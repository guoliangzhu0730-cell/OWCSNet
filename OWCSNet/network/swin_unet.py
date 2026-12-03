# network/swin_unet.py
# -*- coding: utf-8 -*-
"""
Swin-Unet (Cao et al., ECCV 2022 Workshop) - 论文对比基线.

结构 (和官方实现一致的 U 形纯 Transformer):
  - encoder: Swin Transformer Tiny (ImageNet 预训练, 由 timm 提供)
      stage1: stride 4,   96 ch  (128x128 @ 512 输入)
      stage2: stride 8,  192 ch  (64x64)
      stage3: stride 16, 384 ch  (32x32)
      stage4: stride 32, 768 ch  (16x16)
  - decoder: 对称的 Swin decoder
      每级 = PatchExpand(2x 上采样, 通道减半) -> concat skip -> Linear 降维 -> 2x SwinBlock
  - 输出头: FinalPatchExpand (4x 上采样) -> 1x1 Conv 到 num_classes

和 U-Net 系列的区别:
  - encoder/decoder 全部是 window attention, 无卷积 (除最后 1x1 投影)
  - 上采样用 patch expanding (Linear + reshape), 不是插值/转置卷积

注意:
  - img_size 固定 512 (与 --crop_size 512 一致). timm 内部对 window padding,
    所以 encoder 沿用预训练的 window_size=7; decoder 是新初始化的, 用 window_size=8
    以整除各级分辨率 (32/8, 64/8, 128/8).
  - 不带 HAAM (use_haam 被忽略) —— 这是外部对比模型, 保持原始结构.

接口兼容 CemSNet 的 build_optimizer:
  - self.backbone: Swin encoder (lr = 0.1 * base_lr)
  - self.classifier: decoder + 输出头 (lr = base_lr)
"""
import timm
import torch
import torch.nn as nn


class PatchExpand(nn.Module):
    """
    2x 上采样: (B, H, W, C) -> (B, 2H, 2W, C//2).

    实现方式和官方 Swin-Unet 一致: Linear 把通道扩到 2C, 再把 4 个子通道组
    重排成 2x2 空间像素 (每个新像素 C/2 通道).
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = norm_layer(dim // 2)

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        x = self.expand(x)                                  # (B, H, W, 2C)
        x = x.view(B, H, W, 2, 2, C // 2)                    # 拆成 2x2 子像素
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()         # (B, H, 2, W, 2, C/2)
        x = x.view(B, H * 2, W * 2, C // 2)                  # (B, 2H, 2W, C/2)
        return self.norm(x)


class FinalPatchExpand(nn.Module):
    """
    4x 上采样, 通道不变: (B, H, W, C) -> (B, 4H, 4W, C).
    用于把 stride-4 的特征恢复到输入分辨率.
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.norm = norm_layer(dim)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)                                  # (B, H, W, 16C)
        x = x.view(B, H, W, 4, 4, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()         # (B, H, 4, W, 4, C)
        x = x.view(B, H * 4, W * 4, C)
        return self.norm(x)


class SwinDecoderStage(nn.Module):
    """
    一级 decoder: PatchExpand(prev) -> concat(skip) -> Linear 降维 -> depth 个 SwinBlock.

    参数:
        in_dim:     上一级(更深)特征的通道数
        skip_dim:   同级 encoder skip 的通道数
        out_dim:    本级输出通道数 (= skip_dim)
        resolution: 本级空间分辨率 (H, W)
    """

    def __init__(self, in_dim, skip_dim, out_dim, resolution, num_heads,
                 depth=2, window_size=8):
        super().__init__()
        from timm.models.swin_transformer import SwinTransformerBlock

        self.up = PatchExpand(in_dim)                     # in_dim -> in_dim // 2
        self.reduce = nn.Linear(in_dim // 2 + skip_dim, out_dim, bias=False)
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=out_dim,
                input_resolution=resolution,
                num_heads=num_heads,
                window_size=window_size,
                # 偶数层不 shift, 奇数层 shift 半个窗口 (标准 Swin 交替设置)
                shift_size=0 if (i % 2 == 0) else window_size // 2,
            )
            for i in range(depth)
        ])

    def forward(self, x, skip):
        x = self.up(x)                          # (B, 2H, 2W, in_dim//2)
        x = torch.cat([x, skip], dim=-1)        # 通道维 concat (NHWC)
        x = self.reduce(x)
        for blk in self.blocks:
            x = blk(x)
        return x


class SwinUnet(nn.Module):
    """
    Swin-Unet: Swin-Tiny encoder + 对称 Swin decoder.

    参数:
        num_classes: 类别数 (含背景)
        pretrained_backbone: 是否加载 ImageNet 预训练 Swin-Tiny
        img_size: 输入边长 (必须和训练 crop_size 一致, 默认 512)
    """

    def __init__(self, num_classes=2, pretrained_backbone=True, img_size=512, **kwargs):
        super().__init__()
        self.img_size = img_size

        # encoder: features_only 返回 4 个 stage 的 NHWC 特征
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained_backbone,
            features_only=True,
            img_size=img_size,
        )
        chs = self.backbone.feature_info.channels()        # [96, 192, 384, 768]
        reds = self.backbone.feature_info.reduction()      # [4, 8, 16, 32]
        res = [(img_size // r, img_size // r) for r in reds]

        # decoder: 从最深 (stage4) 往浅走, 每级和对应 skip 融合
        # in_dim 取上一级输出, skip/out_dim 取同级 encoder 通道
        self.dec3 = SwinDecoderStage(chs[3], chs[2], chs[2], res[2], num_heads=12)
        self.dec2 = SwinDecoderStage(chs[2], chs[1], chs[1], res[1], num_heads=6)
        self.dec1 = SwinDecoderStage(chs[1], chs[0], chs[0], res[0], num_heads=3)

        self.final_up = FinalPatchExpand(chs[0])
        self.final = nn.Conv2d(chs[0], num_classes, kernel_size=1, bias=False)

        # 打包成 classifier, 让 build_optimizer 用 base_lr (encoder 用 0.1x)
        self.classifier = nn.ModuleList([
            self.dec3, self.dec2, self.dec1, self.final_up, self.final,
        ])

        self._init_weight()

    def forward(self, x):
        f1, f2, f3, f4 = self.backbone(x)      # NHWC, stride 4/8/16/32

        d3 = self.dec3(f4, f3)                 # stride 16
        d2 = self.dec2(d3, f2)                 # stride 8
        d1 = self.dec1(d2, f1)                 # stride 4

        out = self.final_up(d1)                # (B, H, W, 96)
        out = out.permute(0, 3, 1, 2)          # NHWC -> NCHW
        return self.final(out)

    def _init_weight(self):
        # 只初始化 decoder, 不动 backbone (保留 ImageNet 预训练权重)
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
