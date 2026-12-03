# network/transunet.py
# -*- coding: utf-8 -*-
"""
TransUNet (R50-ViT-B/16 混合编码器 + CUP 解码器).

为什么放进对比: 它代表"用全局注意力替代局部卷积"的另一条路线. 本文的做法是
保留卷积编码器, 只在跳跃连接上做**局部**的多尺度筛选 (HAAM);
TransUNet 的做法是在编码器最深处插入 12 层自注意力, 让每个位置直接看到全图.
两者都想解决"浅层特征缺语义"的问题, 手段一个在跳跃连接、一个在编码器末端.

结构:
  encoder = ResNetV2-50 前三个 stage (s16) + ViT-B/16 的 12 层 Transformer
      hybrid patch embedding: 在 s16 特征图上用 1x1 卷积投影到 768 维,
      故 token 网格 = 输入 / 16 (512 输入 -> 32x32 = 1024 个 token)
  decoder = CUP (Cascaded UPsampler): 4 级 "上采样 + 拼接 skip + 双卷积"
      skip 取自 ResNetV2 的三层中间特征:
          s8  512ch (stages.1)
          s4  256ch (stages.0)
          s2   64ch (stem.norm)
      通道数 (256, 128, 64, 16) 与原文一致

实现说明 (三点必须在正文/脚注交代的差异):

1) 主干权重来源与其余各行**不同**. 其余各行 (U-Net/DeepLabV3+/UNet++/
   Attention U-Net) 用的是 torchvision 的 ResNet50 IMAGENET1K_V1;
   TransUNet 的混合主干是 BiT 风格的 ResNetV2-50 + ViT-B/16, 权重取
   timm 的 `vit_base_r50_s16_384.orig_in21k_ft_in1k` —— ImageNet-21k 预训练后
   在 ImageNet-1k 上微调, 故**最终权重的监督数据是 ImageNet-1k**, 与其余各行
   的 IMAGENET1K_V1 同源. 架构与原文完全一致 (R50-ViT-B/16, 12 层, 768 维);
   不换成 torchvision ResNet50, 因为那样 ViT 就失去与之匹配的预训练, 不再是原方法.

2) 参数量约 1.03e8 (编码器 98M + 解码器 4.4M), 是 U-Net+ResNet50 的两倍以上.
   表 5 需并列参数量列, 避免读成"同等容量下的比较".

3) 位置编码. 该权重预训练在 384 输入 (24x24 token), 本文输入 512 (32x32 token),
   用 timm 的 `dynamic_img_size=True` 对位置编码做双三次插值 —— 这与原文
   在非预训练分辨率上的做法一致, 也是 ViT 迁移的标准手段.
   (选 384 那一组而非 224 那一组的附带好处: 24 -> 32 的外插幅度小于 14 -> 32.)

skip 特征通过 forward hook 取出, 而非重跑一遍卷积主干: 后者会让编码器的
卷积部分算两次. hook 挂在固定的三个子模块上, 形状在 __init__ 后即可校验.

接口兼容 CemSNet 的 build_optimizer:
  - self.backbone:   整个预训练编码器 (ResNetV2 + ViT blocks), lr = 0.1 * base_lr
  - self.classifier: CUP 解码器 + 输出头, lr = base_lr

注意: 输入边长需为 16 的整数倍 (本文固定 512).

来源: Chen et al., TransUNet: Transformers Make Strong Encoders for Medical
      Image Segmentation, arXiv:2102.04306, 2021.
"""
import torch
import torch.nn as nn

# skip 特征所在的三个子模块名, 与通道数. 顺序 = 解码时的使用顺序 (深 -> 浅)
_SKIP_NODES = [("stages.1", 512), ("stages.0", 256), ("stem.norm", 64)]


def _skip_hook(module, inputs, output):
    """
    把 skip 特征存在**被 hook 的子模块**上, 而不是存在 TransUNet 实例上.

    原因: 训练时模型被 DataParallel 包裹. replicate() 为每张卡生成新的模块对象,
    但 __dict__ 是浅拷贝 —— 若把 skip 存进 self._skips 这个 dict, 所有 replica
    共用同一个 dict 对象, 多卡并发写会互相覆盖. 存成子模块的属性则各 replica
    各写自己的 __dict__, 天然隔离.
    """
    module._cem_skip = output


class DecoderBlock(nn.Module):
    """CUP 的一级: 上采样 -> (可选)拼接 skip -> 2 x (3x3 Conv + BN + ReLU)."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([skip, x], dim=1)
        return self.block(x)


class TransUNet(nn.Module):
    """
    TransUNet: R50-ViT-B/16 混合编码器 + CUP 解码器.

    参数:
        num_classes: 类别数 (含背景)
        pretrained_backbone: 是否加载 timm 预训练权重
        model_name: timm 模型名. 默认 R50-ViT-B/16 的 in1k 微调版
                    (架构与原文一致, 最终监督数据为 ImageNet-1k, 与其余各行同源).
                    若要改回原文的纯 21k 权重, 传
                    "vit_base_r50_s16_224.orig_in21k" —— 参数量与显存开销几乎相同
                    (只差位置编码的 0.3M), 换权重不会让模型变轻.
    """

    def __init__(self, num_classes=2, pretrained_backbone=True,
                 model_name="vit_base_r50_s16_384.orig_in21k_ft_in1k", **kwargs):
        super().__init__()
        import timm

        # num_classes=0 去掉分类头; dynamic_img_size 让位置编码随输入尺寸插值
        vit = timm.create_model(model_name, pretrained=pretrained_backbone,
                                num_classes=0, dynamic_img_size=True)
        self.backbone = vit
        self.embed_dim = vit.embed_dim                 # 768
        self.num_prefix_tokens = vit.num_prefix_tokens  # 1 (cls token)

        # 在卷积主干的三个节点上挂 hook, 前向时把 skip 存进 self._skips
        cnn = vit.patch_embed.backbone
        self.cnn_nodes = [cnn.get_submodule(name) for name, _ in _SKIP_NODES]
        for mod in self.cnn_nodes:
            mod.register_forward_hook(_skip_hook)

        dec = [256, 128, 64, 16]
        self.decoder = nn.ModuleList([
            DecoderBlock(self.embed_dim, _SKIP_NODES[0][1], dec[0]),   # s16 -> s8
            DecoderBlock(dec[0], _SKIP_NODES[1][1], dec[1]),           # s8  -> s4
            DecoderBlock(dec[1], _SKIP_NODES[2][1], dec[2]),           # s4  -> s2
            DecoderBlock(dec[2], 0, dec[3]),                           # s2  -> s1, 无 skip
        ])
        self.final = nn.Conv2d(dec[3], num_classes, 1)

        self.classifier = nn.ModuleList([self.decoder, self.final])
        self._init_weight()

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 16 or w % 16:
            raise RuntimeError(f"TransUNet 输入边长需为 16 的倍数, 收到 {(h, w)}")

        # forward_features 内部会跑卷积主干 (触发 hook) -> patch embed -> 12 层 Transformer
        tokens = self.backbone.forward_features(x)          # (b, 1 + hw/256, 768)
        tokens = tokens[:, self.num_prefix_tokens:, :]      # 丢掉 cls token
        b, n, c = tokens.shape
        gh, gw = h // 16, w // 16
        assert n == gh * gw, f"token 数 {n} 与网格 {gh}x{gw} 不符"
        # (b, n, c) -> (b, c, gh, gw): 序列还原成特征图, 供卷积解码器使用
        feat = tokens.transpose(1, 2).reshape(b, c, gh, gw)

        for i, blk in enumerate(self.decoder):
            # 最后一级无 skip (原文 skip_channels = 512/256/64/0)
            skip = self.cnn_nodes[i]._cem_skip if i < len(self.cnn_nodes) else None
            feat = blk(feat, skip)
        return self.final(feat)

    def _init_weight(self):
        # 只初始化 decoder, 不动预训练编码器
        for m in self.classifier.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
