# network/unet_resnet.py
# -*- coding: utf-8 -*-
"""
U-Net with ResNet encoder (CemSNet 论文 U-Net 变体, ResNet backbone 版本).

结构:
  - encoder: ResNet50 (ImageNet 预训练), 提取 5 层特征
      feat1: stride 2,   64 ch   (conv1 + BN + ReLU, 浅层细节)
      feat2: stride 4,  256 ch   (layer1)
      feat3: stride 8,  512 ch   (layer2)
      feat4: stride 16,1024 ch   (layer3)
      feat5: stride 32,2048 ch   (layer4, 深层语义)
  - decoder: U-Net 对称 decoder + skip connection
  - HAAM: 作用于 skip connection (带 residual, 和 DeepLabV3+ 系列一致)
      注意: ResNet skip 通道宽 (最高 1024), HAAM 用 reduced_channels 压缩
      c' = max(32, in_channels // 4), 避免 HAAM 参数爆炸

和 DeepLabV3+ 的区别:
  - 无 ASPP, 用 U-Net decoder (上采样 + concat skip) 替代
  - HAAM 作用位置: skip connection (vs ASPP 输出)

接口兼容 CemSNet 的 build_optimizer:
  - self.backbone: ResNet encoder (lr = 0.1 * base_lr)
  - self.classifier: U-Net decoder (lr = base_lr)
"""
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from network.haam import HAAM
from network.attention import SEBlock, CBAM, AttentionGate


class ResNetBackbone(nn.Module):
    """
    ResNet50 encoder, 提取 5 层特征用于 U-Net skip connection.

    返回 [feat1, feat2, feat3, feat4, feat5]:
      feat1: stride 2,   64 ch   (conv1+BN+ReLU 输出, 浅层细节)
      feat2: stride 4,  256 ch   (layer1)
      feat3: stride 8,  512 ch   (layer2)
      feat4: stride 16,1024 ch   (layer3)
      feat5: stride 32,2048 ch   (layer4, 深层语义)
    """

    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = resnet50(weights=weights)
        self.conv1 = resnet.conv1      # 7x7, stride 2, 64ch
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool  # 3x3, stride 2 -> s4
        self.layer1 = resnet.layer1    # 256ch @ s4
        self.layer2 = resnet.layer2    # 512ch @ s8
        self.layer3 = resnet.layer3    # 1024ch @ s16
        self.layer4 = resnet.layer4    # 2048ch @ s32

    def forward(self, x):
        feat1 = self.relu(self.bn1(self.conv1(x)))  # s2, 64ch
        x = self.maxpool(feat1)                      # s4, 64ch
        feat2 = self.layer1(x)                       # s4, 256ch
        feat3 = self.layer2(feat2)                   # s8, 512ch
        feat4 = self.layer3(feat3)                   # s16, 1024ch
        feat5 = self.layer4(feat4)                   # s32, 2048ch
        return [feat1, feat2, feat3, feat4, feat5]


class unetUp(nn.Module):
    """
    U-Net 上采样模块: skip(feat) + up(prev) -> concat -> 2x Conv -> 上采样.
    可选注意力模块作用于 skip 特征.

    attn 取值:
      "none" / "haam" / "se" / "cbam" / "ag"
    四种注意力挂载在完全相同的位置, 唯一变量是模块本身.

    HAAM 的 reduced_channels 压缩: c' = max(32, skip_channels // 4)
    (SE / CBAM 不需要该压缩, 其瓶颈是 FC 隐层的 reduction=16, 见 attention.py;
     ag 的瓶颈是 F_int = skip_channels // 2)

    "ag" (Attention U-Net 的注意力门) 需要两个输入: skip 与门控信号.
    门控信号取 up(prev), 其通道数 = in_channels - skip_channels.
    """

    def __init__(self, in_channels, out_channels, skip_channels, attn="none"):
        super().__init__()
        self.attn_type = attn
        # 按类型分别命名, 不用统一的 self.attn:
        # 已有 checkpoint 的键名是 up_concatN.haam.*, 改名会导致旧权重无法加载,
        # 且 probe_ckpt_haam.py 依赖键名中的 'haam' 反查开关状态.
        if attn == "haam":
            c_prime = max(32, skip_channels // 4)
            self.haam = HAAM(in_channels=skip_channels, reduced_channels=c_prime)
        elif attn == "se":
            self.se = SEBlock(in_channels=skip_channels)
        elif attn == "cbam":
            self.cbam = CBAM(in_channels=skip_channels)
        elif attn == "ag":
            self.ag = AttentionGate(in_channels=skip_channels,
                                    gate_channels=in_channels - skip_channels)
        elif attn != "none":
            raise ValueError(f"未知 attn: {attn} (可选 none/haam/se/cbam/ag)")

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, skip, prev):
        # ag 需要用上采样后的 prev 作门控信号, 故先算 up(prev)
        up_prev = self.up(prev)
        if self.attn_type == "haam":
            skip = self.haam(skip)      # HAAM 内部已做 residual: return x + F_final
        elif self.attn_type == "se":
            skip = self.se(skip)        # 乘性门控
        elif self.attn_type == "cbam":
            skip = self.cbam(skip)      # 乘性门控
        elif self.attn_type == "ag":
            skip = self.ag(skip, up_prev)   # 空间门控, 条件于深层语义
        out = torch.cat([skip, up_prev], dim=1)
        out = self.relu(self.bn1(self.conv1(out)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out


class UnetResNet(nn.Module):
    """
    U-Net + ResNet50 encoder + 可选跳跃连接注意力 (CemSNet 论文 U-Net 变体, ResNet 版本).

    参数:
        num_classes: 类别数 (含背景)
        use_haam: 兼容旧接口. attn 为 None 时, True -> "haam", False -> "none"
        attn: 跳跃连接上的注意力模块, "none"/"haam"/"se"/"cbam"/"ag".
              显式给出时优先于 use_haam.
        pretrained_backbone: 是否用 ImageNet 预训练权重初始化 ResNet
    """

    def __init__(self, num_classes=2, use_haam=False, pretrained_backbone=True,
                 attn=None, **kwargs):
        super().__init__()
        if attn is None:
            attn = "haam" if use_haam else "none"
        self.attn_type = attn
        # 忽略 kwargs 里的 output_stride (ResNet 用标准 stride, U-Net 不需要 OS)
        self.backbone = ResNetBackbone(pretrained=pretrained_backbone)

        # ResNet50 5 层通道数
        skip_filters = [64, 256, 512, 1024]   # feat1-4
        feat5_ch = 2048
        out_filters = [64, 128, 256, 512]

        # concat 后通道: skip + up(prev)
        in_filters = [
            skip_filters[0] + out_filters[1],   # 64 + 128 = 192
            skip_filters[1] + out_filters[2],   # 256 + 256 = 512
            skip_filters[2] + out_filters[3],   # 512 + 512 = 1024
            skip_filters[3] + feat5_ch,          # 1024 + 2048 = 3072
        ]

        # 4 层上采样 (从深到浅), 每层挂同一种注意力
        self.up_concat4 = unetUp(in_filters[3], out_filters[3], skip_filters[3], attn=attn)
        self.up_concat3 = unetUp(in_filters[2], out_filters[2], skip_filters[2], attn=attn)
        self.up_concat2 = unetUp(in_filters[1], out_filters[1], skip_filters[1], attn=attn)
        self.up_concat1 = unetUp(in_filters[0], out_filters[0], skip_filters[0], attn=attn)

        # 最终上采样 + 卷积 (恢复到输入分辨率)
        self.up_conv = nn.Sequential(
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(out_filters[0], out_filters[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(out_filters[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_filters[0], out_filters[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(out_filters[0]),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Conv2d(out_filters[0], num_classes, 1)

        # 包装 decoder 成 classifier, 方便 build_optimizer 分组学习率
        self.classifier = nn.ModuleList([
            self.up_concat4, self.up_concat3, self.up_concat2, self.up_concat1,
            self.up_conv, self.final,
        ])

        self._init_weight()

    def forward(self, x):
        [feat1, feat2, feat3, feat4, feat5] = self.backbone(x)

        up4 = self.up_concat4(feat4, feat5)
        up3 = self.up_concat3(feat3, up4)
        up2 = self.up_concat2(feat2, up3)
        up1 = self.up_concat1(feat1, up2)

        up1 = self.up_conv(up1)
        return self.final(up1)

    def _init_weight(self):
        # 只初始化 classifier (decoder), 不动 backbone - 保留预训练权重
        for m in self.classifier.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
