# network/unet_mobilenet.py
# -*- coding: utf-8 -*-
"""
U-Net with MobileNetV2 encoder (CemSNet 论文 U-Net 变体).

结构:
  - encoder: MobileNetV2 (ImageNet 预训练), 提取 5 层特征
  - decoder: U-Net 对称 decoder + skip connection
  - HAAM: 作用于 skip connection (带 residual, 和 DeepLabV3+ 系列一致)

和 DeepLabV3+ 的区别:
  - 无 ASPP, 用 U-Net decoder (上采样 + concat skip) 替代
  - HAAM 作用位置: skip connection (vs ASPP 输出)

接口兼容 CemSNet 的 build_optimizer:
  - self.backbone: MobileNetV2 encoder (lr = 0.1 * base_lr)
  - self.classifier: U-Net decoder (lr = base_lr)
"""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from network.haam import HAAM


class MobileNetV2Backbone(nn.Module):
    """
    MobileNetV2 encoder, 提取 5 层特征用于 U-Net skip connection.

    返回 [feat1, feat2, feat3, feat4, feat5]:
      feat1: stride 2,  16 ch   (浅层细节)
      feat2: stride 4,  24 ch
      feat3: stride 8,  32 ch
      feat4: stride 16, 96 ch
      feat5: stride 32, 320 ch  (深层语义)
    """

    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        mobilenet = mobilenet_v2(weights=weights)
        self.features = mobilenet.features  # nn.Sequential, 19 blocks (indices 0-18)

    def forward(self, x):
        # MobileNetV2 19 blocks 实测通道/stride 分布:
        #   [0]:    s2, 32ch (中间, 不是输出)
        #   [1]:    s2, 16ch  -> feat1
        #   [2-3]:  s4, 24ch  -> feat2
        #   [4-6]:  s8, 32ch  -> feat3
        #   [7-13]: s16, 96ch -> feat4
        #   [14-17]:s32, 320ch-> feat5 (跳过 [18] = 1x1 conv to 1280, 那是分类头)
        feat1 = self.features[0](x)
        feat1 = self.features[1](feat1)   # stride 2, 16 ch
        feat2 = self.features[2](feat1)   # stride 4
        feat2 = self.features[3](feat2)   # 24 ch
        feat3 = self.features[4](feat2)   # stride 8
        feat3 = self.features[5](feat3)
        feat3 = self.features[6](feat3)   # 32 ch
        feat4 = self.features[7](feat3)   # stride 16
        for i in range(8, 14):
            feat4 = self.features[i](feat4)  # 96 ch
        feat5 = self.features[14](feat4)  # stride 32
        for i in range(15, 18):
            feat5 = self.features[i](feat5)  # 320 ch
        return [feat1, feat2, feat3, feat4, feat5]


class unetUp(nn.Module):
    """
    U-Net 上采样模块: skip(feat) + up(prev) -> concat -> 2x Conv -> 上采样.
    可选 HAAM 作用于 skip 特征 (带 residual, 和 DeepLabV3+ 系列一致).
    """

    def __init__(self, in_channels, out_channels, skip_channels, use_haam=False):
        super().__init__()
        self.use_haam = use_haam
        if use_haam:
            self.haam = HAAM(in_channels=skip_channels)

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, skip, prev):
        if self.use_haam:
            skip = self.haam(skip)  # HAAM 内部已做 residual: return x + F_final
        out = torch.cat([skip, self.up(prev)], dim=1)
        out = self.relu(self.bn1(self.conv1(out)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out


class UnetMobileNet(nn.Module):
    """
    U-Net + MobileNetV2 encoder + HAAM (CemSNet 论文 U-Net 变体).

    参数:
        num_classes: 类别数 (含背景)
        use_haam: 是否在 skip connection 上启用 HAAM
        pretrained_backbone: 是否用 ImageNet 预训练权重初始化 MobileNetV2
    """

    def __init__(self, num_classes=2, use_haam=False, pretrained_backbone=True, **kwargs):
        super().__init__()
        # 忽略 kwargs 里的 output_stride (MobileNetV2 用标准 stride, U-Net 不需要 OS)
        self.backbone = MobileNetV2Backbone(pretrained=pretrained_backbone)

        # MobileNetV2 5 层通道数
        skip_filters = [16, 24, 32, 96]   # feat1-4
        feat5_ch = 320
        out_filters = [64, 128, 256, 512]

        # concat 后通道: skip + up(prev)
        in_filters = [
            skip_filters[0] + out_filters[1],  # 16 + 128 = 144
            skip_filters[1] + out_filters[2],  # 24 + 256 = 280
            skip_filters[2] + out_filters[3],  # 32 + 512 = 544
            skip_filters[3] + feat5_ch,         # 96 + 320 = 416
        ]

        # 4 层上采样 (从深到浅), 每层可选 HAAM
        self.up_concat4 = unetUp(in_filters[3], out_filters[3], skip_filters[3], use_haam=use_haam)
        self.up_concat3 = unetUp(in_filters[2], out_filters[2], skip_filters[2], use_haam=use_haam)
        self.up_concat2 = unetUp(in_filters[1], out_filters[1], skip_filters[1], use_haam=use_haam)
        self.up_concat1 = unetUp(in_filters[0], out_filters[0], skip_filters[0], use_haam=use_haam)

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
        # (backbone 用 0.1*lr, classifier 用 1.0*lr, 和 DeepLabV3+ 一致)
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
        # (之前用 self.modules() 会覆盖 MobileNetV2 的 ImageNet 权重)
        for m in self.classifier.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
