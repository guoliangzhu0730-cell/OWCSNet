# network/unet_vgg.py
# -*- coding: utf-8 -*-
"""
Original U-Net (Ronneberger et al., 2015) - CemSNet 论文 [12] 对比基线.

经典 VGG-style encoder + 对称 decoder + skip connection.
- 无预训练 backbone (original U-Net 从零训练)
- 无 HAAM, 无 ASPP
- 输入 512x512 -> 输出 512x512 (padding=1 保持尺寸)

结构 (input 3x512x512):
  Encoder:
    inc  (DoubleConv 3->64)    : 512x512x64   (skip1)
    down1 (MaxPool+DoubleConv) : 256x256x128  (skip2)
    down2                     : 128x128x256  (skip3)
    down3                     :  64x 64x512  (skip4)
    down4 (bottleneck)        :  32x 32x1024

  Decoder:
    up4: ConvT(1024->512) + concat skip4(512) -> DoubleConv -> 64x64x512
    up3: ConvT(512->256)  + concat skip3(256) -> DoubleConv -> 128x128x256
    up2: ConvT(256->128)  + concat skip2(128) -> DoubleConv -> 256x256x128
    up1: ConvT(128->64)   + concat skip1(64)  -> DoubleConv -> 512x512x64
    final: 1x1 Conv 64 -> num_classes

接口兼容 build_optimizer:
  - self.backbone: encoder (5 层 DoubleConv) lr = 0.1 * base_lr
  - self.classifier: decoder (4 层 Up + final) lr = base_lr
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2x2 + DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """
    ConvTranspose2d 2x2 stride 2 (halves channels) + concat skip + DoubleConv.

    forward(skip, prev):
      prev (b, prev_ch, h, w) -> up -> (b, prev_ch//2, 2h, 2w)
      concat skip (b, skip_ch, 2h, 2w) -> (b, prev_ch//2 + skip_ch, 2h, 2w)
      DoubleConv -> (b, out_ch, 2h, 2w)
    """

    def __init__(self, prev_channels, skip_channels, out_channels):
        super().__init__()
        up_ch = prev_channels // 2
        self.up = nn.ConvTranspose2d(prev_channels, up_ch, 2, stride=2)
        self.conv = DoubleConv(up_ch + skip_channels, out_channels)

    def forward(self, skip, prev):
        prev = self.up(prev)
        out = torch.cat([skip, prev], dim=1)
        return self.conv(out)


class UnetVGG(nn.Module):
    """
    Original U-Net (Ronneberger 2015), VGG-style encoder, from scratch.

    参数:
        num_classes: 类别数 (含背景)
        use_haam: 接口兼容, 原始 U-Net 不支持 HAAM, 强制 False
        pretrained_backbone: 接口兼容, 原始 U-Net 无预训练, 忽略
    """

    def __init__(self, num_classes=2, use_haam=False, pretrained_backbone=False, **kwargs):
        super().__init__()
        if use_haam:
            print("[UnetVGG] warning: original U-Net does not support HAAM, use_haam ignored.")
        if pretrained_backbone:
            print("[UnetVGG] warning: original U-Net is from scratch, pretrained_backbone ignored.")

        # --- Encoder (backbone) ---
        self.backbone = nn.Module()
        self.backbone.inc = DoubleConv(3, 64)
        self.backbone.down1 = Down(64, 128)
        self.backbone.down2 = Down(128, 256)
        self.backbone.down3 = Down(256, 512)
        self.backbone.down4 = Down(512, 1024)

        # --- Decoder (classifier) ---
        self.up4 = Up(1024, 512, 512)
        self.up3 = Up(512, 256, 256)
        self.up2 = Up(256, 128, 128)
        self.up1 = Up(128, 64, 64)
        self.final = nn.Conv2d(64, num_classes, 1)

        self.classifier = nn.ModuleList([
            self.up4, self.up3, self.up2, self.up1, self.final,
        ])

        self._init_weight()

    def forward(self, x):
        s1 = self.backbone.inc(x)       # 512x512x64
        s2 = self.backbone.down1(s1)    # 256x256x128
        s3 = self.backbone.down2(s2)    # 128x128x256
        s4 = self.backbone.down3(s3)    #  64x 64x512
        b = self.backbone.down4(s4)     #  32x 32x1024

        u4 = self.up4(s4, b)            #  64x 64x512
        u3 = self.up3(s3, u4)           # 128x128x256
        u2 = self.up2(s2, u3)           # 256x256x128
        u1 = self.up1(s1, u2)           # 512x512x64

        return self.final(u1)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
