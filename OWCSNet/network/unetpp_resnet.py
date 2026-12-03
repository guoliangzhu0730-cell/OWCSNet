# network/unetpp_resnet.py
# -*- coding: utf-8 -*-
"""
UNet++ (Nested U-Net) with ResNet50 encoder.

为什么放进对比: 它与本文是**针对同一问题的两种不同解法**.
U-Net 的跳跃连接把编码器浅层特征直接送给解码器, 这些特征分辨率高但未经语义
筛选. 本文的做法是在跳跃连接上挂注意力模块做筛选 (2.4.4 节位置 A);
UNet++ 的做法是把单条跳跃连接换成嵌套的稠密连接, 让浅层特征在与深层拼接前
先经过若干个卷积块逐级"补语义". 两者都不改动编码器, 挂载点也相同, 因此
UNet++ 是本文最直接的对照方法, 而非泛泛的 baseline.

结构 (X^{i,j}, i = 编码层级, j = 该层级上的嵌套深度):
    X^{0,0} X^{0,1} X^{0,2} X^{0,3} X^{0,4}   <- s2,  64ch
    X^{1,0} X^{1,1} X^{1,2} X^{1,3}           <- s4,  256ch
    X^{2,0} X^{2,1} X^{2,2}                   <- s8,  512ch
    X^{3,0} X^{3,1}                           <- s16, 1024ch
    X^{4,0}                                   <- s32, 2048ch
X^{i,0} 由编码器给出; j > 0 时
    X^{i,j} = Conv( [X^{i,0}, ..., X^{i,j-1}, Up(X^{i+1,j-1})] )
即同层级所有前序节点 + 下一层级前一深度节点的上采样, 全部拼接后过卷积块.

编码器与 unet_resnet.py 共用同一个 ResNetBackbone, 因此主干权重来源
(torchvision IMAGENET1K_V1)、特征层选取、输入归一化与其余各行完全一致,
差异只在解码器结构上.

深监督: 原文可选对 X^{0,1..4} 各出一个 head 求平均损失. 本文其余各行均无深监督,
为保持可比默认关闭 (deep_supervision=False), 只用 X^{0,4} 出图.

接口兼容 CemSNet 的 build_optimizer:
  - self.backbone:   ResNet encoder (lr = 0.1 * base_lr)
  - self.classifier: 全部嵌套解码块 + 输出头 (lr = base_lr)

来源: Zhou et al., UNet++: A Nested U-Net Architecture for Medical Image
      Segmentation, MICCAI DLMIA 2018 / TMI 2019.
"""
import torch
import torch.nn as nn

from network.unet_resnet import ResNetBackbone


class ConvBlock(nn.Module):
    """UNet++ 的基本节点: 2 x (3x3 Conv + BN + ReLU), 与 unetUp 的卷积部分一致."""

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


class UnetPlusPlusResNet(nn.Module):
    """
    UNet++ + ResNet50 encoder.

    参数:
        num_classes: 类别数 (含背景)
        pretrained_backbone: 是否用 ImageNet 预训练权重初始化 ResNet
        deep_supervision: 是否对 X^{0,1..4} 各出一个 head. 默认 False,
                          与本文其余各行一致 (其余各行均无深监督).
    """

    def __init__(self, num_classes=2, pretrained_backbone=True,
                 deep_supervision=False, **kwargs):
        super().__init__()
        self.deep_supervision = deep_supervision
        # 忽略 kwargs 里的 output_stride / use_haam / attn:
        # ResNet 用标准 stride, 且 UNet++ 作为对照方法不挂注意力
        self.backbone = ResNetBackbone(pretrained=pretrained_backbone)

        # 编码器各层级通道 (X^{i,0}) 与解码器各层级统一输出通道
        enc = [64, 256, 512, 1024, 2048]
        dec = [64, 128, 256, 512]     # 与 unet_resnet.py 的 out_filters 一致

        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

        # X^{i,j} 的输入通道 = 同层级前序节点通道之和 + 下一层级 j-1 节点通道
        #   同层级: X^{i,0} 为 enc[i], X^{i,1..j-1} 均为 dec[i]
        #   下一层级: i+1 层的 j-1 节点, j-1 == 0 时是 enc[i+1], 否则是 dec[i+1]
        def in_ch(i, j):
            same = enc[i] + dec[i] * (j - 1)
            below = enc[i + 1] if j == 1 else dec[i + 1]
            return same + below

        # i 从 0 (最浅, s2) 到 3 (s16); j 从 1 到 4-i
        self.blocks = nn.ModuleDict()
        for i in range(4):
            for j in range(1, 5 - i):
                self.blocks[f"x{i}_{j}"] = ConvBlock(in_ch(i, j), dec[i])

        # X^{0,j} 在 s2 上, 需再上采样一次回到输入分辨率
        def make_head():
            return nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor=2),
                nn.Conv2d(dec[0], dec[0], 3, padding=1, bias=False),
                nn.BatchNorm2d(dec[0]),
                nn.ReLU(inplace=True),
                nn.Conv2d(dec[0], num_classes, 1),
            )

        # 深监督时 X^{0,1..4} 各一个 head; 否则只有 X^{0,4} 一个
        n_heads = 4 if deep_supervision else 1
        self.heads = nn.ModuleList([make_head() for _ in range(n_heads)])

        self.classifier = nn.ModuleList([self.blocks, self.heads])
        self._init_weight()

    def forward(self, x):
        # X^{i,0} 来自编码器
        f = self.backbone(x)                       # [s2/64, s4/256, s8/512, s16/1024, s32/2048]
        node = {(i, 0): f[i] for i in range(5)}

        # 按 j 递增填表: 计算 X^{i,j} 时 X^{i,0..j-1} 与 X^{i+1,j-1} 均已就绪
        for j in range(1, 5):
            for i in range(4 - j + 1):
                same = [node[(i, k)] for k in range(j)]
                below = self.up(node[(i + 1, j - 1)])
                node[(i, j)] = self.blocks[f"x{i}_{j}"](torch.cat(same + [below], dim=1))

        if self.deep_supervision and self.training:
            # 训练时返回 4 个输出, 由损失端平均; 推理时仍只用最深的那个
            return [h(node[(0, k)]) for h, k in zip(self.heads, range(1, 5))]
        return self.heads[-1](node[(0, 4)])

    def _init_weight(self):
        # 只初始化 decoder, 不动 backbone - 保留预训练权重
        for m in self.classifier.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

