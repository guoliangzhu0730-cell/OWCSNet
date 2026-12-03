# network/haam.py
# -*- coding: utf-8 -*-
"""
HAAM (Hybrid Adaptive Attention Module).

来源: CemSNet (Yang et al., 2026) Section 3.3, 基于 AAU-Net [25] 的 HAAM 模块.
论文: "Deep Learning-Based Adaptive Characterization Identification of Cement
       Microstructure in Well Cement", Case Studies in Construction Materials 24 (2026) e05903.

结构:
  输入 F_input (c, h, w) 经过 3 路并行卷积:
    - 3x3 标准卷积          -> F_3x3    (c', h, w)
    - 5x5 卷积              -> F_5x5    (c', h, w)
    - 3x3 空洞卷积 dilation=3 -> F_dilated (c', h, w)

  Channel Self-Attention Block (CSAB, 作用于 F_5x5, F_dilated):
    - F_sum   = F_5x5 + F_dilated            # pixel-wise addition (论文原文)
    - F_GAP   = GAP(F_sum)                    # (b, c')
    - F_f_GAP = ReLU(BN(FC1(F_GAP)))          # FC -> BN -> ReLU
    - α       = Sigmoid(FC2(F_f_GAP))         # (b, c', 1, 1)
    - α'      = 1 - α                          # 互补通道注意力
    - F_C_5x5    = α  ⊗ F_5x5
    - F_C_dilated= α' ⊗ F_dilated
    - F_C_S   = 1x1 conv(F_C_5x5 + F_C_dilated)   # 论文式 (7)

  Spatial Self-Attention Block (SSAB, 作用于 F_3x3, F_C_S):
    - F_s     = 3x3 conv(F_3x3)
    - β       = Sigmoid(1x1 conv(ReLU(F_C_S + F_s)))   # 论文式 (8), 单通道
    - β'      = 1 - β
    - F_final = 1x1 conv[ concat(β ⊗ F_C_S, β' ⊗ F_s) ]

集成位置: DeepLabHeadV3Plus.forward() 中, ASPP 输出 (256 ch) 之后, 上采样/concat low_level 之前.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HAAM(nn.Module):
    """
    Hybrid Adaptive Attention Module.

    参数:
        in_channels: 输入通道数 (ASPP 输出 256)
        reduced_channels: 三路并行卷积的输出通道数 c' (默认 = in_channels)
        out_channels: HAAM 最终输出通道数 (默认 = in_channels, 保持形状以便无缝替换)
        reduction: 通道注意力的 FC 降维比 (SE-style, 默认 16)
    """

    def __init__(self, in_channels, reduced_channels=None, out_channels=None, reduction=16):
        super(HAAM, self).__init__()
        c = in_channels
        c_prime = reduced_channels if reduced_channels is not None else c
        c_out = out_channels if out_channels is not None else c

        # --- 三路并行卷积 (论文 Fig. 6) ---
        self.conv_3x3 = nn.Sequential(
            nn.Conv2d(c, c_prime, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_prime),
            nn.ReLU(inplace=True),
        )
        self.conv_5x5 = nn.Sequential(
            nn.Conv2d(c, c_prime, 5, padding=2, bias=False),
            nn.BatchNorm2d(c_prime),
            nn.ReLU(inplace=True),
        )
        self.conv_dilated = nn.Sequential(
            nn.Conv2d(c, c_prime, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(c_prime),
            nn.ReLU(inplace=True),
        )

        # --- Channel Self-Attention (CSAB, 论文 Fig. 7) ---
        # FC -> BN -> ReLU -> FC -> Sigmoid
        hidden = max(c_prime // reduction, 4)
        self.fc1 = nn.Linear(c_prime, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, c_prime)

        # --- Spatial Self-Attention (SSAB, 论文 Fig. 8) ---
        # F_C_S = 1x1 conv(F_C_5x5 + F_C_dilated)
        self.spatial_conv_cs = nn.Conv2d(c_prime, c_prime, 1, bias=False)
        # F_s = 3x3 conv(F_3x3)
        self.spatial_conv_s = nn.Conv2d(c_prime, c_prime, 3, padding=1, bias=False)
        # β = Sigmoid(1x1 conv(ReLU(F_C_S + F_s)))  -> 单通道
        self.beta_conv = nn.Conv2d(c_prime, 1, 1, bias=False)

        # --- 最终融合: 1x1 conv(concat(β*F_C_S, β'*F_s)) -> c_out ---
        # 不加 ReLU: 残差分支需要能正能负, 否则只能正向调节 ASPP 特征
        self.final_conv = nn.Sequential(
            nn.Conv2d(2 * c_prime, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self._init_weight()

    def forward(self, x):
        b = x.shape[0]

        # 三路并行卷积
        F_3x3 = self.conv_3x3(x)
        F_5x5 = self.conv_5x5(x)
        F_dilated = self.conv_dilated(x)

        # --- Channel Self-Attention ---
        F_sum = F_5x5 + F_dilated                           # (b, c', h, w)
        f_gap = F.adaptive_avg_pool2d(F_sum, 1).view(b, -1)  # (b, c')
        f = self.fc1(f_gap)                                  # FC
        f = self.bn1(f)                                      # BN
        f = F.relu(f, inplace=True)                          # ReLU
        f = self.fc2(f)                                      # FC
        alpha = torch.sigmoid(f).view(b, -1, 1, 1)           # (b, c', 1, 1)
        alpha_c = 1.0 - alpha

        F_C_5x5 = alpha * F_5x5
        F_C_dilated = alpha_c * F_dilated

        # F_C_S = 1x1 conv(F_C_5x5 + F_C_dilated)  论文式 (7)
        F_C_S = self.spatial_conv_cs(F_C_5x5 + F_C_dilated)  # (b, c', h, w)

        # --- Spatial Self-Attention ---
        F_s = self.spatial_conv_s(F_3x3)                     # (b, c', h, w)
        # β = Sigmoid(1x1 conv(ReLU(F_C_S + F_s)))  论文式 (8)
        F_comb = F.relu(F_C_S + F_s, inplace=True)           # (b, c', h, w)
        beta = torch.sigmoid(self.beta_conv(F_comb))         # (b, 1, h, w)
        beta_c = 1.0 - beta

        # F_final = 1x1 conv[ concat(β*F_C_S, β'*F_s) ]
        F_cat = torch.cat([beta * F_C_S, beta_c * F_s], dim=1)  # (b, 2c', h, w)
        F_final = self.final_conv(F_cat)                        # (b, c_out, h, w)

        # 残差连接: 保证 HAAM 至少不破坏 ASPP 学到的特征
        # 最坏情况 F_final=0, 输出=输入; 最好情况 F_final 学到注意力精炼
        return x + F_final

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
