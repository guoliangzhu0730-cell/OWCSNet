# network/attention.py
# -*- coding: utf-8 -*-
"""
SE / CBAM / Attention Gate: 用作 HAAM 的对照模块.

目的: 回答"跳跃连接上的增益是来自该位置, 还是来自 HAAM 这一特定模块".
四者挂载在完全相同的位置 (unetUp 的 skip 输入端), 主干/调度/种子一致,
唯一变量是模块本身.

与 HAAM 的两点结构差异 (刻意保留, 不强行对齐):

1) 输出形式. HAAM 三路并行卷积产生一个新张量, 需外加恒等残差 (x + F_att)
   才能保证不破坏原特征; SE / CBAM / AttentionGate 本身是**乘性门控**
   (x * s, s∈(0,1)), 恒等性由门控形式自带, 加残差反而偏离其标准定义.
   故各自保留原始形式.

2) 内部瓶颈. HAAM 的 c' = max(32, C/4) 压缩的是三路卷积的宽度;
   SE/CBAM 的 reduction=16 压缩的是通道注意力 FC 的隐层;
   AttentionGate 的 F_int = C/2 压缩的是两路 1x1 卷积对齐后的公共维度.
   三者不是同一维度, 无法令其"相同", 因此各自采用文献默认值.
   参数量差异见论文表 4.

AttentionGate 与其余三者还有一处**接口**差异: 它需要两个输入 (skip 特征 x
与来自更深层解码路径的门控信号 g), 而 SE/CBAM/HAAM 只吃 skip 一路. 这是
Oktay 等人设计的本意 —— 用粗尺度的语义特征去筛选细尺度的 skip 特征.
在 unetUp 中 g 取 up(prev), 与 skip 空间尺寸已对齐.

来源:
  SE:   Hu et al., Squeeze-and-Excitation Networks, CVPR 2018.
  CBAM: Woo et al., CBAM: Convolutional Block Attention Module, ECCV 2018.
  AG:   Oktay et al., Attention U-Net: Learning Where to Look for the
        Pancreas, MIDL 2018.
"""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: 仅通道注意力, 乘性门控."""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden = max(in_channels // reduction, 4)
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, in_channels)
        self.relu = nn.ReLU(inplace=True)
        self._init_weight()

    def forward(self, x):
        b, c, _, _ = x.shape
        z = x.mean(dim=(2, 3))                       # GAP -> (b, c)
        s = torch.sigmoid(self.fc2(self.relu(self.fc1(z))))
        return x * s.view(b, c, 1, 1)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module: 通道注意力后接空间注意力, 均为乘性门控.

    通道分支: avgpool 与 maxpool 各过共享 MLP, 相加后 sigmoid.
    空间分支: 沿通道取 mean 与 max 拼接 (2 通道), 过 7x7 卷积后 sigmoid.
    """

    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        hidden = max(in_channels // reduction, 4)
        # 共享 MLP (用 1x1 卷积实现, 免去 reshape)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self._init_weight()

    def forward(self, x):
        # --- 通道注意力 ---
        avg = x.mean(dim=(2, 3), keepdim=True)                    # (b, c, 1, 1)
        mx = x.amax(dim=(2, 3), keepdim=True)                     # (b, c, 1, 1)
        ca = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        x = x * ca

        # --- 空间注意力 ---
        avg_s = x.mean(dim=1, keepdim=True)                       # (b, 1, h, w)
        mx_s = x.amax(dim=1, keepdim=True)                        # (b, 1, h, w)
        sa = torch.sigmoid(self.spatial(torch.cat([avg_s, mx_s], dim=1)))
        return x * sa

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)


class AttentionGate(nn.Module):
    """
    Attention U-Net 的注意力门 (Oktay et al., MIDL 2018).

    与 SE/CBAM 的区别是它是**空间**门控且带外部条件: 门控图只有 1 个通道,
    由 skip 特征 x 与更深层的门控信号 g 共同决定, 因此"关注哪里"由语义信号
    指定, 而非从 x 自身推断.

        q = ReLU(W_x(x) + W_g(g))          # 对齐到 F_int 通道后相加
        a = sigmoid(psi(q))                # (b, 1, h, w) 空间门控图
        out = x * a

    参数:
        in_channels:    skip 特征 x 的通道数
        gate_channels:  门控信号 g 的通道数
        inter_channels: 公共维度 F_int, 默认 max(in_channels // 2, 16),
                        取 C/2 是原文的默认设置

    要求 g 与 x 空间尺寸一致. 在 unetUp 中 g = up(prev), 已对齐;
    若不一致则直接报错, 不做静默插值 —— 静默对齐会掩盖上层结构接错的问题.
    """

    def __init__(self, in_channels, gate_channels, inter_channels=None):
        super().__init__()
        f_int = inter_channels or max(in_channels // 2, 16)
        self.w_x = nn.Conv2d(in_channels, f_int, 1, bias=False)
        self.w_g = nn.Conv2d(gate_channels, f_int, 1, bias=False)
        self.psi = nn.Conv2d(f_int, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self._init_weight()

    def forward(self, x, g):
        if x.shape[-2:] != g.shape[-2:]:
            raise RuntimeError(
                f"AttentionGate: skip {tuple(x.shape[-2:])} 与门控信号 "
                f"{tuple(g.shape[-2:])} 空间尺寸不一致")
        q = self.relu(self.w_x(x) + self.w_g(g))
        return x * torch.sigmoid(self.psi(q))

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
