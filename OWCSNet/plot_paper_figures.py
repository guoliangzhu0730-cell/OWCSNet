"""
论文配图生成脚本
================
生成 4 张论文配图:
  fig1_owcsnet_arch.png  - OWCSNet 整体架构图
  fig2_haam_module.png   - HAAM 模块结构图
  fig3_ablation_bar.png  - 14 组消融实验 mIoU 对比柱状图
  fig4_abc_comparison.png - a/b/c 三种训练数据规模对照图

输出: CemSNet/figures/
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

# 中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)


# ================================================================
# 图 1: OWCSNet 整体架构
# ================================================================
def plot_owcsnet_arch():
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title('OWCSNet 整体架构 (U-Net + ResNet50 + HAAM)', fontsize=14, pad=10)

    def box(x, y, w, h, text, color='#E8F4FD', edge='#2196F3', fontsize=9, bold=False):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                              linewidth=1.5, edgecolor=edge, facecolor=color)
        ax.add_patch(rect)
        weight = 'bold' if bold else 'normal'
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight=weight)

    def arrow(x1, y1, x2, y2, color='#666'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.2))

    # 输入
    box(0.2, 3.5, 1.0, 1.0, '输入\n512×512×3', color='#FFF3E0', edge='#FF9800', fontsize=8)

    # ResNet50 encoder (5 层)
    enc_x = [1.8, 3.2, 4.6, 6.0, 7.4]
    enc_labels = ['conv1\n64ch\ns2', 'layer1\n256ch\ns4', 'layer2\n512ch\ns8',
                  'layer3\n1024ch\ns16', 'layer4\n2048ch\ns32']
    enc_colors = ['#E3F2FD', '#BBDEFB', '#90CAF9', '#64B5F6', '#42A5F5']
    for x, lab, c in zip(enc_x, enc_labels, enc_colors):
        box(x, 5.5, 1.1, 1.3, lab, color=c, edge='#1565C0', fontsize=7)
    # encoder 箭头
    for i in range(4):
        arrow(enc_x[i] + 1.1, 6.15, enc_x[i+1], 6.15)

    # 输入 -> conv1
    arrow(1.2, 4.0, 1.8, 5.5)

    # Decoder (4 层上采样)
    dec_x = [9.0, 10.6, 12.2, 13.8]
    dec_labels = ['up4\n512ch\ns16', 'up3\n256ch\ns8', 'up2\n128ch\ns4', 'up1\n64ch\ns2']
    for x, lab in zip(dec_x, dec_labels):
        box(x, 5.5, 1.4, 1.3, lab, color='#E8F5E9', edge='#4CAF50', fontsize=7)
    # decoder 箭头 (右到左反向, 但箭头方向左到右)
    for i in range(3):
        arrow(dec_x[i] + 1.4, 6.15, dec_x[i+1], 6.15)

    # layer4 -> up4
    arrow(enc_x[4] + 1.1, 6.15, dec_x[0], 6.15)

    # skip connections (带 HAAM)
    skip_pairs = [(1, 3), (2, 2), (3, 1), (4, 0)]  # (encoder idx, decoder idx)
    for enc_i, dec_i in skip_pairs:
        ex = enc_x[enc_i] + 0.55
        ey = 5.5
        dx = dec_x[dec_i] + 0.7
        dy = 6.8
        # HAAM 框
        box(ex - 0.3, 4.2, 0.9, 0.5, 'HAAM', color='#FFE0B2', edge='#FF6F00', fontsize=7, bold=True)
        # encoder -> HAAM
        arrow(ex, ey, ex, 4.7, color='#FF6F00')
        # HAAM -> decoder (concat)
        arrow(ex + 0.2, 4.45, dx, dy, color='#FF6F00')

    # 最终输出
    box(14.6, 3.5, 1.2, 1.0, 'up_conv\n+ final\n512×512×2', color='#F3E5F5', edge='#9C27B0', fontsize=7)
    arrow(dec_x[3] + 1.4, 6.15, 14.6 + 0.6, 4.5)

    # 标注区域
    ax.text(4.5, 7.2, 'ResNet50 Encoder (ImageNet 预训练)', ha='center', fontsize=10,
            color='#1565C0', fontweight='bold')
    ax.text(11.5, 7.2, 'U-Net Decoder', ha='center', fontsize=10,
            color='#4CAF50', fontweight='bold')
    ax.text(5.0, 3.8, 'Skip Connection + HAAM', ha='center', fontsize=9,
            color='#FF6F00', fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig1_owcsnet_arch.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[ok] fig1_owcsnet_arch.png")


# ================================================================
# 图 2: HAAM 模块结构
# ================================================================
def plot_haam_module():
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_title('HAAM 混合自适应注意力模块 (Hybrid Adaptive Attention Module)',
                 fontsize=13, pad=10)

    def box(x, y, w, h, text, color='#E8F4FD', edge='#2196F3', fontsize=8, bold=False):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                              linewidth=1.5, edgecolor=edge, facecolor=color)
        ax.add_patch(rect)
        weight = 'bold' if bold else 'normal'
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight=weight)

    def arrow(x1, y1, x2, y2, color='#666', style='->'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.2))

    # 输入
    box(0.2, 4.0, 1.0, 1.0, '输入 F\nc×h×w', color='#FFF3E0', edge='#FF9800', fontsize=8, bold=True)

    # 三路并行卷积
    conv_x = 2.0
    box(conv_x, 6.5, 1.5, 0.8, '3×3 conv\nF_3×3', color='#E3F2FD', edge='#1565C0', fontsize=7)
    box(conv_x, 4.6, 1.5, 0.8, '5×5 conv\nF_5×5', color='#E3F2FD', edge='#1565C0', fontsize=7)
    box(conv_x, 2.7, 1.5, 0.8, '3×3 dilated\nF_dilated', color='#E3F2FD', edge='#1565C0', fontsize=7)

    # 输入 -> 三路
    arrow(1.2, 4.5, 2.0, 6.9)
    arrow(1.2, 4.5, 2.0, 5.0)
    arrow(1.2, 4.5, 2.0, 3.1)

    # ---- CSAB (通道自注意力) ----
    csab_x = 4.5
    box(csab_x, 5.5, 2.8, 2.0, '', color='#FFF8E1', edge='#FF6F00', fontsize=8)
    ax.text(csab_x + 1.4, 7.2, 'CSAB (通道自注意力)', ha='center', fontsize=9,
            color='#FF6F00', fontweight='bold')
    box(csab_x + 0.2, 6.5, 2.4, 0.5, 'F_5×5 + F_dilated', color='#FFE0B2', edge='#FF6F00', fontsize=7)
    box(csab_x + 0.2, 5.8, 2.4, 0.5, 'GAP → FC → ReLU → FC → sigmoid', color='#FFE0B2', edge='#FF6F00', fontsize=7)
    box(csab_x + 0.2, 5.1, 2.4, 0.5, 'a*F_5x5 + (1-a)*F_dilated', color='#FFE0B2', edge='#FF6F00', fontsize=6.5)

    # 5×5 / dilated -> CSAB
    arrow(3.5, 5.0, 4.5, 6.0)
    arrow(3.5, 3.1, 4.5, 5.7)

    # CSAB 输出 -> 1×1 conv -> F_C_S
    box(8.0, 5.8, 1.3, 0.8, '1×1 conv\nF_C_S', color='#E3F2FD', edge='#1565C0', fontsize=7)
    arrow(7.3, 5.8, 8.0, 6.2)

    # ---- SSAB (空间自注意力) ----
    # F_3×3 -> 3×3 conv -> F_s
    box(4.5, 2.0, 1.5, 0.8, '3×3 conv\nF_s', color='#E8F5E9', edge='#4CAF50', fontsize=7)
    arrow(3.5, 6.9, 4.5, 2.4, color='#4CAF50')  # F_3×3 -> F_s (长路径)

    # F_C_S + F_s -> ReLU -> 1×1 conv -> b
    box(6.5, 2.0, 2.2, 0.8, 'ReLU → 1×1 conv\nb (1×h×w)', color='#E8F5E9', edge='#4CAF50', fontsize=7)
    arrow(9.3, 6.2, 8.7, 2.4, color='#4CAF50')  # F_C_S -> SSAB
    arrow(6.0, 2.4, 6.5, 2.4)

    # 最终融合
    box(9.5, 3.5, 2.5, 1.0, '1x1 conv(concat(\nb*F_C_S, (1-b)*F_s))\nF_final', color='#F3E5F5', edge='#9C27B0', fontsize=7)
    arrow(8.7, 2.4, 9.5, 3.8, color='#9C27B0')
    arrow(8.6, 6.2, 9.5, 4.2, color='#9C27B0')

    # 残差
    box(12.5, 4.0, 1.2, 1.0, 'x + F_final\n(残差)', color='#FFEBEE', edge='#F44336', fontsize=8, bold=True)
    arrow(12.0, 4.0, 12.5, 4.5, color='#F44336')
    # x 直接跳到输出 (残差路径)
    ax.annotate('', xy=(13.1, 4.0), xytext=(0.7, 4.0),
                arrowprops=dict(arrowstyle='->', color='#F44336', lw=1.5,
                                connectionstyle='arc3,rad=0.3'))
    ax.text(6.5, 0.8, '残差连接 (x)', ha='center', fontsize=8, color='#F44336', style='italic')

    # 区域标注
    ax.add_patch(mpatches.FancyBboxPatch((4.3, 4.9), 3.2, 2.8,
                 boxstyle="round,pad=0.1", linewidth=1.5,
                 edgecolor='#FF6F00', facecolor='none', linestyle='--'))
    ax.add_patch(mpatches.FancyBboxPatch((4.3, 1.8), 4.5, 1.2,
                 boxstyle="round,pad=0.1", linewidth=1.5,
                 edgecolor='#4CAF50', facecolor='none', linestyle='--'))

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig2_haam_module.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[ok] fig2_haam_module.png")


# ================================================================
# 图 3: 消融实验柱状图
# ================================================================
def plot_ablation_bar():
    experiments = [
        ('exp30', 'U-Net+VGG\n(原始[12])', 0.8286, '#9E9E9E'),
        ('exp21', 'U-Net+MB\nP1', 0.8810, '#90CAF9'),
        ('exp27', 'U-Net+R50\nP1', 0.8877, '#64B5F6'),
        ('exp14', 'DLV3++MB\nP1', 0.9131, '#90CAF9'),
        ('exp15', 'DLV3++MB\nP2+HAAM', 0.9172, '#A5D6A7'),
        ('exp16', 'DLV3++MB\nP3+HAAM+FM', 0.9183, '#A5D6A7'),
        ('exp22', 'U-Net+MB\nP2+HAAM', 0.9183, '#A5D6A7'),
        ('exp23', 'U-Net+MB\nP3+HAAM+FM', 0.9204, '#A5D6A7'),
        ('exp24', 'DLV3++R50\nP1', 0.9218, '#64B5F6'),
        ('exp26', 'DLV3++R50\nP3+HAAM+FM', 0.9223, '#A5D6A7'),
        ('exp25', 'DLV3++R50\nP2+HAAM', 0.9250, '#A5D6A7'),
        ('exp29', 'U-Net+R50\nP3+HAAM+FM', 0.9258, '#A5D6A7'),
        ('exp28', 'OWCSNet\n(a 小数据)', 0.9276, '#FFB74D'),
        ('exp31', 'OWCSNet\n(c 全量监督)', 0.9398, '#E53935'),
    ]

    fig, ax = plt.subplots(figsize=(15, 7))
    names = [e[1] for e in experiments]
    mious = [e[2] for e in experiments]
    colors = [e[3] for e in experiments]
    x = np.arange(len(experiments))

    bars = ax.bar(x, mious, color=colors, edgecolor='black', linewidth=0.8, width=0.7)

    # 在柱子上方标数值
    for bar, miou in zip(bars, mious):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0015,
                f'{miou:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('mIoU', fontsize=11)
    ax.set_title('14 组消融实验 mIoU 对比 (含 a/b/c 三种训练数据规模)', fontsize=13, pad=10)
    ax.set_ylim(0.80, 0.96)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0.8286, color='#9E9E9E', linestyle=':', alpha=0.7, label='原始 U-Net [12] 基线')
    ax.axhline(y=0.9183, color='#A5D6A7', linestyle=':', alpha=0.7, label='CemSNet 论文原配置 (exp16)')

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#9E9E9E', label='原始 U-Net [12]'),
        Patch(facecolor='#90CAF9', label='阶段一 (P1, 监督基线)'),
        Patch(facecolor='#A5D6A7', label='阶段二/三 (+HAAM/FixMatch)'),
        Patch(facecolor='#64B5F6', label='ResNet50 骨干'),
        Patch(facecolor='#FFB74D', label='OWCSNet (a 小数据监督)'),
        Patch(facecolor='#E53935', label='OWCSNet (c 全量监督) ★ 最优'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig3_ablation_bar.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[ok] fig3_ablation_bar.png")


# ================================================================
# 图 4: a/b/c 对照柱状图
# ================================================================
def plot_abc_comparison():
    fig, ax = plt.subplots(figsize=(9, 6))

    scenarios = ['a) 小数据监督\n519 v0', 'b) 小数据半监督\n519 v0 + 2076 v1-v4\n(FixMatch SSL)',
                 'c) 全量监督\n3255 v0+v1-v4']
    mious = [0.9276, 0.9258, 0.9398]
    exp_ids = ['exp28', 'exp29', 'exp31']
    colors = ['#FFB74D', '#81C784', '#E53935']

    x = np.arange(len(scenarios))
    bars = ax.bar(x, mious, color=colors, edgecolor='black', linewidth=1.0, width=0.55)

    for bar, miou, eid in zip(bars, mious, exp_ids):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{miou:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.008,
                eid, ha='center', va='top', fontsize=9, color='white', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.set_ylabel('mIoU', fontsize=12)
    ax.set_title('OWCSNet 在三种训练数据规模下的对比 (论文 §5.3 a/b/c)', fontsize=12, pad=10)
    ax.set_ylim(0.90, 0.96)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # 标注增益
    ax.annotate('', xy=(2, 0.941), xytext=(1, 0.927),
                arrowprops=dict(arrowstyle='->', color='#F44336', lw=1.5))
    ax.text(1.5, 0.944, '+1.40%', ha='center', fontsize=10, color='#F44336', fontweight='bold')

    ax.annotate('', xy=(2, 0.941), xytext=(0, 0.929),
                arrowprops=dict(arrowstyle='->', color='#F44336', lw=1.5,
                                connectionstyle='arc3,rad=-0.3'))
    ax.text(1.0, 0.948, '+1.22%', ha='center', fontsize=10, color='#F44336', fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig4_abc_comparison.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[ok] fig4_abc_comparison.png")


if __name__ == "__main__":
    plot_owcsnet_arch()
    plot_haam_module()
    plot_ablation_bar()
    plot_abc_comparison()
    print(f"\n[done] 4 张图已生成到: {OUT_DIR}")
