"""
plot_fig3_haam.py
=================
Publication-grade schematic of the HAAM (Hybrid Adaptive Attention Module)
for CemSNet (Case Studies in Construction Materials, Elsevier).

Output (D:/MachineLearning/Deeplearning/.../CemSNet/figures/):
    fig3_haam.pdf   (vector, primary)
    fig3_haam.svg
    fig3_haam.png   (600 dpi raster)

All labels are in English. No title inside the figure.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle


# ----------------------------------------------------------------------
# Output configuration
# ----------------------------------------------------------------------
OUT_DIR = Path(r"D:/MachineLearning/Deeplearning/水泥图像分割数据集/CemSNet/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Page geometry
# ----------------------------------------------------------------------
FIG_W_MM = 174
FIG_H_MM = 200
FIG_W = FIG_W_MM / 25.4
FIG_H = FIG_H_MM / 25.4

# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.6,
})

# Restrained palette: greys + 3 accents.  Print-safe in greyscale.
COL_BG_CSAB   = "#F2F2F4"
COL_BG_SSAB   = "#EFF3F0"
COL_BG_STAGE1 = "#FBFBFC"
COL_BG_OUT    = "#FBFBFC"

COL_BLOCK_FACE = "#FFFFFF"
COL_BLOCK_EDGE = "#2B2B2B"
COL_BLOCK_EDGE_SOFT = "#5A5A5A"

COL_ACCENT_1 = "#1F5BA8"   # deep blue  (channel / alpha)
COL_ACCENT_2 = "#7A3D9F"   # deep purple (spatial / beta)
COL_ACCENT_3 = "#B45A1E"   # burnt orange (residual / output)

COL_TEXT       = "#111111"
COL_TEXT_MUTED = "#555555"
COL_ARROW      = "#333333"

LW_BLOCK      = 0.9
LW_BLOCK_SOFT = 0.7
LW_DASH_DEV   = 0.9
LW_ARROW      = 0.8


# ----------------------------------------------------------------------
# Helper drawing primitives
# ----------------------------------------------------------------------
def add_box(ax, x, y, w, h, text, *, face=COL_BLOCK_FACE, edge=COL_BLOCK_EDGE,
            lw=LW_BLOCK, fontsize=6.5, fontweight="normal",
            text_color=COL_TEXT, ha="center", va="center"):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=lw, edgecolor=edge, facecolor=face)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha=ha, va=va,
            fontsize=fontsize, fontweight=fontweight, color=text_color)


def add_panel(ax, x, y, w, h, title, *, face="#FFFFFF", edge="#9A9A9A",
              label_xy=None, fontsize=7):
    panel = Rectangle((x, y), w, h, linewidth=0.6,
                      edgecolor=edge, facecolor=face, linestyle="-", zorder=0)
    ax.add_patch(panel)
    if label_xy is None:
        label_xy = (x + 0.7, y + h - 0.5)
    ax.text(label_xy[0], label_xy[1], title, ha="left", va="center",
            fontsize=fontsize, fontweight="bold", color=COL_TEXT_MUTED)


def add_arrow(ax, p1, p2, *, color=COL_ARROW, lw=LW_ARROW,
              mutation_scale=8, linestyle="-"):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=mutation_scale,
                                shrinkA=0, shrinkB=0,
                                linestyle=linestyle))


def add_orth_arrow(ax, points, *, color=COL_ARROW, lw=LW_ARROW,
                   mutation_scale=8, linestyle="-"):
    """Polyline arrow that travels through a list of (x, y) points."""
    if len(points) < 2:
        return
    for i in range(len(points) - 1):
        if i < len(points) - 2:
            ax.plot([points[i][0], points[i + 1][0]],
                    [points[i][1], points[i + 1][1]],
                    color=color, lw=lw, linestyle=linestyle, zorder=2)
        else:
            ax.annotate("", xy=points[i + 1], xytext=points[i],
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                        mutation_scale=mutation_scale,
                                        shrinkA=0, shrinkB=0,
                                        linestyle=linestyle))


def add_label(ax, x, y, text, *, fontsize=6, color=COL_TEXT_MUTED,
              ha="left", va="center", style="italic", fontweight="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color,
            ha=ha, va=va, style=style, fontweight=fontweight)


def add_dev_marker(ax, x, y, n):
    """Small superscript numeral circle."""
    ax.scatter([x], [y], s=180, marker=f"${n}$",
               facecolor="white", edgecolor="#7A1F1F", linewidth=0.8, zorder=6)


def add_dashed_box(ax, x, y, w, h):
    r = Rectangle((x, y), w, h, linewidth=LW_DASH_DEV,
                  edgecolor="#7A1F1F", facecolor="none",
                  linestyle=(0, (3, 2)), zorder=4)
    ax.add_patch(r)


# ----------------------------------------------------------------------
# Operator glyph legend
# ----------------------------------------------------------------------
def draw_op_glyph(ax, x, y, kind, size=0.18):
    if kind == "add":
        ax.plot([x - size, x + size], [y, y], color=COL_TEXT, lw=1.0)
        ax.plot([x, x], [y - size, y + size], color=COL_TEXT, lw=1.0)
        ax.add_patch(Circle((x, y), size * 1.15, fill=False,
                            edgecolor=COL_TEXT, lw=0.7))
    elif kind == "mul_chan":
        ax.add_patch(Circle((x, y), size * 1.15, fill=False,
                            edgecolor=COL_ACCENT_1, lw=0.9))
        ax.plot([x - size, x + size], [y - size, y + size],
                color=COL_ACCENT_1, lw=0.9)
        ax.plot([x - size, x + size], [y + size, y - size],
                color=COL_ACCENT_1, lw=0.9)
    elif kind == "mul_spat":
        ax.add_patch(Circle((x, y), size * 1.15, fill=False,
                            edgecolor=COL_ACCENT_2, lw=0.9))
        ax.plot([x - size, x + size], [y - size, y + size],
                color=COL_ACCENT_2, lw=0.9)
        ax.plot([x - size, x + size], [y + size, y - size],
                color=COL_ACCENT_2, lw=0.9)
    elif kind == "cat":
        ax.add_patch(Rectangle((x - size, y - size * 0.35), size * 2, size * 0.7,
                               facecolor="#DDDDDD", edgecolor=COL_TEXT, lw=0.6))
        ax.add_patch(Rectangle((x - size, y - size * 0.35 - size * 0.5),
                               size * 2, size * 0.7,
                               facecolor="#BBBBBB", edgecolor=COL_TEXT, lw=0.6))
    elif kind == "sigmoid":
        ax.text(x, y, r"$\sigma$", ha="center", va="center",
                fontsize=6.5, color=COL_TEXT, fontweight="bold")
    elif kind == "relu":
        ax.text(x, y, "ReLU", ha="center", va="center",
                fontsize=5, color=COL_TEXT, fontweight="bold")


# ======================================================================
# Main figure
# ======================================================================
def build_figure():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-42, 100)
    ax.set_aspect("equal")
    ax.axis("off")

    # ----- top header (figure identifier, NOT a manuscript title) -----
    ax.text(50, 97.5, "Hybrid Adaptive Attention Module (HAAM)",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=COL_TEXT)
    ax.plot([3, 97], [95.5, 95.5], color="#888888", lw=0.5)

    # ------------------------------------------------------------------
    # 0. Input
    # ------------------------------------------------------------------
    in_x, in_y, in_w, in_h = 4.0, 75.0, 11.0, 5.5
    add_box(ax, in_x, in_y, in_w, in_h,
            r"$\mathbf{F}_\mathrm{input}$" + "\n(C, h, w)",
            face=COL_BG_OUT, edge=COL_BLOCK_EDGE, lw=LW_BLOCK,
            fontsize=7.5)
    add_label(ax, in_x + in_w / 2, in_y - 1.1,
              "Input feature map", fontsize=6.0, ha="center")

    # ------------------------------------------------------------------
    # 1. Stage 1 panel
    # ------------------------------------------------------------------
    s1_x, s1_y, s1_w, s1_h = 22, 55, 70, 32
    add_panel(ax, s1_x, s1_y, s1_w, s1_h,
              "Stage 1   Three parallel convolution branches",
              face=COL_BG_STAGE1, edge="#BBBBBB", fontsize=7.0)
    ax.text(s1_x + 0.7, s1_y + s1_h - 1.6,
            r"receptive fields 3 / 5 / 7   (multi-scale)",
            ha="left", va="center", fontsize=5.8, color=COL_TEXT_MUTED,
            style="italic")

    bx = [25, 50, 75]              # left edges of branch conv blocks
    by = 75.5                      # top of conv blocks
    bw, bh = 13, 4.5
    branch_labels = [
        ("Conv 3x3",      "padding = 1",   "RF = 3"),
        ("Conv 5x5",      "padding = 2",   "RF = 5"),
        ("Conv 3x3, d=3", "pad = 3",       "RF = 7 (dilated)"),
    ]
    for x, (head, sub, rf) in zip(bx, branch_labels):
        add_box(ax, x, by, bw, bh,
                f"{head}\n{sub}\nC" + r"$\rightarrow$" + f"c'",
                face=COL_BLOCK_FACE, edge=COL_BLOCK_EDGE,
                fontsize=6.0, text_color=COL_TEXT)
        ax.text(x + bw / 2, by - 1.0, rf, ha="center", va="center",
                fontsize=5.8, color=COL_TEXT_MUTED, style="italic")
        add_box(ax, x, by - 5.0, bw, 2.5, "BN + ReLU",
                face="#F4F4F6", edge=COL_BLOCK_EDGE_SOFT,
                lw=LW_BLOCK_SOFT, fontsize=6.0)
        # ② representative marker on one of the three Stage-1 ReLU sites
        add_dev_marker(ax, x + bw - 0.3, by - 3.7, 2)

    # Input -> branch trunk
    trunk_x = 20.0
    add_orth_arrow(ax,
                   [(in_x + in_w, in_y + in_h / 2),
                    (trunk_x, in_y + in_h / 2)],
                   color=COL_ARROW, lw=LW_ARROW)
    for x in bx:
        add_orth_arrow(ax,
                       [(trunk_x, in_y + in_h / 2),
                        (x + 0.2, in_y + in_h / 2),
                        (x + 0.2, by + bh)],
                       color=COL_ARROW, lw=LW_ARROW)
    ax.scatter([trunk_x], [in_y + in_h / 2], s=12,
               color=COL_ARROW, zorder=3)

    # Branch outputs (labels below BN+ReLU)
    branch_out_y = 56.5
    for x, (head, _, _) in zip(bx, branch_labels):
        add_orth_arrow(ax,
                       [(x + bw / 2, by - 5.0),
                        (x + bw / 2, branch_out_y + 1.4)],
                       color=COL_ARROW, lw=LW_ARROW)
    out_texts = [
        r"$\mathbf{F}_\mathrm{3x3}$" + f"   (c', h, w)",
        r"$\mathbf{F}_\mathrm{5x5}$" + f"   (c', h, w)",
        r"$\mathbf{F}_\mathrm{dilated}$" + f"   (c', h, w)",
    ]
    for x, t in zip(bx, out_texts):
        add_box(ax, x + 0.5, branch_out_y, bw - 1.0, 1.4, t,
                face="#FAFAFB", edge="#9A9A9A", lw=LW_BLOCK_SOFT,
                fontsize=5.8)

    # Deviation ①
    dev1_x = bx[0] - 0.3
    dev1_y = branch_out_y - 0.5
    dev1_w = (bx[2] + bw) - bx[0] + 0.6
    dev1_h = 2.4
    add_dashed_box(ax, dev1_x, dev1_y, dev1_w, dev1_h)
    add_dev_marker(ax, dev1_x + dev1_w - 0.5, dev1_y + dev1_h - 0.3, 1)
    add_label(ax, dev1_x + dev1_w / 2, dev1_y - 1.0,
              r"$\mathbf{c' = \max(32,\ C/4)}$" + "   (channel compression)",
              fontsize=5.8, color="#7A1F1F", ha="center")

    # ------------------------------------------------------------------
    # 2. CSAB panel
    # ------------------------------------------------------------------
    csab_x, csab_y, csab_w, csab_h = 22, 22, 70, 30
    add_panel(ax, csab_x, csab_y, csab_w, csab_h,
              "Stage 2   Channel Self-Attention Block (CSAB)",
              face=COL_BG_CSAB, edge="#C6C6C6", fontsize=7.0)

    sum_x = csab_x + 12
    sum_y = csab_y + csab_h - 3.0
    add_box(ax, sum_x - 5.5, sum_y, 11, 2.6,
            r"$\mathbf{F}_\mathrm{sum}=\mathbf{F}_\mathrm{5x5}+\mathbf{F}_\mathrm{dilated}$"
            + "\n(c', h, w)",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.6)

    draw_op_glyph(ax, sum_x, sum_y - 2.4, "add", size=0.55)
    add_label(ax, sum_x, sum_y - 3.7, "element-wise add",
              fontsize=5.4, ha="center")

    gap_y = sum_y - 6.5
    add_box(ax, sum_x - 5.5, gap_y, 11, 2.2,
            "GAP\n(c', h, w) " + r"$\rightarrow$" + " (c',)",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.6)
    add_orth_arrow(ax,
                   [(sum_x, sum_y - 2.4),
                    (sum_x, gap_y + 2.2)],
                   color=COL_ARROW, lw=LW_ARROW)

    fc1_y = gap_y - 3.0
    add_box(ax, sum_x - 5.5, fc1_y, 11, 2.4,
            "FC  c' " + r"$\rightarrow$" + " h   |   BN1d   |   ReLU",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.5)
    add_orth_arrow(ax,
                   [(sum_x, gap_y),
                    (sum_x, fc1_y + 2.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_dev_marker(ax, sum_x + 5.6, fc1_y + 0.4, 2)

    fc2_y = fc1_y - 2.8
    add_box(ax, sum_x - 5.5, fc2_y, 11, 2.4,
            "FC  h " + r"$\rightarrow$" + " c'   |   Sigmoid",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.5)
    add_orth_arrow(ax,
                   [(sum_x, fc1_y),
                    (sum_x, fc2_y + 2.4)],
                   color=COL_ARROW, lw=LW_ARROW)

    alpha_y = fc2_y - 3.0
    add_box(ax, sum_x - 5.5, alpha_y, 11, 2.4,
            r"$\boldsymbol{\alpha}$" + "   (c', 1, 1)",
            face="#FFFFFF", edge=COL_ACCENT_1, lw=0.9, fontsize=6.0,
            text_color=COL_ACCENT_1, fontweight="bold")
    add_orth_arrow(ax,
                   [(sum_x, fc2_y),
                    (sum_x, alpha_y + 2.4)],
                   color=COL_ARROW, lw=LW_ARROW)

    alphac_y = alpha_y - 2.8
    add_box(ax, sum_x - 5.5, alphac_y, 11, 2.4,
            r"$\boldsymbol{\alpha}' = 1 - \boldsymbol{\alpha}$"
            + "   (c', 1, 1)",
            face="#FFFFFF", edge=COL_ACCENT_1, lw=0.9, fontsize=6.0,
            text_color=COL_ACCENT_1, fontweight="bold")
    add_orth_arrow(ax,
                   [(sum_x, alpha_y),
                    (sum_x, alphac_y + 2.4)],
                   color=COL_ARROW, lw=LW_ARROW)

    # Two multiplication glyphs on the right side of CSAB
    mul_top_x = csab_x + 35
    mul_top_y = csab_y + csab_h - 4.0
    mul_bot_x = csab_x + 35
    mul_bot_y = csab_y + 4.0
    draw_op_glyph(ax, mul_top_x, mul_top_y, "mul_chan", size=0.55)
    draw_op_glyph(ax, mul_bot_x, mul_bot_y, "mul_chan", size=0.55)

    # F_5x5 -> top mul  (straight horizontal at mul_top_y)
    f5x5_enter = (bx[1] + bw / 2, branch_out_y)
    add_orth_arrow(ax,
                   [f5x5_enter,
                    (mul_top_x - 0.7, branch_out_y),
                    (mul_top_x - 0.7, mul_top_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    # F_dilated -> bot mul
    fdi_enter = (bx[2] + bw / 2, branch_out_y)
    add_orth_arrow(ax,
                   [fdi_enter,
                    (mul_bot_x - 0.7, branch_out_y),
                    (mul_bot_x - 0.7, mul_bot_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)

    # alpha -> top mul
    ax.annotate("", xy=(mul_top_x - 0.7, mul_top_y + 0.2),
                xytext=(sum_x + 5.5, alpha_y + 1.0),
                arrowprops=dict(arrowstyle="-|>", color=COL_ACCENT_1,
                                lw=0.9, mutation_scale=8,
                                linestyle=(0, (2, 1.2))))
    ax.text((sum_x + 5.5 + mul_top_x - 0.7) / 2,
            (alpha_y + 1.0 + mul_top_y + 0.2) / 2 + 0.3,
            r"$\boldsymbol{\alpha}$", color=COL_ACCENT_1, fontsize=6.5,
            fontweight="bold", ha="center")
    # alpha' -> bot mul
    ax.annotate("", xy=(mul_bot_x - 0.7, mul_bot_y - 0.2),
                xytext=(sum_x + 5.5, alphac_y + 1.0),
                arrowprops=dict(arrowstyle="-|>", color=COL_ACCENT_1,
                                lw=0.9, mutation_scale=8,
                                linestyle=(0, (2, 1.2))))
    ax.text((sum_x + 5.5 + mul_bot_x - 0.7) / 2,
            (alphac_y + 1.0 + mul_bot_y - 0.2) / 2 - 0.5,
            r"$\boldsymbol{\alpha}'$", color=COL_ACCENT_1, fontsize=6.5,
            fontweight="bold", ha="center")

    # product labels
    ax.text(mul_top_x + 1.6, mul_top_y + 0.4,
            r"$\mathbf{F}_\mathrm{C,5x5}=\boldsymbol{\alpha}\otimes\mathbf{F}_\mathrm{5x5}$",
            ha="left", va="center", fontsize=5.6, color=COL_TEXT)
    ax.text(mul_bot_x + 1.6, mul_bot_y - 0.4,
            r"$\mathbf{F}_\mathrm{C,dilated}=\boldsymbol{\alpha}'\otimes\mathbf{F}_\mathrm{dilated}$",
            ha="left", va="center", fontsize=5.6, color=COL_TEXT)

    # Add node and 1x1 conv
    add_x = csab_x + 58
    add_y = (mul_top_y + mul_bot_y) / 2
    draw_op_glyph(ax, add_x, add_y, "add", size=0.55)
    add_orth_arrow(ax,
                   [(mul_top_x + 1.0, mul_top_y - 0.3),
                    (add_x - 0.7, add_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_orth_arrow(ax,
                   [(mul_bot_x + 1.0, mul_bot_y + 0.3),
                    (add_x - 0.7, add_y - 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_label(ax, add_x, add_y - 1.6, "element-wise add",
              fontsize=5.4, ha="center")

    conv1x1_x = csab_x + 61
    conv1x1_y = add_y - 1.6
    add_box(ax, conv1x1_x, conv1x1_y, 9, 3.0,
            "Conv 1x1\n(c', h, w)",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.7)
    add_orth_arrow(ax,
                   [(add_x + 0.7, add_y),
                    (conv1x1_x, conv1x1_y + 1.5)],
                   color=COL_ARROW, lw=LW_ARROW)

    # F_C_S output label: place as a small label inline with the wire
    # that exits the CSAB panel and enters the SSAB panel below.
    fcs_label_x = csab_x + 27
    fcs_label_y = csab_y - 1.6
    fcs_label_w = 16
    fcs_label_h = 1.8
    add_box(ax, fcs_label_x, fcs_label_y, fcs_label_w, fcs_label_h,
            r"$\mathbf{F}_\mathrm{C,S}$   (c', h, w)",
            face="#FFFFFF", edge=COL_ACCENT_1, lw=0.9,
            fontsize=6.0, text_color=COL_ACCENT_1, fontweight="bold")
    # arrow from conv1x1 down then left to fcs_label
    add_orth_arrow(ax,
                   [(conv1x1_x + 4.5, conv1x1_y),
                    (conv1x1_x + 4.5, fcs_label_y + fcs_label_h / 2),
                    (fcs_label_x + fcs_label_w,
                     fcs_label_y + fcs_label_h / 2)],
                   color=COL_ARROW, lw=LW_ARROW)

    # F_C_S anchor point (centre bottom of label) for downstream arrows
    fcs_anchor = (fcs_label_x + fcs_label_w / 2, fcs_label_y)

    # ------------------------------------------------------------------
    # 3. SSAB panel
    # ------------------------------------------------------------------
    ssab_x, ssab_y, ssab_w, ssab_h = 6, -18, 80, 30
    add_panel(ax, ssab_x, ssab_y, ssab_w, ssab_h,
              "Stage 3   Spatial Self-Attention Block (SSAB)",
              face=COL_BG_SSAB, edge="#C6C6C6", fontsize=7.0)

    # F_s block (left)
    fs_x = ssab_x + 12
    fs_y = ssab_y + ssab_h - 3.8
    add_box(ax, fs_x - 6, fs_y, 12, 2.6,
            "Conv 3x3\n" + r"$\mathbf{F}_\mathrm{s}=\mathrm{Conv}_{3\times3}(\mathbf{F}_\mathrm{3x3})$"
            + "\n(c', h, w)",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.6)
    # F_3x3 -> F_s (route down the left side, outside both CSAB and dev boxes)
    f3x3_enter = (bx[0] + bw / 2, branch_out_y)
    # Use a dedicated channel at x=18 (between F_input and CSAB panel)
    add_orth_arrow(ax,
                   [f3x3_enter,
                    (bx[0] + bw / 2, 54.0),                 # below the dev ① box
                    (18.0, 54.0),                            # left out of CSAB
                    (18.0, ssab_y + ssab_h),                 # down to SSAB top
                    (fs_x - 2, ssab_y + ssab_h),             # right to above F_s
                    (fs_x - 2, fs_y + 2.6)],
                   color=COL_ARROW, lw=LW_ARROW)

    # F_C_S + F_s add node
    add_node_x = ssab_x + 30
    add_node_y = ssab_y + ssab_h - 2.5
    draw_op_glyph(ax, add_node_x, add_node_y, "add", size=0.55)
    # F_C_S -> add node
    add_orth_arrow(ax,
                   [(fcs_anchor[0], fcs_anchor[1]),
                    (fcs_anchor[0], add_node_y - 1.0),
                    (add_node_x - 0.6, add_node_y - 1.0),
                    (add_node_x - 0.6, add_node_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    # F_s -> add node
    add_orth_arrow(ax,
                   [(fs_x, fs_y),
                    (add_node_x - 0.6, add_node_y - 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_label(ax, add_node_x, add_node_y - 1.6,
              "element-wise add", fontsize=5.4, ha="center")

    relu_x, relu_y = add_node_x, add_node_y - 3.0
    add_box(ax, relu_x - 3.0, relu_y, 6.0, 1.8, "ReLU",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.6)
    add_orth_arrow(ax,
                   [(add_node_x, add_node_y - 0.7),
                    (relu_x, relu_y + 1.8)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_dev_marker(ax, relu_x + 3.2, relu_y + 0.3, 2)

    conv11_x, conv11_y = relu_x, relu_y - 2.6
    add_box(ax, conv11_x - 3.0, conv11_y, 6.0, 2.2,
            "Conv 1x1\nc' " + r"$\rightarrow$" + " 1",
            face="#FFFFFF", edge=COL_BLOCK_EDGE_SOFT, lw=LW_BLOCK_SOFT,
            fontsize=5.5)
    add_orth_arrow(ax,
                   [(relu_x, relu_y),
                    (conv11_x, conv11_y + 2.2)],
                   color=COL_ARROW, lw=LW_ARROW)

    sig_x, sig_y = conv11_x, conv11_y - 2.0
    draw_op_glyph(ax, sig_x, sig_y, "sigmoid", size=0.5)
    add_orth_arrow(ax,
                   [(conv11_x, conv11_y),
                    (sig_x, sig_y + 0.5)],
                   color=COL_ARROW, lw=LW_ARROW)

    beta_x, beta_y = sig_x, sig_y - 2.0
    add_box(ax, beta_x - 4, beta_y, 8, 2.0,
            r"$\boldsymbol{\beta}$" + "   (1, h, w)",
            face="#FFFFFF", edge=COL_ACCENT_2, lw=0.9,
            fontsize=6.0, text_color=COL_ACCENT_2, fontweight="bold")
    add_orth_arrow(ax,
                   [(sig_x, sig_y - 0.6),
                    (beta_x, beta_y + 2.0)],
                   color=COL_ARROW, lw=LW_ARROW)

    betac_x, betac_y = beta_x, beta_y - 2.4
    add_box(ax, betac_x - 4, betac_y, 8, 2.0,
            r"$\boldsymbol{\beta}' = 1-\boldsymbol{\beta}$"
            + "   (1, h, w)",
            face="#FFFFFF", edge=COL_ACCENT_2, lw=0.9,
            fontsize=6.0, text_color=COL_ACCENT_2, fontweight="bold")
    add_orth_arrow(ax,
                   [(beta_x, beta_y),
                    (betac_x, betac_y + 2.0)],
                   color=COL_ARROW, lw=LW_ARROW)

    # Spatial mul nodes + concat + final conv
    sm_top_x = ssab_x + 48
    sm_top_y = ssab_y + ssab_h - 4.0
    sm_bot_x = ssab_x + 48
    sm_bot_y = ssab_y + 4.0
    draw_op_glyph(ax, sm_top_x, sm_top_y, "mul_spat", size=0.55)
    draw_op_glyph(ax, sm_bot_x, sm_bot_y, "mul_spat", size=0.55)

    # F_C_S into sm_top
    add_orth_arrow(ax,
                   [(fcs_anchor[0], fcs_anchor[1]),
                    (fcs_anchor[0], sm_top_y + 1.0),
                    (sm_top_x - 0.6, sm_top_y + 1.0),
                    (sm_top_x - 0.6, sm_top_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    # F_s into sm_bot
    add_orth_arrow(ax,
                   [(fs_x, fs_y - 0.4),
                    (sm_bot_x - 0.6, sm_bot_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)

    # beta -> sm_top
    ax.annotate("", xy=(sm_top_x + 0.6, sm_top_y + 0.3),
                xytext=(beta_x + 4, beta_y + 1.0),
                arrowprops=dict(arrowstyle="-|>", color=COL_ACCENT_2,
                                lw=0.9, mutation_scale=8,
                                linestyle=(0, (2, 1.2))))
    ax.text(sm_top_x + 0.9, sm_top_y + 1.3, r"$\boldsymbol{\beta}$",
            color=COL_ACCENT_2, fontsize=6.5, fontweight="bold", ha="left")
    # beta' -> sm_bot
    ax.annotate("", xy=(sm_bot_x + 0.6, sm_bot_y - 0.3),
                xytext=(betac_x + 4, betac_y + 1.0),
                arrowprops=dict(arrowstyle="-|>", color=COL_ACCENT_2,
                                lw=0.9, mutation_scale=8,
                                linestyle=(0, (2, 1.2))))
    ax.text(sm_bot_x + 0.9, sm_bot_y - 1.2, r"$\boldsymbol{\beta}'$",
            color=COL_ACCENT_2, fontsize=6.5, fontweight="bold", ha="left")

    ax.text(sm_top_x + 1.4, sm_top_y - 0.3,
            r"$\boldsymbol{\beta}\otimes\mathbf{F}_\mathrm{C,S}$",
            fontsize=5.6, color=COL_TEXT, ha="left")
    ax.text(sm_bot_x + 1.4, sm_bot_y + 0.3,
            r"$\boldsymbol{\beta}'\otimes\mathbf{F}_\mathrm{s}$",
            fontsize=5.6, color=COL_TEXT, ha="left")

    cat_x = ssab_x + 60
    cat_y = (sm_top_y + sm_bot_y) / 2
    draw_op_glyph(ax, cat_x, cat_y, "cat", size=0.6)
    add_orth_arrow(ax,
                   [(sm_top_x + 1.0, sm_top_y - 0.2),
                    (cat_x - 0.7, cat_y + 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_orth_arrow(ax,
                   [(sm_bot_x + 1.0, sm_bot_y + 0.2),
                    (cat_x - 0.7, cat_y - 0.4)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_label(ax, cat_x, cat_y - 2.0, "concat\n(2c', h, w)",
              fontsize=5.4, ha="center")

    final_x = ssab_x + 67
    final_y = cat_y - 1.4
    add_box(ax, final_x, final_y, 10, 4.0,
            "Conv 1x1\n(2c' " + r"$\rightarrow$" + " C)\n+ BatchNorm",
            face="#FFFFFF", edge=COL_BLOCK_EDGE, lw=LW_BLOCK,
            fontsize=5.6)
    add_orth_arrow(ax,
                   [(cat_x + 0.7, cat_y),
                    (final_x, final_y + 2.0)],
                   color=COL_ARROW, lw=LW_ARROW)
    # Deviation ④
    add_dashed_box(ax, final_x - 0.3, final_y - 0.3, 10.6, 4.6)
    add_dev_marker(ax, final_x + 10.0, final_y + 4.0, 4)
    ax.text(final_x + 5.0, final_y - 1.2,
            "no activation (BN only)", ha="center", va="center",
            fontsize=5.5, color="#7A1F1F", style="italic")

    # F_final label (below the SSAB panel)
    ffin_x = final_x
    ffin_y = ssab_y - 3.6
    add_box(ax, ffin_x, ffin_y, 10, 2.2,
            r"$\mathbf{F}_\mathrm{final}$" + "   (C, h, w)",
            face="#FFFFFF", edge=COL_BLOCK_EDGE, lw=LW_BLOCK,
            fontsize=6.5, fontweight="bold")
    add_orth_arrow(ax,
                   [(final_x + 5.0, final_y),
                    (final_x + 5.0, ffin_y + 2.2)],
                   color=COL_ARROW, lw=LW_ARROW)

    # ------------------------------------------------------------------
    # 4. Stage 4 : residual output
    # ------------------------------------------------------------------
    # F_input -> residual path (down the right of input, across, up into res_add)
    res_add_x = ffin_x + 5.0
    res_add_y = ffin_y - 2.8
    draw_op_glyph(ax, res_add_x, res_add_y, "add", size=0.55)
    add_orth_arrow(ax,
                   [(in_x + in_w, in_y + in_h / 2),
                    (in_x + in_w + 1.0, in_y + in_h / 2),
                    (in_x + in_w + 1.0, res_add_y),
                    (res_add_x - 0.7, res_add_y)],
                   color=COL_ACCENT_3, lw=1.0, linestyle="-")
    # F_final -> res_add
    add_orth_arrow(ax,
                   [(ffin_x + 5.0, ffin_y),
                    (res_add_x, ffin_y - 0.6),
                    (res_add_x, res_add_y + 0.6)],
                   color=COL_ARROW, lw=LW_ARROW)
    add_label(ax, res_add_x + 1.4, res_add_y + 0.4,
              "residual add", fontsize=5.4, ha="left")

    # Deviation ③
    add_dashed_box(ax, res_add_x - 2.4, res_add_y - 2.0, 4.8, 3.6)
    add_dev_marker(ax, res_add_x + 2.2, res_add_y + 1.4, 3)

    # Output box
    out_x = res_add_x - 5.0
    out_y = res_add_y - 3.6
    add_box(ax, out_x, out_y, 10, 2.2,
            r"$\mathbf{Output}$" + "   (C, h, w)",
            face="#FFFFFF", edge=COL_ACCENT_3, lw=1.0,
            fontsize=6.5, fontweight="bold", text_color=COL_ACCENT_3)
    add_orth_arrow(ax,
                   [(res_add_x, res_add_y - 0.7),
                    (out_x + 5.0, out_y + 2.2)],
                   color=COL_ARROW, lw=LW_ARROW)

    # ------------------------------------------------------------------
    # Operator legend (bottom-left)
    # ------------------------------------------------------------------
    leg_x, leg_y = 2, -38
    leg_w, leg_h = 42, 5
    add_panel(ax, leg_x, leg_y, leg_w, leg_h,
              "Operator legend", face="#FFFFFF", edge="#AAAAAA",
              label_xy=(leg_x + 0.5, leg_y + leg_h - 0.5), fontsize=6.2)
    glyphs = [
        ("add",      "element-wise add"),
        ("mul_chan", "channel-wise mult."),
        ("mul_spat", "spatial mult."),
        ("cat",      "concatenate"),
        ("sigmoid",  "sigmoid"),
    ]
    gx = leg_x + 1.5
    gy = leg_y + 1.4
    for kind, label in glyphs:
        draw_op_glyph(ax, gx, gy, kind, size=0.45)
        ax.text(gx + 1.0, gy, label, ha="left", va="center",
                fontsize=5.4, color=COL_TEXT)
        gx += 8.0

    # ------------------------------------------------------------------
    # Deviation key (bottom-right)
    # ------------------------------------------------------------------
    dk_x, dk_y = 46, -38
    dk_w, dk_h = 52, 5
    add_panel(ax, dk_x, dk_y, dk_w, dk_h,
              "Departures from the original HAAM [ref]",
              face="#FFFFFF", edge="#7A1F1F",
              label_xy=(dk_x + 0.5, dk_y + dk_h - 0.5), fontsize=6.2)
    entries = [
        (1, r"$c'=\max(32,\,C/4)$ - channel compression"),
        (2, "ReLU in place of LeakyReLU (5 sites)"),
        (3, "Outer residual: Output = F_input + F_final"),
        (4, "No activation after the final 1x1 conv"),
    ]
    col_x = [dk_x + 0.8, dk_x + 26.5]
    row_y = [dk_y + 3.3, dk_y + 1.3]
    for i, (n, txt) in enumerate(entries):
        cx = col_x[i % 2]
        cy = row_y[i // 2]
        add_dev_marker(ax, cx + 0.6, cy, n)
        ax.text(cx + 1.7, cy, txt, ha="left", va="center",
                fontsize=5.6, color=COL_TEXT)

    return fig


# ======================================================================
def main():
    fig = build_figure()
    base = OUT_DIR / "fig3_haam"
    fig.savefig(str(base) + ".pdf", bbox_inches="tight", pad_inches=0.4)
    fig.savefig(str(base) + ".svg", bbox_inches="tight", pad_inches=0.4)
    fig.savefig(str(base) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.4)
    plt.close(fig)

    for ext in (".pdf", ".svg", ".png"):
        p = base.with_suffix(ext)
        size_kb = p.stat().st_size / 1024.0
        print(f"[OK] {p}  {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
