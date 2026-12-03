# -*- coding: utf-8 -*-
"""make_figures.py —— 为两张外部论文图像生成验证图件（读 owcsnet_validation 的结果）。"""
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OW = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\OWCSNet")
VAL = OW.parent / "cement_dataset_v3" / "qitalunwen" / "owcsnet_validation"
FIG = VAL / "figures"
FIG.mkdir(exist_ok=True)

RES = json.loads((VAL / "results_external.json").read_text(encoding="utf-8"))
ABL = json.loads((VAL / "protocol_ablation.json").read_text(encoding="utf-8"))

STEMS = [("GHR2001.tif", "GHR2001"), ("GH-80-2M 01.tif", "GH-80-2M_01")]


def rd(p):
    return np.array(Image.open(str(p)))


def overlay(gray, mask01, color=(255, 40, 40), alpha=0.45):
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    out = rgb.copy()
    out[mask01 > 0] = color
    return cv2.addWeighted(rgb, 1 - alpha, out, alpha, 0)


def errormap(gray, pred, ref):
    """TP 灰(原图) / FP 红 / FN 蓝"""
    rgb = np.repeat((gray * 0.55).astype(np.uint8)[:, :, None], 3, axis=2)
    rgb[np.logical_and(pred > 0, ref > 0)] = (120, 120, 120)
    rgb[np.logical_and(pred > 0, ref == 0)] = (230, 40, 40)    # 误判为孔隙
    rgb[np.logical_and(pred == 0, ref > 0)] = (40, 90, 230)    # 漏检孔隙
    return rgb


# ============================================================ 图 1：总览
def fig1():
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.2))
    for r, (fn, stem) in enumerate(STEMS):
        img = RES["images"][r] if RES["images"][r]["file"] == fn else \
            [m for m in RES["images"] if m["file"] == fn][0]
        gray = rd(VAL / "preprocessed" / f"{stem}_resampled_eq.png")
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        pred = rd(VAL / "masks" / f"{stem}__exp78_mask.png")
        ref = rd(VAL / "masks" / f"{stem}__otsu_ref_mask.png")
        g_e = img["models"]["exp78"]["geometry"]
        g_o = img["otsu_reference"]
        a = img["models"]["exp78"]["vs_otsu"]

        axes[r, 0].imshow(gray, cmap="gray")
        axes[r, 0].set_title(f"(a) Input  {img['mag']}x, {img['nm_per_px_orig']:.1f} nm/px\n"
                             f"-> resampled to 50 nm/px, {img['resampled_hw'][1]}x{img['resampled_hw'][0]} px",
                             fontsize=10)
        axes[r, 1].imshow(overlay(gray, pred > 0))
        axes[r, 1].set_title(f"(b) OWCSNet (exp78)  porosity={g_e['pore_fraction']*100:.2f}%\n"
                             f"{g_e['n_pores']} pores, d50={g_e['d50_um']:.2f} um", fontsize=10)
        axes[r, 2].imshow(overlay(gray, ref > 0, color=(255, 170, 0)))
        axes[r, 2].set_title(f"(c) Otsu reference  porosity={g_o['pore_fraction']*100:.2f}%\n"
                             f"{g_o['n_pores']} pores", fontsize=10)
        axes[r, 3].imshow(errormap(gray, pred, ref))
        axes[r, 3].set_title(f"(d) vs Otsu: IoU={a['iou_pore']:.3f}, Dice={a['dice_pore']:.3f}\n"
                             f"red=FP {a['fp']/(pred.size)*100:.1f}%, blue=FN {a['fn']/(pred.size)*100:.1f}%",
                             fontsize=10)
        for c in range(4):
            axes[r, c].axis("off")
    fig.suptitle("OWCSNet (U-Net+ResNet50+HAAM@skip, exp78) applied to two external paper SEM images\n"
                 "inference at the training protocol: info-bar crop -> 50 nm/px -> histogram equalisation -> 512 sliding window",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG / "fig1_external_validation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# ============================================================ 图 2：协议消融
def fig2():
    order = ["V1_official_fullimage", "V2_win_native_raw_withbar", "V3_win_native_raw",
             "V4_win_native_eq", "V5_win_50nm_raw", "V6_win_50nm_eq_paper"]
    labels = ["V1 official\nscript\n(full img)", "V2 win\nnative\n+bar", "V3 win\nnative",
              "V4 win\nnative\n+eq", "V5 win\n50nm", "V6 win\n50nm+eq\n(PAPER)"]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(order))
    w = 0.36
    for k, (fn, stem) in enumerate(STEMS):
        vals = [ABL["images"][fn]["variants"][o]["porosity"] * 100 for o in order]
        b = ax.bar(x + (k - 0.5) * w, vals, w, label=f"{stem} ({ABL['images'][fn]['nm_per_px']:.0f} nm/px)",
                   color=["#4C72B0", "#DD8452"][k], edgecolor="black", linewidth=0.5)
        for xi, v in zip(x + (k - 0.5) * w, vals):
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=8)
        ref = [m for m in RES["images"] if m["file"] == fn][0]["otsu_reference"]["pore_fraction"] * 100
        ax.hlines(ref, -0.5, len(order) - 0.5, linestyles="--",
                  colors=["#4C72B0", "#DD8452"][k], alpha=0.7, linewidth=1.2)
        ax.text(len(order) - 0.45, ref, f" Otsu {ref:.1f}%", fontsize=8, va="center",
                color=["#4C72B0", "#DD8452"][k])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("predicted pore fraction / %")
    ax.set_ylim(0, 85)
    ax.axhspan(23.6, 76.4, color="grey", alpha=0.08)
    ax.text(0.02, 75, "grey band = per-tile GT porosity range of the training set (23.6-76.4%)",
            fontsize=8, color="dimgrey")
    ax.set_title("Effect of input protocol on predicted porosity (same weights, exp78)\n"
                 "dashed lines = Otsu reference computed at the same 50 nm/px scale", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG / "fig2_protocol_ablation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


# ============================================================ 图 3：多权重对比
def fig3():
    exps = ["exp78", "exp50", "exp51", "exp43", "exp47", "exp48"]
    nice = {"exp78": "exp78\nOWCSNet\n(HAAM)", "exp50": "exp50\nOWCSNet\n(HAAM)",
            "exp51": "exp51\nOWCSNet\n(HAAM)", "exp43": "exp43\nSE",
            "exp47": "exp47\nno attn", "exp48": "exp48\nno attn"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(exps))
    w = 0.36
    for k, (fn, stem) in enumerate(STEMS):
        img = [m for m in RES["images"] if m["file"] == fn][0]
        por = [img["models"][e]["geometry"]["pore_fraction"] * 100 for e in exps]
        iou = [img["models"][e]["vs_otsu"]["iou_pore"] * 100 for e in exps]
        col = ["#4C72B0", "#DD8452"][k]
        axes[0].bar(x + (k - 0.5) * w, por, w, label=stem, color=col, edgecolor="black", linewidth=0.5)
        axes[1].bar(x + (k - 0.5) * w, iou, w, label=stem, color=col, edgecolor="black", linewidth=0.5)
        # 域内验证集孔隙 IoU 参考
        for xi, v in zip(x + (k - 0.5) * w, por):
            axes[0].text(xi, v + 0.6, f"{v:.1f}", ha="center", fontsize=7)
        for xi, v in zip(x + (k - 0.5) * w, iou):
            axes[1].text(xi, v + 0.4, f"{v:.1f}", ha="center", fontsize=7)
    axes[0].set_ylabel("predicted porosity / %")
    axes[0].set_title("Predicted porosity")
    axes[1].set_ylabel("pore-class IoU vs Otsu reference / %")
    axes[1].set_title("Agreement with Otsu reference (pore class)")
    axes[1].set_ylim(80, 97)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([nice[e] for e in exps], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Attention placement on external data: HAAM@skip (OWCSNet) vs SE vs no attention", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG / "fig3_models_compare.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


# ============================================================ 图 4：孔径分布
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, (fn, stem) in enumerate(STEMS):
        gray = rd(VAL / "preprocessed" / f"{stem}_resampled_eq.png")
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        for exp, col, lbl in [("exp78", "#C44E52", "OWCSNet exp78"),
                              ("exp47", "#8172B2", "no attention exp47")]:
            m = (rd(VAL / "masks" / f"{stem}__{exp}_mask.png") > 0).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            a = st[1:, cv2.CC_STAT_AREA]
            a = a[a >= 50]
            eqd = 2 * np.sqrt(a / np.pi) * 0.05
            axes[k].hist(eqd, bins=40, alpha=0.6, color=col, label=f"{lbl} (n={len(eqd)})")
        axes[k].set_xlabel("pore equivalent diameter / um")
        axes[k].set_ylabel("count")
        axes[k].set_title(f"{stem}  ({ABL['images'][fn]['nm_per_px']:.0f} nm/px source)")
        axes[k].legend(fontsize=8)
        axes[k].grid(alpha=0.3)
    fig.suptitle("Pore size distribution at 50 nm/px (0.05 um/px), min area 50 px", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG / "fig4_pore_size_distribution.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
