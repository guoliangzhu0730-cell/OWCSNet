# -*- coding: utf-8 -*-
"""plot_training_curves.py —— 从 metrics.csv 画训练曲线（预览版）

三张图:
  fig_A_training_miou.png   各主流模型 + OWCSNet 的 val mIoU vs epoch (SOTA 对比主图)
  fig_B_semisup_loss.png    半监督: labeled-only vs 半监督 的 val loss / val mIoU + 伪标签高置信度比例
  fig_C_ablation_loss.png   消融: none/SE/CBAM/HAAM 的 train+val loss 收敛曲线

用法:
  python plot_training_curves.py                     # 用默认 exp 号(旧实验, 预览)
  python plot_training_curves.py --train_dir <CemSNet路径>
  # 重跑完 umamba 后, 改下面的 EXP 映射为新 exp 号再跑即可
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_TRAIN = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet\run\train"

# 预览用的 exp 映射 (旧实验, 泄漏划分; 仅供看版式, 重跑 umamba 后替换为新 exp 号)
EXP_SOTA = [
    ("exp38", "OWCSNet (U-Net+R50+HAAM)", "#E53935"),
    ("exp39", "U-Net+R50 (无注意力)",      "#90A4AE"),
    ("exp41", "DeepLabV3+ (R50)",         "#64B5F6"),
    ("exp36", "Swin-Unet",                "#FFB300"),
    ("exp30", "U-Net (VGG16)",            "#8D6E63"),
]
EXP_SEMISUP_LABELED = ("exp38", "有监督 (519 标注)")
EXP_SEMISUP_SSL     = ("exp35", "半监督 (519+2076)")
EXP_ABLATION = [
    ("exp39", "无注意力", "#90A4AE"),
    ("exp38", "+HAAM",    "#E53935"),
    ("exp42", "+SE",      "#1E88E5"),
    ("exp45", "+CBAM",    "#43A047"),
]


def read_metrics(exp_dir):
    p = os.path.join(exp_dir, "metrics.csv")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    def col(name, default=0.0):
        return [float(r[name]) if r.get(name) not in (None, "") else default for r in rows]
    return {
        "epoch": [int(float(r["epoch"])) for r in rows],
        "train_loss": col("train_loss"),
        "val_loss": col("val_loss"),
        "val_miou": col("val_miou"),
        "val_pacc": col("val_pacc"),
        "mask_ratio": col("mask_ratio", np.nan),
    }


def smooth(y, window=5):
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return y
    k = np.ones(window) / window
    return np.convolve(y, k, mode="same")


def fig_A(train_dir, out_dir):
    plt.figure(figsize=(9, 5.5))
    for exp, label, color in EXP_SOTA:
        d = read_metrics(os.path.join(train_dir, exp))
        if d is None:
            print(f"[figA] 跳过 {exp} (无 metrics.csv)")
            continue
        plt.plot(d["epoch"], d["val_miou"], label=label, color=color, linewidth=1.6)
    plt.xlabel("Epoch")
    plt.ylabel("验证集 mIoU")
    plt.title("各模型验证集 mIoU 随训练轮次变化 (预览)")
    plt.legend(fontsize=9)
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    p = os.path.join(out_dir, "fig_A_training_miou.png")
    plt.savefig(p, dpi=200)
    plt.close()
    print(f"[figA] {p}")


def fig_B(train_dir, out_dir):
    dl = read_metrics(os.path.join(train_dir, EXP_SEMISUP_LABELED[0]))
    ds = read_metrics(os.path.join(train_dir, EXP_SEMISUP_SSL[0]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # panel1: val loss
    ax = axes[0]
    ax.plot(dl["epoch"], smooth(dl["val_loss"]), label=EXP_SEMISUP_LABELED[1], linewidth=1.6)
    ax.plot(ds["epoch"], smooth(ds["val_loss"]), label=EXP_SEMISUP_SSL[1], linewidth=1.6)
    ax.set_xlabel("Epoch"); ax.set_ylabel("验证 loss"); ax.set_title("验证 loss 收敛")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, linestyle="--")
    # panel2: val mIoU
    ax = axes[1]
    ax.plot(dl["epoch"], dl["val_miou"], label=EXP_SEMISUP_LABELED[1], linewidth=1.6)
    ax.plot(ds["epoch"], ds["val_miou"], label=EXP_SEMISUP_SSL[1], linewidth=1.6)
    ax.set_xlabel("Epoch"); ax.set_ylabel("验证 mIoU"); ax.set_title("验证 mIoU")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, linestyle="--")
    # panel3: mask_ratio (伪标签高置信度比例)
    ax = axes[2]
    mr = ds["mask_ratio"]
    if np.all(np.isnan(mr)):
        ax.text(0.5, 0.5, "无 mask_ratio 数据", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.plot(ds["epoch"], mr, color="#7B1FA2", linewidth=1.6)
        ax.set_ylim(0, 1)
    ax.set_xlabel("Epoch"); ax.set_ylabel("高置信度伪标签比例"); ax.set_title("FixMatch mask_ratio")
    ax.grid(alpha=0.3, linestyle="--")
    fig.suptitle("半监督学习: 无标注池为增强副本时 (预览)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(out_dir, "fig_B_semisup_loss.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"[figB] {p}")


def fig_C(train_dir, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, key in zip(axes, ("train_loss", "val_loss")):
        for exp, label, color in EXP_ABLATION:
            d = read_metrics(os.path.join(train_dir, exp))
            if d is None:
                continue
            ax.plot(d["epoch"], smooth(d[key], 5), label=label, color=color, linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("训练 loss" if key == "train_loss" else "验证 loss")
        ax.set_title("训练 loss (平滑)" if key == "train_loss" else "验证 loss (平滑)")
        ax.legend(fontsize=9); ax.grid(alpha=0.3, linestyle="--")
    fig.suptitle("注意力模块消融: 训练稳定性 (预览)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(out_dir, "fig_C_ablation_loss.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"[figC] {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default=DEFAULT_TRAIN)
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_preview"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    fig_A(a.train_dir, a.out_dir)
    fig_B(a.train_dir, a.out_dir)
    fig_C(a.train_dir, a.out_dir)
    print("\n[done] 三张预览图已生成到:", a.out_dir)


if __name__ == "__main__":
    main()
