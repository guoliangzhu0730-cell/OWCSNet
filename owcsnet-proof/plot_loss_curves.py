# -*- coding: utf-8 -*-
"""plot_loss_curves.py —— 多实验 loss 曲线对比 (train_loss / val_loss, 平滑)

数据来源: <train_dir>/exp*/metrics.csv 的 train_loss, val_loss 列。

用法:
  python plot_loss_curves.py                          # 默认映射 (预览)
  python plot_loss_curves.py --exps exp47 exp49 --labels "无注意力" "+SE"
  # 重跑完把下面的 DEFAULT_EXPS 换成新 exp 号 + 标签即可

注意:
  - 只把"同一划分、同一代码版本"的实验放一起比 loss, 否则 loss 尺度不可比。
  - loss 曲线是"收敛性/稳定性"证据, 不是"谁更好"的证据; 谁更好请看 val mIoU。
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_TRAIN = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet\run\train"

# 默认映射: exp 号 -> (标签, 颜色). 用新 umamba 实验; 跑完一个往这加一个.
DEFAULT_EXPS = [
    ("exp47", "无注意力 (s1)", "#90A4AE"),
    ("exp48", "无注意力 (s2)", "#90A4AE"),
    ("exp49", "+SE (s1)",       "#1E88E5"),
    # ("exp50", "+CBAM (s1)",  "#43A047"),   # 跑完取消注释
    # ("exp51", "+HAAM (s1)",  "#E53935"),   # 跑完取消注释
]


def read_loss(exp_dir):
    p = os.path.join(exp_dir, "metrics.csv")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    epoch = [int(float(r["epoch"])) for r in rows]
    train = [float(r["train_loss"]) for r in rows]
    val = [float(r["val_loss"]) for r in rows]
    return epoch, train, val


def smooth(y, window=5):
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return y
    k = np.ones(window) / window
    return np.convolve(y, k, mode="same")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default=DEFAULT_TRAIN)
    ap.add_argument("--exps", nargs="+", default=None,
                    help="exp 号列表, 如 --exps exp47 exp49")
    ap.add_argument("--labels", nargs="+", default=None, help="与 --exps 对应的标签")
    ap.add_argument("--window", type=int, default=5, help="平滑窗口")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "figures_preview", "fig_loss_curves.png"))
    a = ap.parse_args()

    if a.exps:
        if not a.labels or len(a.labels) != len(a.exps):
            a.labels = a.exps
        exps = [(e, lbl, None) for e, lbl in zip(a.exps, a.labels)]
    else:
        exps = DEFAULT_EXPS

    # 同色多 seed 自动取均值
    from collections import defaultdict
    groups = defaultdict(list)
    for exp, label, color in exps:
        d = read_loss(os.path.join(a.train_dir, exp))
        if d is None:
            print(f"[跳过] {exp}: 无 metrics.csv")
            continue
        groups[(label, color)].append((exp, d))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in zip(axes, (0, 1), ("训练 loss (平滑)", "验证 loss (平滑)")):
        for (label, color), items in groups.items():
            # 同标签多 seed: 插值到公共 epoch 网格后取均值
            epochs_grid = sorted({e for _, (ep, _, _) in items for e in ep})
            arrs = []
            for exp, (ep, tr, vl) in items:
                y = tr if key == 0 else vl
                if set(ep) == set(epochs_grid):
                    arrs.append(y)
                else:
                    arrs.append(np.interp(epochs_grid, ep, y))
            mean = np.mean(arrs, axis=0) if len(arrs) > 1 else arrs[0]
            ax.plot(epochs_grid, smooth(mean, a.window), label=label,
                    color=color, linewidth=1.6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("loss")
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
    fig.suptitle("不同配置的 loss 收敛曲线 (umamba 无泄漏划分, 预览)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=200)
    plt.close(fig)
    print(f"[done] {a.out}")


if __name__ == "__main__":
    main()
