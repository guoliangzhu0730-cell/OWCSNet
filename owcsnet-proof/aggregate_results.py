# -*- coding: utf-8 -*-
"""aggregate_results.py —— 读取 eval_all_umamba.py 生成的 pore_iou_summary.csv,
按 (model, attn) 分组, 输出论文表 3.2 格式的 "均值 ± 单次值" 表.

用法 (在 PyCharm FCN 环境, Phase A/B 全部跑完并执行过 eval_all_umamba.py 之后):
  python aggregate_results.py                       # 读默认 CemSNet/run/train/pore_iou_summary.csv
  python aggregate_results.py --csv <路径> --out <输出.md>

输出: markdown 表格, 每行一个配置, 列含 mIoU / 孔隙IoU / 孔隙Dice 的均值与单次值.
"""
import argparse, csv, os
from collections import defaultdict

DEFAULT_CSV = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet\run\train\pore_iou_summary.csv"

# 展示顺序: Phase A 的 unet_resnet50 按注意力顺序, 其余按 (model, attn)
ATTN_ORDER = {"none": 0, "se": 1, "cbam": 2, "haam": 3}


def load_rows(csv_path):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"找不到 {csv_path}\n请先运行 eval_all_umamba.py 生成汇总表")
    with open(csv_path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fmt_mean(rows, col):
    vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
    if not vals:
        return "-"
    return f"{sum(vals)/len(vals):.4f}"


def fmt_singles(rows, col):
    return " / ".join(f"{float(r[col]):.4f}" for r in rows if r.get(col) not in (None, ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rows = load_rows(a.csv)
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["attn"])].append(r)

    # 排序: unet_resnet50 在前, 内部按 attn 顺序
    def sort_key(k):
        model, attn = k
        model_rank = 0 if model == "unet_resnet50" else 1
        return (model_rank, model, ATTN_ORDER.get(attn, 9), attn)

    lines = []
    lines.append("# 论文表 3.2 注意力模块对照 (umamba 无泄漏划分, 均值 ± 单次值)\n")
    lines.append("| 配置 | 种子数 | mIoU 均值 | mIoU 单次值 | 孔隙IoU 均值 | 孔隙IoU 单次值 | 孔隙Dice 均值 | 孔隙Dice 单次值 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for key in sorted(by.keys(), key=sort_key):
        model, attn = key
        items = sorted(by[key], key=lambda r: str(r.get("seed", "")))
        n = len(items)
        tag = " [仅1种子]" if n < 2 else ""
        lines.append(
            f"| {model} + {attn}{tag} | {n} | "
            f"{fmt_mean(items,'mIoU')} | {fmt_singles(items,'mIoU')} | "
            f"{fmt_mean(items,'IoU_pore')} | {fmt_singles(items,'IoU_pore')} | "
            f"{fmt_mean(items,'Dice_pore')} | {fmt_singles(items,'Dice_pore')} |"
        )

    table = "\n".join(lines)
    print(table)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")
        print("\n[SAVED]", a.out)


if __name__ == "__main__":
    main()
