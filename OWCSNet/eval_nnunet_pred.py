# eval_nnunet_pred.py
# -*- coding: utf-8 -*-
"""
用本文的指标实现评估 nnU-Net / U-Mamba 的预测 PNG.

为什么不直接用 nnU-Net 的 summary.json:
  nnU-Net 自己会输出 Dice, 但它的类别聚合方式 (逐样本 Dice 再平均) 与本文
  式 (14)-(19) 的"全局混淆矩阵累加后再算"不同, 在孔隙占比小的图上两者能差
  出几个百分点. 表 4 各行必须来自同一套实现, 否则数字不可比.
  因此这里复用 utils/stream_metrics.py 的 StreamSegMetrics, 与 train.py /
  validate() 走完全相同的代码路径.

输入:
  --pred_dir  预测 PNG 目录. nnU-Net 训练完的自验证结果在
              nnUNet_results/Dataset002_CementPoreGrouped/<trainer>__<plans>__2d/fold_0/validation/
              显式推理的结果在 nnUNetv2_predict 的 -o 目录.
  --gt_dir    真值 PNG 目录, 即 nnUNet_raw/Dataset002_CementPoreGrouped/labelsTr
  --splits    splits_final.json. 给了就只评估其中 fold 的 val 列表 (无泄漏划分为 117 张),
              不给则评估 pred_dir 与 gt_dir 的交集.

输出: PA / MPA / mIoU / FWIoU / 孔隙类 IoU / 孔隙类 Dice, 并存一份 json.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from utils.stream_metrics import StreamSegMetrics


def load_case_ids(pred_dir, gt_dir, splits, fold):
    """确定要评估哪些 case. 返回 case id 列表 (不含扩展名)."""
    pred_ids = {os.path.splitext(f)[0] for f in os.listdir(pred_dir) if f.endswith(".png")}
    gt_ids = {os.path.splitext(f)[0] for f in os.listdir(gt_dir) if f.endswith(".png")}

    if splits:
        with open(splits, "r", encoding="utf-8") as f:
            folds = json.load(f)
        want = set(folds[fold]["val"])
        missing_pred = want - pred_ids
        missing_gt = want - gt_ids
        # 缺预测就是漏推理了, 静默按少的算会让指标虚高, 必须报错
        if missing_pred:
            raise RuntimeError(
                f"splits 的 val 列表有 {len(missing_pred)} 个 case 在 pred_dir 中缺失, "
                f"例如 {sorted(missing_pred)[:5]}. 推理没跑全, 不能评估.")
        if missing_gt:
            raise RuntimeError(f"以下 case 缺真值: {sorted(missing_gt)[:5]}")
        return sorted(want), f"splits fold {fold} 的 val 集"

    ids = pred_ids & gt_ids
    if not ids:
        raise RuntimeError("pred_dir 与 gt_dir 没有同名 PNG, 检查路径")
    if pred_ids - gt_ids:
        print(f"[Warn] {len(pred_ids - gt_ids)} 个预测没有对应真值, 已跳过")
    return sorted(ids), "pred/gt 目录交集"


def read_mask(path, n_classes):
    a = np.array(Image.open(path))
    if a.ndim == 3:
        # nnU-Net 输出应为单通道; 若是 RGB 则说明保存环节有问题, 不猜测取哪个通道
        raise RuntimeError(f"{path} 是 {a.shape} 的多通道图, 期望单通道类别图")
    vals = np.unique(a)
    if vals.max() >= n_classes:
        raise RuntimeError(
            f"{path} 含类别值 {vals.tolist()}, 超出 num_classes={n_classes}. "
            f"若是 0/255 的二值图, 需先除以 255.")
    return a


def main(a):
    ids, src_desc = load_case_ids(a.pred_dir, a.gt_dir, a.splits, a.fold)
    print(f"[Data] 评估 {len(ids)} 个 case  (来源: {src_desc})")

    metrics = StreamSegMetrics(a.num_classes)
    for cid in ids:
        gt = read_mask(os.path.join(a.gt_dir, cid + ".png"), a.num_classes)
        pr = read_mask(os.path.join(a.pred_dir, cid + ".png"), a.num_classes)
        if gt.shape != pr.shape:
            raise RuntimeError(f"{cid}: 尺寸不一致 gt {gt.shape} vs pred {pr.shape}")
        metrics.update([gt], [pr])

    score = metrics.get_results()
    hist = metrics.confusion_matrix
    p = a.pore_class

    # 孔隙类 IoU 直接取式 (14) 的 i=p; Dice 按式 (19) 从混淆矩阵重算,
    # 不用 2*IoU/(1+IoU) 换算, 这样两个数是独立算出来的, 可互相校验
    iou_p = score["Class IoU"][p]
    dice_p = 2 * hist[p, p] / (hist[p, :].sum() + hist[:, p].sum())

    print()
    print(f"  PA    (式16) = {score['Overall Acc']:.4f}")
    print(f"  MPA   (式17) = {score['Mean Acc']:.4f}")
    print(f"  mIoU  (式15) = {score['Mean IoU']:.4f}")
    print(f"  FWIoU (式18) = {score['FreqW Acc']:.4f}")
    print(f"  孔隙类 IoU  (式14, i=p) = {iou_p:.4f}")
    print(f"  孔隙类 Dice (式19)      = {dice_p:.4f}")
    # 单调关系自检: 若这行不成立, 说明混淆矩阵取用有误
    print(f"  [自检] 2*IoU_p/(1+IoU_p) = {2 * iou_p / (1 + iou_p):.4f} "
          f"(应等于上面的 Dice)")

    out = {
        "pred_dir": a.pred_dir, "gt_dir": a.gt_dir, "n_cases": len(ids),
        "case_source": src_desc,
        "PA": float(score["Overall Acc"]), "MPA": float(score["Mean Acc"]),
        "mIoU": float(score["Mean IoU"]), "FWIoU": float(score["FreqW Acc"]),
        "IoU_per_class": {int(k): float(v) for k, v in score["Class IoU"].items()},
        "IoU_pore": float(iou_p), "Dice_pore": float(dice_p),
        "confusion_matrix": hist.astype(np.int64).tolist(),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[Save] {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True, help="预测 PNG 目录")
    ap.add_argument("--gt_dir", required=True, help="真值 PNG 目录 (labelsTr)")
    ap.add_argument("--splits", default="", help="splits_final.json 路径, 用于锁定 fold 0 的 val 子集")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--pore_class", type=int, default=1, help="孔隙类索引")
    ap.add_argument("--out", default="nnunet_eval.json")
    main(ap.parse_args())
