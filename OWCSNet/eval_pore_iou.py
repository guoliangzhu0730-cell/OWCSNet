# eval_pore_iou.py
# -*- coding: utf-8 -*-
"""
从已有 best checkpoint 重评孔隙类 IoU 与 Dice, 补论文表 4 的孔隙类列.

无需重训练: 训练时只把 mIoU 写进了 metrics.csv, 但混淆矩阵里本来就含孔隙类
的全部信息, 重跑一次验证集前向即可得到式 (14) i=p 的 IoU 与式 (19) 的 Dice.

配置的来源 (不依赖 config.json, 因为 exp34 之前没有落盘):
  - 模型名与 output_stride: 从权重文件名 best_<model>_os<N>_num<C>.pth 解析
  - 注意力类型: 从 state_dict 键名反查 (haam / se / cbam / none),
    与 probe_ckpt_haam.py 同一原理, 是可从磁盘恢复的事实而非人工回忆

自带一致性校验: 重评出的 mIoU 会与该 exp 的 metrics.csv best 比对. 若两者
不一致, 说明模型配置反查错了或数据划分对不上, 此时孔隙类数字也不可信.

默认 CPU 运行, 不占 GPU, 可与训练并行.

用法:
  python eval_pore_iou.py --exps exp27 exp39 exp28 exp38 exp42 exp43
  python eval_pore_iou.py --exps exp28 --device cuda      # 显存空闲时更快
"""
import argparse
import csv
import os
import re

import torch

import network
from utils.engine import build_loaders, build_metrics, validate


def parse_weight_name(fname):
    """从 best_<model>_os<N>_num<C>.pth 解析模型名 / output_stride / num_classes."""
    m = re.match(r"best_(.+)_os(\d+)_num(\d+)\.pth$", fname)
    if not m:
        raise RuntimeError(f"权重文件名不符合预期格式: {fname}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def detect_attn(state_dict):
    """
    从键名反查跳跃连接上挂的注意力模块.

    键名形如 module.up_concat4.haam.* / .se.fc1.* / .cbam.mlp.* / .ag.psi.*
    用带点的模式匹配, 避免 'se' 作为子串误命中 (如 'dense', 'se' 出现在别处).
    """
    keys = list(state_dict)
    if any("haam" in k.lower() for k in keys):
        return "haam"
    if any(re.search(r"\.se\.(fc1|fc2)\.", k) for k in keys):
        return "se"
    if any(re.search(r"\.cbam\.", k) for k in keys):
        return "cbam"
    if any(re.search(r"\.ag\.(w_x|w_g|psi)\.", k) for k in keys):
        return "ag"
    return "none"


def logged_best(exp_dir):
    """metrics.csv 中记录的 best val_miou 及其 epoch."""
    with open(os.path.join(exp_dir, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    b = max(rows, key=lambda r: float(r["val_miou"]))
    return float(b["val_miou"]), int(b["epoch"])


def eval_one(exp, opts_base, device, tol):
    exp_dir = os.path.join("run", "train", exp)
    wdir = os.path.join(exp_dir, "weights")
    cands = [f for f in os.listdir(wdir) if f.startswith("best_") and f.endswith(".pth")]
    if len(cands) != 1:
        raise RuntimeError(f"{exp}: 期望恰好 1 个 best 权重, 实际 {cands}")
    model_name, output_stride, num_classes = parse_weight_name(cands[0])

    ckpt = torch.load(os.path.join(wdir, cands[0]), map_location="cpu", weights_only=False)
    # 训练时用 DataParallel 包裹, 键名带 module. 前缀
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["model_state"].items()}
    attn = detect_attn(sd)

    kwargs = dict(num_classes=num_classes, output_stride=output_stride,
                  pretrained_backbone=False)
    # attn 只有 unet_resnet50 支持; 其余模型用旧的 use_haam 开关
    if model_name == "unet_resnet50":
        kwargs["attn"] = attn
    else:
        kwargs["use_haam"] = (attn == "haam")
    model = network.modeling.__dict__[model_name](**kwargs)

    # strict=True: 配置反查错了会在这里直接暴露, 而不是静默产生一个错的数
    model.load_state_dict(sd, strict=True)

    opts = argparse.Namespace(**vars(opts_base))
    opts.num_classes = num_classes
    model = model.to(device).eval()

    # 留住 metrics 引用, 以便从混淆矩阵按式 (19) 独立算 Dice
    metrics = build_metrics(opts)
    score = validate(opts=opts, model=model, loader=opts_base._val_loader,
                     device=device, metrics=metrics, criterion=None)

    p = opts_base.pore_class
    hist = metrics.confusion_matrix
    iou_p = score["Class IoU"][p]                                   # 式 (14) i=p
    dice_p = 2 * hist[p, p] / (hist[p, :].sum() + hist[:, p].sum())  # 式 (19)
    # 二者互为单调变换, 不成立说明混淆矩阵取用有误
    assert abs(dice_p - 2 * iou_p / (1 + iou_p)) < 1e-9, f"{exp}: IoU/Dice 关系不成立"

    want, ep = logged_best(exp_dir)
    got = score["Mean IoU"]
    ok = abs(got - want) < tol

    return {
        "exp": exp, "model": model_name, "attn": attn,
        "mIoU_logged": want, "best_epoch": ep, "mIoU_reeval": float(got),
        "diff": float(abs(got - want)), "consistent": bool(ok),
        "PA": float(score["Overall Acc"]), "MPA": float(score["Mean Acc"]),
        "FWIoU": float(score["FreqW Acc"]),
        "IoU_bg": float(score["Class IoU"][0]), "IoU_pore": float(iou_p),
        "Dice_pore": float(dice_p),
    }


def main(a):
    device = torch.device(a.device)
    opts = argparse.Namespace(
        data_root=a.data_root, image_subdir=a.image_subdir,
        train_image_set=a.train_image_set, train_image_subdir="",
        split_dir=a.split_dir, num_classes=2, crop_size=512, crop_val=False,
        batch_size=8, val_batch_size=a.val_batch_size, loss_type="cross_entropy",
        pore_class=a.pore_class,
    )
    # 验证集只需构建一次, 所有 exp 复用同一个 loader, 保证口径完全一致
    _, val_dst, _, val_loader = build_loaders(opts)
    opts._val_loader = val_loader
    print(f"[Data] split_dir={a.split_dir}  val set = {len(val_dst)}  device={a.device}\n")

    rows = []
    for exp in a.exps:
        r = eval_one(exp, opts, device, a.tol)
        rows.append(r)
        flag = "OK" if r["consistent"] else "!! 不一致"
        print(f"[{r['exp']}] {r['model']}  attn={r['attn']}  "
              f"mIoU {r['mIoU_reeval']:.4f} (记录 {r['mIoU_logged']:.4f}, "
              f"diff {r['diff']:.1e}) {flag}")

    print("\n" + "=" * 96)
    print(f"{'exp':<7}{'attn':<7}{'mIoU':<9}{'PA':<9}{'MPA':<9}{'FWIoU':<9}"
          f"{'IoU_bg':<9}{'IoU_孔隙':<11}{'Dice_孔隙':<10}")
    print("-" * 96)
    for r in rows:
        print(f"{r['exp']:<7}{r['attn']:<7}{r['mIoU_reeval']:<9.4f}{r['PA']:<9.4f}"
              f"{r['MPA']:<9.4f}{r['FWIoU']:<9.4f}{r['IoU_bg']:<9.4f}"
              f"{r['IoU_pore']:<11.4f}{r['Dice_pore']:<10.4f}")

    bad = [r["exp"] for r in rows if not r["consistent"]]
    if bad:
        print(f"\n[警告] 以下 exp 重评 mIoU 与记录值不符, 数字不可用: {bad}")

    import json
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\n[Save] {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True, help="要评估的 exp 目录名")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--val_batch_size", type=int, default=1)
    ap.add_argument("--pore_class", type=int, default=1)
    ap.add_argument("--data_root", type=str,
                    default=r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
    ap.add_argument("--split_dir", type=str, default="umamba",
                    help="ImageSets 下的划分子目录. umamba = 母图级划分 (534/117, 无泄漏, "
                         "全文口径); Segmentation = 旧的图块级随机划分 (519/132, 有母图级泄漏)")
    ap.add_argument("--train_image_set", type=str, default="train",
                    help="训练集 split 文件名. umamba 划分用 train, Segmentation 用 train_split. "
                         "本脚本只评验证集, 该参数仅供 build_loaders 构图, 不影响结果")
    ap.add_argument("--image_subdir", type=str, default="normal")
    # 1e-4: 训练时记录值在 GPU 上算得, 本脚本默认 CPU 复算, 浮点顺序差异约 1e-5
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--out", default="pore_iou_eval.json")
    main(ap.parse_args())
