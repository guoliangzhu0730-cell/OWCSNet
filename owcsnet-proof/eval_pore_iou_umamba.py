# -*- coding: utf-8 -*-
"""eval_pore_iou_umamba.py —— 在 umamba 划分上重评单个实验的孔隙类 IoU/Dice(即F1).

修复 eval_pore_iou.py 的硬编码问题: umamba 目录只有 train.txt, 需 train_image_set="train".
用法:
  python eval_pore_iou_umamba.py --exps exp50 [--device cuda|cpu] [--out <path>]
"""
import argparse, csv, json, os, sys

sys.path.insert(0, r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet")
import torch
import torch.utils.data as data
import network
from utils import VOCSegmentation
from utils import ext_transforms as et
from utils.engine import build_metrics, validate

BASE = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet"
DATA_ROOT = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3"


def detect_attn(sd):
    keys = list(sd)
    if any("haam" in k for k in keys):
        return "haam"
    if any(".se." in k for k in keys):
        return "se"
    if any(".cbam." in k for k in keys):
        return "cbam"
    return "none"


def eval_one(exp, device):
    exp_dir = os.path.join(BASE, "run", "train", exp)
    wdir = os.path.join(exp_dir, "weights")
    cands = [f for f in os.listdir(wdir) if f.startswith("best_") and f.endswith(".pth")]
    assert len(cands) == 1, f"{exp}: 期望 1 个 best 权重, 实际 {cands}"
    ckpt_path = os.path.join(wdir, cands[0])

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["model_state"].items()}
    attn = detect_attn(sd)

    kwargs = dict(num_classes=2, output_stride=16, pretrained_backbone=False)
    if attn in ("haam", "se", "cbam"):
        kwargs["attn"] = attn
    model = network.modeling.unet_resnet50(**kwargs)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    opts = argparse.Namespace(
        data_root=DATA_ROOT, image_subdir="normal",
        train_image_set="train", train_image_subdir="",   # umamba 用 train.txt
        split_dir="umamba", num_classes=2, crop_size=512, crop_val=False,
        batch_size=8, val_batch_size=1, loss_type="cross_entropy", pore_class=1,
    )
    # 手动构建验证 loader (num_workers=0, 避免沙箱下多进程管道被拦)
    val_transform = et.ExtCompose([
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_dst = VOCSegmentation(
        root=DATA_ROOT, image_set="val", transform=val_transform,
        image_subdir="normal", split_dir="umamba",
    )
    val_loader = data.DataLoader(val_dst, batch_size=1, shuffle=False, num_workers=0)
    metrics = build_metrics(opts)
    score = validate(opts=opts, model=model, loader=val_loader, device=device,
                     metrics=metrics, criterion=None)

    p = 1
    hist = metrics.confusion_matrix
    iou_p = float(score["Class IoU"][p])
    dice_p = float(2 * hist[p, p] / (hist[p, :].sum() + hist[:, p].sum()))

    # 一致性校验: 与 metrics.csv 记录的 best val_miou 对比
    with open(os.path.join(exp_dir, "metrics.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    logged = max(rows, key=lambda r: float(r["val_miou"]))
    logged_miou = float(logged["val_miou"])
    re_miou = float(score["Mean IoU"])
    ok = abs(re_miou - logged_miou) < 1e-3

    return {
        "exp": exp, "model": "unet_resnet50", "attn": attn,
        "split_dir": "umamba", "n_val": len(val_dst),
        "mIoU_logged": logged_miou, "best_epoch": int(float(logged["epoch"])),
        "mIoU_reeval": re_miou, "consistent": bool(ok),
        "PA": float(score["Overall Acc"]),
        "MPA": float(score["Mean Acc"]),
        "FWIoU": float(score["FreqW Acc"]),
        "IoU_bg": float(score["Class IoU"][0]),
        "IoU_pore": iou_p,
        "Dice_pore": dice_p,          # 孔隙类 F1
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--out", default=os.path.join(BASE, "pore_iou_umamba.json"))
    a = ap.parse_args()

    device = torch.device(a.device)
    rows = [eval_one(e, device) for e in a.exps]
    for r in rows:
        flag = "OK" if r["consistent"] else "!! 不一致"
        print(f"[{r['exp']}] attn={r['attn']}  mIoU {r['mIoU_reeval']:.4f} "
              f"(记录 {r['mIoU_logged']:.4f}) {flag}  "
              f"IoU_pore={r['IoU_pore']:.4f}  Dice_pore(F1)={r['Dice_pore']:.4f}")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("\n[SAVED]", a.out)


if __name__ == "__main__":
    main()
