# -*- coding: utf-8 -*-
"""
control_indomain.py
===================
域内对照：确认"权重 + 预处理 + 前向口径"这条链路本身没问题。

在 umamba/val.txt（117 张 512×512 验证图块，与 exp47–exp80 训练时同一划分）
上复算各 checkpoint 的 mIoU，并与该实验 metrics.csv 中记录的最优值比对。
若二者一致（差异在 CPU/GPU 浮点噪声量级），则外部图像上的结果可归因于
数据分布差异而非管线错误。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import network

OWCSNET = Path(__file__).resolve().parent
DATA_ROOT = OWCSNET.parent / "cement_dataset_v3"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# (exp, attn, 该实验训练时所用的 ImageSets 划分)
MODELS = [
    ("exp78", "haam", "umamba"), ("exp50", "haam", "umamba"), ("exp51", "haam", "umamba"),
    ("exp47", "none", "umamba"), ("exp48", "none", "umamba"),
    ("exp43", "se", "Segmentation"),
]


def load_split(split):
    names = [l.strip() for l in (DATA_ROOT / "ImageSets" / split / "val.txt")
             .read_text(encoding="utf-8").splitlines() if l.strip()]
    img_dir = DATA_ROOT / "JPEGImages" / "normal"
    msk_dir = DATA_ROOT / "SegmentationClass"
    imgs, gts = [], []
    for nm in names:
        imgs.append(np.array(Image.open(str(img_dir / f"{nm}.png")).convert("RGB")))
        gts.append(np.array(Image.open(str(msk_dir / f"{nm}.png"))).astype(np.int64))
    arr = np.stack(imgs).astype(np.float32) / 255.0
    arr = (arr.transpose(0, 3, 1, 2) - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)
    return torch.from_numpy(arr), np.stack(gts), len(names)


def logged_best(exp):
    p = OWCSNET / "run" / "train" / exp / "metrics.csv"
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    b = max(rows, key=lambda r: float(r["val_miou"]))
    return float(b["val_miou"]), int(b["epoch"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")

    cache = {}
    out = {}
    for exp, attn, split in MODELS:
        if split not in cache:
            X, G, n = load_split(split)
            cache[split] = (X, G, n)
            print(f"[split] {split}: val tiles={n}  GT孔隙率={(G > 0).mean() * 100:.2f}%")
        X, G, n = cache[split]

        ck = torch.load(str(OWCSNET / "run/train" / exp / "weights" /
                            "best_unet_resnet50_os16_num2.pth"),
                        map_location="cpu", weights_only=False)
        model = network.modeling.unet_resnet50(num_classes=2, output_stride=16,
                                               pretrained_backbone=False, attn=attn)
        sd = {k.replace("module.", "", 1): v for k, v in ck["model_state"].items()}
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()

        conf = np.zeros((2, 2), np.int64)
        with torch.no_grad():
            for i in range(0, len(X), 4):
                pr = torch.argmax(model(X[i:i + 4].to(device)), 1).cpu().numpy()
                gt = G[i:i + 4]
                for c in range(2):
                    for d in range(2):
                        conf[c, d] += int(np.logical_and(gt == c, pr == d).sum())

        iou = [conf[c, c] / max(conf[c].sum() + conf[:, c].sum() - conf[c, c], 1) for c in range(2)]
        miou = float(np.mean(iou))
        pa = float(np.trace(conf) / conf.sum())
        want, ep = logged_best(exp)
        out[exp] = dict(attn=attn, split=split, n_val=n, miou_recomputed=miou,
                        miou_logged=want, delta=abs(miou - want), logged_epoch=ep,
                        iou_bg=float(iou[0]), iou_pore=float(iou[1]), pa=pa,
                        conf=conf.tolist())
        print(f"  {exp:<6} attn={attn:<5} split={split:<12} mIoU复算={miou:.6f}  "
              f"记录={want:.6f}  差={abs(miou-want):.2e}  孔隙IoU={iou[1]:.4f}  PA={pa:.4f}")

    if a.save:
        Path(a.save).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved ->", a.save)


if __name__ == "__main__":
    main()
