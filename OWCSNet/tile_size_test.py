# -*- coding: utf-8 -*-
"""
tile_size_test.py —— 推理窗口尺寸敏感性
=========================================
问题：训练用的是 512×512 crop，预测时是否必须也按 512 出图？

做法：同一权重(exp78)、同一预处理(裁条→50nm/px→均衡化)，只改推理窗口尺寸，
比较 (a) 孔隙率 (b) 与 512 结果的逐像素 IoU (c) 显存/耗时。
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

OW = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\OWCSNet")
DATA = OW.parent / "cement_dataset_v3"
sys.path.insert(0, str(OW))
import network

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEV = torch.device("cuda:0")

ck = torch.load(str(OW / "run/train/exp78/weights/best_unet_resnet50_os16_num2.pth"),
                map_location="cpu", weights_only=False)
MODEL = network.modeling.owcsnet(num_classes=2, output_stride=16, pretrained_backbone=False)
MODEL.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["model_state"].items()},
                      strict=True)
MODEL.to(DEV).eval()


def crop_bar(g):
    h, _ = g.shape
    sf = int(h * 0.80)
    hits = np.where(g[sf:].mean(axis=1) > 200)[0]
    return g if hits.size == 0 else g[:max(0, sf + int(hits[0]) - 4), :]


def prep(fn, px_um):
    g = np.array(Image.open(str(DATA / "qitalunwen" / fn)).convert("L"), np.uint8)
    c = crop_bar(g)
    sc = px_um / 0.05
    rs = cv2.resize(c, (int(round(c.shape[1] * sc)), int(round(c.shape[0] * sc))),
                    interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    return cv2.equalizeHist(rs)


@torch.no_grad()
def infer(img, win, stride=None):
    """win=None 表示整图一次前向；返回孔隙概率图 + 是否补边。"""
    H, W = img.shape
    if win is None:
        win = max(H, W)
    w = win
    ph, pw = max(0, w - H), max(0, w - W)
    g = np.pad(img, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else img
    Hp, Wp = g.shape
    # 保证边长能被 32 整除
    dp, dq = (-Hp) % 32, (-Wp) % 32
    if dp or dq:
        g = np.pad(g, ((0, dp), (0, dq)), mode="reflect")
    Hp, Wp = g.shape
    s = stride or max(1, w // 2)

    ys = list(range(0, max(1, Hp - w + 1), s))
    if ys[-1] != Hp - w:
        ys.append(Hp - w)
    xs = list(range(0, max(1, Wp - w + 1), s))
    if xs[-1] != Wp - w:
        xs.append(Wp - w)

    acc = np.zeros((Hp, Wp), np.float32)
    cnt = np.zeros((Hp, Wp), np.float32)
    coords = [(y, x) for y in ys for x in xs]
    for y, x in coords:
        t = g[y:y + w, x:x + w].astype(np.float32) / 255.0
        t = np.repeat(t[:, :, None], 3, axis=2)[None]
        t = (t.transpose(0, 3, 1, 2) - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)
        pr = torch.softmax(MODEL(torch.from_numpy(t).to(DEV)), 1)[0, 1].cpu().numpy()
        acc[y:y + w, x:x + w] += pr
        cnt[y:y + w, x:x + w] += 1
    return (acc / np.maximum(cnt, 1e-6))[:H, :W]


IMG = [("GHR2001.tif", 0.11165), ("GH-80-2M 01.tif", 0.02233)]

for fn, px in IMG:
    img = prep(fn, px)
    print("=" * 78)
    print(f"{fn}  预处理后 {img.shape[1]}x{img.shape[0]} @50nm/px")
    base = None
    for win in [512, 768, 1024, 1536, None]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            p = infer(img, win)
        except RuntimeError as e:
            print(f"  窗口 {str(win):>6} : 失败 ({str(e)[:60]})")
            continue
        dt = time.time() - t0
        mem = torch.cuda.max_memory_allocated() / 2**30
        m = (p > 0.5)
        if win == 512:
            base = m
            iou = 1.0
        else:
            iou = np.logical_and(m, base).sum() / max(np.logical_or(m, base).sum(), 1)
        tag = "整图" if win is None else f"{win}x{win}"
        print(f"  窗口 {tag:>8} : 孔隙率={m.mean()*100:6.2f}%  与512的IoU={iou:.4f}  "
              f"耗时={dt:5.2f}s  峰值显存={mem:5.2f}GB")
    print()
