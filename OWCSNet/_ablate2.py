# -*- coding: utf-8 -*-
"""
_ablate2.py —— 预处理协议消融（统一用官方测试脚本的 RGB 输入口径）

对比 5 种输入构造方式对 OWCSNet(exp78) 孔隙率估计的影响：
  V1 官方测试脚本口径（仅参考，整图一次前向）
  V2 512滑窗 · 原生尺度 · 不均衡 · 含信息条
  V3 512滑窗 · 原生尺度 · 不均衡 · 裁信息条
  V4 512滑窗 · 原生尺度 · 均衡化 · 裁信息条
  V5 512滑窗 · 50nm/px · 不均衡 · 裁信息条
  V6 512滑窗 · 50nm/px · 均衡化 · 裁信息条   ← 论文/训练协议
输出 owcsnet_validation/protocol_ablation.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

OW = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\OWCSNet")
DATA = OW.parent / "cement_dataset_v3"
OUT = DATA / "qitalunwen" / "owcsnet_validation"
OUT.mkdir(parents=True, exist_ok=True)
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


def to_tensor(rgb_u8):
    """官方口径：PIL convert('RGB') 后 /255，ImageNet 归一化。"""
    a = rgb_u8.astype(np.float32) / 255.0
    a = (a.transpose(2, 0, 1) - MEAN.reshape(3, 1, 1)) / STD.reshape(3, 1, 1)
    return a


@torch.no_grad()
def infer_whole(rgb):
    H, W = rgb.shape[:2]
    dp, dq = (-H) % 32, (-W) % 32
    g = np.pad(rgb, ((0, dp), (0, dq), (0, 0)), mode="reflect") if (dp or dq) else rgb
    out = torch.softmax(MODEL(torch.from_numpy(to_tensor(g))[None].to(DEV)), 1)[0, 1].cpu().numpy()
    return out[:H, :W]


@torch.no_grad()
def infer_win(rgb, w=512, s=256, batch=6):
    H, W = rgb.shape[:2]
    ph, pw = max(0, w - H), max(0, w - W)
    g = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else rgb
    Hp, Wp = g.shape[:2]
    ys = list(range(0, max(1, Hp - w + 1), s))
    if ys[-1] != Hp - w:
        ys.append(Hp - w)
    xs = list(range(0, max(1, Wp - w + 1), s))
    if xs[-1] != Wp - w:
        xs.append(Wp - w)
    acc = np.zeros((Hp, Wp), np.float32)
    cnt = np.zeros((Hp, Wp), np.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch):
        ch = coords[i:i + batch]
        arr = np.stack([to_tensor(g[y:y + w, x:x + w]) for y, x in ch])
        pr = torch.softmax(MODEL(torch.from_numpy(arr).to(DEV)), 1)[:, 1].cpu().numpy()
        for j, (y, x) in enumerate(ch):
            acc[y:y + w, x:x + w] += pr[j]
            cnt[y:y + w, x:x + w] += 1
    return (acc / np.maximum(cnt, 1e-6))[:H, :W]


def crop_bar(rgb):
    h = rgb.shape[0]
    sf = int(h * 0.80)
    hits = np.where(rgb[sf:].mean(axis=(1, 2)) > 200)[0]
    return rgb if hits.size == 0 else rgb[:max(0, sf + int(hits[0]) - 4), :]


def eq_hist(rgb):
    """Y 通道直方图均衡化（等价于 cv2.equalizeHist 作用于灰度图），再复制回 3 通道。"""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.equalizeHist(g)
    return np.repeat(e[:, :, None], 3, axis=2)


def resize(rgb, sc):
    if abs(sc - 1.0) < 1e-3:
        return rgb
    h, w = rgb.shape[:2]
    interp = cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC
    return cv2.resize(rgb, (int(round(w * sc)), int(round(h * sc))), interpolation=interp)


def stats(prob):
    return dict(porosity=float((prob > 0.5).mean()),
                mean_prob=float(prob.mean()),
                mean_conf=float(np.maximum(prob, 1 - prob).mean()),
                frac_conf_ge_095=float((np.maximum(prob, 1 - prob) >= 0.95).mean()))


IMG = [("GHR2001.tif", 0.11165, 1000), ("GH-80-2M 01.tif", 0.02233, 5000)]
res = {"model": "exp78 (OWCSNet, HAAM@skip, logged val mIoU 0.9331)",
       "window": 512, "stride": 256, "images": {}}

for fn, px_um, mag in IMG:
    raw = np.array(Image.open(str(DATA / "qitalunwen" / fn)).convert("RGB"))
    c = crop_bar(raw)
    sc = px_um / 0.05
    r50 = resize(c, sc)
    print(f"\n=== {fn}  {mag}x  {px_um*1000:.1f} nm/px | raw {raw.shape[:2]} | crop {c.shape[:2]} "
          f"| 50nm {r50.shape[:2]} (scale {sc:.3f})")
    variants = {
        "V1_official_fullimage":       infer_whole(raw),
        "V2_win_native_raw_withbar":   infer_win(raw),
        "V3_win_native_raw":           infer_win(c),
        "V4_win_native_eq":            infer_win(eq_hist(c)),
        "V5_win_50nm_raw":             infer_win(r50),
        "V6_win_50nm_eq_paper":        infer_win(eq_hist(r50)),
    }
    res["images"][fn] = {"mag": mag, "nm_per_px": px_um * 1000,
                         "shapes": {"raw": list(raw.shape[:2]), "crop": list(c.shape[:2]),
                                    "resampled_50nm": list(r50.shape[:2])},
                         "variants": {}}
    for k, p in variants.items():
        s = stats(p)
        res["images"][fn]["variants"][k] = s
        print(f"  {k:<28} 孔隙率={s['porosity']*100:6.2f}%  平均置信={s['mean_conf']:.3f}")

(OUT / "protocol_ablation.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
print("\nsaved ->", OUT / "protocol_ablation.json")
