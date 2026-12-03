# -*- coding: utf-8 -*-
"""
predict_pores_red.py —— 用 OWCSNet 分割孔隙，孔隙用红色显示
============================================================
给 cement_dataset_v3/qitalunwen/ 下的外部论文 SEM 图像用。

在 PyCharm 终端里直接运行（不需要任何参数）：

    D:\\Users\\anaconda3\\envs\\FCN\\python.exe predict_pores_red.py

或在已激活 FCN 环境的终端里：

    python predict_pores_red.py

输出（默认写到 qitalunwen/pores_red/）：
    {图名}_overlay_red.png        原图分辨率的红色叠加图（孔隙=红）
    {图名}_mask.png               原图分辨率的二值 mask（白=孔隙，黑=基体）
    {图名}_overlay_red_50nm.png   重采样到 50 nm/px 后的全分辨率红色叠加图
    summary.json                  每张图的孔隙率 / 孔数 / 孔径统计

关键：推理必须复刻训练管线（裁信息条 → 重采样 0.05 μm/px → 直方图均衡化 →
512×512 滑窗），否则孔隙率会严重虚高（实测约 72% 而非正确的约 47–50%）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# ---- 中文输出防崩（Windows 终端默认 gbk，打印中文可能 UnicodeEncodeError）----
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np
import torch
from PIL import Image

# ============================================================ 默认配置
HERE = Path(__file__).resolve().parent          # ...\OWCSNet
DATA_ROOT = HERE.parent / "cement_dataset_v3"
DEFAULT_INPUT = DATA_ROOT / "qitalunwen"
DEFAULT_OUT = DATA_ROOT / "qitalunwen" / "pores_red"
DEFAULT_CKPT = HERE / "run" / "train" / "exp78" / "weights" / "best_unet_resnet50_os16_num2.pth"

TARGET_PX_UM = 0.05      # 训练时统一的物理像素尺寸 50 nm/px
WINDOW, STRIDE = 512, 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # 与 utils/engine.py 一致
STD = np.array([0.229, 0.224, 0.225], np.float32)

# 两张图的像素当量，从 TIFF tag 34118 解析得到（μm/px）。
# 脚本会优先自动读 tag 34118，读不到时才用这里的值。
KNOWN_PX_UM = {
    "GHR2001": 1.116500e-07 / 1e-6,      # 1000x, 111.65 nm/px
    "GH-80-2M 01": 2.233000e-08 / 1e-6,  # 5000x,  22.33 nm/px
}
FALLBACK_PX_UM = 0.05    # 读不到元数据时假定已是 50 nm/px

RED = np.array([255, 0, 0], np.uint8)    # 孔隙颜色
ALPHA = 0.45                             # 红色透明度


# ============================================================ 元数据
def read_pixel_size_um(path: Path):
    """从 TIFF tag 34118 读像素当量（米）。失败返回 None。"""
    try:
        im = Image.open(str(path))
        raw = im.tag_v2.get(34118)
        im.close()
        if raw is None:
            return None
        txt = raw.decode("utf-8", "ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        toks = [t.strip() for t in txt.replace("\x00", "").splitlines() if t.strip()]
        # 记录格式: idx, idx, idx, pixel_size_m, mag, ...
        for t in toks[:8]:
            v = float(t)
            if 1e-10 < abs(v) < 1e-3:      # 像素尺寸量级: 0.1 nm ~ 1000 nm
                return abs(v) * 1e6        # m -> μm
    except Exception:
        return None
    return None


# ============================================================ 预处理（与训练一致）
def crop_info_bar(gray: np.ndarray) -> np.ndarray:
    """裁掉 SEM 底部信息条（与 prepare_dataset.crop_info_bar 逐字一致）。"""
    h, _ = gray.shape
    search_from = int(h * 0.80)
    row_mean = gray[search_from:].mean(axis=1)
    hits = np.where(row_mean > 200)[0]
    if hits.size == 0:
        return gray
    bar_start = max(0, search_from + int(hits[0]) - 4)
    return gray[:bar_start, :]


def resample_to_target(gray: np.ndarray, px_um: float) -> np.ndarray:
    scale = px_um / TARGET_PX_UM
    h, w = gray.shape
    if abs(scale - 1.0) < 1e-3:
        return gray
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                      interpolation=interp)


# ============================================================ 推理
@torch.no_grad()
def predict_prob(model, gray_u8: np.ndarray, device, batch: int = 6) -> np.ndarray:
    """512×512 滑窗（stride 256），softmax 概率平均，返回孔隙类概率图。"""
    H, W = gray_u8.shape
    ph, pw = max(0, WINDOW - H), max(0, WINDOW - W)
    g = np.pad(gray_u8, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else gray_u8
    Hp, Wp = g.shape

    ys = list(range(0, max(1, Hp - WINDOW + 1), STRIDE))
    if ys[-1] != Hp - WINDOW:
        ys.append(Hp - WINDOW)
    xs = list(range(0, max(1, Wp - WINDOW + 1), STRIDE))
    if xs[-1] != Wp - WINDOW:
        xs.append(Wp - WINDOW)

    acc = np.zeros((Hp, Wp), np.float32)
    cnt = np.zeros((Hp, Wp), np.float32)
    coords = [(y, x) for y in ys for x in xs]

    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        arr = np.stack([g[y:y + WINDOW, x:x + WINDOW] for y, x in chunk]).astype(np.float32) / 255.0
        arr = np.repeat(arr[:, None], 3, axis=1)                       # N,3,H,W
        arr = (arr - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)
        pr = torch.softmax(model(torch.from_numpy(arr).to(device)), 1)[:, 1].cpu().numpy()
        for j, (y, x) in enumerate(chunk):
            acc[y:y + WINDOW, x:x + WINDOW] += pr[j]
            cnt[y:y + WINDOW, x:x + WINDOW] += 1.0
    return (acc / np.maximum(cnt, 1e-6))[:H, :W]


def pore_stats(mask01: np.ndarray, px_um: float) -> dict:
    """孔隙几何统计（面积 ≥50 px 的连通域，与标注口径一致）。"""
    m = mask01.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas, eqd, sf = [], [], []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 50:
            continue
        areas.append(a)
        eqd.append(2.0 * np.sqrt(a / np.pi) * px_um)
        cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if cnts:
            p = cv2.arcLength(cnts[0], True)
            sf.append(4 * np.pi * a / (p ** 2) if p > 0 else np.nan)
    eqd = np.array(eqd, float)
    return dict(
        porosity=float(m.mean()),
        n_pores=int(eqd.size),
        d50_um=float(np.percentile(eqd, 50)) if eqd.size else 0.0,
        d90_um=float(np.percentile(eqd, 90)) if eqd.size else 0.0,
        d_mean_um=float(eqd.mean()) if eqd.size else 0.0,
        d_max_um=float(eqd.max()) if eqd.size else 0.0,
        shape_factor=float(np.nanmean(sf)) if sf else 0.0,
        area_total_um2=float(sum(areas) * px_um ** 2),
    )


# ============================================================ 输出
def save_png(arr: np.ndarray, path: Path):
    """用 PIL 保存。

    两个坑都绕开：
      1) cv2.imwrite 在 Windows 中文路径下静默失败；
      2) cv2.imencode 把 3 通道按 BGR 解释，若传 RGB 数组会把红色存成蓝色。
    arr 可以是 HxW(0/255 灰度) 或 HxWx3(RGB)。
    """
    Image.fromarray(arr).save(str(path))


def red_overlay(gray_u8: np.ndarray, mask01: np.ndarray, alpha: float) -> np.ndarray:
    """灰度图 + 红色半透明孔隙，返回 RGB。"""
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    out = rgb.copy()
    out[mask01 > 0] = RED
    return cv2.addWeighted(rgb, 1.0 - alpha, out, alpha, 0)


# ============================================================ 主流程
def main():
    ap = argparse.ArgumentParser(
        description="OWCSNet 孔隙分割，孔隙用红色显示",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="图片或文件夹（含 .tif/.png）")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出文件夹")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="权重路径")
    ap.add_argument("--thr", type=float, default=0.5, help="孔隙概率阈值")
    ap.add_argument("--alpha", type=float, default=ALPHA, help="红色透明度 0~1")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 或 cpu")
    a = ap.parse_args()

    print("=" * 72)
    print("OWCSNet 孔隙分割（孔隙 = 红色）")
    print(f"  python : {sys.executable}")
    print(f"  torch  : {torch.__version__}  CUDA={torch.cuda.is_available()}")
    print("=" * 72)

    device = torch.device(a.device if (torch.cuda.is_available() and "cuda" in a.device) else "cpu")
    ckpt_path = Path(a.ckpt)
    if not ckpt_path.is_file():
        sys.exit(f"[错误] 找不到权重: {ckpt_path}")

    # ---- 建模型（owcsnet = U-Net+ResNet50+HAAM@跳跃连接）----
    sys.path.insert(0, str(HERE))
    import network
    model = network.modeling.owcsnet(num_classes=2, output_stride=16, pretrained_backbone=False)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_state"].items()}
    model.load_state_dict(sd, strict=True)     # 严格加载：结构不符立即报错
    model.to(device).eval()
    print(f"[权重] {ckpt_path.name}  (记录 val mIoU = {ck.get('best_score', float('nan')):.4f})")
    print(f"[设备] {device}\n")

    # ---- 收集输入 ----
    inp = Path(a.input)
    if not inp.exists():
        sys.exit(f"[错误] 输入不存在: {inp}")
    if inp.is_file():
        files = [inp]
    else:
        exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
        files = sorted([p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not files:
        sys.exit(f"[错误] {inp} 里没有图片")

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[输出] {out_dir}")
    print(f"[输入] {len(files)} 张图\n")

    summary = {"ckpt": str(ckpt_path), "threshold": a.thr, "alpha": a.alpha,
               "target_px_um": TARGET_PX_UM, "window": WINDOW, "stride": STRIDE,
               "images": []}

    for k, fp in enumerate(files, 1):
        t0 = time.time()
        stem = fp.stem.replace(" ", "_")

        # 1) 读灰度（用 PIL，避开 cv2 中文路径问题）
        gray = np.array(Image.open(str(fp)).convert("L"), np.uint8)
        h0, w0 = gray.shape

        # 2) 像素当量
        px_tag = read_pixel_size_um(fp)
        if px_tag:
            px_um, src = px_tag, "TIFF tag 34118"
        elif fp.stem in KNOWN_PX_UM:
            px_um, src = KNOWN_PX_UM[fp.stem], "内置表"
        else:
            px_um, src = FALLBACK_PX_UM, "默认值(假定已是50nm/px)"

        # 3) 训练管线：裁信息条 -> 重采样 50nm/px -> 直方图均衡化
        cropped = crop_info_bar(gray)
        h_bar = h0 - cropped.shape[0]
        rs = resample_to_target(cropped, px_um)
        eq = cv2.equalizeHist(rs)

        # 4) 推理
        prob = predict_prob(model, eq, device)
        mask = (prob > a.thr).astype(np.uint8)
        st = pore_stats(mask, TARGET_PX_UM)

        # 5) 输出 A：50 nm/px 全分辨率（红色叠加 + 黑底红孔）
        save_png(red_overlay(eq, mask, a.alpha), out_dir / f"{stem}_overlay_red_50nm.png")
        pores_only = np.zeros((mask.shape[0], mask.shape[1], 3), np.uint8)
        pores_only[mask > 0] = RED
        save_png(pores_only, out_dir / f"{stem}_pores_only_red_50nm.png")

        # 6) 输出 B：原图分辨率（红色叠加在原图上，信息条保持原样）
        #    先把 mask 用 INTER_AREA 面积平均缩回原尺寸再取 0.5，避免 NEAREST 掉细节
        valid_h = h0 - h_bar
        m_small = cv2.resize(mask.astype(np.float32), (w0, valid_h),
                             interpolation=cv2.INTER_AREA) > 0.5
        mask_orig = np.zeros((h0, w0), np.uint8)
        mask_orig[:valid_h] = (m_small * 255).astype(np.uint8)
        save_png(mask_orig, out_dir / f"{stem}_mask.png")
        save_png(red_overlay(gray, mask_orig, a.alpha), out_dir / f"{stem}_overlay_red.png")

        conf = float(np.maximum(prob, 1 - prob).mean())
        summary["images"].append(dict(
            file=fp.name, orig_hw=[int(h0), int(w0)],
            px_um=px_um, px_source=src, info_bar_rows=int(h_bar),
            resampled_hw=[int(rs.shape[0]), int(rs.shape[1])],
            stats=st, mean_confidence=conf))

        print(f"[{k}/{len(files)}] {fp.name}")
        print(f"    像素当量 {px_um*1000:.2f} nm/px ({src}) | 原图 {w0}x{h0} | "
              f"裁信息条 {h_bar} 行 | -> {rs.shape[1]}x{rs.shape[0]} @50nm/px")
        print(f"    孔隙率 {st['porosity']*100:.2f}% | 孔数 {st['n_pores']} | "
              f"d50 {st['d50_um']:.3f} μm | d90 {st['d90_um']:.3f} μm | "
              f"形状因子 {st['shape_factor']:.3f} | 平均置信度 {conf:.3f}")
        print(f"    耗时 {time.time()-t0:.1f}s  已存 {stem}_overlay_red.png / _mask.png\n")

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"完成。红色 = 孔隙。文件在：\n  {out_dir}")
    for f in sorted(os.listdir(out_dir)):
        print(f"    {f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
