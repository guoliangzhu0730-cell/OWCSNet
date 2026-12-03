# -*- coding: utf-8 -*-
"""
validate_qitalunwen.py
======================
用 OWCSNet（U-Net+ResNet50+HAAM@跳跃连接）验证两张外部论文 SEM 图像。

协议与训练/数据构建完全一致（prepare_dataset.py）：
  1) 裁除 SEM 底部信息条          crop_info_bar()
  2) 重采样到统一物理像素尺寸 0.05 μm/px   resample_to_target()
  3) Y 通道直方图均衡化            yuv_equalize() = cv2.equalizeHist
  4) 灰度复制为 3 通道 + ImageNet mean/std 归一化（utils/engine.py 同款）
  5) 512×512 滑窗（stride 256）推理，softmax 概率平均后取 argmax

输出：run 目录下 masks / overlays / 指标 JSON / 汇总图。

用法：
  python validate_qitalunwen.py --stage control      # 域内对照：复现验证集 mIoU
  python validate_qitalunwen.py --stage external     # 两张外部图像推理
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # OWCSNet/
import network  # noqa: E402

# ------------------------------------------------------------------ paths
OWCSNET = Path(__file__).resolve().parent
DATA_ROOT = OWCSNET.parent / "cement_dataset_v3"
EXT_DIR = DATA_ROOT / "qitalunwen"
OUT_DIR = EXT_DIR / "owcsnet_validation"

TARGET_PX_UM = 0.05          # 与 prepare_dataset.TARGET_PIXEL_SIZE_UM 一致
WINDOW, STRIDE = 512, 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# 外部图像元数据（由 TIFF tag 34118 解析；1000x/5000x 与像素当量比值相互校验一致）
EXT_IMAGES = [
    dict(file="GHR2001.tif",      mag=1000, px_um=1.1165e-07 / 1e-6),
    dict(file="GH-80-2M 01.tif",  mag=5000, px_um=2.2330e-08 / 1e-6),
]

# 待验证的模型：(exp, attn, 说明)
MODELS = [
    ("exp78", "haam", "OWCSNet (HAAM, CE, no_aug)"),
    ("exp50", "haam", "OWCSNet (HAAM, CE, seed A)"),
    ("exp51", "haam", "OWCSNet (HAAM, CE, seed B)"),
    ("exp47", "none", "U-Net+ResNet50 无注意力 (seed A)"),
    ("exp48", "none", "U-Net+ResNet50 无注意力 (seed B)"),
    ("exp43", "se",   "SE@跳跃连接 (对照)"),
]
PRIMARY = "exp78"


def save_png(arr: np.ndarray, path: Path) -> None:
    """cv2.imwrite 在 Windows 中文路径下会静默失败，故用 imencode + tofile。"""
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError(f"imencode failed: {path}")
    buf.tofile(str(path))


# ============================ 以下 3 个函数逐字复制自 prepare_dataset.py（保证同协议）
def crop_info_bar(gray: np.ndarray) -> np.ndarray:
    """裁剪 SEM 底部信息条 (论文 §4.1)."""
    h, w = gray.shape
    search_from = int(h * 0.80)
    row_mean = gray[search_from:].mean(axis=1)
    hits = np.where(row_mean > 200)[0]
    if hits.size == 0:
        return gray
    bar_start = max(0, search_from + int(hits[0]) - 4)
    return gray[:bar_start, :]


def resample_to_target(gray: np.ndarray, pixel_size_um: float, target_px_um: float) -> np.ndarray:
    scale = pixel_size_um / target_px_um
    h, w = gray.shape
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if abs(scale - 1.0) < 1e-3:
        return gray
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(gray, (new_w, new_h), interpolation=interp)


def yuv_equalize(gray: np.ndarray) -> np.ndarray:
    """YUV Y 通道直方图均衡化 (论文 §4.1 step c)."""
    return cv2.equalizeHist(gray)


def otsu_reference(gray: np.ndarray) -> np.ndarray:
    """与 prepare_dataset.compute_mask(method='otsu', invert=True, morph, min_area=50) 等价。

    该方法即论文 2.3 节所述"自适应阈值自动标注"流程，用作无人工真值时的参照。
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 50:
            keep[labels == i] = 255
    return keep


# ============================================================ 模型
def load_model(exp: str, attn: str, device):
    ckpt_path = OWCSNET / "run" / "train" / exp / "weights" / "best_unet_resnet50_os16_num2.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    model = network.modeling.unet_resnet50(
        num_classes=2, output_stride=16, pretrained_backbone=False, attn=attn)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_state"].items()}
    model.load_state_dict(sd, strict=True)          # 严格加载，结构不符即报错
    model.to(device).eval()
    return model, float(ck.get("best_score", float("nan")))


@torch.no_grad()
def infer_prob(model, gray_u8: np.ndarray, device, batch=6) -> np.ndarray:
    """512×512 滑窗推理，返回孔隙类概率图（与原图同尺寸）。"""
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

    tiles, coords = [], []
    for y in ys:
        for x in xs:
            tiles.append(g[y:y + WINDOW, x:x + WINDOW])
            coords.append((y, x))

    for i in range(0, len(tiles), batch):
        chunk = tiles[i:i + batch]
        arr = np.stack(chunk).astype(np.float32) / 255.0           # N,H,W
        arr = np.repeat(arr[:, None], 3, axis=1)                    # N,3,H,W
        arr = (arr - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)
        x_t = torch.from_numpy(arr).to(device)
        prob = torch.softmax(model(x_t), dim=1)[:, 1].cpu().numpy()  # N,H,W
        for j, (y, x) in enumerate(coords[i:i + batch]):
            acc[y:y + WINDOW, x:x + WINDOW] += prob[j]
            cnt[y:y + WINDOW, x:x + WINDOW] += 1.0
    acc /= np.maximum(cnt, 1e-6)
    return acc[:H, :W]


# ============================================================ 指标
def pore_geometry(mask_u8: np.ndarray, px_um: float = TARGET_PX_UM) -> dict:
    """孔隙几何统计（面积、等效直径、形状因子）。mask_u8: 0/255."""
    m = (mask_u8 > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas, eqd, sf = [], [], []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 50:                       # 与标注 min_area 一致
            continue
        areas.append(a)
        eqd.append(2.0 * np.sqrt(a / np.pi) * px_um)
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            p = cv2.arcLength(cnts[0], True)
            sf.append(4 * np.pi * a / (p ** 2) if p > 0 else np.nan)
    areas = np.array(areas, float)
    eqd = np.array(eqd, float)
    sf = np.array(sf, float)
    valid = m.sum() > 0
    return dict(
        n_pores=int(areas.size),
        pore_fraction=float(m.mean()) if valid else 0.0,
        area_um2_mean=float(areas.mean() * px_um ** 2) if areas.size else 0.0,
        area_um2_total=float(areas.sum() * px_um ** 2) if areas.size else 0.0,
        eqd_um_mean=float(np.nanmean(eqd)) if eqd.size else 0.0,
        eqd_um_p10=float(np.nanpercentile(eqd, 10)) if eqd.size else 0.0,
        eqd_um_p50=float(np.nanpercentile(eqd, 50)) if eqd.size else 0.0,
        eqd_um_p90=float(np.nanpercentile(eqd, 90)) if eqd.size else 0.0,
        eqd_um_max=float(np.nanmax(eqd)) if eqd.size else 0.0,
        shape_factor_mean=float(np.nanmean(sf)) if sf.size else 0.0,
        d50_um=float(np.nanpercentile(eqd, 50)) if eqd.size else 0.0,
    )


def agree_with_ref(pred: np.ndarray, ref: np.ndarray) -> dict:
    """孔隙类（正类）与参照 mask 的一致性。"""
    p = pred > 0
    r = ref > 0
    tp = int(np.logical_and(p, r).sum())
    fp = int(np.logical_and(p, ~r).sum())
    fn = int(np.logical_and(~p, r).sum())
    tn = int(np.logical_and(~p, ~r).sum())
    iou = tp / max(tp + fp + fn, 1)
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, iou_pore=iou, dice_pore=dice,
                precision=prec, recall=rec)


# ============================================================ 预处理外部图
def prep_external(img: dict, resample: bool = True):
    p = EXT_DIR / img["file"]
    im = Image.open(str(p))
    gray = np.array(im.convert("L"), dtype=np.uint8)
    h0, w0 = gray.shape
    cropped = crop_info_bar(gray)
    h1, w1 = cropped.shape
    rs = resample_to_target(cropped, img["px_um"], TARGET_PX_UM) if resample else cropped
    eq = yuv_equalize(rs)
    meta = dict(
        file=img["file"], mag=img["mag"], px_um_orig=img["px_um"],
        nm_per_px_orig=img["px_um"] * 1000.0,
        orig_hw=[int(h0), int(w0)],
        crop_hw=[int(h1), int(w1)],
        crop_rows_removed=int(h0 - h1),
        resampled_hw=[int(rs.shape[0]), int(rs.shape[1])],
        scale_to_target=img["px_um"] / TARGET_PX_UM,
        fov_um=[round(rs.shape[1] * TARGET_PX_UM, 2), round(rs.shape[0] * TARGET_PX_UM, 2)],
        resampled=bool(resample),
        below_min_tile=bool(rs.shape[0] < WINDOW or rs.shape[1] < WINDOW),
    )
    return gray, cropped, rs, eq, meta


# ============================================================ stage: external
def stage_external(device, resample=True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "masks").mkdir(exist_ok=True)
    (OUT_DIR / "overlays").mkdir(exist_ok=True)
    (OUT_DIR / "preprocessed").mkdir(exist_ok=True)

    results = {"protocol": dict(target_px_um=TARGET_PX_UM, window=WINDOW, stride=STRIDE,
                                normalization="ImageNet mean/std on 3-ch replicated gray",
                                resample=resample),
               "images": []}

    models = {}
    for exp, attn, desc in MODELS:
        model, best = load_model(exp, attn, device)
        models[exp] = (model, attn, desc, best)
        print(f"[load] {exp:<6} attn={attn:<5} logged_best_mIoU={best:.4f}")

    for img in EXT_IMAGES:
        gray, cropped, rs, eq, meta = prep_external(img, resample=resample)
        stem = Path(img["file"]).stem.replace(" ", "_")
        save_png(eq, OUT_DIR / "preprocessed" / f"{stem}_resampled_eq.png")
        ref = otsu_reference(eq)
        ref_stats = pore_geometry(ref)
        meta["otsu_reference"] = ref_stats
        meta["models"] = {}

        print(f"\n=== {img['file']}  {meta['orig_hw']} -> crop {meta['crop_hw']} "
              f"-> resampled {meta['resampled_hw']} ({meta['px_um_orig']*1000:.1f} nm/px -> 50 nm/px)")

        # --- 尺度敏感性：同一权重、按原生像素当量（不重采样）滑窗 ---
        meta["native_scale"] = {}
        for exp in [PRIMARY]:
            model, attn, desc, best = models[exp]
            p_nat = infer_prob(model, cropped, device)
            m_nat = (p_nat > 0.5).astype(np.uint8) * 255
            ref_nat = otsu_reference(cropped)   # 同一尺度下算参照，保证可逐像素比较
            meta["native_scale"][exp] = dict(
                desc="原生像素当量、不重采样、未均衡化、512 滑窗",
                nm_per_px=meta["nm_per_px_orig"],
                geometry=pore_geometry(m_nat),
                otsu_reference=pore_geometry(ref_nat),
                vs_otsu=agree_with_ref(m_nat, ref_nat),
                mean_prob=float(p_nat.mean()),
            )
            print(f"  [尺度对照] {exp} 原生 {meta['nm_per_px_orig']:.1f}nm/px -> "
                  f"孔隙率={meta['native_scale'][exp]['geometry']['pore_fraction']*100:.2f}%")

        for exp, (model, attn, desc, best) in models.items():
            prob = infer_prob(model, eq, device)
            mask = (prob > 0.5).astype(np.uint8) * 255
            geo = pore_geometry(mask)
            agr = agree_with_ref(mask, ref)
            conf = dict(
                mean_max_prob=float(np.maximum(prob, 1 - prob).mean()),
                frac_conf_ge_095=float((np.maximum(prob, 1 - prob) >= 0.95).mean()),
                frac_uncertain=float(((prob > 0.05) & (prob < 0.95)).mean()),
                prob_min=float(prob.min()), prob_mean=float(prob.mean()),
                prob_max=float(prob.max()),
            )
            meta["models"][exp] = dict(desc=desc, attn=attn, logged_best_mIoU=best,
                                       geometry=geo, vs_otsu=agr, confidence=conf,
                                       mean_prob=float(prob.mean()))
            save_png(mask, OUT_DIR / "masks" / f"{stem}__{exp}_mask.png")
            ov = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
            ov[mask > 0] = (0, 0, 255)
            ov = cv2.addWeighted(cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR), 0.55, ov, 0.45, 0)
            save_png(ov, OUT_DIR / "overlays" / f"{stem}__{exp}_overlay.png")
            print(f"  {exp:<6} porosity={geo['pore_fraction']*100:6.2f}%  "
                  f"n_pores={geo['n_pores']:4d}  d50={geo['d50_um']:6.3f}um  "
                  f"IoU_vs_Otsu={agr['iou_pore']:.3f}  Dice={agr['dice_pore']:.3f}  "
                  f"conf>=0.95={conf['frac_conf_ge_095']*100:5.1f}%")

        # 参照 mask 也存一份
        save_png(ref, OUT_DIR / "masks" / f"{stem}__otsu_ref_mask.png")
        results["images"].append(meta)
        print(f"  Otsu 参照: porosity={ref_stats['pore_fraction']*100:.2f}%  n_pores={ref_stats['n_pores']}")

    tag = "external" if resample else "external_native_scale"
    (OUT_DIR / f"results_{tag}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] -> {OUT_DIR / f'results_{tag}.json'}")
    return results


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["external", "external_native"], default="external")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    stage_external(device, resample=(a.stage == "external"))


if __name__ == "__main__":
    main()
