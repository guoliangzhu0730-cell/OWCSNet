"""
基于"原图"文件夹准备水泥微观结构分割数据集 (v3 - 加入放大倍数归一化)
================================================================
对齐论文: Yang et al. 2026, CemSNet, §4.1 (数据准备) + §5.2 (4:1 半监督划分)

输入: D:/.../原图/{25℃-7d, 50℃-7d, 80℃-7d}/*.tif
输出: D:/.../cement_dataset_v3/
       ├── JPEGImages/
       │   ├── normal/        v0_orig.png + .json        (有标注)
       │   └── unlabeled/     v1_geo..v4_rotcomp.png     (无标注)
       ├── SegmentationClass/     单通道 mask PNG (0=bg, 1=pore)
       ├── SegmentationClassVis/  原图+mask 红色叠加可视化
       ├── ImageSets/Segmentation/
       │   ├── train.txt          normal 图像名列表
       │   └── unlabeled.txt      unlabeled 图像名列表
       └── manifest.json          每张原图的放大倍数/像素尺寸/切片信息

流程 (论文 §4.1 + 放大倍数归一化):
  0. 放大倍数归一化 (NEW in v3, 用户数据集放大倍数 76×–8452× 跨度极大)
     a) 从 TIFF tag 34118 解析每张图的 pixel_size 与 magnification (预先提取到 manifest)
     b) 重采样到统一物理像素尺寸 TARGET_PIXEL_SIZE_UM = 0.05 μm/px (= 论文 2000× 规格)
     c) 跳过重采样后任一维度 < 512 的图 (过高倍率, 切片不足)
     d) 跳过重采样后任一维度 > MAX_RESAMPLED_DIM 的图 (过低倍率, 切片过多/内存压力)
     e) 每张图最多保留 MAX_TILES_PER_IMAGE 个 512×512 切片 (随机无放回, 防止低倍率图主导)
  1. 预处理
     a) 裁剪 SEM 底部信息条 (高亮度窄带, 在重采样前进行)
     b) 重采样到目标像素尺寸 (INTER_AREA 下采样 / INTER_CUBIC 上采样)
     c) YUV Y 通道直方图均衡化
     d) 切 512×512 子图 (无重叠, 丢弃边缘不足 512 的部分)
  2. 增强 x5 (论文 §4.1 step 2)
     v0_orig / v1_geo / v2_comp / v3_cutmix / v4_rotcomp
  3. 自适应阈值标注 (论文 §4.1 step 3, 仅对 v0_orig)
     Otsu 阈值 + invert (孔隙暗) + 形态学开运算 + 最小连通域过滤
     输出 labelme JSON + 单通道 PNG mask + 可视化叠加图
  4. 4:1 划分 (论文 §5.2)
     v0_orig -> normal (有标注), v1-v4 -> unlabeled (无标注)

文件名约定 (v3 加入 m{mag} 标识原始放大倍数, 便于下游物理分析):
  {FORMULATION}_{TEMP}_{origstem}_m{mag}_q{idx}_v{0-4}_{suffix}.png
  例: FA30_25C_FA-1_m2000_q0_v0_orig.png
      ESP30_80C_ESP307D80-20000000_m2000_q2_v3_cutmix.png

配方识别 (基于原图文件名):
  25℃ 组命名省略 "30": ESP-* -> ESP30, FA-* -> FA30, FAESP15-* -> FA15ESP15
  50/80℃ 组命名完整: ESP30-*, FA30-*, FA15ESP15-*

跳过:
  - ~$*.docx Word 临时文件
  - manifest 中无放大倍数信息的图
  - 重采样后尺寸 < 512 或 > MAX_RESAMPLED_DIM 的图
"""
from __future__ import annotations
import argparse
import base64
import json
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ================================================================ config
SRC_ROOT = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\raw_images")
DST_ROOT = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
MANIFEST_PATH = Path(r"D:\Claude code project\zhishiku\magnification_manifest.json")

JPEG_NORMAL = DST_ROOT / "JPEGImages" / "normal"
JPEG_UNLABELED = DST_ROOT / "JPEGImages" / "unlabeled"
SEG_CLASS = DST_ROOT / "SegmentationClass"
SEG_VIS = DST_ROOT / "SegmentationClassVis"
IMG_SETS = DST_ROOT / "ImageSets" / "Segmentation"

TILE = 512
SEED = 20260729
LABEL_NAME = "pore"
CLASS_ID = {"pore": 1}
LABELME_VERSION = "5.4.1"

# 放大倍数归一化 (NEW in v3)
TARGET_PIXEL_SIZE_UM = 0.05    # 目标物理像素尺寸 (μm/px), 论文 2000× 规格
MIN_RESAMPLED_DIM = 512        # 重采样后任一维度 < 此值则跳过 (过高倍率, 切片不足)
MAX_RESAMPLED_DIM = 16384      # 重采样后任一维度 > 此值则跳过 (过低倍率, 切片过多/内存压力)
MAX_TILES_PER_IMAGE = 16       # 每张原图最多保留多少 512×512 切片 (随机无放回)

# 标注参数 (对齐 threshold_annotator.py 默认值)
ANNOT_METHOD = "otsu"      # otsu / global / adaptive
ANNOT_INVERT = True        # 孔隙暗色 -> 勾选 invert
ANNOT_THRESH = 120         # global 方法时使用
ANNOT_BLOCK = 21           # adaptive 方法 block size (奇数)
ANNOT_C = 5                # adaptive 方法 C
ANNOT_MORPH_OPEN = True    # 3x3 开运算去零碎点
ANNOT_MIN_AREA = 50        # 最小连通域像素数


# ================================================================ 名称解析
def detect_formulation(stem: str) -> str | None:
    """原图文件名 stem -> {FA30, FA15ESP15, ESP30}."""
    s = stem.upper()
    # 顺序敏感: FA15ESP15 必须先于 FA, ESP30 先于 ESP
    if "FA15ESP15" in s or "FAESP15" in s or "FA15ESP157D80" in s:
        return "FA15ESP15"
    if "ESP30" in s or s.startswith("ESP-") or s.startswith("ESP_"):
        return "ESP30"
    if "FA30" in s or s.startswith("FA-") or s.startswith("FA_"):
        return "FA30"
    return None


def detect_temp(folder_name: str) -> str | None:
    """文件夹名 -> {25C, 50C, 80C}."""
    f = folder_name.upper()
    if "25" in f:
        return "25C"
    if "50" in f:
        return "50C"
    if "80" in f:
        return "80C"
    return None


def is_skip(stem: str, ext: str) -> tuple[bool, str]:
    """是否跳过该文件, 返回 (是否跳过, 原因)."""
    if ext.lower() in (".docx",) or stem.startswith("~$"):
        return True, "Word 临时文件"
    return False, ""


# ================================================================ 放大倍数 manifest
def load_magnification_manifest() -> dict:
    """加载放大倍数清单. 返回 {filename_stem: {pixel_size_um, magnification, ...}}.

    清单预先从原图 TIFF tag 34118 解析得到 (见 magnification_manifest.json).
    """
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"放大倍数清单不存在: {MANIFEST_PATH}\n"
            "请先运行解析脚本生成清单 (从 TIFF tag 34118 提取 pixel_size 与 magnification)"
        )
    with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
        records = json.load(f)
    return {r['stem']: r for r in records}


# ================================================================ 预处理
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


def yuv_equalize(gray: np.ndarray) -> np.ndarray:
    """YUV Y 通道直方图均衡化 (论文 §4.1 step c)."""
    return cv2.equalizeHist(gray)


def resample_to_target(gray: np.ndarray, pixel_size_um: float,
                       target_px_um: float) -> np.ndarray:
    """重采样到目标物理像素尺寸.

    scale = pixel_size_um / target_px_um:
      > 1 -> 当前像素比目标大 (低倍率图) -> 需要上采样 (更多像素) -> INTER_CUBIC
      < 1 -> 当前像素比目标小 (高倍率图) -> 需要下采样 (更少像素) -> INTER_AREA
      = 1 -> 无需重采样
    """
    scale = pixel_size_um / target_px_um
    h, w = gray.shape
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if abs(scale - 1.0) < 1e-3:
        return gray
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(gray, (new_w, new_h), interpolation=interp)


def tile_512(gray: np.ndarray, tile: int = TILE) -> list[tuple[int, np.ndarray]]:
    """切 512×512 子图 (无重叠, 丢弃边缘不足 512 的部分). 返回 [(q_idx, tile_array), ...]."""
    h, w = gray.shape
    nx = w // tile
    ny = h // tile
    tiles: list[tuple[int, np.ndarray]] = []
    q = 0
    for iy in range(ny):
        for ix in range(nx):
            sub = gray[iy*tile:(iy+1)*tile, ix*tile:(ix+1)*tile]
            tiles.append((q, sub))
            q += 1
    return tiles


def preprocess_one(img_path: Path, pixel_size_um: float) -> list[tuple[int, np.ndarray]]:
    """读单张原图 -> (条件裁信息条) -> 重采样到 TARGET_PIXEL_SIZE_UM -> YUV 均衡化 -> 切 512×512.
    返回 [(q_idx, tile), ...]; 若重采样后尺寸越界返回 [].

    对"紧凑"图像 (理论重采样后最小维度 < 1.3×MIN_RESAMPLED_DIM) 跳过 crop_info_bar,
    避免高倍率小 FOV 图像因裁剪后低于 512 阈值而被丢弃.
    """
    raw = np.fromfile(str(img_path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        bgr = cv2.cvtColor(np.array(Image.open(img_path).convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 计算理论重采样尺寸 (未裁剪)
    scale = pixel_size_um / TARGET_PIXEL_SIZE_UM
    h0, w0 = gray.shape
    new_w = max(1, int(round(w0 * scale)))
    new_h = max(1, int(round(h0 * scale)))

    # 越界检查 (基于理论尺寸)
    if min(new_h, new_w) < MIN_RESAMPLED_DIM or max(new_h, new_w) > MAX_RESAMPLED_DIM:
        return []

    # 仅当有足够余量时才裁信息条 (避免高倍率小图被裁后低于 512)
    CROP_MARGIN = 1.3
    if min(new_h, new_w) >= int(MIN_RESAMPLED_DIM * CROP_MARGIN):
        gray = crop_info_bar(gray)
        # 裁剪后重新计算尺寸
        h0, w0 = gray.shape
        new_h = max(1, int(round(h0 * scale)))
        new_w = max(1, int(round(w0 * scale)))
        if min(new_h, new_w) < MIN_RESAMPLED_DIM:
            return []

    resampled = resample_to_target(gray, pixel_size_um, TARGET_PIXEL_SIZE_UM)
    h, w = resampled.shape
    if min(h, w) < MIN_RESAMPLED_DIM:
        return []
    equalized = yuv_equalize(resampled)
    return tile_512(equalized)


# ================================================================ 增强
def aug_geometric(img: np.ndarray) -> np.ndarray:
    """简单几何: 翻转/旋转."""
    op = random.choice(["hflip", "vflip", "rot90", "rot180", "rot270"])
    if op == "hflip":
        return np.fliplr(img).copy()
    if op == "vflip":
        return np.flipud(img).copy()
    if op == "rot90":
        return np.rot90(img, 1).copy()
    if op == "rot180":
        return np.rot90(img, 2).copy()
    return np.rot90(img, 3).copy()


def aug_composite(img: np.ndarray) -> np.ndarray:
    """复合像素: 亮度/对比度 + 噪声 + 模糊."""
    out = img.astype(np.float32)
    out = out * random.uniform(0.75, 1.25) + random.uniform(-25.0, 25.0)
    if random.random() < 0.5:
        out += np.random.normal(0, random.uniform(3.0, 10.0), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if random.random() < 0.4:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def aug_cutmix(img: np.ndarray, partner: np.ndarray) -> np.ndarray:
    """CutMix: 从 partner 粘贴随机矩形."""
    h, w = img.shape
    ratio = random.uniform(0.15, 0.40)
    cw = int(w * np.sqrt(ratio))
    ch = int(h * np.sqrt(ratio))
    x = random.randint(0, w - cw)
    y = random.randint(0, h - ch)
    px = random.randint(0, w - cw)
    py = random.randint(0, h - ch)
    out = img.copy()
    out[y:y + ch, x:x + cw] = partner[py:py + ch, px:px + cw]
    return out


def aug_rot_composite(img: np.ndarray) -> np.ndarray:
    """旋转 + 复合像素."""
    return aug_composite(aug_geometric(img))


# ================================================================ 标注
def compute_mask(gray: np.ndarray, method: str, invert: bool,
                 thresh: int, block: int, c: int,
                 morph_open: bool, min_area: int) -> np.ndarray:
    """自适应阈值 -> 二值 mask (孔隙=255)."""
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "global":
        _, mask = cv2.threshold(gray, thresh, 255, thresh_type)
    elif method == "otsu":
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, thresh_type | cv2.THRESH_OTSU)
    elif method == "adaptive":
        if block % 2 == 0:
            block += 1
        block = max(3, block)
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     thresh_type, block, c)
    else:
        raise ValueError(method)

    if morph_open:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    if min_area > 0:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                keep[labels == i] = 255
        mask = keep
    return mask


def mask_to_polygons(mask: np.ndarray, min_area: int = 50,
                     epsilon: float = 1.5) -> list[list[list[float]]]:
    """mask -> labelme polygon 点列表."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
    polys: list[list[list[float]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue
        polys.append([[float(p[0][0]), float(p[0][1])] for p in approx])
    return polys


def encode_image_data(img_path: Path) -> str:
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def save_labelme_json(img_path: Path, polygons: list, img_h: int, img_w: int) -> Path:
    """写 labelme 5.x JSON."""
    data = {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": [
            {"label": LABEL_NAME, "points": pts, "group_id": None,
             "description": "", "shape_type": "polygon",
             "flags": {}, "mask": None}
            for pts in polygons
        ],
        "imagePath": img_path.name,
        "imageData": encode_image_data(img_path),
        "imageHeight": img_h,
        "imageWidth": img_w,
    }
    json_path = img_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return json_path


def save_mask_png(mask: np.ndarray, out_path: Path) -> None:
    """单通道 PNG, pixel value = class id (0=bg, 1=pore)."""
    cls = np.zeros_like(mask)
    cls[mask > 0] = CLASS_ID[LABEL_NAME]
    cv2.imencode(".png", cls)[1].tofile(str(out_path))


def save_vis_png(gray: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    """可视化: 原图 + 红色半透明 mask 叠加."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = bgr.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = cv2.addWeighted(bgr, 0.55, overlay, 0.45, 0)
    cv2.imencode(".png", vis)[1].tofile(str(out_path))


# ================================================================ PIL 编码 (中文路径安全)
def save_pil_png(arr: np.ndarray, out_path: Path) -> None:
    Image.fromarray(arr).save(str(out_path))


# ================================================================ 主流程
def process_all(method: str, dry_run: bool = False) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    rng = random.Random(SEED)

    # 创建输出目录
    for d in [JPEG_NORMAL, JPEG_UNLABELED, SEG_CLASS, SEG_VIS, IMG_SETS]:
        d.mkdir(parents=True, exist_ok=True)

    # 加载放大倍数清单
    manifest = load_magnification_manifest()
    print(f"[info] 加载放大倍数清单: {len(manifest)} 张图 (来源: {MANIFEST_PATH.name})")

    # 收集所有原图
    all_files: list[tuple[Path, str, str, dict]] = []  # (path, formulation, temp, manifest_entry)
    skipped: list[tuple[str, str]] = []
    for temp_dir in sorted(SRC_ROOT.iterdir()):
        if not temp_dir.is_dir():
            continue
        temp = detect_temp(temp_dir.name)
        if temp is None:
            continue
        for fp in sorted(temp_dir.iterdir()):
            if not fp.is_file():
                continue
            skip, reason = is_skip(fp.stem, fp.suffix)
            if skip:
                skipped.append((fp.name, reason))
                continue
            form = detect_formulation(fp.stem)
            if form is None:
                skipped.append((fp.name, "无法识别配方"))
                continue
            entry = manifest.get(fp.stem)
            if entry is None:
                skipped.append((fp.name, "manifest 中无放大倍数信息"))
                continue
            all_files.append((fp, form, temp, entry))

    print(f"[info] 原图: {len(all_files)} 张, 跳过 {len(skipped)} 张")
    for name, reason in skipped:
        print(f"  [skip] {name}: {reason}")

    if dry_run:
        print("\n[dry-run] 配方×温度×放大倍数 分布:")
        from collections import Counter
        dist = Counter((f, t, round(e['magnification'])) for _, f, t, e in all_files)
        for (f, t, m), n in sorted(dist.items()):
            print(f"  {f} @ {t} @ {m}x: {n} 张")
        # 预估切片数
        print("\n[dry-run] 预估切片数 (重采样到 0.05 μm/px, max 16/图):")
        total_est = 0
        for fp, f, t, e in all_files:
            mag = round(e['magnification'])
            px_um = e['pixel_size_um']
            w_r = int(round(e['width'] * px_um / TARGET_PIXEL_SIZE_UM))
            h_r = int(round(e['height'] * px_um / TARGET_PIXEL_SIZE_UM))
            if min(w_r, h_r) < MIN_RESAMPLED_DIM or max(w_r, h_r) > MAX_RESAMPLED_DIM:
                n_tiles = 0
                status = "SKIP (尺寸越界)"
            else:
                n_total = (w_r // TILE) * (h_r // TILE)
                n_tiles = min(n_total, MAX_TILES_PER_IMAGE)
                status = f"{n_tiles}/{n_total} tiles (resampled {w_r}x{h_r})"
            total_est += n_tiles
            print(f"  {f}@{t} {fp.name} m{mag}: {status}")
        print(f"\n[dry-run] 预估 normal tiles 总数: {total_est} (×5 = 总数据量)")
        return

    # 预处理 + 收集所有 tile (供 CutMix partner 采样)
    print("\n[stage 1] 预处理: 裁信息条 -> 重采样到 0.05 μm/px -> YUV 均衡化 -> 切 512×512")
    all_tiles: list[np.ndarray] = []
    tile_meta: list[tuple[str, np.ndarray, str, str, int]] = []
    # (out_stem, tile_array, formulation, temp, mag)
    per_image_log: list[dict] = []

    for idx, (fp, form, temp, entry) in enumerate(all_files, 1):
        mag = round(entry['magnification'])
        px_um = entry['pixel_size_um']
        tiles = preprocess_one(fp, px_um)

        # 计算重采样后尺寸 (用于日志)
        w_r = int(round(entry['width'] * px_um / TARGET_PIXEL_SIZE_UM))
        h_r = int(round(entry['height'] * px_um / TARGET_PIXEL_SIZE_UM))

        if not tiles:
            per_image_log.append({
                'filename': fp.name, 'formulation': form, 'temp': temp,
                'magnification': mag, 'pixel_size_um': px_um,
                'orig_size': f"{entry['width']}x{entry['height']}",
                'resampled_size': f"{w_r}x{h_r} (skipped, out of bounds)",
                'n_tiles_kept': 0, 'n_tiles_total': 0,
            })
            if idx <= 3 or idx % 20 == 0 or idx == len(all_files):
                print(f"  [{idx}/{len(all_files)}] {form}@{temp} {fp.name} m{mag} -> SKIPPED (resampled {w_r}x{h_r} 越界)")
            continue

        # 子采样到 MAX_TILES_PER_IMAGE
        n_total = len(tiles)
        if n_total > MAX_TILES_PER_IMAGE:
            tiles = rng.sample(tiles, MAX_TILES_PER_IMAGE)
        n_kept = len(tiles)

        for q_idx, tile in tiles:
            out_stem = f"{form}_{temp}_{fp.stem}_m{mag}_q{q_idx}"
            tile_meta.append((out_stem, tile, form, temp, mag))
            all_tiles.append(tile)

        per_image_log.append({
            'filename': fp.name, 'formulation': form, 'temp': temp,
            'magnification': mag, 'pixel_size_um': px_um,
            'orig_size': f"{entry['width']}x{entry['height']}",
            'resampled_size': f"{w_r}x{h_r}",
            'n_tiles_kept': n_kept, 'n_tiles_total': n_total,
        })

        if idx <= 3 or idx % 20 == 0 or idx == len(all_files):
            print(f"  [{idx}/{len(all_files)}] {form}@{temp} {fp.name} m{mag} -> {n_kept}/{n_total} tiles (resampled {w_r}x{h_r})")

    print(f"[info] tiles 总数: {len(tile_meta)} (来自 {len(per_image_log)} 张图)")

    # 增强 + 标注 + 划分
    print("\n[stage 2] 增强 x5 + 标注 v0_orig + 4:1 划分")
    n_normal = n_unlabeled = 0
    train_list: list[str] = []
    unlabeled_list: list[str] = []

    for i, (out_stem, tile, form, temp, mag) in enumerate(tile_meta, 1):
        # v0_orig -> normal (有标注)
        v0_name = f"{out_stem}_v0_orig"
        v0_path = JPEG_NORMAL / f"{v0_name}.png"
        save_pil_png(tile, v0_path)

        mask = compute_mask(tile, method, ANNOT_INVERT, ANNOT_THRESH,
                            ANNOT_BLOCK, ANNOT_C, ANNOT_MORPH_OPEN, ANNOT_MIN_AREA)
        polys = mask_to_polygons(mask, min_area=ANNOT_MIN_AREA)
        save_labelme_json(v0_path, polys, tile.shape[0], tile.shape[1])
        save_mask_png(mask, SEG_CLASS / f"{v0_name}.png")
        save_vis_png(tile, mask, SEG_VIS / f"{v0_name}.png")
        n_normal += 1
        train_list.append(v0_name)

        # v1_geo -> unlabeled
        v1 = aug_geometric(tile)
        v1_name = f"{out_stem}_v1_geo"
        save_pil_png(v1, JPEG_UNLABELED / f"{v1_name}.png")
        unlabeled_list.append(v1_name)
        n_unlabeled += 1

        # v2_comp -> unlabeled
        v2 = aug_composite(tile)
        v2_name = f"{out_stem}_v2_comp"
        save_pil_png(v2, JPEG_UNLABELED / f"{v2_name}.png")
        unlabeled_list.append(v2_name)
        n_unlabeled += 1

        # v3_cutmix -> unlabeled (partner 随机其它 tile)
        partner = random.choice(all_tiles)
        while partner is tile:
            partner = random.choice(all_tiles)
        v3 = aug_cutmix(tile, partner)
        v3_name = f"{out_stem}_v3_cutmix"
        save_pil_png(v3, JPEG_UNLABELED / f"{v3_name}.png")
        unlabeled_list.append(v3_name)
        n_unlabeled += 1

        # v4_rotcomp -> unlabeled
        v4 = aug_rot_composite(tile)
        v4_name = f"{out_stem}_v4_rotcomp"
        save_pil_png(v4, JPEG_UNLABELED / f"{v4_name}.png")
        unlabeled_list.append(v4_name)
        n_unlabeled += 1

        if i <= 3 or i % 50 == 0 or i == len(tile_meta):
            pore_ratio = (mask > 0).mean()
            print(f"  [{i}/{len(tile_meta)}] {v0_name}  polys={len(polys)}  pore={pore_ratio:.2%}")

    # 写 ImageSets + manifest
    (IMG_SETS / "train.txt").write_text("\n".join(train_list) + "\n", encoding="utf-8")
    (IMG_SETS / "unlabeled.txt").write_text("\n".join(unlabeled_list) + "\n", encoding="utf-8")
    with open(DST_ROOT / "manifest.json", 'w', encoding='utf-8') as f:
        json.dump({
            'target_pixel_size_um': TARGET_PIXEL_SIZE_UM,
            'tile_size': TILE,
            'max_tiles_per_image': MAX_TILES_PER_IMAGE,
            'min_resampled_dim': MIN_RESAMPLED_DIM,
            'max_resampled_dim': MAX_RESAMPLED_DIM,
            'images': per_image_log,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[done] normal (有标注): {n_normal}    unlabeled: {n_unlabeled}")
    print(f"       比例 normal:unlabeled = 1:{n_unlabeled // max(n_normal, 1)} "
          f"(论文 §5.2 目标 1:4)")
    print(f"       输出根目录: {DST_ROOT}")
    print(f"       ImageSets: train.txt ({len(train_list)}), "
          f"unlabeled.txt ({len(unlabeled_list)})")
    print(f"       manifest.json: {len(per_image_log)} 图像记录")


# ================================================================ entry
def main():
    ap = argparse.ArgumentParser(description="准备水泥微观结构分割数据集 (论文 §4.1+§5.2)")
    ap.add_argument("--method", default=ANNOT_METHOD,
                    choices=["otsu", "global", "adaptive"],
                    help=f"自适应阈值方法 (默认 {ANNOT_METHOD})")
    ap.add_argument("--dry-run", action="store_true",
                    help="仅扫描原图+识别配方, 不处理")
    args = ap.parse_args()
    process_all(method=args.method, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
