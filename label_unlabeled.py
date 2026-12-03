"""
为 2604 张 v1-v4 增强图像生成 mask (论文 §5.3 c) 实验: 全部 3255 张图监督训练).
====================================================================
策略: 通过复现 prepare_dataset.py 的随机数序列 (SEED=20260729),
     从 v0 mask 派生 v1-v4 mask:
       - v1_geo:     对 v0_mask 应用相同的几何变换 (hflip/vflip/rot90/rot180/rot270)
       - v2_comp:    像素级增强 (亮度/对比度/噪声/模糊) 不改变空间结构, mask = v0_mask
       - v3_cutmix:  对 v0_mask 应用相同的 cutmix 矩形, 从 partner 的 v0_mask 粘贴
       - v4_rotcomp: v0_mask 应用几何变换 (composite 部分不影响 mask)

输出:
  cement_dataset_v3/SegmentationClass/{stem}_v{1-4}_{type}.png  (2604 张)
  cement_dataset_v3/ImageSets/Segmentation/train_all.txt        (3255 行)

Sanity check:
  对比重建的 v1-v4 图像和磁盘上的 v1-v4 图像, 必须完全一致 (验证随机序列正确).
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# 复用 prepare_dataset.py 的常量和函数
sys.path.insert(0, str(Path(__file__).parent))
from prepare_dataset import (
    SRC_ROOT, MANIFEST_PATH,
    JPEG_NORMAL, JPEG_UNLABELED, SEG_CLASS, IMG_SETS,
    SEED, MAX_TILES_PER_IMAGE,
    load_magnification_manifest, detect_formulation, detect_temp, is_skip,
    preprocess_one,
)


# ================================================================ 增强函数 (捕获参数)
def aug_geometric_capture(img):
    """和 aug_geometric 消耗同样的随机状态, 返回 (out_img, op_name)."""
    op = random.choice(["hflip", "vflip", "rot90", "rot180", "rot270"])
    if op == "hflip":
        return np.fliplr(img).copy(), op
    if op == "vflip":
        return np.flipud(img).copy(), op
    if op == "rot90":
        return np.rot90(img, 1).copy(), op
    if op == "rot180":
        return np.rot90(img, 2).copy(), op
    return np.rot90(img, 3).copy(), op


def apply_geometric_to_mask(mask, op):
    """对 mask 应用相同的几何变换 (mask 是 0/1 单通道)."""
    if op == "hflip":
        return np.fliplr(mask).copy()
    if op == "vflip":
        return np.flipud(mask).copy()
    if op == "rot90":
        return np.rot90(mask, 1).copy()
    if op == "rot180":
        return np.rot90(mask, 2).copy()
    return np.rot90(mask, 3).copy()


def aug_composite_consume(img):
    """消耗和 aug_composite 一样的随机状态, 返回 out_img (mask 不变)."""
    out = img.astype(np.float32)
    out = out * random.uniform(0.75, 1.25) + random.uniform(-25.0, 25.0)
    if random.random() < 0.5:
        out += np.random.normal(0, random.uniform(3.0, 10.0), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if random.random() < 0.4:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def aug_cutmix_capture(img, partner):
    """消耗和 aug_cutmix 一样的随机状态, 返回 (out_img, (x, y, cw, ch, px, py))."""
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
    return out, (x, y, cw, ch, px, py)


def aug_rot_composite_capture(img):
    """消耗和 aug_rot_composite 一样的随机状态, 返回 (out_img, geo_op).

    rot_composite = composite(geometric(img)), mask 只受 geometric 影响.
    """
    img_geo, geo_op = aug_geometric_capture(img)
    out = aug_composite_consume(img_geo)
    return out, geo_op


# ================================================================ mask I/O
def save_mask_png(mask_01, out_path):
    """单通道 PNG, pixel value = class id (0=bg, 1=pore), mode=L."""
    arr = (mask_01 > 0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(str(out_path))


def load_mask(path):
    """加载单通道 mask, 返回 0/1 uint8."""
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def load_gray(path):
    """加载灰度图, 返回 uint8."""
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


# ================================================================ 主流程
def main():
    # === 1) 复现 stage 1 预处理 (使用相同 SEED, 重建 tile_meta + all_tiles) ===
    random.seed(SEED)
    np.random.seed(SEED)
    rng = random.Random(SEED)

    manifest = load_magnification_manifest()
    all_files = []
    for temp_dir in sorted(SRC_ROOT.iterdir()):
        if not temp_dir.is_dir():
            continue
        temp = detect_temp(temp_dir.name)
        if temp is None:
            continue
        for fp in sorted(temp_dir.iterdir()):
            if not fp.is_file():
                continue
            skip, _ = is_skip(fp.stem, fp.suffix)
            if skip:
                continue
            form = detect_formulation(fp.stem)
            if form is None:
                continue
            entry = manifest.get(fp.stem)
            if entry is None:
                continue
            all_files.append((fp, form, temp, entry))

    print(f"[stage 1] 重建 tile_meta (SEED={SEED}, 原图 {len(all_files)} 张)")
    all_tiles = []
    tile_meta = []
    for fp, form, temp, entry in all_files:
        mag = round(entry['magnification'])
        px_um = entry['pixel_size_um']
        tiles = preprocess_one(fp, px_um)
        if not tiles:
            continue
        if len(tiles) > MAX_TILES_PER_IMAGE:
            tiles = rng.sample(tiles, MAX_TILES_PER_IMAGE)
        for q_idx, tile in tiles:
            out_stem = f"{form}_{temp}_{fp.stem}_m{mag}_q{q_idx}"
            tile_meta.append((out_stem, tile))
            all_tiles.append(tile)

    print(f"[info] tile_meta: {len(tile_meta)} (期望 651)")
    if len(tile_meta) != 651:
        print(f"[ERROR] tile_meta 数量异常: {len(tile_meta)} != 651, 中止")
        return

    # === 2) 复现 stage 2 增强, 派生 v1-v4 mask + sanity check ===
    print(f"\n[stage 2] 派生 v1-v4 mask + sanity check")
    n_labeled = 0
    n_mismatch = 0
    n_v0_missing = 0
    train_all_list = []

    for i, (out_stem, tile) in enumerate(tile_meta, 1):
        v0_name = f"{out_stem}_v0_orig"
        v0_mask_path = SEG_CLASS / f"{v0_name}.png"
        if not v0_mask_path.exists():
            n_v0_missing += 1
            if n_v0_missing <= 3:
                print(f"  [warn] v0 mask 不存在: {v0_mask_path}")
            continue
        v0_mask = load_mask(v0_mask_path)

        train_all_list.append(v0_name)

        # --- v1_geo: 捕获几何 op ---
        v1, op1 = aug_geometric_capture(tile)
        v1_name = f"{out_stem}_v1_geo"
        v1_mask = apply_geometric_to_mask(v0_mask, op1)
        save_mask_png(v1_mask, SEG_CLASS / f"{v1_name}.png")
        train_all_list.append(v1_name)
        n_labeled += 1

        # sanity: 对比重建的 v1 和磁盘上的 v1
        v1_disk = load_gray(JPEG_UNLABELED / f"{v1_name}.png")
        if not np.array_equal(v1, v1_disk):
            n_mismatch += 1
            if n_mismatch <= 3:
                print(f"  [mismatch] v1 {v1_name}")

        # --- v2_comp: 消耗随机状态, mask = v0_mask ---
        v2 = aug_composite_consume(tile)
        v2_name = f"{out_stem}_v2_comp"
        save_mask_png(v0_mask, SEG_CLASS / f"{v2_name}.png")
        train_all_list.append(v2_name)
        n_labeled += 1

        v2_disk = load_gray(JPEG_UNLABELED / f"{v2_name}.png")
        if not np.array_equal(v2, v2_disk):
            n_mismatch += 1
            if n_mismatch <= 3:
                print(f"  [mismatch] v2 {v2_name}")

        # --- v3_cutmix: 捕获 partner + 矩形 ---
        partner = random.choice(all_tiles)
        while partner is tile:
            partner = random.choice(all_tiles)
        # 找 partner 的索引 (用 is 而不是 ==, numpy array == 不返回 bool)
        partner_idx = None
        for j, t in enumerate(all_tiles):
            if t is partner:
                partner_idx = j
                break
        if partner_idx is None:
            print(f"  [ERROR] partner not found in all_tiles (should not happen)")
            continue
        partner_stem = tile_meta[partner_idx][0]
        partner_v0_mask_path = SEG_CLASS / f"{partner_stem}_v0_orig.png"
        if not partner_v0_mask_path.exists():
            print(f"  [warn] partner v0 mask 不存在: {partner_v0_mask_path}")
            # 仍然需要消耗 cutmix 的随机状态
            v3, _ = aug_cutmix_capture(tile, partner)
            v3_name = f"{out_stem}_v3_cutmix"
            save_mask_png(v0_mask, SEG_CLASS / f"{v3_name}.png")  # fallback: 用 v0 mask
            train_all_list.append(v3_name)
            n_labeled += 1
            continue

        partner_v0_mask = load_mask(partner_v0_mask_path)
        v3, (x, y, cw, ch, px, py) = aug_cutmix_capture(tile, partner)
        v3_name = f"{out_stem}_v3_cutmix"
        v3_mask = v0_mask.copy()
        v3_mask[y:y + ch, x:x + cw] = partner_v0_mask[py:py + ch, px:px + cw]
        save_mask_png(v3_mask, SEG_CLASS / f"{v3_name}.png")
        train_all_list.append(v3_name)
        n_labeled += 1

        v3_disk = load_gray(JPEG_UNLABELED / f"{v3_name}.png")
        if not np.array_equal(v3, v3_disk):
            n_mismatch += 1
            if n_mismatch <= 3:
                print(f"  [mismatch] v3 {v3_name}")

        # --- v4_rotcomp: 捕获几何 op (composite 不影响 mask) ---
        v4, op4 = aug_rot_composite_capture(tile)
        v4_name = f"{out_stem}_v4_rotcomp"
        v4_mask = apply_geometric_to_mask(v0_mask, op4)
        save_mask_png(v4_mask, SEG_CLASS / f"{v4_name}.png")
        train_all_list.append(v4_name)
        n_labeled += 1

        v4_disk = load_gray(JPEG_UNLABELED / f"{v4_name}.png")
        if not np.array_equal(v4, v4_disk):
            n_mismatch += 1
            if n_mismatch <= 3:
                print(f"  [mismatch] v4 {v4_name}")

        if i <= 3 or i % 100 == 0 or i == len(tile_meta):
            print(f"  [{i}/{len(tile_meta)}] {v0_name}  op1={op1}  op4={op4}")

    # === 3) 写 train_all.txt ===
    train_all_path = IMG_SETS / "train_all.txt"
    train_all_path.write_text("\n".join(train_all_list) + "\n", encoding="utf-8")

    print(f"\n[done] labeled {n_labeled} v1-v4 masks (期望 2604)")
    print(f"       v0 missing: {n_v0_missing}")
    print(f"       train_all.txt: {len(train_all_list)} 行 (期望 3255)")
    print(f"       sanity check mismatches: {n_mismatch} (期望 0)")
    print(f"       输出: {SEG_CLASS}")
    print(f"       split: {train_all_path}")

    if n_mismatch == 0 and n_labeled == 2604 and len(train_all_list) == 3255:
        print("\n[OK] 全部通过, 可以用于论文 c) 实验")
    else:
        print("\n[WARN] 有异常, 请检查上述日志")


if __name__ == "__main__":
    main()
