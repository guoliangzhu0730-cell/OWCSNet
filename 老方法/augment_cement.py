"""
Cement microstructure dataset augmentation.

Reproduces the pipeline from Yang et al. 2026 (CemSNet, §4.1):
  1. Detect + crop SEM info bar at bottom
  2. Resize to 1024x1024
  3. Split into 4 non-overlapping 512x512 sub-images
  4. Grayscale normalization via YUV Y-channel histogram equalization
  5. Augment x5 (original + geometric + composite pixel + CutMix + rotation-composite)

Input:  D:/MachineLearning/Deeplearning/水泥图像分割数据集/cement_dataset/images/*.tif
Output: D:/MachineLearning/Deeplearning/水泥图像分割数据集/augmented_dataset/
          |- preprocessed/    (54 x 4 = 216 subimages, 512x512, equalized)
          |- augmented/       (216 x 5 = 1080 augmented images)
"""
from __future__ import annotations
import os
import glob
import random
import numpy as np
from PIL import Image, ImageFilter
import cv2

# ---------------------------------------------------------------- config
SRC_DIR = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\images"
OUT_ROOT = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\augmented_dataset"
PREP_DIR = os.path.join(OUT_ROOT, "preprocessed")
AUG_DIR = os.path.join(OUT_ROOT, "augmented")
TILE = 512
FULL = 1024
SEED = 20260729

random.seed(SEED)
np.random.seed(SEED)

os.makedirs(PREP_DIR, exist_ok=True)
os.makedirs(AUG_DIR, exist_ok=True)


# ---------------------------------------------------------------- info-bar crop
def crop_info_bar(gray: np.ndarray) -> np.ndarray:
    """
    SEM info bar is a narrow high-brightness band near the bottom
    (mean pixel > 200 across most of the row). Find the topmost such
    row in the lower 20% of the image and crop everything from there down.
    """
    h, w = gray.shape
    search_from = int(h * 0.80)
    row_mean = gray[search_from:].mean(axis=1)
    # Find first row where mean jumps above 200 (bar starts)
    hits = np.where(row_mean > 200)[0]
    if hits.size == 0:
        return gray
    bar_start = search_from + int(hits[0])
    # Add a small safety margin above the detected bar
    bar_start = max(0, bar_start - 4)
    return gray[:bar_start, :]


# ---------------------------------------------------------------- Y-channel equalize
def yuv_equalize(gray: np.ndarray) -> np.ndarray:
    """
    Paper §4.1 step (c): convert to YUV and equalize the Y channel.
    Input is already grayscale (L mode); expand to a 3-ch image, then
    treat it as luminance directly.
    """
    return cv2.equalizeHist(gray)


# ---------------------------------------------------------------- augmentations
def aug_geometric(img: np.ndarray) -> np.ndarray:
    """Simple geometric: pick one of flip / rotate."""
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
    """Composite pixel-level: brightness/contrast + optional gaussian noise + optional blur."""
    out = img.astype(np.float32)
    alpha = random.uniform(0.75, 1.25)          # contrast
    beta = random.uniform(-25.0, 25.0)          # brightness
    out = out * alpha + beta
    if random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(3.0, 10.0), out.shape)
        out = out + noise
    out = np.clip(out, 0, 255).astype(np.uint8)
    if random.random() < 0.4:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def aug_cutmix(img: np.ndarray, partner: np.ndarray) -> np.ndarray:
    """CutMix: paste a random rectangle from partner into img."""
    h, w = img.shape
    # rectangle covers 15%-40% of area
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
    """Rotation + composite pixel: closer to paper's Fig.10 'complex composite'."""
    tmp = aug_geometric(img)
    return aug_composite(tmp)


# ---------------------------------------------------------------- main
def process():
    files = sorted(glob.glob(os.path.join(SRC_DIR, "*.tif")))
    print(f"[info] found {len(files)} source images")

    preprocessed: list[tuple[str, np.ndarray]] = []

    # ---------- stage 1: preprocess + tile ----------
    for fp in files:
        stem = os.path.splitext(os.path.basename(fp))[0]
        img = np.array(Image.open(fp).convert("L"))
        cropped = crop_info_bar(img)
        # Resize to 1024x1024
        resized = cv2.resize(cropped, (FULL, FULL), interpolation=cv2.INTER_AREA)
        equalized = yuv_equalize(resized)
        # Tile into four 512x512
        for i, (yy, xx) in enumerate([(0, 0), (0, TILE), (TILE, 0), (TILE, TILE)]):
            tile = equalized[yy:yy + TILE, xx:xx + TILE]
            name = f"{stem}_q{i}.png"
            Image.fromarray(tile).save(os.path.join(PREP_DIR, name))
            preprocessed.append((name, tile))

    print(f"[info] preprocessed tiles: {len(preprocessed)}")

    # ---------- stage 2: augmentation x5 ----------
    #  variant 0: original (equalized tile)
    #  variant 1: geometric
    #  variant 2: composite pixel
    #  variant 3: cutmix with random partner
    #  variant 4: rotation + composite
    all_tiles = [t for _, t in preprocessed]
    saved = 0
    for name, tile in preprocessed:
        stem = os.path.splitext(name)[0]

        Image.fromarray(tile).save(os.path.join(AUG_DIR, f"{stem}_v0_orig.png"))
        Image.fromarray(aug_geometric(tile)).save(os.path.join(AUG_DIR, f"{stem}_v1_geo.png"))
        Image.fromarray(aug_composite(tile)).save(os.path.join(AUG_DIR, f"{stem}_v2_comp.png"))
        partner = random.choice(all_tiles)
        while partner is tile:
            partner = random.choice(all_tiles)
        Image.fromarray(aug_cutmix(tile, partner)).save(os.path.join(AUG_DIR, f"{stem}_v3_cutmix.png"))
        Image.fromarray(aug_rot_composite(tile)).save(os.path.join(AUG_DIR, f"{stem}_v4_rotcomp.png"))
        saved += 5

    print(f"[info] augmented images saved: {saved}")
    print(f"[info] output root: {OUT_ROOT}")


if __name__ == "__main__":
    process()
