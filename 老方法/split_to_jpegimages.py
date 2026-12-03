"""
Split augmented images into cement_dataset/JPEGImages/{normal, unlabeled}.

Paper §5.2 semi-supervised setup: 20% labeled (normal) : 80% unlabeled.
For 1080 augmented images -> 216 normal + 864 unlabeled (matches paper's
288:1152 ratio at 1:4).

The split is stratified by the source subimage (stem_qN), so that all 5
augmentation variants of a single 512x512 tile go into the same split
(prevents label/pseudo-label leakage between train and unlabeled pools).
"""
from __future__ import annotations
import os
import glob
import shutil
import random
import re

SRC = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\augmented_dataset\augmented"
DST_NORMAL = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\normal"
DST_UNLABELED = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\unlabeled"
SEED = 20260729
NORMAL_RATIO = 0.20  # 1:4

os.makedirs(DST_NORMAL, exist_ok=True)
os.makedirs(DST_UNLABELED, exist_ok=True)


def stem_of(fname: str) -> str:
    # e.g. "ds_FA307D80-20000000_q0_v3_cutmix.png" -> "ds_FA307D80-20000000_q0"
    return re.sub(r"_v\d+_[^.]+\.png$", "", fname)


def main():
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(SRC, "*.png")))
    stems = sorted({stem_of(f) for f in files})
    print(f"[info] {len(files)} images from {len(stems)} unique tiles")

    rng = random.Random(SEED)
    rng.shuffle(stems)
    n_normal_stems = round(len(stems) * NORMAL_RATIO)
    normal_stems = set(stems[:n_normal_stems])
    print(f"[info] normal tiles: {len(normal_stems)}  unlabeled tiles: {len(stems) - len(normal_stems)}")

    n_norm = n_unl = 0
    for f in files:
        src = os.path.join(SRC, f)
        dst = os.path.join(DST_NORMAL if stem_of(f) in normal_stems else DST_UNLABELED, f)
        shutil.copy2(src, dst)
        if stem_of(f) in normal_stems:
            n_norm += 1
        else:
            n_unl += 1
    print(f"[done] normal: {n_norm} imgs  unlabeled: {n_unl} imgs")


if __name__ == "__main__":
    main()
