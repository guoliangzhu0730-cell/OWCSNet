"""Remove leftover VOC2012 sample images from the two framework VOCdevkit trees.

Cement stems always contain an underscore + one of our tile markers (q0..q3
and v0..v4). VOC stems are `YYYY_NNNNNN` (year_seq). Delete anything that
matches the VOC pattern and doesn't match our cement pattern.
"""
import re
from pathlib import Path

VOC_STEM = re.compile(r'^\d{4}_\d{6}$')          # e.g. 2007_000032
CEMENT_MARK = re.compile(r'_q[0-3]_v[0-4]_')     # our tile+variant marker

DIRS = [
    Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\U-Net\VOCdevkit\VOC2012'),
    Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\DeepLabV3Plus\VOCdevkit\VOC2012'),
]

for root in DIRS:
    total_removed = 0
    for sub in ('JPEGImages', 'SegmentationClass'):
        d = root / sub
        if not d.is_dir():
            continue
        removed = 0
        for p in d.iterdir():
            if not p.is_file():
                continue
            stem = p.stem
            if VOC_STEM.match(stem) and not CEMENT_MARK.search(stem):
                p.unlink()
                removed += 1
        print(f'  {d}: removed {removed}')
        total_removed += removed
    print(f'[done] {root}  total_removed={total_removed}')
