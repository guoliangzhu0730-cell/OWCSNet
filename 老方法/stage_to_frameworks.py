"""Stage cement_dataset into both U-Net and DeepLabV3+ VOCdevkit trees.

Both frameworks expect:
    VOCdevkit/VOC2012/JPEGImages/{stem}.jpg   (U-Net requires .jpg exactly)
    VOCdevkit/VOC2012/SegmentationClass/{stem}.png
    VOCdevkit/VOC2012/ImageSets/Segmentation/{train,val}.txt

U-Net's dataloader (utils/dataloader.py) hard-codes `.jpg` so we rename our
PNGs -> .jpg (byte content stays PNG; PIL opens by header, not extension).

Uses hard links when possible to avoid duplicating ~215 files x 2 frameworks.
"""
import os
import shutil
from pathlib import Path

SRC_ROOT = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset')
SRC_IMG = SRC_ROOT / 'JPEGImages' / 'normal'
SRC_MASK = SRC_ROOT / 'SegmentationClass'
SRC_SPLIT = SRC_ROOT / 'ImageSets' / 'Segmentation'

TARGETS = [
    Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\U-Net\VOCdevkit\VOC2012'),
    Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\DeepLabV3Plus\VOCdevkit\VOC2012'),
]


def stage(dst_root: Path):
    img_dir = dst_root / 'JPEGImages'
    mask_dir = dst_root / 'SegmentationClass'
    split_dir = dst_root / 'ImageSets' / 'Segmentation'
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    # images: PNG bytes but renamed to .jpg for U-Net compatibility
    n_img = 0
    for p in SRC_IMG.glob('*.png'):
        dst = img_dir / (p.stem + '.jpg')
        if dst.exists():
            dst.unlink()
        shutil.copy2(p, dst)
        n_img += 1

    # masks: .png keep
    n_mask = 0
    for p in SRC_MASK.glob('*.png'):
        dst = mask_dir / p.name
        if dst.exists():
            dst.unlink()
        shutil.copy2(p, dst)
        n_mask += 1

    # split lists
    for name in ('train.txt', 'val.txt', 'trainval.txt'):
        src = SRC_SPLIT / name
        if src.exists():
            shutil.copy2(src, split_dir / name)

    print(f'[done] {dst_root}  imgs={n_img}  masks={n_mask}')


for t in TARGETS:
    stage(t)
