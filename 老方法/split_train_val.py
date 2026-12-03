"""Split the 215 labeled images into train/val (8:2), VOC-style ImageSets.

Stratified by source tile stem (e.g. ds_FA30..._q0) so all 5 augmented
variants of one tile go to the same split — prevents variant leakage
between train and val.

Also emits unlabeled.txt from JPEGImages/unlabeled for FixMatch stage.
"""
import random
import re
from pathlib import Path

ROOT = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset')
NORMAL = ROOT / 'JPEGImages' / 'normal'
UNLABELED = ROOT / 'JPEGImages' / 'unlabeled'
OUT = ROOT / 'ImageSets' / 'Segmentation'
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.8
SEED = 20260729

STEM_RE = re.compile(r'_v\d+_[^.]+$')


def tile_stem(name: str) -> str:
    return STEM_RE.sub('', Path(name).stem)


files = sorted(p.stem for p in NORMAL.glob('*.png'))
stems = sorted({tile_stem(f) for f in files})
print(f'[info] {len(files)} labeled imgs across {len(stems)} tiles')

rng = random.Random(SEED)
rng.shuffle(stems)
n_train = round(len(stems) * TRAIN_RATIO)
train_stems = set(stems[:n_train])

train = [f for f in files if tile_stem(f) in train_stems]
val = [f for f in files if tile_stem(f) not in train_stems]

(OUT / 'train.txt').write_text('\n'.join(train) + '\n', encoding='utf-8')
(OUT / 'val.txt').write_text('\n'.join(val) + '\n', encoding='utf-8')
(OUT / 'trainval.txt').write_text('\n'.join(train + val) + '\n', encoding='utf-8')

unl = sorted(p.stem for p in UNLABELED.glob('*.png'))
(OUT / 'unlabeled.txt').write_text('\n'.join(unl) + '\n', encoding='utf-8')

print(f'[done] train={len(train)}  val={len(val)}  unlabeled={len(unl)}')
print(f'       tiles train={len(train_stems)}  val={len(stems) - len(train_stems)}')
print(f'       -> {OUT}')
