# -*- coding: utf-8 -*-
"""
生成无泄漏训练集 train_no_leak.txt:
  = train_split 519 v0 + 对应 519*4=2076 v1-v4
  = 2595 张, val 132 张完全独立

c) 当前 train_all (3255) 含 val 132 v0 + 528 v1-v4, 有泄漏.
无泄漏版 c) 应排除所有 val 来源样本.
"""
from pathlib import Path

DATA_ROOT = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
IMG_SET_DIR = DATA_ROOT / "ImageSets" / "Segmentation"
MASK_DIR = DATA_ROOT / "SegmentationClass"
JPEG_DIR = DATA_ROOT / "JPEGImages"

TRAIN_SPLIT = IMG_SET_DIR / "train_split.txt"
UNLABELED = IMG_SET_DIR / "unlabeled.txt"
VAL_TXT = IMG_SET_DIR / "val.txt"
OUT_TXT = IMG_SET_DIR / "train_no_leak.txt"

V_SUFFIXES = ["_v1_geo", "_v2_comp", "_v3_cutmix", "_v4_rotcomp"]

train_v0 = [l.strip() for l in TRAIN_SPLIT.read_text().splitlines() if l.strip()]
val_v0 = set(l.strip() for l in VAL_TXT.read_text().splitlines() if l.strip())
unlabeled = set(l.strip() for l in UNLABELED.read_text().splitlines() if l.strip())

print(f"train_split v0: {len(train_v0)}")
print(f"val v0: {len(val_v0)}")
print(f"unlabeled v1-v4: {len(unlabeled)}")

# 从 train v0 提取 base stem (去掉 _v0_orig)
train_bases = []
for s in train_v0:
    assert s.endswith("_v0_orig"), f"unexpected: {s}"
    train_bases.append(s[:-len("_v0_orig")])

# 无泄漏训练集 = 519 v0 + 对应 2076 v1-v4
no_leak = []
missing_mask = []
missing_img = []
for base in train_bases:
    v0 = base + "_v0_orig"
    no_leak.append(v0)
    # 检查 v0 mask + image 存在
    if not (MASK_DIR / f"{v0}.png").exists():
        missing_mask.append(v0)
    if not (JPEG_DIR / "normal" / f"{v0}.png").exists():
        missing_img.append(v0)
    # 加 4 个增强版 (需在 unlabeled 集合里)
    for sfx in V_SUFFIXES:
        v = base + sfx
        if v in unlabeled:
            no_leak.append(v)
            if not (MASK_DIR / f"{v}.png").exists():
                missing_mask.append(v)
            # v1-v4 在 unlabeled/ 子目录
            if not (JPEG_DIR / "unlabeled" / f"{v}.png").exists():
                missing_img.append(v)
        else:
            print(f"[warn] {v} not in unlabeled.txt")

print(f"\nno_leak 总数: {len(no_leak)}  (期望 519*5 = {519*5})")
print(f"missing mask: {len(missing_mask)}")
print(f"missing img : {len(missing_img)}")

# 泄漏检查: 不应含 val v0 或 val v0 对应的 v1-v4
val_bases = set(s[:-len("_v0_orig")] for s in val_v0)
ALL_SUFFIXES = ["_v0_orig"] + V_SUFFIXES
def _base(s):
    for sfx in ALL_SUFFIXES:
        if s.endswith(sfx):
            return s[:-len(sfx)]
    return None
no_leak_bases = set(_base(s) for s in no_leak)
leak_bases = no_leak_bases & val_bases
print(f"泄漏 base 数: {len(leak_bases)}  (应为 0)")

# 写出
OUT_TXT.write_text("\n".join(no_leak) + "\n")
print(f"\n[ok] saved: {OUT_TXT}")

# 统计各 v 分布
from collections import Counter
cnt = Counter()
for s in no_leak:
    if s.endswith("_v0_orig"):
        cnt["v0"] += 1
    elif s.endswith("_v1_geo"):
        cnt["v1"] += 1
    elif s.endswith("_v2_comp"):
        cnt["v2"] += 1
    elif s.endswith("_v3_cutmix"):
        cnt["v3"] += 1
    elif s.endswith("_v4_rotcomp"):
        cnt["v4"] += 1
print(f"分布: {dict(cnt)}")
