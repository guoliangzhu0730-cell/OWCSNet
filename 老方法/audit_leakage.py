# -*- coding: utf-8 -*-
"""
数据泄漏审计：把样本 id 规范化到「真实原图」层面，检查 train/val/unlabeled 的重叠。

样本 id 形如：
    ds_zgl_50-7d__FA30-7d-50-2_q0_v1_geo
    sem_28d_w10__w10-1_q0_v0_orig
    sm_AFt5_q1_v3_cutmix

规范化规则（前缀是采集批次/目录名，不是图像身份）：
  1. 去掉 _q<N>_v<M>_<augtype> 后缀
  2. 取最后一个 "__" 之后的部分（去掉 sem_28d_w10__ / zgl_50-7d__ 之类批次前缀）
  3. 去掉开头的 ds_ / sm_ / zgl_ 前缀
  4. 统一小写（w10-1 vs W10-1）
"""
import os
import re
from collections import defaultdict

ROOT = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集"
SEG = os.path.join(ROOT, "DeepLabV3Plus", "VOCdevkit", "VOC2012", "ImageSets", "Segmentation")
UNLAB = os.path.join(ROOT, "cement_dataset", "ImageSets", "Segmentation", "unlabeled.txt")

SUFFIX = re.compile(r"_q\d+_v\d+_[a-z]+$")
PREFIX = re.compile(r"^(ds_|sm_|zgl_)+")


def normalize(sample_id):
    s = SUFFIX.sub("", sample_id.strip())
    if "__" in s:
        s = s.split("__")[-1]          # 去掉 sem_28d_w10__ / zgl_50-7d__ 批次前缀
    s = PREFIX.sub("", s)
    return s.lower()


def load(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def group(ids):
    d = defaultdict(list)
    for i in ids:
        d[normalize(i)].append(i)
    return d


train, val = load(os.path.join(SEG, "train.txt")), load(os.path.join(SEG, "val.txt"))
unlab = load(UNLAB)
gt, gv, gu = group(train), group(val), group(unlab)

print(f"train      : {len(train):4d} 行 -> {len(gt):3d} 张真实原图")
print(f"val        : {len(val):4d} 行 -> {len(gv):3d} 张真实原图")
print(f"unlabeled  : {len(unlab):4d} 行 -> {len(gu):3d} 张真实原图")

print("\n=== val 的每张原图：是否出现在 train / unlabeled ===")
leak_tr = leak_ul = 0
for k in sorted(gv):
    in_tr, in_ul = k in gt, k in gu
    leak_tr += len(gv[k]) if in_tr else 0
    leak_ul += len(gv[k]) if in_ul else 0
    flags = []
    if in_tr:
        flags.append("在train")
    if in_ul:
        flags.append("在unlabeled")
    print(f"  {k:28s} {len(gv[k]):2d}行  {'+'.join(flags) if flags else '干净'}")

print(f"\nval 中与 train 同源的行数     : {leak_tr}/{len(val)} = {leak_tr/len(val):.1%}")
print(f"val 中出现在 unlabeled 的行数 : {leak_ul}/{len(val)} = {leak_ul/len(val):.1%}")

allsrc = set(gt) | set(gv)
print(f"\n已标注真实原图总数            : {len(allsrc)}")
print(f"unlabeled 中未被标注的原图数  : {len(set(gu) - allsrc)}")

print("\n=== 规范化合并了哪些原本被当成不同原图的 id ===")
raw2norm = defaultdict(set)
for i in train + val + unlab:
    raw = SUFFIX.sub("", i)
    raw2norm[normalize(i)].add(raw)
for k, v in sorted(raw2norm.items()):
    if len(v) > 1:
        print(f"  {k:28s} <- {sorted(v)}")
