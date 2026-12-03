# utils/fixmatch_dataset.py
# -*- coding: utf-8 -*-
"""
FixMatch 半监督学习的数据工具.

包含:
  - UnlabeledDataset: 加载 cement_dataset_v3/JPEGImages/unlabeled/ 下的无标注图
  - FixMatchTransform: 对同一张图生成 (weak, strong) 两个版本
      * weak  = 随机缩放 + 裁剪 + 翻转 + ToTensor + Normalize (生成伪标签)
      * strong = weak 的空间变换 + ColorJitter (额外颜色扰动, 训练一致性)
  - cutmix_segmentation: 对 batch 做 CutMix (同时作用于 image 和 label)

参考:
  - FixMatch (Sohn et al. 2020): strong-weak consistency + confidence threshold
  - CemSNet 论文 Sec 3.1: CutMix 生成伪标签, 只用高置信度样本
"""
import os
import random

import numpy as np
from PIL import Image
import torch
import torch.utils.data as data

from utils import ext_transforms as et


class FixMatchTransform:
    """
    对无标注图生成 (weak_tensor, strong_tensor).

    weak 和 strong 共享同一套空间变换 (scale/crop/flip), 保证像素对齐.
    strong 在 weak 基础上额外做 ColorJitter (颜色扰动).

    用法:
        transform = FixMatchTransform(crop_size=512)
        img_weak, img_strong = transform(pil_img)
    """

    def __init__(self, crop_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        # 空间变换 (weak 和 strong 共用同一组随机参数, 只调用一次)
        self.spatial = et.ExtCompose([
            et.ExtRandomScale((0.5, 2.0)),
            et.ExtRandomCrop(size=(crop_size, crop_size), pad_if_needed=True),
            et.ExtRandomHorizontalFlip(),
        ])
        # strong 专用的颜色扰动 (作用在 PIL 图上, 在 ToTensor 之前)
        self.color_jitter = et.ExtColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
        )
        self.to_tensor = et.ExtToTensor()
        self.normalize = et.ExtNormalize(mean=list(mean), std=list(std))

    def __call__(self, img):
        # img: PIL.Image (RGB)
        w, h = img.size
        # 用全零 dummy label 满足 ExtTransform 的 (img, lbl) 接口, 之后丢弃
        dummy_lbl = Image.fromarray(np.zeros((h, w), dtype=np.uint8))

        # 1) 空间变换 (weak/strong 共用)
        img_spatial, _ = self.spatial(img, dummy_lbl)

        # 2) weak: 直接 ToTensor + Normalize
        img_weak, _ = self.to_tensor(img_spatial, dummy_lbl)
        img_weak, _ = self.normalize(img_weak, dummy_lbl)

        # 3) strong: 在 img_spatial 上额外做 ColorJitter -> ToTensor -> Normalize
        img_jittered, _ = self.color_jitter(img_spatial, dummy_lbl)
        img_strong, _ = self.to_tensor(img_jittered, dummy_lbl)
        img_strong, _ = self.normalize(img_strong, dummy_lbl)

        return img_weak, img_strong


class UnlabeledDataset(data.Dataset):
    """
    无标注数据集: 加载 JPEGImages/<image_subdir>/ 下所有图, 返回 (weak, strong) 对.

    默认 image_subdir='unlabeled', 对应 cement_dataset_v3 的 2604 张无标注图.
    """

    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    def __init__(self, root, image_subdir="unlabeled", transform=None, file_list=None,
                 split_dir="Segmentation"):
        self.root = os.path.expanduser(root)
        self.image_dir = os.path.join(self.root, "JPEGImages", image_subdir)
        self.transform = transform

        if not os.path.isdir(self.image_dir):
            raise RuntimeError(
                f"无标注图目录不存在: {self.image_dir}\n"
                f"请检查 data_root 和 image_subdir (默认 'unlabeled')."
            )

        if file_list:
            # 按 ImageSets/<split_dir>/<file_list>.txt 里的 stem 过滤,
            # 用于排除 val 来源的增强副本 (半监督也要求未标注集与验证集不相交).
            list_path = os.path.join(self.root, "ImageSets", split_dir, f"{file_list}.txt")
            if not os.path.isfile(list_path):
                raise RuntimeError(f"未标注列表文件不存在: {list_path}")
            with open(list_path, "r", encoding="utf-8") as f:
                stems = [l.strip() for l in f if l.strip()]
            self.images = []
            missing = []
            for s in stems:
                for ext in self.IMG_EXTS:
                    p = os.path.join(self.image_dir, s + ext)
                    if os.path.isfile(p):
                        self.images.append(p)
                        break
                else:
                    missing.append(s)
            if missing:
                raise RuntimeError(
                    f"未标注列表里有 {len(missing)} 个 stem 在 {self.image_dir} 找不到对应图, "
                    f"例如: {missing[:3]}"
                )
        else:
            # 收集所有支持后缀的图
            self.images = sorted([
                os.path.join(self.image_dir, f)
                for f in os.listdir(self.image_dir)
                if f.lower().endswith(self.IMG_EXTS)
            ])
        if len(self.images) == 0:
            raise RuntimeError(f"无标注图目录为空: {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        if self.transform is not None:
            return self.transform(img)
        return img


def cutmix_segmentation(images, labels, mask=None, alpha=1.0):
    """
    对 batch 做 CutMix (同时作用于 image 和 label, 保持空间对齐).

    参数:
        images: (B, C, H, W) tensor
        labels: (B, H, W) tensor (long)
        mask:   (B, H, W) tensor (float/bool) 可选, 同样做 CutMix
        alpha:  Beta 分布参数, 控制剪切区域大小

    返回:
        mixed_images, mixed_labels, mixed_mask (若输入 mask 为 None 则返回 None)
    """
    B, C, H, W = images.shape
    device = images.device

    # 随机打乱配对
    perm = torch.randperm(B, device=device)

    # 生成剪切区域 (用 Beta 采样 lam, 然后 lam 越小切越大)
    lam = float(np.random.beta(alpha, alpha))
    # 实际切割比例: cut_h, cut_w 与 (1-lam) 的平方根成正比
    cut_h = int(H * np.sqrt(1.0 - lam))
    cut_w = int(W * np.sqrt(1.0 - lam))
    cut_h = max(1, cut_h)
    cut_w = max(1, cut_w)
    cy = random.randint(0, H - cut_h)
    cx = random.randint(0, W - cut_w)

    # 混合 image
    mixed_images = images.clone()
    mixed_images[:, :, cy:cy + cut_h, cx:cx + cut_w] = \
        images[perm, :, cy:cy + cut_h, cx:cx + cut_w]

    # 混合 label (同样的空间区域)
    mixed_labels = labels.clone()
    mixed_labels[:, cy:cy + cut_h, cx:cx + cut_w] = \
        labels[perm, cy:cy + cut_h, cx:cx + cut_w]

    # 混合 mask (可选, 同样的空间区域)
    mixed_mask = None
    if mask is not None:
        mixed_mask = mask.clone()
        mixed_mask[:, cy:cy + cut_h, cx:cx + cut_w] = \
            mask[perm, cy:cy + cut_h, cx:cx + cut_w]

    return mixed_images, mixed_labels, mixed_mask
