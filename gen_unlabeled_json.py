"""
为 unlabeled/ 下的 2604 张 v1-v4 图片生成 labelme JSON 标注.
====================================================================
从 SegmentationClass/ 下的 0/1 mask 反向生成 polygon JSON,
和 normal/ 下的 v0_orig JSON 格式一致 (labelme 5.x).

输出:
  cement_dataset_v3/JPEGImages/unlabeled/{stem}_v{1-4}_{type}.json
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from prepare_dataset import (
    JPEG_UNLABELED, SEG_CLASS,
    mask_to_polygons, save_labelme_json, ANNOT_MIN_AREA,
)


V_SUFFIXES = ["_v1_geo", "_v2_comp", "_v3_cutmix", "_v4_rotcomp"]


def main():
    # 收集所有 v1-v4 mask
    mask_paths = []
    for p in sorted(SEG_CLASS.glob("*.png")):
        if any(p.stem.endswith(s) for s in V_SUFFIXES):
            mask_paths.append(p)

    print(f"[info] 待生成 JSON: {len(mask_paths)} 张 (期望 2604)")
    if len(mask_paths) != 2604:
        print(f"[ERROR] mask 数量异常: {len(mask_paths)}")
        return

    n_done = 0
    n_skip = 0
    for i, mask_path in enumerate(mask_paths, 1):
        stem = mask_path.stem
        img_path = JPEG_UNLABELED / f"{stem}.png"
        if not img_path.exists():
            n_skip += 1
            if n_skip <= 3:
                print(f"  [skip] 图片不存在: {img_path}")
            continue

        # 读 mask (0/1) -> 转成 0/255 (和 v0 流程一致)
        mask_01 = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
        mask_255 = (mask_01 > 0).astype(np.uint8) * 255

        # 生成 polygon (和 prepare_dataset.py 同参数)
        polys = mask_to_polygons(mask_255, min_area=ANNOT_MIN_AREA)

        # 保存 JSON
        h, w = mask_255.shape
        save_labelme_json(img_path, polys, h, w)
        n_done += 1

        if i <= 3 or i % 500 == 0 or i == len(mask_paths):
            print(f"  [{i}/{len(mask_paths)}] {stem}  polys={len(polys)}")

    print(f"\n[done] 生成 JSON: {n_done}, 跳过: {n_skip}")
    print(f"       输出: {JPEG_UNLABELED}")


if __name__ == "__main__":
    main()
