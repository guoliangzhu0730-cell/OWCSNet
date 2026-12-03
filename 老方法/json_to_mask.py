"""Convert labelme JSON polygons to VOC-style SegmentationClass PNGs.

Output: single-channel uint8 PNG, pixel value = class id
    0 = background
    1 = pore

Compatible with mmseg / DeepLabv3+ / segmentation_models_pytorch dataloaders.
"""
import json
from pathlib import Path
import numpy as np
import cv2

SRC = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\normal')
DST = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\SegmentationClass')
DST.mkdir(parents=True, exist_ok=True)

CLASS_ID = {'pore': 1}

files = sorted(SRC.glob('*.json'))
print(f'[info] converting {len(files)} JSON -> PNG masks')

for i, jp in enumerate(files, 1):
    with open(jp, 'r', encoding='utf-8') as f:
        data = json.load(f)
    H, W = data['imageHeight'], data['imageWidth']
    mask = np.zeros((H, W), dtype=np.uint8)
    for shp in data['shapes']:
        cid = CLASS_ID.get(shp['label'], 0)
        if cid == 0:
            continue
        pts = np.array(shp['points'], dtype=np.int32)
        cv2.fillPoly(mask, [pts], cid)
    out = DST / (jp.stem + '.png')
    cv2.imencode('.png', mask)[1].tofile(str(out))
    if i <= 3 or i % 50 == 0 or i == len(files):
        print(f'  [{i}/{len(files)}] {out.name}  pore_ratio={(mask > 0).mean():.2%}')

print(f'[done] wrote {len(files)} masks to {DST}')
