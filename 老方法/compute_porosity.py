"""Compute average porosity across the 215 auto-labeled JSON files."""
import json
from pathlib import Path
import numpy as np
import cv2

SRC = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\normal')

ratios = []
for jp in sorted(SRC.glob('*.json')):
    with open(jp, 'r', encoding='utf-8') as f:
        data = json.load(f)
    H, W = data['imageHeight'], data['imageWidth']
    mask = np.zeros((H, W), dtype=np.uint8)
    for shp in data['shapes']:
        pts = np.array(shp['points'], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    ratios.append((mask > 0).mean())

r = np.array(ratios)
print(f'n = {len(r)}')
print(f'mean   = {r.mean():.2%}')
print(f'median = {np.median(r):.2%}')
print(f'std    = {r.std():.2%}')
print(f'min    = {r.min():.2%}')
print(f'max    = {r.max():.2%}')
print(f'p10/p90 = {np.percentile(r,10):.2%} / {np.percentile(r,90):.2%}')
