"""Render a side-by-side sanity check: original vs mask overlay."""
import cv2, numpy as np, os
from pathlib import Path

SRC = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\normal')
OUT = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\sanity_check')
OUT.mkdir(exist_ok=True)

# pick 3 diverse samples
samples = sorted(SRC.glob('*_v0_orig.png'))[:3]

for p in samples:
    gray = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask_dark = cv2.threshold(255 - blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    ovd = color.copy(); ovd[mask_dark > 0] = (0, 0, 255)
    dark_vis = cv2.addWeighted(color, 0.55, ovd, 0.45, 0)

    ovb = color.copy(); ovb[mask_bright > 0] = (0, 255, 255)
    bright_vis = cv2.addWeighted(color, 0.55, ovb, 0.45, 0)

    cv2.putText(color, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(dark_vis, 'RED = dark regions (pores)', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(bright_vis, 'YELLOW = bright regions (NOT pores)', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    side = np.hstack([color, dark_vis, bright_vis])
    out_path = OUT / f'sanity_{p.stem}.png'
    cv2.imencode('.png', side)[1].tofile(str(out_path))
    dark_ratio = (mask_dark > 0).mean()
    bright_ratio = (mask_bright > 0).mean()
    print(f'{p.name}  dark_ratio={dark_ratio:.2%}  bright_ratio={bright_ratio:.2%}')

print(f'\nout: {OUT}')
