"""Generate human-viewable colored masks from the training masks.

Training masks in SegmentationClass/ use class IDs (0/1) — nearly black to the
eye. This produces a parallel folder with visible colors for visual QA only.
Do NOT feed these into the model.
"""
from pathlib import Path
import numpy as np
import cv2

SRC = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\SegmentationClass')
DST = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\SegmentationClassVis')
DST.mkdir(parents=True, exist_ok=True)

# palette: bg=black, pore=red
palette = np.array([[0, 0, 0], [0, 0, 255]], dtype=np.uint8)  # BGR

files = sorted(SRC.glob('*.png'))
for p in files:
    m = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    vis = palette[m]
    out = DST / p.name
    cv2.imencode('.png', vis)[1].tofile(str(out))
print(f'[done] {len(files)} visualizations -> {DST}')
