# -*- coding: utf-8 -*-
"""
把 refine_43/ 里精标完的 labelme JSON 转成评估用 mask，并报告与 Otsu 弱标注的差异。

标签映射（三类协议）：
    _background_ / 未覆盖  -> 0    基体
    pore                   -> 1    孔隙
    uncertain              -> 255  边界不确定，loss 与指标都忽略

255 已经端到端支持：
  - loss: build_criterion 里 CrossEntropyLoss(ignore_index=255)
  - 指标: StreamSegMetrics._fast_hist 的 mask = (t >= 0) & (t < n_classes)

绘制顺序：先 pore 后 uncertain，所以 uncertain 会覆盖 pore —— 你在 labelme 里
用 uncertain 多边形圈住模糊边界带，那一圈就自动从评估中排除，不需要精确到像素。

用法：
    python refine_json_to_mask.py
    python refine_json_to_mask.py --check-only     # 只对比，不写文件
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集')
SRC = ROOT / 'refine_43'
DST = ROOT / 'cement_dataset' / 'SegmentationClassRefined'
OTSU = ROOT / 'cement_dataset' / 'SegmentationClass'

ORDER = [('pore', 1), ('uncertain', 255)]


def render(data):
    H, W = data['imageHeight'], data['imageWidth']
    m = np.zeros((H, W), dtype=np.uint8)
    for name, cid in ORDER:
        for shp in data['shapes']:
            if shp['label'] != name:
                continue
            pts = np.array(shp['points'], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(m, [pts], cid)
    return m


def main(check_only):
    files = sorted(SRC.glob('*_v0_orig.json'))
    if not files:
        raise SystemExit(f'{SRC} 里没有 *_v0_orig.json，先跑 prep_refine_labelme.py')
    if not check_only:
        DST.mkdir(parents=True, exist_ok=True)

    rows = []
    for jp in files:
        data = json.loads(jp.read_text(encoding='utf-8'))
        m = render(data)
        pore = float((m == 1).mean())
        unc = float((m == 255).mean())

        op = OTSU / f'{jp.stem}.png'
        o_pore = float('nan')
        iou = float('nan')
        if op.exists():
            o = cv2.imdecode(np.fromfile(str(op), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            o_pore = float((o > 0).mean())
            valid = m != 255
            a, b = (m == 1) & valid, (o > 0) & valid
            union = (a | b).sum()
            iou = (a & b).sum() / union if union else 1.0

        rows.append((jp.stem, pore, o_pore, unc, iou))
        if not check_only:
            out = DST / f'{jp.stem}.png'
            cv2.imencode('.png', m)[1].tofile(str(out))

    print(f'{"block":46s} {"精标孔隙":>8} {"Otsu":>7} {"忽略带":>7} {"IoU":>6}')
    for stem, p, o, u, i in rows:
        print(f'{stem:46s} {p:8.1%} {o:7.1%} {u:7.1%} {i:6.3f}')

    P = np.array([r[1] for r in rows])
    O = np.array([r[2] for r in rows])
    I = np.array([r[4] for r in rows])
    print(f'\n精标孔隙率: 均值 {P.mean():.1%}  中位 {np.median(P):.1%}  '
          f'范围 {P.min():.1%}~{P.max():.1%}')
    print(f'Otsu 孔隙率: 均值 {np.nanmean(O):.1%}  中位 {np.nanmedian(O):.1%}  '
          f'范围 {np.nanmin(O):.1%}~{np.nanmax(O):.1%}')
    print(f'精标 vs Otsu 的 IoU: 均值 {np.nanmean(I):.3f}  '
          f'最低 {np.nanmin(I):.3f} ({rows[int(np.nanargmin(I))][0]})')
    print('\n这个 IoU 就是论文里「Otsu 弱标注与人工标注的一致性」这一句的数据来源，'
          '也是模型 mIoU 的上限参照。')
    if not check_only:
        print(f'\n[done] {len(rows)} 个 mask -> {DST}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    main(ap.parse_args().check_only)
