# -*- coding: utf-8 -*-
"""
为 labelme 精标准备 43 个真实块（*_v0_orig）。

为什么需要这一步：
  现有 JSON 是 Otsu 自动生成的，每张图约 42 个多边形、每个 9~37 个顶点。
  直接在 labelme 里改这个数量的多边形不现实。这里用更大的 min_area / epsilon
  重新从 mask 提取多边形，把数量和顶点数都压下来，作为「精标起点」：
    - 大孔隙保留，顶点变少 -> 拖动顶点微调边界，成本可接受
    - 面积 < min_area 的碎点直接丢掉（Otsu 在暗噪声上的假阳性大部分是这些），
      真实的小孔隙由你在 labelme 里手工补画
  这不是「简化标注」，是把自动标注降级成一个更干净的初始猜测。

用法：
    # 1) 先看不同参数下多边形数量，选一组
    python prep_refine_labelme.py --report

    # 2) 用选定参数生成工作目录
    python prep_refine_labelme.py --min-area 150 --epsilon 2.5
"""
import argparse
import base64
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r'D:\MachineLearning\Deeplearning\水泥图像分割数据集')
IMG_DIR = ROOT / 'cement_dataset' / 'JPEGImages' / 'normal'
MASK_DIR = ROOT / 'cement_dataset' / 'SegmentationClass'
OUT_DIR = ROOT / 'refine_43'
LABELME_VERSION = '5.4.1'


def real_blocks():
    """43 个真实块：文件名以 _v0_orig 结尾的（其余 172 个是增广副本）"""
    return sorted(IMG_DIR.glob('*_v0_orig.png'))


def polygons_from_mask(mask, min_area, epsilon):
    """外轮廓 + Douglas-Peucker 简化。mask 为 uint8，非 0 即孔隙。"""
    bw = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
    polys = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue
        polys.append([[float(p[0][0]), float(p[0][1])] for p in approx])
    return polys


def read_mask(stem):
    p = MASK_DIR / f'{stem}.png'
    m = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(p)
    return m


def report():
    blocks = real_blocks()
    print(f'真实块数量: {len(blocks)}\n')
    grids = [(50, 1.5), (100, 2.0), (150, 2.5), (250, 3.0), (400, 3.0)]
    print(f'{"min_area/eps":>14} | {"多边形/图 中位":>14} | {"顶点/图 中位":>13} | {"保留孔隙面积":>12}')
    print('-' * 64)
    for ma, eps in grids:
        n_poly, n_vert, kept = [], [], []
        for p in blocks:
            m = read_mask(p.stem)
            total = float((m > 0).sum()) or 1.0
            polys = polygons_from_mask(m, ma, eps)
            n_poly.append(len(polys))
            n_vert.append(sum(len(x) for x in polys))
            re = np.zeros_like(m)
            for x in polys:
                cv2.fillPoly(re, [np.array(x, dtype=np.int32)], 1)
            kept.append((re > 0).sum() / total)
        print(f'{ma:6d}/{eps:<7.1f} | {np.median(n_poly):14.0f} | '
              f'{np.median(n_vert):13.0f} | {np.mean(kept):11.1%}')
    print('\n选参考: 多边形/图 降到 10~20、保留面积 >90% 时，手工改一张约 10~15 分钟。')


def build(min_area, epsilon, embed):
    OUT_DIR.mkdir(exist_ok=True)
    blocks = real_blocks()
    tot_before = tot_after = 0
    for p in blocks:
        shutil.copy2(p, OUT_DIR / p.name)
        m = read_mask(p.stem)
        polys = polygons_from_mask(m, min_area, epsilon)

        old = IMG_DIR / f'{p.stem}.json'
        if old.exists():
            tot_before += len(json.loads(old.read_text(encoding='utf-8'))['shapes'])
        tot_after += len(polys)

        data = {
            'version': LABELME_VERSION,
            'flags': {},
            'shapes': [{'label': 'pore', 'points': pts, 'group_id': None,
                        'description': '', 'shape_type': 'polygon',
                        'flags': {}, 'mask': None} for pts in polys],
            'imagePath': p.name,
            'imageData': base64.b64encode(p.read_bytes()).decode() if embed else None,
            'imageHeight': int(m.shape[0]),
            'imageWidth': int(m.shape[1]),
        }
        (OUT_DIR / f'{p.stem}.json').write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

    (OUT_DIR / 'labels.txt').write_text(
        '__ignore__\n_background_\npore\nuncertain\n', encoding='utf-8')

    print(f'[done] {len(blocks)} 组 图+JSON -> {OUT_DIR}')
    print(f'  多边形总数 {tot_before} -> {tot_after} '
          f'(平均 {tot_before / len(blocks):.0f} -> {tot_after / len(blocks):.0f} 每图)')
    print(f'\n下一步：\n  conda activate labelme\n  cd /d {OUT_DIR}\n'
          f'  labelme . --labels labels.txt --nodata --autosave')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', action='store_true', help='只打印不同参数下的多边形数量')
    ap.add_argument('--min-area', type=int, default=150)
    ap.add_argument('--epsilon', type=float, default=2.5)
    ap.add_argument('--embed', action='store_true', help='JSON 内嵌 base64 图像（体积大，不建议）')
    a = ap.parse_args()
    report() if a.report else build(a.min_area, a.epsilon, a.embed)
