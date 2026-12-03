"""
水泥孔隙自适应阈值标注工具 (对齐论文 Yang et al. 2026 Section 4.1.3)
=====================================================================
"For regular morphologies with clear boundaries, an adaptive threshold
segmentation method was applied for automated annotation. This method
applied a grayscale threshold to differentiate target areas from the
background, utilizing a custom-developed tool for experimental adjustments
to fine-tune segmentation parameters and visually preview results."

功能:
    - 全局阈值 / Otsu / 局部自适应阈值
    - 形态学开运算 + 最小连通域面积过滤
    - Invert 选项 (孔隙暗则勾选)
    - 实时预览 (红色半透明 overlay)
    - 保存为 labelme JSON, 与 prepare_dataset.py --step convert 兼容
    - Prev/Next 快速切换, 已有 json 的图默认加载

用法:
    conda activate labelme
    python threshold_annotator.py                      # 所有图
    python threshold_annotator.py --only-unlabeled     # 仅未标注的图
    python threshold_annotator.py --dir path/to/imgs
"""
import argparse
import base64
import json
import os
from pathlib import Path
from tkinter import (Tk, Frame, Label, Button, Scale, Radiobutton, Checkbutton,
                     StringVar, IntVar, HORIZONTAL, LEFT, RIGHT, TOP, BOTTOM, X, Y, BOTH)

import cv2
import numpy as np
from PIL import Image, ImageTk

DEFAULT_DIR = r'D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\normal'
LABELME_VERSION = '5.8.1'
LABEL_NAME = 'pore'


def encode_image_data(img_path):
    with open(img_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def compute_mask(gray, method, params):
    """按方法+参数生成二值 mask (孔隙=1)"""
    thresh_type = cv2.THRESH_BINARY_INV if params['invert'] else cv2.THRESH_BINARY

    if method == 'global':
        _, mask = cv2.threshold(gray, params['thresh'], 255, thresh_type)
    elif method == 'otsu':
        _, mask = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
    elif method == 'adaptive':
        block = params['block']
        if block % 2 == 0:
            block += 1
        block = max(3, block)
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     thresh_type, block, params['C'])
    else:
        raise ValueError(method)

    if params['morph_open']:
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    if params['min_area'] > 0:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= params['min_area']:
                keep[labels == i] = 255
        mask = keep

    return mask


def mask_to_polygons(mask, min_area=50, epsilon=1.5):
    """opencv 轮廓 → labelme polygon points"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_TC89_L1)
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue
        pts = [[float(p[0][0]), float(p[0][1])] for p in approx]
        polygons.append(pts)
    return polygons


def save_labelme_json(img_path, polygons, img_h, img_w):
    """写 labelme 5.x 格式 JSON"""
    data = {
        'version': LABELME_VERSION,
        'flags': {},
        'shapes': [
            {'label': LABEL_NAME, 'points': pts, 'group_id': None,
             'description': '', 'shape_type': 'polygon',
             'flags': {}, 'mask': None}
            for pts in polygons
        ],
        'imagePath': Path(img_path).name,
        'imageData': encode_image_data(img_path),
        'imageHeight': img_h,
        'imageWidth': img_w,
    }
    json_path = Path(img_path).with_suffix('.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return json_path


class Annotator:
    def __init__(self, root, img_dir, only_unlabeled=False):
        self.root = root
        self.img_dir = Path(img_dir)
        all_files = sorted(self.img_dir.glob('*.jpg'))
        if only_unlabeled:
            self.files = [p for p in all_files if not p.with_suffix('.json').exists()]
            if not self.files:
                raise SystemExit(f'目录中所有图都已标注: {self.img_dir}')
        else:
            self.files = all_files
        if not self.files:
            raise SystemExit(f'目录中没有 jpg: {self.img_dir}')
        self.only_unlabeled = only_unlabeled
        self.idx = 0
        self.img_bgr = None
        self.gray = None
        self.mask = None

        title = 'Cement Pore Threshold Annotator'
        if only_unlabeled:
            title += ' [仅未标注]'
        root.title(title)

        # 顶栏
        top = Frame(root)
        top.pack(side=TOP, fill=X)
        Button(top, text='◀ Prev (a)', command=self.prev_img).pack(side=LEFT)
        Button(top, text='Next (d) ▶', command=self.next_img).pack(side=LEFT)
        Button(top, text='Skip (s)', command=self.skip_img).pack(side=LEFT)
        Button(top, text='Save (Enter)', command=self.save_img, bg='#c8f0c8').pack(side=LEFT)
        self.status = Label(top, text='', font=('Consolas', 10))
        self.status.pack(side=LEFT, padx=10)

        # 主体: 左预览, 右参数
        body = Frame(root)
        body.pack(fill=BOTH, expand=True)
        self.canvas = Label(body)
        self.canvas.pack(side=LEFT, padx=6, pady=6)

        panel = Frame(body)
        panel.pack(side=RIGHT, fill=Y, padx=6, pady=6)

        # 方法选择
        self.method = StringVar(value='otsu')
        Label(panel, text='方法 Method').pack(anchor='w')
        for txt, val in [('Global 全局', 'global'), ('Otsu 自动', 'otsu'),
                         ('Adaptive 局部', 'adaptive')]:
            Radiobutton(panel, text=txt, variable=self.method, value=val,
                        command=self.update).pack(anchor='w')

        # Invert
        self.invert = IntVar(value=1)
        Checkbutton(panel, text='Invert (孔隙暗色 勾选)',
                    variable=self.invert, command=self.update).pack(anchor='w', pady=(6, 0))

        # 参数滑块
        Label(panel, text='Global thresh').pack(anchor='w', pady=(8, 0))
        self.s_thresh = Scale(panel, from_=0, to=255, orient=HORIZONTAL,
                              length=220, command=lambda _: self.update())
        self.s_thresh.set(120)
        self.s_thresh.pack()

        Label(panel, text='Adaptive block (奇数)').pack(anchor='w', pady=(4, 0))
        self.s_block = Scale(panel, from_=3, to=51, orient=HORIZONTAL,
                             length=220, resolution=2,
                             command=lambda _: self.update())
        self.s_block.set(21)
        self.s_block.pack()

        Label(panel, text='Adaptive C').pack(anchor='w', pady=(4, 0))
        self.s_C = Scale(panel, from_=-10, to=20, orient=HORIZONTAL,
                         length=220, command=lambda _: self.update())
        self.s_C.set(5)
        self.s_C.pack()

        # 后处理
        Label(panel, text='后处理 Postprocess', font=('TkDefaultFont', 9, 'bold')
              ).pack(anchor='w', pady=(10, 0))
        self.morph_open = IntVar(value=1)
        Checkbutton(panel, text='Morph open 3x3 (去零碎点)',
                    variable=self.morph_open, command=self.update).pack(anchor='w')

        Label(panel, text='Min area (像素)').pack(anchor='w', pady=(4, 0))
        self.s_area = Scale(panel, from_=0, to=500, orient=HORIZONTAL,
                            length=220, command=lambda _: self.update())
        self.s_area.set(50)
        self.s_area.pack()

        # 快捷键
        root.bind('<a>', lambda e: self.prev_img())
        root.bind('<d>', lambda e: self.next_img())
        root.bind('<s>', lambda e: self.skip_img())
        root.bind('<Return>', lambda e: self.save_img())
        root.bind('<Escape>', lambda e: root.quit())

        self.load_img()

    # ----- image navigation -----
    def load_img(self):
        p = self.files[self.idx]
        self.img_bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8),
                                    cv2.IMREAD_COLOR)
        if self.img_bgr is None:
            print(f'[跳过] 无法读取: {p}')
            self.next_img()
            return
        self.gray = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2GRAY)
        self.update()

    def prev_img(self):
        if self.idx > 0:
            self.idx -= 1
            self.load_img()

    def next_img(self):
        if self.idx < len(self.files) - 1:
            self.idx += 1
            self.load_img()

    def skip_img(self):
        self.next_img()

    def save_img(self):
        if self.mask is None:
            return
        polys = mask_to_polygons(self.mask,
                                 min_area=int(self.s_area.get()),
                                 epsilon=1.5)
        p = self.files[self.idx]
        json_path = save_labelme_json(str(p), polys,
                                      img_h=self.img_bgr.shape[0],
                                      img_w=self.img_bgr.shape[1])
        print(f'[已保存] {json_path.name}  ({len(polys)} polygons)')
        self.next_img()

    # ----- render -----
    def update(self):
        if self.gray is None:
            return
        params = dict(
            thresh=int(self.s_thresh.get()),
            block=int(self.s_block.get()),
            C=int(self.s_C.get()),
            invert=bool(self.invert.get()),
            morph_open=bool(self.morph_open.get()),
            min_area=int(self.s_area.get()),
        )
        self.mask = compute_mask(self.gray, self.method.get(), params)

        # overlay: 红色半透明
        overlay = self.img_bgr.copy()
        overlay[self.mask > 0] = (0, 0, 255)  # BGR 红
        vis = cv2.addWeighted(self.img_bgr, 0.55, overlay, 0.45, 0)

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        # 缩放到合适显示尺寸 (最长边 640)
        max_side = 640
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
        self.tkimg = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.tkimg)

        p = self.files[self.idx]
        annotated = p.with_suffix('.json').exists()
        polys_now = mask_to_polygons(self.mask, min_area=params['min_area'])
        mark = '●' if annotated else '○'
        self.status.config(
            text=f'{mark} [{self.idx + 1}/{len(self.files)}] {p.name}   '
                 f'polygons={len(polys_now)}   pore_ratio={self.mask.mean() / 255:.2%}'
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=DEFAULT_DIR)
    ap.add_argument('--only-unlabeled', action='store_true',
                    help='仅显示未标注的图 (跳过已有 json 的)')
    args = ap.parse_args()

    root = Tk()
    Annotator(root, args.dir, only_unlabeled=args.only_unlabeled)
    root.mainloop()


if __name__ == '__main__':
    main()
