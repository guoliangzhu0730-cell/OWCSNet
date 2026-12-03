"""
Auto-annotate pore regions in cement microstructure images, output labelme JSON.

Approach (paper §4.1.3): adaptive threshold segmentation for pore identification.
Pores appear DARKER than the surrounding matrix in equalized SEM images.

Pipeline per image:
  1. Load 512x512 grayscale
  2. Light Gaussian blur to suppress speckle noise
  3. Otsu threshold on inverted image -> pores are foreground (white)
  4. Morphological open+close to clean up
  5. Find external contours, filter by area, simplify with Douglas-Peucker
  6. Serialize as labelme JSON (v5.x schema, imageData=null)

Output: <img>.json next to each image in normal/.
"""
from __future__ import annotations
import os
import json
import glob
import base64
import numpy as np
import cv2
from PIL import Image

SRC_DIR = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset\JPEGImages\normal"
LABEL = "pore"
LABELME_VERSION = "5.4.1"

# tuning
PORE_THRESH = 60      # pixels darker than this are pores (0-255, tune 40-80)
MIN_AREA = 40         # ignore blobs smaller than 40 px (noise)
MAX_AREA_RATIO = 0.5  # ignore blobs larger than 50% of the image
POLY_EPS_FRAC = 0.004 # Douglas-Peucker epsilon, relative to contour perimeter
MIN_VERTICES = 4      # labelme polygons need >= 3 points; keep >= 4 for stability


def segment_pores(gray: np.ndarray) -> np.ndarray:
    """Return binary mask (uint8, 0/255) where pores are white.

    Fixed threshold: pixels darker than PORE_THRESH are pores. Otsu tends to
    over-segment on histogram-equalized SEM images (splits ~50/50 by design),
    so a fixed low threshold gives more realistic 5-30% porosity.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, PORE_THRESH, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    return th


def mask_to_polygons(mask: np.ndarray) -> list[list[list[float]]]:
    """Extract contour polygons from a binary mask."""
    h, w = mask.shape
    max_area = h * w * MAX_AREA_RATIO
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys: list[list[list[float]]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > max_area:
            continue
        eps = POLY_EPS_FRAC * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < MIN_VERTICES:
            continue
        polys.append([[float(p[0][0]), float(p[0][1])] for p in approx])
    return polys


def build_labelme_json(image_name: str, image_size: tuple[int, int],
                       polygons: list[list[list[float]]]) -> dict:
    h, w = image_size
    shapes = [{
        "label": LABEL,
        "points": poly,
        "group_id": None,
        "description": "",
        "shape_type": "polygon",
        "flags": {},
        "mask": None,
    } for poly in polygons]
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
    }


def process_file(png_path: str) -> tuple[int, int]:
    img = np.array(Image.open(png_path).convert("L"))
    mask = segment_pores(img)
    polys = mask_to_polygons(mask)
    payload = build_labelme_json(os.path.basename(png_path), img.shape, polys)
    json_path = os.path.splitext(png_path)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return len(polys), int(mask.sum() // 255)


def main():
    files = sorted(glob.glob(os.path.join(SRC_DIR, "*.png")))
    print(f"[info] annotating {len(files)} images")
    total_polys = 0
    for i, fp in enumerate(files, 1):
        n_poly, n_px = process_file(fp)
        total_polys += n_poly
        if i <= 5 or i % 50 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] {os.path.basename(fp)}  polys={n_poly}  pore_px={n_px}")
    print(f"[done] wrote {len(files)} JSON files, {total_polys} polygons total "
          f"(avg {total_polys / max(len(files), 1):.1f} per image)")


if __name__ == "__main__":
    main()
