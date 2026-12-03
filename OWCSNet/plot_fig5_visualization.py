# -*- coding: utf-8 -*-
"""
画图 5: 分割结果可视化对比.
选 4 张验证集样本, 每行 = [原图, GT, U-Net(VGG), DeepLabV3+ MobileNet, OWCSNet].
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import torch

# 中文字体
for f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 加载模型
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import network
from predict import (
    _torch_load_compat,
    strip_module_prefix,
    infer_separable_conv_from_ckpt,
    preprocess_pil,
)

# ---------------- 配置 ----------------
DATA_ROOT = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
JPEG_DIR = DATA_ROOT / "JPEGImages" / "normal"
MASK_DIR = DATA_ROOT / "SegmentationClass"
FIG_OUT = HERE / "figures" / "fig5_segmentation_visualization.png"

MODELS = [
    {
        "name": "U-Net (VGG)",
        "short": "UNetVGG",
        "model": "unet_vgg",
        "use_haam": False,
        "ckpt": HERE / "run" / "train" / "exp30" / "weights" / "best_unet_vgg_os16_num2.pth",
        "color": "#EF5350",  # 红
    },
    {
        "name": "U-Net MobileNetV2",
        "short": "UNetMobile",
        "model": "unet_mobilenet",
        "use_haam": False,
        "ckpt": HERE / "run" / "train" / "exp21" / "weights" / "best_unet_mobilenet_os16_num2.pth",
        "color": "#FF9800",  # 橙
    },
    {
        "name": "U-Net ResNet50",
        "short": "UNetResNet",
        "model": "unet_resnet50",
        "use_haam": False,
        "ckpt": HERE / "run" / "train" / "exp27" / "weights" / "best_unet_resnet50_os16_num2.pth",
        "color": "#AB47BC",  # 紫
    },
    {
        "name": "DeepLabV3+ MobileNetV2",
        "short": "DeepLabMobile",
        "model": "deeplabv3plus_mobilenet",
        "use_haam": False,
        "ckpt": HERE / "run" / "train" / "exp1" / "weights" / "best_deeplabv3plus_mobilenet_os16_num2.pth",
        "color": "#29B6F6",  # 蓝
    },
    {
        "name": "DeepLabV3+ ResNet50",
        "short": "DeepLabResNet",
        "model": "deeplabv3plus_resnet50",
        "use_haam": False,
        "ckpt": HERE / "run" / "train" / "exp24" / "weights" / "best_deeplabv3plus_resnet50_os16_num2.pth",
        "color": "#00ACC1",  # 青
    },
    {
        "name": "OWCSNet (Ours)",
        "short": "OWCSNet",
        "model": "unet_resnet50",
        "use_haam": True,
        "ckpt": HERE / "run" / "train" / "exp31" / "weights" / "best_unet_resnet50_os16_num2.pth",
        "color": "#2E7D32",  # 绿
    },
]

NUM_CLASSES = 2
OUTPUT_STRIDE = 16

# 9 张样本: 3 类 (ESP30/FA15ESP15/FA30) × 3 温度 (25C/50C/80C), 每组孔隙率最低
SAMPLES = [
    "ESP30_25C_ESP-6_m500_q72_v0_orig",                       # 17.26%
    "ESP30_50C_ESP30-7d-50-52_m2064_q4_v0_orig",              # 31.60%
    "ESP30_80C_ESP307D80-1_m3281_q0_v0_orig",                 # 47.32%
    "FA15ESP15_25C_FAESP15-2_m500_q77_v0_orig",               # 18.95%
    "FA15ESP15_50C_FA15ESP15-7d-50-8_m2000_q0_v0_orig",       # 36.69%
    "FA15ESP15_80C_FA15ESP157D80-10000007_m529_q26_v0_orig",  # 28.64%
    "FA30_25C_FA-4_m1000_q32_v0_orig",                        # 23.39%
    "FA30_50C_FA30-7d-50-2_m2000_q0_v0_orig",                 # 46.41%
    "FA30_80C_FA307D80-30000001_m507_q119_v0_orig",           # 22.83%
]

# 单独保存预测图的输出目录 (供用户自行组图)
PRED_OUT_DIR = HERE / "figures" / "fig5_predictions"


def build_model(model_name: str, device: torch.device):
    """构建模型 + 加载权重."""
    # 找到对应配置
    cfg = next(m for m in MODELS if m["model"] == model_name)
    ckpt_path = cfg["ckpt"]
    ckpt = _torch_load_compat(ckpt_path, map_location="cpu")
    sep = infer_separable_conv_from_ckpt(ckpt)

    model_fn = network.modeling.__dict__[model_name]
    import inspect
    sig = inspect.signature(model_fn)
    kwargs = {
        "num_classes": NUM_CLASSES,
        "output_stride": OUTPUT_STRIDE,
        "pretrained_backbone": False,
        "use_haam": cfg.get("use_haam", False),
        "separable_conv": sep,
    }
    safe = {k: v for k, v in kwargs.items() if k in sig.parameters}
    model = model_fn(**safe)

    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    state = strip_module_prefix(state)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict(model, pil_img: Image.Image, device) -> np.ndarray:
    x = preprocess_pil(pil_img).to(device)
    logits = model(x)
    if isinstance(logits, dict):
        logits = logits["out"]
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred


def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def overlay(rgb: np.ndarray, mask: np.ndarray, color, alpha: float = 0.55) -> np.ndarray:
    """彩色 overlay: mask==1 处叠加 color (hex 或 RGB tuple)."""
    if isinstance(color, str):
        color = hex_to_rgb(color)
    out = rgb.copy().astype(np.float32)
    m = mask == 1
    out[m] = out[m] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def save_individual(stem: str, tag: str, img: np.ndarray, sub: Path):
    """保存单张 PNG: stem_tag.png"""
    sub.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(sub / f"{stem}_{tag}.png")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 构建所有模型
    models = {}
    for m in MODELS:
        print(f"Loading {m['name']}...")
        models[m["short"]] = build_model(m["model"], device)

    PRED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[dir] 单张预测输出: {PRED_OUT_DIR}")

    fg_color = (255, 0, 0)  # 红色 = GT 孔隙

    for stem in SAMPLES:
        img_path = JPEG_DIR / f"{stem}.png"
        mask_path = MASK_DIR / f"{stem}.png"
        if not img_path.exists() or not mask_path.exists():
            print(f"[skip] missing: {stem}")
            continue

        pil_img = Image.open(img_path).convert("RGB")
        gt_mask = np.array(Image.open(mask_path))
        if gt_mask.max() > 1:
            gt_mask = (gt_mask > 127).astype(np.uint8)
        rgb = np.array(pil_img).astype(np.uint8)

        # 保存原图 + GT (overlay + 纯 mask)
        save_individual(stem, "image", rgb, PRED_OUT_DIR / "images")
        save_individual(stem, "gt_overlay", overlay(rgb, gt_mask, fg_color), PRED_OUT_DIR / "gt")
        save_individual(stem, "gt_mask", (gt_mask * 255).astype(np.uint8), PRED_OUT_DIR / "gt")

        # 各模型预测
        for m in MODELS:
            short = m["short"]
            pred = predict(models[short], pil_img, device)
            # overlay (用模型专属颜色)
            ov = overlay(rgb, pred, m["color"])
            save_individual(stem, f"{short}_overlay", ov, PRED_OUT_DIR / short)
            # 纯 mask (0/255)
            save_individual(stem, f"{short}_mask", (pred * 255).astype(np.uint8), PRED_OUT_DIR / short)
            print(f"  [{short}] {stem}  pred pore ratio = {pred.sum()/pred.size*100:.2f}%")

    # 同时画组合图 (9 行 × 8 列: 原图 + GT + 6 模型)
    n_rows = len(SAMPLES)
    n_cols = 2 + len(MODELS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["原图", "GT"] + [m["name"] for m in MODELS]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=9, fontweight="bold")

    for i, stem in enumerate(SAMPLES):
        img_path = JPEG_DIR / f"{stem}.png"
        mask_path = MASK_DIR / f"{stem}.png"
        if not img_path.exists() or not mask_path.exists():
            continue
        pil_img = Image.open(img_path).convert("RGB")
        gt_mask = np.array(Image.open(mask_path))
        if gt_mask.max() > 1:
            gt_mask = (gt_mask > 127).astype(np.uint8)
        rgb = np.array(pil_img).astype(np.uint8)

        axes[i, 0].imshow(rgb)
        axes[i, 1].imshow(overlay(rgb, gt_mask, fg_color))
        for j, m in enumerate(MODELS):
            short = m["short"]
            pred = predict(models[short], pil_img, device)
            axes[i, 2 + j].imshow(overlay(rgb, pred, m["color"]))

        sample_label = stem.replace("_v0_orig", "")
        if len(sample_label) > 35:
            sample_label = sample_label[:32] + "..."
        axes[i, 0].set_ylabel(sample_label, fontsize=7, rotation=0,
                              labelpad=80, va="center", ha="right")
        for j in range(n_cols):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_OUT, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] {FIG_OUT.name}")
    print(f"[done] 组合图: {FIG_OUT}")
    print(f"[done] 单张图: {PRED_OUT_DIR}")


if __name__ == "__main__":
    main()
