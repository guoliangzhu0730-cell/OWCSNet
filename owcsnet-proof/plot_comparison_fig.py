# -*- coding: utf-8 -*-
"""plot_comparison_fig.py —— 生成"图14"式分割预测对比图.

每行 = 一张验证集样本, 列 = [原图, GT, OWCSNet, TransUNet, Swin-Unet, Attention U-Net,
UNet++, DeepLabV3+(R50), FCN, U-Net(VGG)] 的预测 overlay.
所有模型用 umamba 划分训练的权重.
"""
import os, sys, inspect
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import torch

CEMSNET = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet"
sys.path.insert(0, CEMSNET)
import network
from predict import _torch_load_compat, strip_module_prefix, preprocess_pil

for f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
CTRAIN = Path(CEMSNET) / "run" / "train"
DATA_ROOT = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
JPEG_DIR = DATA_ROOT / "JPEGImages" / "normal"
MASK_DIR = DATA_ROOT / "SegmentationClass"
OUT_DIR = HERE / "comparison_preds"
FIG_OUT = HERE / "fig_comparison.png"

NUM_CLASSES = 2
OUTPUT_STRIDE = 16
IMG_SIZE = 512

# 模型: (显示名, 模型名, 构建参数, ckpt 路径, 颜色)
MODELS = [
    ("OWCSNet (Ours)",  "unet_resnet50", {"attn": "haam"}, CTRAIN / "exp50" / "weights" / "best_unet_resnet50_os16_num2.pth", "#2E7D32"),
    ("TransUNet",       "transunet",     {}, CTRAIN / "exp61" / "weights" / "best_transunet_os16_num2.pth", "#7B1FA2"),
    ("Swin-Unet",       "swin_unet",     {}, CTRAIN / "exp59" / "weights" / "best_swin_unet_os16_num2.pth", "#F57C00"),
    ("Attention U-Net", "unet_resnet50", {"attn": "ag"}, CTRAIN / "exp60" / "weights" / "best_unet_resnet50_os16_num2.pth", "#00897B"),
    ("UNet++",          "unetpp_resnet50", {}, CTRAIN / "exp63" / "weights" / "best_unetpp_resnet50_os16_num2.pth", "#5D4037"),
    ("DeepLabV3+ (R50)", "deeplabv3plus_resnet50", {"use_haam": False}, CTRAIN / "exp55" / "weights" / "best_deeplabv3plus_resnet50_os16_num2.pth", "#1565C0"),
    ("FCN+R50",         "fcn_resnet50",  {}, CTRAIN / "exp67" / "weights" / "best_fcn_resnet50_os16_num2.pth", "#6D4C41"),
    ("U-Net (VGG16)",   "unet_vgg",      {}, CTRAIN / "exp69" / "weights" / "best_unet_vgg_os16_num2.pth", "#BDBDBD"),
]

# 直接指定 8 个样本 (stem = 文件名去掉 .png)
# 每个样本需在 JPEGImages/normal/ 有图、SegmentationClass/ 有同名 mask
SAMPLES = [
    "ESP30_25C_ESP-4_m3000_q0_v0_orig",              # ← 换你的
    "FA15ESP15_25C_FAESP15-3_m2000_q7_v0_orig",    # ← 换你的
    "FA15ESP15_25C_FAESP15-3_m2000_q10_v0_orig",     # ← 换你的
    "FA15ESP15_50C_FA15ESP15-7d-50-2_m2007_q0_v0_orig",  # ← 换你的
    "FA15ESP15_80C_FA15ESP157D80-7_m904_q0_v0_orig",     # ← 换你的
    "ESP30_25C_ESP-8_m1000_q5_v0_orig",                # ← 换你的
    "FA30_50C_FA30-7d-50-7_m2007_q0_v0_orig",        # ← 换你的
    "FA15ESP15_25C_FAESP15-3_m2000_q1_v0_orig",   # ← 换你的
]




def build_model(model_name, extra, device):
    fn = network.modeling.__dict__[model_name]
    kwargs = dict(num_classes=NUM_CLASSES, output_stride=OUTPUT_STRIDE, pretrained_backbone=False)
    kwargs.update(extra)
    sig = inspect.signature(fn)
    safe = {k: v for k, v in kwargs.items() if k in sig.parameters}
    model = fn(**safe)
    return model


def load_pred_model(model_name, extra, ckpt_path, device):
    model = build_model(model_name, extra, device)
    ck = _torch_load_compat(str(ckpt_path), map_location="cpu")
    sd = ck.get("model_state", ck) if isinstance(ck, dict) else ck
    sd = strip_module_prefix(sd)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, pil_img, device):
    x = preprocess_pil(pil_img).to(device)
    logits = model(x)
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def overlay(rgb, mask, color, alpha=0.5):
    c = hex_to_rgb(color) if isinstance(color, str) else color
    out = rgb.astype(np.float32)
    m = mask == 1
    out[m] = out[m] * (1 - alpha) + np.array(c, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    pred_models = []
    for name, mname, extra, ck, color in MODELS:
        print(f"Loading {name} ...")
        pred_models.append((name, mname, load_pred_model(mname, extra, ck, device), color))

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_rows = len(SAMPLES)
    n_cols = 2 + len(pred_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["原图(灰度)", "GT(人工)"] + [n for n, _, _, _ in pred_models]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=8, fontweight="bold")

    for i, stem in enumerate(SAMPLES):
        img_path = JPEG_DIR / f"{stem}.png"
        mask_path = MASK_DIR / f"{stem}.png"
        if not img_path.exists() or not mask_path.exists():
            print(f"[skip] {stem} 缺文件")
            continue
        pil = Image.open(img_path).convert("L")   # 灰度
        gt = np.array(Image.open(mask_path))
        if gt.max() > 1:
            gt = (gt > 127).astype(np.uint8)
        gray = np.array(pil).astype(np.uint8)

        # 原图灰度 + GT 黑白 + 各模型黑白 (白=孔隙)
        axes[i, 0].imshow(gray, cmap="gray")
        axes[i, 1].imshow(gt * 255, cmap="gray", vmin=0, vmax=255)
        for j, (name, mname, model, color) in enumerate(pred_models):
            pred = predict(model, pil, device)
            axes[i, 2 + j].imshow(pred * 255, cmap="gray", vmin=0, vmax=255)

        lbl = stem.replace("_v0_orig", "")
        axes[i, 0].set_ylabel(lbl[:26] + ("..." if len(lbl) > 26 else ""), fontsize=6,
                             rotation=0, labelpad=60, va="center", ha="right")
        for j in range(n_cols):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.tight_layout()
    fig.savefig(FIG_OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] 组合图: {FIG_OUT}")


if __name__ == "__main__":
    main()
