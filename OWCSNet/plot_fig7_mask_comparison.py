# -*- coding: utf-8 -*-
"""
画图 7: OWCSNet 与 DeepLabV3+ / U-Net / Swin-Unet 的预测 mask 可视化对比.

两张图:
  fig7_mask_comparison.png  9 行 x 6 列 = [原图, GT, 4 个模型], 孔隙统一红色叠加,
                            颜色一致才能直接比形状.
  fig7_error_map.png        9 行 x 4 列 = 4 个模型的误差图 (TP 灰 / FP 红 / FN 蓝),
                            用来看"错在哪", 单色叠加图看不出来.

checkpoint 选取与正文表 5 / 表 4 一致, 全部为 seed 20260804, main 划分 (519/132),
100 轮, 且已用 eval_pore_iou.py 逐个复算验证 (strict=True 加载 + 复现 metrics.csv
的 best mIoU, 见 pore_iou_fig7.json):
  exp28  OWCSNet (U-Net+ResNet50+HAAM)  mIoU 0.9275  IoU_孔隙 0.9234
  exp36  Swin-Unet                      mIoU 0.9300  IoU_孔隙 0.9258
  exp24  DeepLabV3+ ResNet50            mIoU 0.9219  IoU_孔隙 0.9182
  exp30  U-Net (VGG16)                  mIoU 0.8286  IoU_孔隙 0.8193

9 个样本均已核对属于 val.txt, 不在 train_split.txt 中.
预处理与 crop_val=False 时的验证集变换等价 (ToTensor + ImageNet 标准化, 原图尺寸),
因此图上的预测与表格里的数字来自同一次前向口径.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

import torch

for f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import network
from predict import _torch_load_compat, strip_module_prefix, preprocess_pil

DATA_ROOT = Path(r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
JPEG_DIR = DATA_ROOT / "JPEGImages" / "normal"
MASK_DIR = DATA_ROOT / "SegmentationClass"
SPLIT_DIR = DATA_ROOT / "ImageSets" / "Segmentation"
FIG_DIR = HERE / "figures"
PRED_DIR = FIG_DIR / "fig7_predictions"

NUM_CLASSES = 2
OUTPUT_STRIDE = 16

# 顺序 = 正文表 5 的呈现顺序 (由弱到强), OWCSNet 放最后便于与 GT 两端对读
MODELS = [
    {"name": "U-Net (VGG16)",      "short": "UNetVGG",       "model": "unet_vgg",
     "attn": "none", "exp": "exp30", "w": "best_unet_vgg_os16_num2.pth"},
    {"name": "DeepLabV3+ ResNet50", "short": "DeepLabResNet", "model": "deeplabv3plus_resnet50",
     "attn": "none", "exp": "exp24", "w": "best_deeplabv3plus_resnet50_os16_num2.pth"},
    {"name": "Swin-Unet",           "short": "SwinUnet",      "model": "swin_unet",
     "attn": "none", "exp": "exp36", "w": "best_swin_unet_os16_num2.pth"},
    {"name": "OWCSNet (本文)",      "short": "OWCSNet",       "model": "unet_resnet50",
     "attn": "haam", "exp": "exp28", "w": "best_unet_resnet50_os16_num2.pth"},
]

# 3 组胶凝体系 x 3 个养护温度, 覆盖低倍视场 / 照明不均 / 孔隙密集等难例
SAMPLES = [
    "ESP30_25C_ESP-6_m500_q72_v0_orig",
    "ESP30_50C_ESP30-7d-50-52_m2064_q4_v0_orig",
    "ESP30_80C_ESP307D80-1_m3281_q0_v0_orig",
    "FA15ESP15_25C_FAESP15-2_m500_q77_v0_orig",
    "FA15ESP15_50C_FA15ESP15-7d-50-8_m2000_q0_v0_orig",
    "FA15ESP15_80C_FA15ESP157D80-10000007_m529_q26_v0_orig",
    "FA30_25C_FA-4_m1000_q32_v0_orig",
    "FA30_50C_FA30-7d-50-2_m2000_q0_v0_orig",
    "FA30_80C_FA307D80-30000001_m507_q119_v0_orig",
]

PORE_COLOR = (229, 57, 53)   # 红: 孔隙
FP_COLOR = (229, 57, 53)     # 红: 假正 (把基体判成孔隙)
FN_COLOR = (30, 136, 229)    # 蓝: 假负 (漏掉的孔隙)
TP_COLOR = (200, 200, 200)   # 灰: 正确命中的孔隙


def build_model(cfg, device):
    """按 eval_pore_iou.py 已验证的方式构建并 strict 加载."""
    ckpt_path = HERE / "run" / "train" / cfg["exp"] / "weights" / cfg["w"]
    ckpt = _torch_load_compat(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    state = strip_module_prefix(state)

    kwargs = dict(num_classes=NUM_CLASSES, output_stride=OUTPUT_STRIDE,
                  pretrained_backbone=False)
    if cfg["model"] == "unet_resnet50":
        kwargs["attn"] = cfg["attn"]
    else:
        kwargs["use_haam"] = (cfg["attn"] == "haam")
    model = network.modeling.__dict__[cfg["model"]](**kwargs)
    model.load_state_dict(state, strict=True)  # 配置对不上会在这里直接报错
    return model.to(device).eval()


@torch.no_grad()
def predict(model, pil_img, device):
    logits = model(preprocess_pil(pil_img).to(device))
    if isinstance(logits, dict):
        logits = logits["out"]
    return torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)


def overlay(rgb, mask, color, alpha=0.55):
    out = rgb.astype(np.float32).copy()
    m = mask == 1
    out[m] = out[m] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def error_map(rgb, pred, gt, alpha=0.65):
    """TP 灰 / FP 红 / FN 蓝, 背景保留原图灰度."""
    out = rgb.astype(np.float32).copy()
    for m, c in ((pred & gt, TP_COLOR), (pred & ~gt, FP_COLOR), (~pred & gt, FN_COLOR)):
        mb = m.astype(bool)
        out[mb] = out[mb] * (1 - alpha) + np.array(c, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def iou_pore(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / union if union else float("nan")


def check_split():
    """样本必须全在 val, 不在 train_split. 拿训练图做定性图是硬伤."""
    val = set((SPLIT_DIR / "val.txt").read_text().split())
    tr = set((SPLIT_DIR / "train_split.txt").read_text().split())
    bad = [s for s in SAMPLES if s not in val or s in tr]
    if bad:
        raise RuntimeError(f"以下样本不在验证集或落在训练集中: {bad}")
    print(f"[split] 9 个样本均属 val ({len(val)} 张), 无一在 train_split ({len(tr)} 张)")


def strip_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)


def main():
    check_split()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    models = {}
    for m in MODELS:
        models[m["short"]] = build_model(m, device)
        print(f"[load] {m['name']:<22} <- {m['exp']}")

    # 一次前向, 两张图共用
    data = {}
    for stem in SAMPLES:
        pil = Image.open(JPEG_DIR / f"{stem}.png").convert("RGB")
        gt = np.array(Image.open(MASK_DIR / f"{stem}.png"))
        if gt.max() > 1:
            gt = (gt > 127).astype(np.uint8)
        rgb = np.array(pil).astype(np.uint8)
        preds = {m["short"]: predict(models[m["short"]], pil, device) for m in MODELS}
        data[stem] = (rgb, gt, preds)
        ious = "  ".join(f"{m['short']}={iou_pore(preds[m['short']], gt):.3f}" for m in MODELS)
        print(f"[pred] {stem[:44]:<44} IoU_孔隙: {ious}")

    # 单张 PNG 导出 (便于自行重排版)
    for stem, (rgb, gt, preds) in data.items():
        (PRED_DIR / "images").mkdir(parents=True, exist_ok=True)
        (PRED_DIR / "gt").mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(PRED_DIR / "images" / f"{stem}.png")
        Image.fromarray((gt * 255).astype(np.uint8)).save(PRED_DIR / "gt" / f"{stem}_gt_mask.png")
        for m in MODELS:
            d = PRED_DIR / m["short"]
            d.mkdir(parents=True, exist_ok=True)
            p = preds[m["short"]]
            Image.fromarray((p * 255).astype(np.uint8)).save(d / f"{stem}_mask.png")
            Image.fromarray(overlay(rgb, p, PORE_COLOR)).save(d / f"{stem}_overlay.png")
            Image.fromarray(error_map(rgb, p.astype(bool), gt.astype(bool))).save(
                d / f"{stem}_error.png")

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 图 7: 叠加对比 ----
    cols = ["原图", "人工标注 (GT)"] + [m["name"] for m in MODELS]
    fig, axes = plt.subplots(len(SAMPLES), len(cols),
                             figsize=(2.6 * len(cols), 2.6 * len(SAMPLES)))
    for j, t in enumerate(cols):
        axes[0, j].set_title(t, fontsize=11, fontweight="bold", pad=8)
    for i, stem in enumerate(SAMPLES):
        rgb, gt, preds = data[stem]
        axes[i, 0].imshow(rgb)
        axes[i, 1].imshow(overlay(rgb, gt, PORE_COLOR))
        for j, m in enumerate(MODELS):
            p = preds[m["short"]]
            axes[i, 2 + j].imshow(overlay(rgb, p, PORE_COLOR))
            axes[i, 2 + j].set_xlabel(f"IoU$_p$ = {iou_pore(p, gt):.3f}", fontsize=9)
        label = stem.replace("_v0_orig", "").split("_")
        axes[i, 0].set_ylabel(f"{label[0]}\n{label[1]}", fontsize=9, rotation=0,
                              labelpad=26, va="center", ha="right")
        for j in range(len(cols)):
            strip_axes(axes[i, j])
    plt.tight_layout()
    out1 = FIG_DIR / "fig7_mask_comparison.png"
    plt.savefig(out1, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] {out1}")

    # ---- 图 7b: 误差图 ----
    fig, axes = plt.subplots(len(SAMPLES), len(MODELS),
                             figsize=(2.6 * len(MODELS), 2.6 * len(SAMPLES)))
    for j, m in enumerate(MODELS):
        axes[0, j].set_title(m["name"], fontsize=11, fontweight="bold", pad=8)
    for i, stem in enumerate(SAMPLES):
        rgb, gt, preds = data[stem]
        gtb = gt.astype(bool)
        for j, m in enumerate(MODELS):
            p = preds[m["short"]].astype(bool)
            axes[i, j].imshow(error_map(rgb, p, gtb))
            fp = (p & ~gtb).sum() / gtb.size * 100
            fn = (~p & gtb).sum() / gtb.size * 100
            axes[i, j].set_xlabel(f"FP {fp:.2f}%   FN {fn:.2f}%", fontsize=9)
            strip_axes(axes[i, j])
        label = stem.replace("_v0_orig", "").split("_")
        axes[i, 0].set_ylabel(f"{label[0]}\n{label[1]}", fontsize=9, rotation=0,
                              labelpad=26, va="center", ha="right")
    handles = [Patch(facecolor=np.array(TP_COLOR) / 255, label="TP 正确识别的孔隙"),
               Patch(facecolor=np.array(FP_COLOR) / 255, label="FP 误判为孔隙"),
               Patch(facecolor=np.array(FN_COLOR) / 255, label="FN 漏检的孔隙")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, -0.012))
    plt.tight_layout(rect=(0, 0.015, 1, 1))
    out2 = FIG_DIR / "fig7_error_map.png"
    plt.savefig(out2, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] {out2}")
    print(f"[ok] 单张导出: {PRED_DIR}")


if __name__ == "__main__":
    main()
