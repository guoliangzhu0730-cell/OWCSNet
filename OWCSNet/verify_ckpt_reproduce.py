# verify_ckpt_reproduce.py
# -*- coding: utf-8 -*-
"""
用旧 checkpoint 在当前源码上复现其训练时记录的 best mIoU.

目的: network/unet_resnet.py 与 utils/engine.py 在 exp38/exp39 之后被修改
(加入 SE/CBAM 分支), 导致新旧实验的 src_md5 不同. 本脚本验证该改动对
haam / none 通路是否行为中性: 若旧权重能严格加载 (strict=True) 且复现的
mIoU 与 metrics.csv 中记录的 best 值一致, 则两批实验可比.

用 CPU 运行, 避免占用正在训练的 GPU 显存.
"""
import argparse
import csv
import os

import torch
import torch.nn as nn

from utils.engine import build_loaders, build_metrics, validate
import network


def logged_best(exp_dir):
    rows = list(csv.DictReader(open(os.path.join(exp_dir, "metrics.csv"))))
    b = max(rows, key=lambda r: float(r["val_miou"]))
    return float(b["val_miou"]), int(b["epoch"])


def main(exp, attn, data_root, split_dir, image_subdir):
    exp_dir = os.path.join("run", "train", exp)
    ckpt_path = os.path.join(exp_dir, "weights", "best_unet_resnet50_os16_num2.pth")

    opts = argparse.Namespace(
        data_root=data_root, image_subdir=image_subdir,
        train_image_set="train_split", train_image_subdir="",
        split_dir=split_dir, num_classes=2, crop_size=512, crop_val=False,
        batch_size=8, val_batch_size=1, loss_type="cross_entropy",
    )
    _, val_dst, _, val_loader = build_loaders(opts)
    print(f"[Data] val set = {len(val_dst)}")

    model = network.modeling.unet_resnet50(
        num_classes=2, output_stride=16, pretrained_backbone=False, attn=attn)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state"]
    # 训练时用 DataParallel 包裹, 键名带 module. 前缀
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    # 严格加载: 任何键名或形状不一致都会抛异常
    model.load_state_dict(sd, strict=True)
    print(f"[Load] strict=True OK  ({len(sd)} keys)")
    print(f"[Load] ckpt best_score = {ckpt.get('best_score')}")

    # DataParallel 在无可见 GPU 时无法构造; 权重已剥离 module. 前缀, 直接用裸模型.
    # validate 只调用 model(images), 与是否包裹 DataParallel 无关.
    device = torch.device("cpu")
    model = model.to(device).eval()

    score = validate(opts=opts, model=model, loader=val_loader, device=device,
                     metrics=build_metrics(opts), criterion=None)

    got = score["Mean IoU"]
    want, ep = logged_best(exp_dir)
    print(f"\n[{exp}] attn={attn}")
    print(f"  metrics.csv best = {want:.10f}  (epoch {ep})")
    print(f"  当前源码复现值   = {got:.10f}")
    print(f"  差值             = {abs(got - want):.2e}")
    # 判据 1e-4: 训练时的记录值在 GPU 上算得, 本脚本在 CPU 上复算, 浮点运算
    # 顺序不同会带来 ~1e-6 量级的差异, 属数值噪声. 真正的结构性改动 (注意力
    # 是否生效、作用位置变化) 会造成 1e-3 以上的偏移, 与噪声相差三个数量级.
    print("  结论: " + ("一致 (差异在 CPU/GPU 浮点噪声量级), 改动对该通路行为中性"
                        if abs(got - want) < 1e-4 else "不一致, 改动影响了该通路"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--attn", required=True, choices=["none", "haam"])
    p.add_argument("--data_root", type=str,
                   default=r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
    p.add_argument("--split_dir", type=str, default="Segmentation")
    p.add_argument("--image_subdir", type=str, default="normal")
    a = p.parse_args()
    main(a.exp, a.attn, a.data_root, a.split_dir, a.image_subdir)
