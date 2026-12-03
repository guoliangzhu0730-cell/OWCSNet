# to_nnunet.py
# -*- coding: utf-8 -*-
"""
cement_dataset_v3  ->  nnU-Net v2 raw 格式 (2D, 单通道 PNG).

用于在 Linux/WSL2 上跑 nnU-Net 与 U-Mamba 基线, 与本文其余模型对比.

关键设计: 划分锁定
  nnU-Net 默认对 imagesTr 自行做 5-fold 交叉验证. 为使结果与本文其余
  模型可比, 本脚本在导出数据的同时生成 splits_final.json, 把 fold 0
  强制设为本文的划分. 训练时**只能跑 fold 0**.

划分来源 (--split):
  main    ImageSets/Segmentation/train_split.txt (519) + val.txt (132)
          与本文表 4 其余各行完全一致.
          注意: 该划分为图块级随机, 存在母图级泄漏 —— val 的 49 个母图中
          有 47 个的其他图块出现在 train. 同母图图块是同一张 SEM 图的
          非重叠裁块, 相关性高, 故该划分下的指标偏乐观.
  grouped ImageSets/umamba/train.txt (534) + val.txt (117)
          按母图分组, train/val 母图无重叠, 无上述泄漏.

两份划分的验证集不同, 指标不可直接并排比较. 选哪份取决于论文的口径决定.

用法 (在 Windows 或 WSL2 均可):
  python to_nnunet.py --split main
  python to_nnunet.py --split grouped --dataset_id 2 --dataset_name CementPoreGrouped
"""
import argparse
import json
import os
import shutil
import sys

DATA_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "cement_dataset_v3",
)

SPLIT_FILES = {
    "main": ("ImageSets/Segmentation/train_split.txt", "ImageSets/Segmentation/val.txt"),
    "grouped": ("ImageSets/umamba/train.txt", "ImageSets/umamba/val.txt"),
}


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLIT_FILES), default="main")
    ap.add_argument("--data_root", default=DATA_ROOT)
    ap.add_argument("--out_root", default=None,
                    help="nnUNet_raw 目录, 默认 <数据集同级>/nnUNet_raw")
    ap.add_argument("--dataset_id", type=int, default=1)
    ap.add_argument("--dataset_name", default="CementPore")
    args = ap.parse_args()

    root = args.data_root
    out_root = args.out_root or os.path.join(os.path.dirname(root), "nnUNet_raw")
    ds_dir = os.path.join(out_root, f"Dataset{args.dataset_id:03d}_{args.dataset_name}")

    tr_file, va_file = SPLIT_FILES[args.split]
    train_ids = read_ids(os.path.join(root, tr_file))
    val_ids = read_ids(os.path.join(root, va_file))

    overlap = set(train_ids) & set(val_ids)
    if overlap:
        sys.exit(f"错误: train/val 有 {len(overlap)} 个图块重复, 划分文件有问题")

    img_out = os.path.join(ds_dir, "imagesTr")
    lbl_out = os.path.join(ds_dir, "labelsTr")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    # nnU-Net 在 imagesTr 上做交叉验证, 因此 train 与 val 图块都要导出,
    # 由 splits_final.json 区分二者.
    all_ids = train_ids + val_ids
    for i in all_ids:
        src_img = os.path.join(root, "JPEGImages", "normal", i + ".png")
        src_lbl = os.path.join(root, "SegmentationClass", i + ".png")
        for p in (src_img, src_lbl):
            if not os.path.isfile(p):
                sys.exit(f"错误: 缺文件 {p}")
        # nnU-Net 命名: 图像带 _0000 通道后缀, 标签不带
        shutil.copy(src_img, os.path.join(img_out, i + "_0000.png"))
        shutil.copy(src_lbl, os.path.join(lbl_out, i + ".png"))

    # channel_names 取 "R" 只是占位名. 已核对本仓库
    # nnunetv2/preprocessing/normalization/map_channel_name_to_normalization.py:
    # 映射表只认 CT / noNorm / zscore / rescale_to_0_1 / rgb_to_0_1 五个键,
    # 未命中时回落到 ZScoreNormalization. 故 "R" 实际走的是**逐图 z-score**,
    # 而非除以 255, 与本文 ToTensor + ImageNet 固定均值方差的口径不同.
    # 此处不改成 rescale_to_0_1: nnU-Net 的价值在于其自配置流水线, 强行替换
    # 预处理反而破坏其设计; 该差异连同 1000 轮 / TTA 一并作为协议差异在正文脚注说明.
    dataset_json = {
        "channel_names": {"0": "R"},
        "labels": {"background": 0, "pore": 1},
        "numTraining": len(all_ids),
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
        "description": f"Oil-well cement SEM pore segmentation, split={args.split}",
    }
    with open(os.path.join(ds_dir, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2, ensure_ascii=False)

    # 单折, 锁定本文划分. 训练时只跑 fold 0.
    splits = [{"train": train_ids, "val": val_ids}]
    sp_path = os.path.join(ds_dir, "splits_final.json")
    with open(sp_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print(f"完成: {ds_dir}")
    print(f"  划分来源: {args.split}  train={len(train_ids)}  val={len(val_ids)}")
    print(f"  imagesTr: {len(all_ids)} 张,  labelsTr: {len(all_ids)} 张")
    print()
    print("下一步 (必须按顺序):")
    print(f"  1) nnUNetv2_plan_and_preprocess -d {args.dataset_id} --verify_dataset_integrity")
    print(f"  2) 把 {os.path.basename(sp_path)} 复制到")
    print(f"     $nnUNet_preprocessed/Dataset{args.dataset_id:03d}_{args.dataset_name}/splits_final.json")
    print("     覆盖 nnU-Net 自动生成的 5 折文件. 顺序不能反, 否则会被覆盖回去.")
    print(f"  3) nnUNetv2_train {args.dataset_id} 2d 0 -tr nnUNetTrainerUMambaBot   # 只跑 fold 0")


if __name__ == "__main__":
    main()
