# train_fixmatch.py
# -*- coding: utf-8 -*-
"""
FixMatch 半监督训练脚本 (CemSNet Phase 3).

论文 Sec 3.1: 基于 FixMatch 的强-弱一致性半监督学习, 结合 CutMix 生成伪标签,
只用高置信度伪标签训练.

流程 (每个 iteration):
  1. 有标注 batch (x_l, y_l): weak aug -> model -> CE loss (监督)
  2. 无标注 batch (x_u_weak, x_u_strong): 同一张图的两个增强版本
     a. x_u_weak -> model (no_grad) -> softmax -> pseudo_label + confidence mask
     b. CutMix(x_u_strong, pseudo_label, mask) -> 混合图 + 混合伪标签 + 混合 mask
     c. x_u_strong_mixed -> model -> CE loss (只在高置信度像素上)
  3. loss = loss_l + lambda_u * loss_u

超参 (FixMatch 常用默认):
  - threshold = 0.95  (置信度阈值)
  - lambda_u  = 1.0   (无监督损失权重)
  - mu        = 1     (无标注 batch / 有标注 batch, 受显存限制)
  - cutmix_alpha = 1.0 (Beta 分布参数)

用法:
  cd D:\\MachineLearning\\Deeplearning\\水泥图像分割数据集\\CemSNet
  python train_fixmatch.py --use_haam --epochs 50 --batch_size 8

预期: mIoU 从 Phase 2 的 0.9014 提升到 ~0.92 (论文 CemSNet 完整版).
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import data
from tqdm import tqdm

import network
from utils.engine import (
    setup_device_and_seed, resolve_num_classes,
    build_model, build_metrics, build_optimizer, build_scheduler,
    build_criterion, save_checkpoint, validate,
    restore_from_checkpoint, format_seg_metrics_line,
)
from utils.create_exp_folder import create_exp_folder
from utils.seg_metrics_logger import SegMetricsLogger
from train import dump_run_config, fmt_hms
from utils.voc import VOCSegmentation
from utils import ext_transforms as et
from utils.fixmatch_dataset import UnlabeledDataset, FixMatchTransform, cutmix_segmentation


def get_labeled_dataset(opts):
    """构建有标注数据集, 用和监督训练一致的 weak augmentation."""
    train_transform = et.ExtCompose([
        et.ExtRandomScale((0.5, 2.0)),
        et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size), pad_if_needed=True),
        et.ExtRandomHorizontalFlip(),
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = et.ExtCompose([
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    split_dir = getattr(opts, "split_dir", "Segmentation")
    train_image_set = "train" if split_dir == "umamba" else "train_split"
    train_dst = VOCSegmentation(
        root=opts.data_root,
        image_set=train_image_set,
        transform=train_transform,
        image_subdir=opts.image_subdir,
        split_dir=split_dir,
    )
    val_dst = VOCSegmentation(
        root=opts.data_root,
        image_set="val",
        transform=val_transform,
        image_subdir=opts.image_subdir,
        split_dir=split_dir,
    )
    return train_dst, val_dst


def build_fixmatch_loaders(opts):
    """构建 labeled + unlabeled 两个 DataLoader."""
    if not opts.crop_val:
        opts.val_batch_size = 1

    train_dst, val_dst = get_labeled_dataset(opts)

    # 有标注 loader
    labeled_loader = data.DataLoader(
        train_dst,
        batch_size=opts.batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )
    val_loader = data.DataLoader(
        val_dst,
        batch_size=opts.val_batch_size,
        shuffle=False,
        num_workers=2,
    )

    # 无标注 loader: FixMatchTransform 返回 (weak, strong)
    fixmatch_transform = FixMatchTransform(crop_size=opts.crop_size)
    unlabeled_dst = UnlabeledDataset(
        root=opts.data_root,
        image_subdir=opts.unlabeled_subdir,
        transform=fixmatch_transform,
        file_list=getattr(opts, "unlabeled_list", "") or None,
        split_dir=getattr(opts, "split_dir", "Segmentation"),
    )
    # 无标注 batch size = mu * labeled batch size
    unlabeled_batch_size = opts.mu * opts.batch_size
    unlabeled_loader = data.DataLoader(
        unlabeled_dst,
        batch_size=unlabeled_batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )

    print(f"[Data] Labeled:   {len(train_dst)} images (normal, train_split)")
    print(f"[Data] Unlabeled: {len(unlabeled_dst)} images ({opts.unlabeled_subdir})")
    print(f"[Data] Val:       {len(val_dst)} images")
    print(f"[Data] batch_size: labeled={opts.batch_size}, unlabeled={unlabeled_batch_size}")

    return train_dst, val_dst, labeled_loader, unlabeled_loader, val_loader


def main(opts):
    resolve_num_classes(opts)
    device = setup_device_and_seed(opts)
    print(f"Device: {device}")

    train_dst, val_dst, labeled_loader, unlabeled_loader, val_loader = build_fixmatch_loaders(opts)

    exp_dir, weights_dir = create_exp_folder()
    print(f"[Folder] Experiment dir: {exp_dir}")
    print(f"[Folder] Weights dir   : {weights_dir}")
    dump_run_config(opts, exp_dir, len(train_dst), len(val_dst),
                    n_unlabeled=len(unlabeled_loader.dataset))
    metrics_logger = SegMetricsLogger(exp_dir)

    if len(labeled_loader) == 0:
        raise RuntimeError("labeled_loader 为空, 检查数据集路径或划分.")
    opts.total_itrs = opts.epochs * len(labeled_loader)

    model = build_model(opts)
    metrics = build_metrics(opts)
    optimizer = build_optimizer(opts, model)
    scheduler = build_scheduler(opts, optimizer)
    criterion = build_criterion(opts)  # CE with ignore_index=255

    model, best_score, cur_itrs, start_epoch = restore_from_checkpoint(
        opts=opts, model=model, optimizer=optimizer, scheduler=scheduler,
        train_loader=labeled_loader, device=device,
    )

    model = nn.DataParallel(model)
    model.to(device)

    # FixMatch 超参打印
    print(f"[FixMatch] threshold={opts.threshold}, lambda_u={opts.lambda_u}, "
          f"mu={opts.mu}, cutmix_alpha={opts.cutmix_alpha}, warmup={opts.warmup_epochs}")

    best_epoch = start_epoch
    best_ckpt_path = None

    t_train_start = time.time()  # 整个训练的起点，用于显示累计耗时 / ETA
    for epoch in range(start_epoch, opts.epochs):
        t_epoch_start = time.time()
        model.train()

        epoch_loss = 0.0
        epoch_loss_l = 0.0
        epoch_loss_u = 0.0
        epoch_train_pacc_num = 0
        epoch_train_pacc_den = 0
        epoch_mask_ratio = 0.0  # 平均高置信度像素比例
        epoch_mask_ratio_fg = 0.0  # 前景类(pseudo==1)伪标签中高置信度比例
        num_batches = 0

        # 无标注 loader 循环迭代器 (一个 epoch 内可能用完, 需要重置)
        unlabeled_iter = iter(unlabeled_loader)

        pbar = tqdm(
            iterable=labeled_loader,
            total=len(labeled_loader),
            desc=f"epoch {epoch + 1}/{opts.epochs}",
            ncols=110,
        )

        for images, labels in pbar:
            cur_itrs += 1
            num_batches += 1

            # 取一个无标注 batch (若用完则重置迭代器)
            try:
                x_u_weak, x_u_strong = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                x_u_weak, x_u_strong = next(unlabeled_iter)

            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)
            x_u_weak = x_u_weak.to(device, dtype=torch.float32)
            x_u_strong = x_u_strong.to(device, dtype=torch.float32)

            # lambda_u warmup: 前 warmup_epochs 轮无监督 loss 权重线性从 0 升到 lambda_u
            if epoch < opts.warmup_epochs:
                lam_u_eff = opts.lambda_u * (epoch + 1) / opts.warmup_epochs
            else:
                lam_u_eff = opts.lambda_u

            optimizer.zero_grad()

            # ===== 监督 loss (有标注) =====
            logits_l = model(images)
            loss_l = criterion(logits_l, labels)
            loss_l.backward()  # 立即反向, 释放有标注前向的激活, 节省显存

            # ===== 伪标签生成 (无梯度) =====
            with torch.no_grad():
                logits_uw = model(x_u_weak)
                probs = F.softmax(logits_uw, dim=1)
                confidence, pseudo = probs.max(dim=1)  # (B, H, W), (B, H, W)
                mask = (confidence > opts.threshold).float()  # (B, H, W)

            # ===== CutMix: 同时混合 strong 图, 伪标签, mask =====
            x_us_mixed, pseudo_mixed, mask_mixed = cutmix_segmentation(
                x_u_strong, pseudo, mask, alpha=opts.cutmix_alpha
            )

            # ===== 无监督 loss (强增强图 + 混合伪标签, 只在高置信度像素上) =====
            logits_us = model(x_us_mixed)
            # 逐像素 CE, 不做 reduction
            loss_u_pp = F.cross_entropy(logits_us, pseudo_mixed, reduction='none')  # (B, H, W)
            # 在 mask 区域内取平均
            mask_sum = mask_mixed.sum() + 1e-8
            loss_u = (loss_u_pp * mask_mixed).sum() / mask_sum
            (lam_u_eff * loss_u).backward()

            optimizer.step()
            scheduler.step()

            # ===== 统计 =====
            batch_loss = float((loss_l + lam_u_eff * loss_u).detach().cpu().numpy())
            batch_loss_l = float(loss_l.detach().cpu().numpy())
            batch_loss_u = float(loss_u.detach().cpu().numpy())
            epoch_loss += batch_loss
            epoch_loss_l += batch_loss_l
            epoch_loss_u += batch_loss_u

            with torch.no_grad():
                preds = logits_l.detach().max(dim=1)[1]
                valid = (labels != 255)
                epoch_train_pacc_den += valid.sum().item()
                epoch_train_pacc_num += ((preds == labels) & valid).sum().item()

            # 高置信度像素比例 (监控用)
            batch_mask_ratio = float(mask.mean().detach().cpu().numpy())
            epoch_mask_ratio += batch_mask_ratio
            # 前景类(pseudo==1)伪标签中高置信度比例 (CutMix 前的原始 mask/pseudo)
            with torch.no_grad():
                fg = (pseudo == 1).float()
                fg_total = fg.sum().item()
                fg_high_conf = (fg * mask).sum().item()
            batch_mask_ratio_fg = fg_high_conf / max(1.0, fg_total)
            epoch_mask_ratio_fg += batch_mask_ratio_fg

            avg_loss = epoch_loss / num_batches
            train_acc = epoch_train_pacc_num / max(1, epoch_train_pacc_den)
            avg_mask = epoch_mask_ratio / num_batches
            avg_mask_fg = epoch_mask_ratio_fg / num_batches

            pbar.set_postfix({
                "loss": f"{avg_loss:.3f}",
                "l": f"{batch_loss_l:.3f}",
                "u": f"{batch_loss_u:.3f}",
                "mk": f"{avg_mask:.2f}",
                "mkfg": f"{avg_mask_fg:.2f}",
                "PAcc": f"{train_acc:.3f}",
                "T": fmt_hms(time.time() - t_train_start),
            })

        # ===== 验证 =====
        val_score = validate(
            opts=opts, model=model, loader=val_loader, device=device,
            metrics=metrics, criterion=criterion,
            epoch=epoch + 1, total_epochs=opts.epochs,
        )
        print("Validation result: ", format_seg_metrics_line(val_score, use_color=True), "\n")

        # ------- 耗时统计：本 epoch 用时 / 累计用时 / 预计剩余 -------
        epoch_sec = time.time() - t_epoch_start
        elapsed = time.time() - t_train_start
        done = epoch + 1 - start_epoch
        eta = elapsed / done * (opts.epochs - epoch - 1)
        print(f"[Time] epoch {epoch + 1}/{opts.epochs}  本轮 {fmt_hms(epoch_sec)}  "
              f"累计 {fmt_hms(elapsed)}  预计剩余 {fmt_hms(eta)}  "
              f"预计总计 {fmt_hms(elapsed + eta)}")

        # 记录指标
        train_loss_epoch = epoch_loss / max(1, num_batches)
        train_pacc_epoch = epoch_train_pacc_num / max(1, epoch_train_pacc_den)
        lr_now = optimizer.param_groups[-1]["lr"]
        val_loss_epoch = float(val_score.get("Loss", 0.0))

        metrics_logger.log_epoch(
            epoch=epoch + 1,
            lr=lr_now,
            train_loss=train_loss_epoch,
            train_pacc=train_pacc_epoch,
            val_loss=val_loss_epoch,
            val_score=val_score,
            mask_ratio=epoch_mask_ratio / max(1, num_batches),
            mask_ratio_fg=epoch_mask_ratio_fg / max(1, num_batches),
        )

        # 保存 latest
        latest_path = os.path.join(
            weights_dir, f"last_{opts.model}_os{opts.output_stride}_num{opts.num_classes}.pth"
        )
        save_checkpoint(latest_path, model, optimizer, scheduler, cur_itrs, best_score, model_name=opts.model)

        # 保存 best
        if val_score["Mean IoU"] > best_score:
            best_score = val_score["Mean IoU"]
            best_epoch = epoch + 1
            best_ckpt_path = os.path.join(
                weights_dir, f"best_{opts.model}_os{opts.output_stride}_num{opts.num_classes}.pth"
            )
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, cur_itrs, best_score, model_name=opts.model)

    print(f"Training finished. 总耗时 {fmt_hms(time.time() - t_train_start)}")
    metrics_logger.save_plots()
    print(f"[Plot] Saved curves to: {exp_dir}")

    if best_ckpt_path is not None:
        print(f"[Best] Best mIoU = {best_score:.4f} at epoch {best_epoch}")
        print(f"[Best] Best weights path: {best_ckpt_path}")
    else:
        print(f"[Best] No new best mIoU in this run. Current best_score = {best_score:.4f}")


if __name__ == "__main__":
    available_models = sorted(
        name for name in network.modeling.__dict__
        if name.islower()
        and not (name.startswith("__") or name.startswith("_"))
        and callable(network.modeling.__dict__[name]))

    parser = argparse.ArgumentParser()

    # --- 数据 ---
    parser.add_argument("--data_root", type=str,
                        default=r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3")
    parser.add_argument("--image_subdir", type=str, default="normal",
                        help="JPEGImages 下的有标注图子目录 (cement_dataset_v3 用 normal/)")
    parser.add_argument("--unlabeled_subdir", type=str, default="unlabeled",
                        help="JPEGImages 下的无标注图子目录 (cement_dataset_v3 用 unlabeled/)")
    parser.add_argument("--unlabeled_list", type=str, default="",
                        help="ImageSets/Segmentation 下的无标注列表名 (不含 .txt)。"
                             "留空=扫全目录(2604 张, 含 val 来源增强副本, 有泄漏)；"
                             "用 unlabeled_no_leak 则只取 train 来源的 2076 张")
    parser.add_argument("--split_dir", type=str, default="Segmentation",
                        help="ImageSets 下的 split 子目录; umamba=母图级无泄漏")
    parser.add_argument("--num_classes", type=int, default=2)

    # --- 模型 ---
    parser.add_argument("--model", type=str, default="deeplabv3plus_mobilenet", choices=available_models)
    parser.add_argument("--ckpt", type=str, default="",
                        help="加载预训练/中断权重. 建议 Phase 3 从 Phase 2 的 best ckpt 续训")
    parser.add_argument("--pretrained_backbone", action="store_true", default=True)
    parser.add_argument("--no_pretrained_backbone", dest="pretrained_backbone", action="store_false")
    parser.add_argument("--continue_training", action="store_true", default=False)
    parser.add_argument("--loss_type", type=str, default="cross_entropy", choices=["cross_entropy", "focal_loss"])
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])
    parser.add_argument("--separable_conv", action="store_true", default=False)
    parser.add_argument("--use_haam", action="store_true", default=False,
                        help="开启 HAAM (CemSNet 完整版 = HAAM + FixMatch)")

    # --- FixMatch 专属 ---
    parser.add_argument("--threshold", type=float, default=0.95,
                        help="伪标签置信度阈值 (FixMatch 默认 0.95)")
    parser.add_argument("--lambda_u", type=float, default=1.0,
                        help="无监督损失权重")
    parser.add_argument("--mu", type=int, default=1,
                        help="无标注 batch / 有标注 batch (受显存限制, 默认 1)")
    parser.add_argument("--cutmix_alpha", type=float, default=1.0,
                        help="CutMix Beta 分布参数")
    parser.add_argument("--warmup_epochs", type=int, default=0,
                        help="lambda_u 线性 warmup 的轮数 (0 = 不 warmup)")

    # --- 训练超参 ---
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lr_policy", type=str, default="poly", choices=["poly", "step"])
    parser.add_argument("--step_size", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=8, help="有标注 batch size")
    parser.add_argument("--val_batch_size", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--crop_val", action="store_true", default=False)
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--random_seed", type=int, default=20260804)

    opt = parser.parse_args()
    main(opt)
