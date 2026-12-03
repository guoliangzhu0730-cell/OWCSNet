# train.py
# -*- coding: utf-8 -*-
"""
DeepLabV3/DeepLabV3+ 训练脚本（按 epoch 训练，并使用 tqdm 动态进度条显示训练/验证过程）。
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from tqdm import tqdm  # 用于动态进度条

import network
from utils.engine import (setup_device_and_seed, resolve_num_classes,
                          build_loaders, build_model, build_metrics, build_optimizer, build_scheduler,
                          build_criterion, save_checkpoint, validate, restore_from_checkpoint, format_seg_metrics_line)

from utils.create_exp_folder import create_exp_folder
from utils.seg_metrics_logger import SegMetricsLogger


def fmt_hms(sec):
    """把秒数格式化成 H:MM:SS。"""
    sec = int(max(0, sec))
    return f"{sec // 3600}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def dump_run_config(opts, exp_dir, n_train, n_val, n_unlabeled=None):
    """
    把本次实验的全部超参 + 数据集规模 + 关键源码指纹写入 exp_dir/config.json。

    记录源码 md5 的原因：exp18/19/20 与 exp21/22/23 曾因 network/unet_mobilenet.py
    在两批实验之间被修改而结果不可比，但当时无从查证。有了指纹就能直接判断
    两次实验是否跑在同一份代码上。
    """
    import json
    import hashlib
    from datetime import datetime

    here = os.path.dirname(os.path.abspath(__file__))
    src_files = ["train.py", "train_fixmatch.py", "utils/engine.py", "utils/voc.py",
                 "utils/ext_transforms.py", "utils/fixmatch_dataset.py", "utils/loss.py",
                 "network/modeling.py", "network/haam.py", "network/_deeplab.py",
                 "network/attention.py",
                 "network/unet_vgg.py", "network/unet_mobilenet.py", "network/unet_resnet.py"]
    src_md5 = {}
    for rel in src_files:
        p = os.path.join(here, rel)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                src_md5[rel] = hashlib.md5(f.read()).hexdigest()[:12]

    cfg = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "argv": " ".join(sys.argv),
        "opts": {k: (str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v)
                 for k, v in sorted(vars(opts).items())},
        "n_train": n_train,
        "n_val": n_val,
        "n_unlabeled": n_unlabeled,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "src_md5": src_md5,
    }
    out = os.path.join(exp_dir, "config.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    extra = f", unlabeled={n_unlabeled}" if n_unlabeled is not None else ""
    print(f"[Config] saved: {out}  (train={n_train}, val={n_val}{extra})")


def main(opts):
    # ---------- 1) 补全 num_classes ----------
    # 如果你没有显式传 --num_classes，就按数据集默认：
    resolve_num_classes(opts)

    # ---------- 2) 设备与随机种子 ----------
    device = setup_device_and_seed(opts)
    print(f"Device: {device}")

    # ---------- 3) 数据集与 DataLoader ----------
    train_dst, val_dst, train_loader, val_loader = build_loaders(opts)
    print(f"Train set: {len(train_dst)}, Val set: {len(val_dst)}")

    # ---------- 3.1) 创建本次实验的文件夹结构：run/train/exp*/weights ----------
    #   exp_dir   : 用来放本次实验的训练日志、图表等（后面可以往这里写曲线图、配置文件）
    #   weights_dir : 用来放 latest / best 的权重文件
    exp_dir, weights_dir = create_exp_folder()
    print(f"[Folder] Experiment dir: {exp_dir}")
    print(f"[Folder] Weights dir   : {weights_dir}")
    dump_run_config(opts, exp_dir, len(train_dst), len(val_dst))
    # ---------- 3.2) 指标记录器：每个 epoch 写入 exp_dir/metrics.csv，并在训练结束后保存曲线图 ----------
    metrics_logger = SegMetricsLogger(exp_dir)

    # 计算总迭代次数（供 PolyLR 使用）= 训练轮数 * 每个 epoch 的 iteration 数
    if len(train_loader) == 0:
        raise RuntimeError("train_loader 为空，检查数据集路径或划分是否正确。")
    opts.total_itrs = opts.epochs * len(train_loader)

    # ---------- 4) 模型 / 指标 / 优化器 / scheduler / loss ----------
    model = build_model(opts)
    metrics = build_metrics(opts)
    optimizer = build_optimizer(opts, model)
    scheduler = build_scheduler(opts, optimizer)
    criterion = build_criterion(opts)

    # ---------- 5) checkpoint 恢复 ----------
    model, best_score, cur_itrs, start_epoch = restore_from_checkpoint(
        opts=opts,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        device=device,
    )

    # ---------- 6) DataParallel + to(device) ----------
    model = nn.DataParallel(model)
    model.to(device)

    # --------------------------
    # 7) 训练主循环（按 epoch）
    # --------------------------
    best_epoch = start_epoch  # 记录最优 mIoU 出现的 epoch（1-based 会用 epoch+1）
    best_ckpt_path = None  # 记录最优权重的保存路径
    t_train_start = time.time()  # 整个训练的起点，用于显示累计耗时 / ETA
    for epoch in range(start_epoch, opts.epochs):
        t_epoch_start = time.time()
        # 每个epoch开始前，把模型切到“训练模式”（启用 BN、Dropout 的训练行为）
        model.train()

        # 统计本 epoch 的训练信息
        epoch_loss = 0.0  # 累计当前 epoch 中所有 batch 的 loss 之和
        correct_pixels = 0  # 累计预测正确的像素数（忽略 label=255 的像素）
        total_pixels = 0  # 累计参与统计的像素总数（label != 255）
        num_batches = 0  # 当前 epoch 已经跑了多少个 batch

        # tqdm 进度条显示当前 epoch 的训练进度
        # iterable=train_loader：迭代的是训练集 DataLoader
        # total=len(train_loader)：进度条总步数 = 该 epoch 中 batch 数
        # desc：进度条左侧标题，例如 "epoch 1/50"
        # ncols：进度条在控制台的宽度（可以根据自己终端宽度调节）
        pbar = tqdm(
            iterable=train_loader,
            total=len(train_loader),
            desc=f"epoch {epoch + 1}/{opts.epochs}",  # 头上的 “epoch 1/20” 样式
            ncols=100,
        )

        # 一个 epoch 内按 batch 遍历训练集
        for images, labels in pbar:
            cur_itrs += 1  # 全局迭代步数 +1（方便保存 ckpt 和恢复训练）
            num_batches += 1  # 该 epoch 内的 batch 计数 +1

            # 把数据搬到对应设备（GPU / CPU），并设定数据类型
            images = images.to(device, dtype=torch.float32)  # 图像用 float32
            labels = labels.to(device, dtype=torch.long)  # 标签是类别 id，用 long

            # --------- 前向 + 反向 + 更新参数 ---------
            optimizer.zero_grad()  # 清空上一轮迭代的梯度
            outputs = model(images)  # 前向传播，得到预测 logits，形状 [N, C, H, W]
            loss = criterion(outputs, labels)  # 计算当前 batch 的损失
            loss.backward()  # 反向传播，计算梯度
            optimizer.step()  # 根据梯度更新模型参数

            # ------- 统计训练 loss（用于进度条和 epoch 平均 loss） -------
            batch_loss = float(loss.detach().cpu().numpy())  # 转成 float，避免张量残留在图里
            epoch_loss += batch_loss  # 累加当前 batch loss

            # ------- 统计像素级准确率（忽略 label=255 的像素）-------
            # 这里在 no_grad 下做统计，避免额外梯度开销
            with torch.no_grad():
                # 取每个像素预测类别：在通道维上取 argmax，得到 [N, H, W]
                preds = outputs.detach().max(dim=1)[1]

                # 有效像素掩码：label=255 的像素是 ignore，不参与准确率计算
                valid_mask = (labels != 255)

                # 统计这一个 batch 有多少有效像素
                total_pixels += valid_mask.sum().item()
                # 在有效像素位置上预测正确的像素数
                correct_pixels += ((preds == labels) & valid_mask).sum().item()

            # 当前 batch 结束后，计算“到目前为止”的平均 loss 和训练像素准确率
            avg_loss = epoch_loss / num_batches
            train_acc = correct_pixels / total_pixels if total_pixels > 0 else 0.0

            # 图像尺寸：这里假设裁剪成方形（H=W），直接取最后一维即可
            size_str = f"{images.shape[-1]}"

            # 更新 tqdm 尾部显示：loss / Acc / Size
            # 类似你 ViT 训练时控制台的动态显示效果
            pbar.set_postfix({
                "loss": f"{avg_loss:.3f}",
                "PAcc": f"{train_acc:.3f}",
                "Size": size_str,
                "T": fmt_hms(time.time() - t_train_start),
            })

            # 学习率调度器仍然按 iteration 更新（每个 batch 调一次）
            scheduler.step()

        # ------- 每个 epoch 结束后，在验证集上做一次完整 validate -------
        val_score = validate(
            opts=opts,
            model=model,
            loader=val_loader,
            device=device,
            metrics=metrics,
            criterion=criterion,  # 把 loss 函数传进去，这样验证时也能算 val loss
            epoch=epoch + 1,
            total_epochs=opts.epochs,
        )
        print("Validation result: ", format_seg_metrics_line(val_score, use_color=True), "\n")

        # ------- 耗时统计：本 epoch 用时 / 累计用时 / 预计剩余 -------
        epoch_sec = time.time() - t_epoch_start
        elapsed = time.time() - t_train_start
        done = epoch + 1 - start_epoch
        eta = elapsed / done * (opts.epochs - epoch - 1)
        print(f"[Time] epoch {epoch + 1}/{opts.epochs}  本轮 {fmt_hms(epoch_sec)}  "
              f"累计 {fmt_hms(elapsed)}  预计剩余 {fmt_hms(eta)}  "
              f"预计总计 {fmt_hms(elapsed + eta)}\n")


        # ---------- 记录本 epoch 的 train/val 指标到 CSV ----------
        # 训练平均 loss（按 epoch）
        train_loss_epoch = epoch_loss / max(1, num_batches)
        # 训练像素准确率（你在循环里一直在累计 correct_pixels/total_pixels，这里直接复用）
        train_pacc_epoch = correct_pixels / total_pixels if total_pixels > 0 else 0.0

        # 当前学习率：建议记录 classifier/head 的 lr（你的 optimizer 第 2 组是 classifier）
        # 如果你后面改了 param_groups 顺序，这里相应调整即可
        lr_now = optimizer.param_groups[-1]["lr"]

        # 验证平均 loss：建议从 val_score 里拿（需要 validate() 把 Loss 写进去）
        val_loss_epoch = float(val_score.get("Loss", 0.0))

        metrics_logger.log_epoch(
            epoch=epoch + 1,
            lr=lr_now,
            train_loss=train_loss_epoch,
            train_pacc=train_pacc_epoch,
            val_loss=val_loss_epoch,
            val_score=val_score,
        )


        # ------- 保存 latest ckpt（“当前进度”的快照）到当前实验的 weights 下 -------
        latest_path = os.path.join(weights_dir,f"last_{opts.model}_os{opts.output_stride}_num{opts.num_classes}.pth")
        save_checkpoint(latest_path, model, optimizer, scheduler, cur_itrs, best_score, model_name=opts.model)

        # ------- 若当前验证 Mean IoU 刷新历史最优，则保存 best ckpt 到 weights 下 -------
        if val_score["Mean IoU"] > best_score:
            best_score = val_score["Mean IoU"]
            best_epoch = epoch + 1  # 记录发生在第几个 epoch（1-based）
            best_ckpt_path = os.path.join(
                weights_dir,
                f"best_{opts.model}_os{opts.output_stride}_num{opts.num_classes}.pth",
            )
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, cur_itrs, best_score, model_name=opts.model)

    # 所有 epoch 跑完
    print(f"Training finished. 总耗时 {fmt_hms(time.time() - t_train_start)}")

    # ---------- 训练结束：保存曲线图到 exp_dir ----------
    metrics_logger.save_plots()
    print(f"[Plot] Saved curves to: {exp_dir} (loss_curve.png / pacc_curve.png / val_metrics_curve.png)")

    # 如果在本次训练过程中出现过“更好的 mIoU”，打印最优轮次和权重路径
    if best_ckpt_path is not None:
        print(f"[Best] Best mIoU = {best_score:.4f} at epoch {best_epoch}")
        print(f"[Best] Best weights path: {best_ckpt_path}")
    else:
        # 没有超过初始 best_score（例如从一个 best ckpt 续训，但这次训练没刷新）
        print(f"[Best] No new best mIoU in this run. Current best_score = {best_score:.4f}")
        print(f"[Best] Check previous run's best checkpoint if needed.")


if __name__ == "__main__":
    # ---------------- 模型相关 ----------------
    available_models = sorted(
        name for name in network.modeling.__dict__
        if name.islower()
        and not (name.startswith("__") or name.startswith("_"))
        and callable(network.modeling.__dict__[name]))

    # 这里定义“训练脚本”的命令行参数
    parser = argparse.ArgumentParser()
    # ---------------- 训练超参数（按 epoch） ----------------
    parser.add_argument("--data_root", type=str,
                        default=r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3",
                        help="数据集根目录路径")
    parser.add_argument("--image_subdir", type=str, default="normal",
                        help="JPEGImages 下的子目录 (cement_dataset_v3 用 normal/)")
    parser.add_argument("--train_image_set", type=str, default="train_split",
                        help="训练集 split 文件名 (不含 .txt). 默认 train_split (519 v0). "
                             "论文 c) 实验用 train_all (3255 v0+v1-v4)")
    parser.add_argument("--train_image_subdir", type=str, default="",
                        help="训练集图像子目录. 留空则用 --image_subdir. "
                             "论文 c) 实验用 'normal,unlabeled' (逗号分隔多目录)")
    parser.add_argument("--split_dir", type=str, default="Segmentation",
                        help="ImageSets 下存放 split txt 的子目录, train/val 均从此读取. "
                             "默认 Segmentation (519/132, 图块级随机, 存在母图级泄漏: "
                             "val 的 49 个母图中 47 个在 train 中也有图块). "
                             "传 umamba 则用按母图分组的划分 (534/117, 母图无重叠), "
                             "此时 --train_image_set 要改成 train")
    parser.add_argument("--num_classes", type=int, default=2,
                        help="类别数（含背景）。水泥孔隙分割: 0=背景, 1=孔隙")
    parser.add_argument("--model", type=str, default="deeplabv3plus_mobilenet", choices=available_models,
                        help="模型名称，对应 network.modeling 里的工厂函数")
    parser.add_argument("--ckpt", type=str, default="",
                        help="用于加载预训练/中断权重; 空字符串表示从零训练 (配合 --pretrained_backbone)")
    parser.add_argument("--pretrained_backbone", action="store_true", default=True,
                        help="是否用 ImageNet 预训练权重初始化 backbone (默认开启)")
    parser.add_argument("--no_pretrained_backbone", dest="pretrained_backbone", action="store_false",
                        help="关闭 ImageNet 预训练 backbone")
    parser.add_argument("--continue_training", action="store_true", default=False, help="是否从 ckpt 继续训练（恢复 optimizer/scheduler/cur_itrs）")
    parser.add_argument("--loss_type", type=str, default="cross_entropy",
                        choices=["cross_entropy", "focal_loss", "wce", "wce_dice", "wce_dice_iou"],
                        help="损失函数类型 (wce=加权交叉熵, wce_dice, wce_dice_iou)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="权重衰减系数（L2 正则），默认 1e-4")
    parser.add_argument("--no_aug", action="store_true", default=False,
                        help="关闭训练数据增强（随机缩放/裁剪/翻转），仅 ToTensor+Normalize")
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16], help="编码器输出特征的下采样倍数：8 或 16")
    parser.add_argument("--separable_conv", action="store_true", default=False, help="是否在 ASPP 和 decoder 中使用 depthwise separable conv")
    parser.add_argument("--use_haam", action="store_true", default=False,
                        help="是否在 ASPP 输出后接入 HAAM (Hybrid Adaptive Attention Module, CemSNet 论文 Sec 3.3). 默认关闭, 开启后等价于 CemSNet (无 FixMatch) 配置.")
    parser.add_argument("--attn", type=str, default="none",
                        choices=["none", "haam", "se", "cbam", "ag"],
                        help="跳跃连接上的注意力模块, 仅 unet_resnet50 支持. "
                             "haam 等价于 --use_haam; se/cbam/ag 为对照模块, "
                             "挂载位置与 haam 完全相同, 用于区分'位置的作用'与'模块的作用'. "
                             "ag = Attention U-Net (Oktay et al., 2018) 的注意力门, "
                             "故 --model unet_resnet50 --attn ag 即表 5 的 Attention U-Net (ResNet50) 行. "
                             "显式指定时优先于 --use_haam.")
    parser.add_argument("--epochs", type=int, default=100, help="训练总轮数（epoch 数）")
    parser.add_argument("--lr", type=float, default=0.01, help="基础学习率（backbone 用 0.1*lr，classifier 用 lr）")
    parser.add_argument("--lr_policy", type=str, default="poly",  choices=["poly", "step"], help="学习率策略：poly / step")
    parser.add_argument("--step_size", type=int, default=10000, help="当 lr_policy=step 时，每多少个 iteration 衰减一次学习率")
    parser.add_argument("--batch_size", type=int, default=8, help="训练 batch size")
    parser.add_argument("--val_batch_size", type=int, default=4, help="验证 batch size（VOC + 不 crop 时会被强制改为 1）")
    parser.add_argument("--crop_size", type=int, default=512, help="训练/验证裁剪尺寸（cement tiles 已是 512×512）")
    parser.add_argument("--crop_val", action="store_true", default=False, help="验证时是否也做 crop（默认 False，为原图评估）")
    parser.add_argument("--gpu_id", type=str, default="0", help="GPU ID（写入 CUDA_VISIBLE_DEVICES）")
    parser.add_argument("--random_seed", type=int, default=20260804,  help="随机种子，方便复现实验")
    opt = parser.parse_args()
    main(opt)


