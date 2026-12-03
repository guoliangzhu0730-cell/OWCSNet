# -*- coding: utf-8 -*-
"""eval_all_umamba.py —— 批量评估所有 umamba 划分实验的孔隙类 IoU/Dice(即F1).

自动扫描 run/train/exp* 里 split_dir=umamba 的实验 (config.json 判定),
对每个 exp:
  1) 加载 best checkpoint, 在 umamba val 集 (117张) 上重评全部指标
  2) 在每个 exp 文件夹内保存 pore_iou_expXX.json (与 metrics.csv 同目录)
  3) 汇总成一张 CSV: 每行一个 exp, 含 mIoU/PA/MPA/FWIoU/IoU_pore/Dice_pore 等列

在 PyCharm (FCN 环境) 里, 所有 Phase A/B 跑完后执行:
  python eval_all_umamba.py
  可选: python eval_all_umamba.py --exps exp50 exp51   (只算指定 exp)
"""
import argparse, csv, json, os, re, sys

sys.path.insert(0, r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet")
import torch
import torch.utils.data as data
import network
from utils import VOCSegmentation
from utils import ext_transforms as et
from utils.engine import build_metrics, validate

BASE = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet"
TRAIN_DIR = os.path.join(BASE, "run", "train")
DATA_ROOT = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\cement_dataset_v3"


def detect_attn(sd):
    keys = list(sd)
    if any("haam" in k for k in keys):
        return "haam"
    if any(".se." in k for k in keys):
        return "se"
    if any(".cbam." in k for k in keys):
        return "cbam"
    if any(".ag." in k for k in keys):        # Attention U-Net 注意力门
        return "ag"
    return "none"


def load_cfg(exp_dir):
    p = os.path.join(exp_dir, "config.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def auto_umamba_exps(train_dir):
    """扫描所有 exp, 返回 split_dir=umamba 且已训练完成的 exp 目录名.

    完成判据: 训练结束会生成 val_metrics_curve.png (SegMetricsLogger.save_plots),
    且存在 best_*.pth. 仍在训练/中断的实验会被跳过并打印原因.
    """
    found, skipped = [], []
    if not os.path.isdir(train_dir):
        return found, skipped
    for d in sorted(os.listdir(train_dir)):
        if not re.fullmatch(r"exp\d+", d):
            continue
        ed = os.path.join(train_dir, d)
        cfg = load_cfg(ed)
        if not (cfg and cfg.get("opts", {}).get("split_dir", "Segmentation") == "umamba"):
            continue
        wdir = os.path.join(ed, "weights")
        has_best = os.path.isdir(wdir) and any(
            f.startswith("best_") and f.endswith(".pth") for f in os.listdir(wdir))
        if not has_best:
            skipped.append((d, "无 best 权重 (未跑完或已中断)"))
            continue
        if not os.path.isfile(os.path.join(ed, "val_metrics_curve.png")):
            skipped.append((d, "无 val_metrics_curve.png (疑似中断)"))
            continue
        found.append(d)
    return found, skipped


def eval_one(exp, device, save_per_exp, ckpt_kind="best"):
    exp_dir = os.path.join(TRAIN_DIR, exp)
    wdir = os.path.join(exp_dir, "weights")
    prefix = "best_" if ckpt_kind == "best" else "last_"
    cands = [f for f in os.listdir(wdir) if f.startswith(prefix) and f.endswith(".pth")] if os.path.isdir(wdir) else []
    if len(cands) == 0:
        print(f"[跳过] {exp}: 无 {prefix} 权重 (未跑完或已中断)")
        return None
    if len(cands) > 1:
        print(f"[警告] {exp}: 存在多个 best 权重, 取第一个: {cands}")

    m = re.match(r"(?:best|last)_(.+)_os(\d+)_num(\d+)\.pth$", cands[0])
    model_name, output_stride, num_classes = m.group(1), int(m.group(2)), int(m.group(3))

    ckpt = torch.load(os.path.join(wdir, cands[0]), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["model_state"].items()}
    attn = detect_attn(sd)

    kwargs = dict(num_classes=num_classes, output_stride=output_stride, pretrained_backbone=False)
    # 按架构族路由: 不同模型的注意力参数接口不同
    if model_name in ("unet_resnet50", "owcsnet"):
        kwargs["attn"] = attn                     # none/haam/se/cbam/ag 都支持
    elif model_name in ("deeplabv3plus_resnet50", "deeplabv3plus_mobilenet",
                        "deeplabv3plus_resnet101", "deeplabv3plus_xception8",
                        "deeplabv3plus_xception16", "unet_mobilenet"):
        kwargs["use_haam"] = (attn == "haam")      # 这些只有布尔 use_haam
    # unet_vgg / unetpp_resnet50 / transunet / swin_unet: 忽略 attn/use_haam
    model = network.modeling.__dict__[model_name](**kwargs)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    opts = argparse.Namespace(
        data_root=DATA_ROOT, image_subdir="normal",
        train_image_set="train", train_image_subdir="",
        split_dir="umamba", num_classes=num_classes, crop_size=512, crop_val=False,
        batch_size=8, val_batch_size=1, loss_type="cross_entropy", pore_class=1,
    )
    # num_workers=0: 避免多进程问题, 117 张图 CPU 约 35s
    val_transform = et.ExtCompose([
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_dst = VOCSegmentation(root=DATA_ROOT, image_set="val", transform=val_transform,
                              image_subdir="normal", split_dir="umamba")
    val_loader = data.DataLoader(val_dst, batch_size=1, shuffle=False, num_workers=0)

    metrics = build_metrics(opts)
    score = validate(opts=opts, model=model, loader=val_loader, device=device,
                     metrics=metrics, criterion=None)

    p = 1
    hist = metrics.confusion_matrix
    iou_p = float(score["Class IoU"][p])
    dice_p = float(2 * hist[p, p] / (hist[p, :].sum() + hist[:, p].sum()))

    with open(os.path.join(exp_dir, "metrics.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if ckpt_kind == "last":
        logged = rows[-1]   # last 权重应对应最后一轮的 val_miou
    else:
        logged = max(rows, key=lambda r: float(r["val_miou"]))
    logged_miou = float(logged["val_miou"])
    re_miou = float(score["Mean IoU"])
    ok = abs(re_miou - logged_miou) < 1e-3

    cfg = load_cfg(exp_dir) or {}
    row = {
        "exp": exp, "model": model_name, "attn": attn,
        "seed": cfg.get("opts", {}).get("random_seed", ""),
        "n_val": len(val_dst),
        "mIoU": re_miou, "mIoU_logged": logged_miou, "consistent": bool(ok),
        "PA": float(score["Overall Acc"]),
        "MPA": float(score["Mean Acc"]),
        "FWIoU": float(score["FreqW Acc"]),
        "IoU_pore": iou_p, "Dice_pore": dice_p,
    }

    if save_per_exp:
        out = os.path.join(exp_dir, f"pore_iou_{exp}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump([row], f, indent=2, ensure_ascii=False)
        print(f"[{exp}] 已保存 {out}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=None, help="指定 exp; 缺省自动扫描 umamba 实验")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--no_per_exp", action="store_true", help="不写每个 exp 文件夹内的 json")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"],
                    help="评估哪个权重: best=最优轮次(默认), last=最后一轮")
    ap.add_argument("--out_summary", default=os.path.join(TRAIN_DIR, "pore_iou_summary.csv"))
    a = ap.parse_args()

    exps, skipped = a.exps, []
    if not a.exps:
        exps, skipped = auto_umamba_exps(TRAIN_DIR)
    for d, reason in skipped:
        print(f"[跳过] {d}: {reason}")
    if not exps:
        print("未找到已完成且可评估的 umamba 实验 (或 --exps 为空)")
        return
    print(f"将评估 {len(exps)} 个 umamba 实验: {', '.join(exps)}\n")

    device = torch.device(a.device)
    rows = [r for r in (eval_one(e, device, save_per_exp=not a.no_per_exp, ckpt_kind=a.ckpt)
                        for e in exps) if r is not None]

    cols = ["exp", "model", "attn", "seed", "n_val", "mIoU", "PA", "MPA", "FWIoU",
            "IoU_pore", "Dice_pore", "consistent"]
    os.makedirs(os.path.dirname(a.out_summary), exist_ok=True)
    with open(a.out_summary, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 100)
    print(f"{'exp':<7}{'attn':<6}{'seed':<11}{'mIoU':<9}{'PA':<9}{'MPA':<9}{'FWIoU':<9}"
          f"{'IoU_pore':<11}{'Dice_pore(F1)':<12}")
    print("-" * 100)
    for r in rows:
        print(f"{r['exp']:<7}{r['attn']:<6}{str(r['seed']):<11}{r['mIoU']:<9.4f}{r['PA']:<9.4f}"
              f"{r['MPA']:<9.4f}{r['FWIoU']:<9.4f}{r['IoU_pore']:<11.4f}{r['Dice_pore']:<12.4f}")
    print("=" * 100)
    print("[SAVED]", a.out_summary)


if __name__ == "__main__":
    main()
