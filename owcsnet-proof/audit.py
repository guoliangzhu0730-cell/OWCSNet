# -*- coding: utf-8 -*-
"""扫描 CemSNet 全部实验, 输出可比性审计表."""
import os, json, csv, glob
from collections import defaultdict

BASE = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet"
TRAIN = os.path.join(BASE, "run", "train")
HERE = os.path.dirname(os.path.abspath(__file__))

def read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def best_miou(exp_dir):
    f = os.path.join(exp_dir, "metrics.csv")
    if not os.path.isfile(f):
        return None, None
    try:
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            return None, None
        b = max(rows, key=lambda r: float(r.get("val_miou", -1)))
        return float(b["val_miou"]), int(float(b.get("epoch", -1)))
    except Exception:
        return None, None

rows = []
for d in sorted(glob.glob(os.path.join(TRAIN, "exp*")), key=lambda p: p.lower()):
    name = os.path.basename(d)
    cfg = read_json(os.path.join(d, "config.json"))
    miou, epoch = best_miou(d)
    if cfg is None:
        rows.append(dict(exp=name, has_cfg=False, model="", attn="", seed="",
                         split="", train_set="", n_train="", n_val="",
                         unet_md5="", eng_md5="", voc_md5="", miou=miou, epoch=epoch))
        continue
    opts = cfg.get("opts", {})
    md5 = cfg.get("src_md5", {})
    attn = opts.get("attn") or ("haam" if opts.get("use_haam") else "none")
    rows.append(dict(
        exp=name, has_cfg=True,
        model=opts.get("model", ""),
        attn=attn,
        seed=opts.get("random_seed", ""),
        split=opts.get("split_dir", "(默认Segmentation)"),
        train_set=opts.get("train_image_set", ""),
        n_train=cfg.get("n_train", ""), n_val=cfg.get("n_val", ""),
        unet_md5=md5.get("network/unet_resnet.py", "")[:12],
        eng_md5=md5.get("utils/engine.py", "")[:12],
        voc_md5=md5.get("utils/voc.py", "")[:12],
        miou=miou, epoch=epoch,
    ))

def code_key(r):
    return (r["unet_md5"], r["eng_md5"], r["voc_md5"])

out = []
out.append("# CemSNet 实验可比性审计表\n")
out.append("> 由 audit.py 自动扫描 run/train/exp* 生成。\n")
out.append("> **代码版本 key = (unet_resnet.md5, engine.md5, voc.md5)**，只有 key 相同 + 划分相同 + 训练集相同 的实验才能直接比较。\n")

out.append("\n## 1. 全部实验明细\n")
out.append("| exp | 模型 | attn | 种子 | 划分 | 训练集 | n_tr/n_val | unet.md5 | eng.md5 | voc.md5 | best mIoU@ep |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    miou = f"{r['miou']:.4f}@{r['epoch']}" if r["miou"] is not None else "无"
    out.append(f"| {r['exp']} | {r['model']} | {r['attn']} | {r['seed']} | {r['split']} | {r['train_set']} | {r['n_train']}/{r['n_val']} | {r['unet_md5']} | {r['eng_md5']} | {r['voc_md5']} | {miou} |")

out.append("\n## 2. 关键对照: U-Net+ResNet50 (Segmentation/train_split 划分)\n")
out.append("> 注意: Segmentation 划分存在母图级泄漏 (val 47/49 母图在 train 有图块)。此表仅供说明「为什么当前结论不可比」。\n")
sub = [r for r in rows if r["model"] == "unet_resnet50" and r["has_cfg"]]
by = defaultdict(list)
for r in sub:
    by[r["attn"]].append(r)
out.append("| attn | 代码key(unet/eng/voc) | 实验(mIoU@ep) | 均值 |")
out.append("|---|---|---|---|")
for attn in ["none", "haam", "se", "cbam"]:
    if attn not in by:
        continue
    # 按代码key再分组
    subby = defaultdict(list)
    for r in by[attn]:
        subby[code_key(r)].append(r)
    for key, items in subby.items():
        vals = [(i["exp"], i["miou"], i["epoch"]) for i in items]
        miou_s = "; ".join(f"{e}:{m:.4f}@{ep}" for e, m, ep in vals if m is not None)
        ms = [m for _, m, _ in vals if m is not None]
        mean = f"{sum(ms)/len(ms):.4f}" if ms else "-"
        exps = ", ".join(e for e, _, _ in vals)
        out.append(f"| {attn} | {key[0]}/{key[1]}/{key[2]} | {exps} ({miou_s}) | {mean} |")

# 输出
report = os.path.join(HERE, "audit_report.md")
with open(report, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\n".join(out))
print("\n[SAVED]", report)
