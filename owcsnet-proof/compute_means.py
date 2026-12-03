import csv, math
rows = list(csv.DictReader(open(r"D:\Claude code project\zhishiku\owcsnet-proof\phaseAB_all.csv", encoding="utf-8-sig")))
groups = {
    "U-Net/R50/跳连/None": ["exp47", "exp48"],
    "U-Net/R50/跳连/SE":   ["exp49", "exp52"],
    "U-Net/R50/跳连/CBAM": ["exp53", "exp54"],
    "U-Net/R50/跳连/HAAM": ["exp50", "exp51"],
    "DLV3+/R50/无/None":   ["exp55", "exp58"],
    "DLV3+/R50/ASPP端/HAAM": ["exp56", "exp57"],
}
cols = ["mIoU", "PA", "MPA", "FWIoU", "IoU_pore", "Dice_pore"]
names = {"mIoU": "mIoU", "PA": "PA", "MPA": "MPA", "FWIoU": "FWIoU", "IoU_pore": "IoUp", "Dice_pore": "Dicep"}
for k, exps in groups.items():
    sub = [r for r in rows if r["exp"] in exps]
    parts = []
    for c in cols:
        vals = [float(r[c]) for r in sub]
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))  # 样本 SD
        parts.append(f"{names[c]}={mean:.4f}±{sd:.4f}")
    print(k, " | ".join(parts))
