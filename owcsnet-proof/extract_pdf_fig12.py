import fitz, re
p = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\1-s2.0-S0958946525003543-main.pdf"
out = r"D:\Claude code project\zhishiku\owcsnet-proof\fig12_extract.txt"
doc = fitz.open(p)
lines = []
for i, page in enumerate(doc):
    text = page.get_text()
    if re.search(r"FLOPs|MACs|FLOPS", text, re.I):
        lines.append(f"\n===== PAGE {i+1} =====\n")
        lines.append(text)
        try:
            tabs = page.find_tables()
            for ti, tab in enumerate(tabs):
                data = tab.extract()
                lines.append(f"\n  [TABLE {ti}] rows={len(data)}")
                for row in data[:25]:
                    lines.append("   " + " | ".join(str(c) for c in row))
        except Exception as e:
            lines.append(f"  table err {e}")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("saved", out)
