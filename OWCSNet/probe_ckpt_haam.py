# probe_ckpt_haam.py
# -*- coding: utf-8 -*-
"""
从 checkpoint 的 state_dict 反查每次实验是否开启了 HAAM.

原理: HAAM 是一个 nn.Module 子模块, 若训练时 --use_haam 生效, 其参数会以
      含 'haam' 的键名出现在 state_dict 中. 因此开关状态是可从磁盘恢复的,
      无需依赖实验笔记.

同时打印参数总量, 用于交叉验证模型配置 (例如区分 MobileNetV2 与 ResNet50).

只读磁盘 + CPU, 不占 GPU, 可与训练并行运行.

用法:
  cd D:\\MachineLearning\\Deeplearning\\水泥图像分割数据集\\CemSNet
  python probe_ckpt_haam.py
"""
import glob
import os
import re

import torch


def exp_num(path):
    m = re.search(r"exp(\d+)", path.replace(os.sep, "/"))
    return int(m.group(1)) if m else -1


def main():
    paths = glob.glob(os.path.join("run", "train", "exp*", "weights", "best_*.pth"))
    if not paths:
        print("未找到 run/train/exp*/weights/best_*.pth")
        return

    print(f"{'exp':<8}{'模型 (来自文件名)':<34}{'HAAM':<8}{'haam键数':<10}"
          f"{'参数量/M':<10}{'best_mIoU':<10}")
    print("-" * 84)

    for p in sorted(paths, key=exp_num):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model_state"]

        n_haam = sum(1 for k in sd if "haam" in k.lower())
        # 去重: U-Net 系列的 self.classifier 是 ModuleList, 重复引用了 up_concat*
        # 等子模块, 同一份存储在 state_dict 中出现两次. 按 storage 去重才是真实参数量.
        seen, n_par = set(), 0
        for v in sd.values():
            if not hasattr(v, "numel"):
                continue
            key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
            if key in seen:
                continue
            seen.add(key)
            n_par += v.numel()
        best = ck.get("best_score", float("nan"))

        tag = os.path.basename(os.path.dirname(os.path.dirname(p)))
        fname = os.path.basename(p)
        m = re.match(r"best_(.+)_os\d+_num\d+\.pth", fname)
        model = m.group(1) if m else fname

        print(f"{tag:<8}{model:<34}{'开' if n_haam else '关':<8}{n_haam:<10}"
              f"{n_par / 1e6:<10.3f}{best:<10.4f}")

    print("-" * 84)
    print("注: 'haam键数' 为 0 表示该次训练未启用 HAAM.")


if __name__ == "__main__":
    main()
