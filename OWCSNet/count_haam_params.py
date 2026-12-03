# count_haam_params.py
# -*- coding: utf-8 -*-
"""
统计 HAAM 参数量, 生成论文表 2.

输出两张表:
  表 2a: 各级跳跃连接上 HAAM 的参数量 —— 通道压缩前 (c'=C) vs 压缩后 (c'=max(32, C//4))
  表 2b: 整模型参数量 —— OWCSNet / U-Net+ResNet50(无 HAAM) / DeepLabV3+ 系列

只在 CPU 上构建模型统计 numel, 不占用 GPU, 可与训练并行运行.
pretrained_backbone 一律 False (只数参数, 权重值无关).

用法:
  cd D:\\MachineLearning\\Deeplearning\\水泥图像分割数据集\\CemSNet
  python count_haam_params.py
"""
from network.haam import HAAM
import network


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def fmt(n):
    """参数量格式化为 M 单位."""
    return f"{n / 1e6:.3f} M" if n >= 1e5 else f"{n / 1e3:.1f} K"


# ---------------- 表 2a: 逐级 HAAM ----------------
# unet_resnet.py 中 skip_filters = [64, 256, 512, 1024]
SKIP_CHANNELS = [64, 256, 512, 1024]


def table_2a():
    print("\n" + "=" * 78)
    print("表 2a  跳跃连接各级 HAAM 参数量: 通道压缩前后对比")
    print("=" * 78)
    print(f"{'跳连级':<8}{'C_skip':>8}{'c′(无压缩)':>12}{'参数量':>12}"
          f"{'c′(压缩后)':>12}{'参数量':>12}{'压缩比':>10}")
    print("-" * 78)

    tot_raw, tot_cmp = 0, 0
    for i, c in enumerate(SKIP_CHANNELS, start=1):
        c_raw = c                      # 原始 HAAM: c' = in_channels
        c_cmp = max(32, c // 4)        # 本文压缩: c' = max(32, C/4)

        p_raw = n_params(HAAM(in_channels=c, reduced_channels=c_raw, out_channels=c))
        p_cmp = n_params(HAAM(in_channels=c, reduced_channels=c_cmp, out_channels=c))
        tot_raw += p_raw
        tot_cmp += p_cmp

        print(f"{'skip' + str(i):<8}{c:>8}{c_raw:>12}{fmt(p_raw):>12}"
              f"{c_cmp:>12}{fmt(p_cmp):>12}{p_raw / p_cmp:>9.2f}×")

    print("-" * 78)
    print(f"{'合计':<8}{'':>8}{'':>12}{fmt(tot_raw):>12}{'':>12}{fmt(tot_cmp):>12}"
          f"{tot_raw / tot_cmp:>9.2f}×")

    # 对照: 文献中 HAAM 置于 ASPP 输出端 (256 ch, 无需压缩) 的单模块开销
    p_aspp = n_params(HAAM(in_channels=256))
    print(f"\n对照  文献放置位置 (ASPP 输出端, 256 ch, 单模块, 无压缩): {fmt(p_aspp)}")
    return tot_raw, tot_cmp


# ---------------- 表 2b: 整模型 ----------------
MODELS = [
    ("OWCSNet (U-Net + ResNet50 + HAAM@skip)", "owcsnet", True),
    ("U-Net + ResNet50 (无 HAAM)", "unet_resnet50", False),
    ("U-Net + MobileNetV2 (无 HAAM)", "unet_mobilenet", False),
    ("U-Net (VGG16)", "unet_vgg", False),
    ("DeepLabV3+ (ResNet50, 无 HAAM)", "deeplabv3plus_resnet50", False),
    ("DeepLabV3+ (ResNet50 + HAAM@ASPP)", "deeplabv3plus_resnet50", True),
    ("DeepLabV3+ (MobileNetV2, 无 HAAM)", "deeplabv3plus_mobilenet", False),
    ("DeepLabV3+ (MobileNetV2 + HAAM@ASPP)", "deeplabv3plus_mobilenet", True),
    ("Swin-Unet", "swin_unet", False),
]


def table_2b():
    print("\n" + "=" * 78)
    print("表 2b  整模型参数量 (num_classes=2, output_stride=16)")
    print("=" * 78)
    print(f"{'模型':<42}{'参数量':>12}{'编码器':>12}{'解码器/头':>12}")
    print("-" * 78)

    for name, fn, haam in MODELS:
        try:
            m = network.modeling.__dict__[fn](
                num_classes=2, output_stride=16,
                pretrained_backbone=False, use_haam=haam,
            )
        except Exception as e:
            print(f"{name:<42}{'构建失败':>12}   ({type(e).__name__}: {e})")
            continue
        tot = n_params(m)
        bb = n_params(m.backbone) if hasattr(m, "backbone") else 0
        head = tot - bb
        print(f"{name:<42}{fmt(tot):>12}{fmt(bb):>12}{fmt(head):>12}")

    print("-" * 78)


if __name__ == "__main__":
    table_2a()
    table_2b()
    print("\n注: HAAM 模块本身出自 Yang 等 (2026) CemSNet; 通道压缩与跳跃连接放置为本文的适配.")
