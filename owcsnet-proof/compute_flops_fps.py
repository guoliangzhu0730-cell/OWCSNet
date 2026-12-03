# -*- coding: utf-8 -*-
"""compute_flops_fps.py —— 计算各模型的 参数量 / FLOPs / 帧率(FPS).

对比模型 (与论文 SOTA 表 3.3 一致):
  OWCSNet / U-Net(VGG) / DeepLabV3+(R50) / DeepLabV3+(M50) / Swin-Unet /
  Attention U-Net / UNet++ / TransUNet

依赖:
  pip install thop          # FLOPs 计数 (Transformer 模块为近似)
  (GPU 需空闲, FPS 才能测准)

用法 (GPU 空闲时):
  python compute_flops_fps.py --size 512 --device cuda
"""
import argparse, sys, time
import torch

sys.path.insert(0, r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet")
import network

RR = r"D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet"

# (名称, 构建函数) —— 全部 pretrained=False, 只需架构算复杂度/速度
MODELS = [
    ("OWCSNet (U-Net+R50+HAAM)",   lambda: network.modeling.unet_resnet50(num_classes=2, attn="haam")),
    ("U-Net (VGG16)",              lambda: network.modeling.unet_vgg(num_classes=2)),
    ("FCN+R50",                    lambda: network.modeling.fcn_resnet50(num_classes=2)),
    ("DeepLabV3+ (R50)",           lambda: network.modeling.deeplabv3plus_resnet50(num_classes=2, output_stride=16)),
    ("Swin-Unet",                  lambda: network.modeling.swin_unet(num_classes=2)),
    ("Attention U-Net",            lambda: network.modeling.unet_resnet50(num_classes=2, attn="ag")),
    ("UNet++",                     lambda: network.modeling.unetpp_resnet50(num_classes=2)),
    ("TransUNet",                  lambda: network.modeling.transunet(num_classes=2)),
]


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_flops(model, device, size):
    """用 fvcore 统计 FLOPs (可靠). 失败返回 None."""
    try:
        from fvcore.nn import FlopCountAnalysis
        x = torch.randn(1, 3, size, size).to(device)
        flops = FlopCountAnalysis(model, x)
        return float(flops.total())
    except Exception:
        return None


def measure_fps(model, device, size, batch=1, warmup=10, reps=30):
    model.eval()
    x = torch.randn(batch, 3, size, size).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            model(x)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / reps
    return batch / dt, dt * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512, help="输入边长 (方形)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    device = torch.device(a.device)

    print(f"[Benchmark] input {a.size}x{a.size}, device={device}\n")
    rows = []
    for name, build in MODELS:
        try:
            model = build().to(device)
            params = count_params(model)
            # 先测 FPS (干净模型), 再测 FLOPs (fvcore 分析会给模型留钩子, 放前面会污染 FPS)
            fps, ms = measure_fps(model, device, a.size) if device.type == "cuda" else (float("nan"), float("nan"))
            flops = count_flops(model, device, a.size)
            rows.append((name, params, flops, fps, ms))
            f = f"{flops/1e9:.2f}G" if flops is not None else "N/A"
            print(f"{name:<26} Params={params/1e6:8.2f}M  FLOPs={f:<10}  FPS={fps:7.1f}  {ms:6.1f}ms")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[跳过] {name}: {type(e).__name__}: {e}")

    # 存 CSV 供论文用
    import csv, os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_complexity.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_M", "flops_G", "fps", "latency_ms"])
        for name, params, flops, fps, ms in rows:
            w.writerow([name, round(params/1e6, 3),
                        round(flops/1e9, 3) if flops is not None else "",
                        round(fps, 1), round(ms, 1)])
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
