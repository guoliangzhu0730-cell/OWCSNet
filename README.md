# OWCSNet: 油井水泥 SEM 图像孔隙分割

面向油井水泥微观孔隙分割的注意力位置优化网络 **OWCSNet**（Oil-Well Cement
Segmentation Network）的代码与数据集。

OWCSNet = U-Net 解码框架 + ImageNet 预训练 ResNet50 编码器 + 混合自适应注意力
模块（HAAM）挂载于**跳跃连接**（而非文献中的 ASPP 输出端），并针对编码器宽跳连
特征引入通道压缩（c' = max(32, C/4)）。任务为二分类语义分割：`0 = 固相/背景，
1 = 孔隙`。

---

## 1 数据集 `cement_dataset_v3`

- 来源：74 张原始 SEM 母图（`原图/`，1024×768 或 2048×1536，8-bit 灰度 TIFF，
  放大倍数 76×–8452×，像素当量由 TIFF tag 34118 记录）。
- 归一化：全部母图重采样到统一物理像素尺寸 **0.05 μm/px（50 nm/px）**，裁除底部
  信息条，Y 通道直方图均衡化后以非重叠窗口切分为 **512×512** 图块，每张母图最多
  保留 16 块，最终得到 **651 个标注图块**（519 训练 / 132 验证，另有 umamba 划分
  534/117 与 qfnet 划分，见 `cement_dataset_v3/ImageSets/`）。
- 标注：自适应阈值自动生成（5×5 高斯滤波 → Otsu 反向二值化 → 3×3 开闭运算 →
  剔除 <50 px 连通域），与 CemSNet 的标注方式一致；labelme JSON 与单通道 PNG
  mask 双格式保存。
- 覆盖 3 种胶凝体系（ESP30 / FA15ESP15 / FA30）× 3 种养护温度（25/50/80 °C）。

### 目录结构

```
cement_dataset_v3/
├── JPEGImages/normal/     # 651 张 512×512 图块 + labelme JSON 标注
├── SegmentationClass/     # 单通道 mask PNG（0=背景, 1=孔隙）
├── ImageSets/             # train/val 划分（Segmentation / umamba / qfnet 三套）
└── manifest.json          # 每张母图的放大倍数/像素当量/切片记录

原图/                       # 74 张原始 SEM TIFF（含 tag 34118 像素当量）
```

> 未入仓库：`JPEGImages/unlabeled/`（2604 张离线增强副本，由 `prepare_dataset.py`
> 重新生成即可）；他人论文的验证图像因版权原因不入库。

## 2 代码

```
OWCSNet/                   # 主仓库（模型 / 训练 / 推理 / 评估 / 绘图）
├── network/               # 全部网络：owcsnet(unet_resnet50+HAAM)、DeepLabV3+、
│                          # Swin-Unet、UNet++、TransUNet、U-Net(VGG/MobileNet)、FCN、SE/CBAM/AG
├── utils/                 # 数据加载(voc)、增强(ext_transforms)、训练引擎(engine)、指标
├── 小论文10train.py        # 训练入口（SGD poly, 100 ep, crop 512, bs 8）
├── 小论文10predict.py      # 推理入口（注意 --model owcsnet）
├── predict_pores_red.py   # 外部图像孔隙分割（红色叠加，自动复刻训练预处理）
├── validate_qitalunwen.py / control_indomain.py / _ablate2.py / make_figures.py
├── train_fixmatch.py      # FixMatch 半监督（用于半监督失效分析实验）
├── eval_pore_iou.py / verify_ckpt_reproduce.py / plot_*.py
├── figures/               # 论文图（Fig3-Fig7 生成结果）
└── requirements.txt

prepare_dataset.py         # 数据集构建全流程（重采样→裁条→均衡化→切块→标注→划分）
dataset.py / config.py     # 早期数据加载配置
老方法/                    # 早期标注工具（threshold_annotator 等）
owcsnet-proof/             # 结果核验与统计脚本
```

### 环境

```
PyTorch 2.11.0 + CUDA 12.8, Python 3.12, NVIDIA RTX 5060 Ti 16GB
依赖见 OWCSNet/requirements.txt
```

### 快速复现

```bash
# 1) 构建数据集（74 张原始 TIFF → 651 标注块 + 增强副本）
python prepare_dataset.py --dry-run   # 预览
python prepare_dataset.py

# 2) 训练 OWCSNet（在 OWCSNet/ 下）
python 小论文10train.py --model owcsnet --split_dir umamba --train_image_set train \
  --num_classes 2 --output_stride 16 --epochs 100 --batch_size 8 --crop_size 512

# 3) 推理（在 OWCSNet/ 下；权重需另行获取，见下）
python 小论文10predict.py --input <图片或文件夹> \
  --ckpt run/train/<exp>/weights/best_unet_resnet50_os16_num2.pth \
  --model owcsnet --num_classes 2 --output_stride 16
```

> **重要**：推理必须复刻训练预处理（裁信息条 → 重采样 50 nm/px → 直方图均衡化），
> 否则孔隙率会严重虚高。`predict_pores_red.py` 已内置该协议并自动读取 TIFF tag
> 34118 的像素当量。

### 关键结果（验证集 mIoU，两次独立种子均值）

| 配置 | mIoU | 说明 |
|---|---|---|
| U-Net + ResNet50 无注意力 | 0.8867 | 基线 |
| **OWCSNet（HAAM@跳跃连接）** | **0.9289** | 本文方法（exp28/38） |
| SE@跳跃连接 | 0.9312 | 对照：模块结构非增益主因 |
| DeepLabV3+ ResNet50 + HAAM@ASPP | 0.9237 | 位置对照：ASPP 端增益仅 +0.28 |

核心结论：注意力模块的增益**强烈依赖于放置位置**（跳跃连接 +3.9~4.2 pp vs ASPP
输出端 +0.3~0.6 pp）；在固定挂载点上，HAAM/SE/CBAM 三者差异（≤0.55 pp）远小于
位置效应，且 SE 参数量仅为 HAAM 的 1/94。

## 3 权重与更多数据

训练权重（约 27.8 GB，exp41–exp80 的 best/last checkpoint）与半监督无标注池未
随仓库分发，如有需要请通过 GitHub Issues 联系。

论文手稿撰写中，引用前请先联系作者。
