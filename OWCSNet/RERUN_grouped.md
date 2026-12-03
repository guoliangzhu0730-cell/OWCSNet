# 无泄漏划分（umamba，534/117）重跑清单

口径：`--split_dir umamba --train_image_set train --epochs 100`，其余超参与旧划分完全一致
（lr=0.01 poly、batch 8、crop 512、ImageNet 预训练主干、output_stride 16）。
两个种子固定为 `20260804` / `20260805`，与旧划分同一对，便于对照泄漏的影响。

**旧划分（Segmentation，519/132）的所有数字作废，不可与本清单的结果混入同一张表。**
nnU-Net 与 U-Mamba 两行已取消，不再跑。

---

## 已完成

| exp | 模型 | 注意力 | seed | best mIoU | 用于 |
|---|---|---|---|---|---|
| exp47 | unet_resnet50 | none | 20260804 | 0.8642@66 | 表 3, 表 4 |
| exp48 | unet_resnet50 | none | 20260805 | 0.8720@56 | 表 3, 表 4 |
| exp49 | unet_resnet50 | se | 20260804 | 0.9228@74 | 表 4 |
| exp50 | unet_resnet50 | haam | 20260804 | 0.9260@68 | 表 3, 表 4, 表 5 |
| exp51 | unet_resnet50 | haam | 20260805 | **进行中** | 表 3, 表 4, 表 5 |

exp46 为中断的空目录（配置同 exp50），不计入。

---

## 待跑（25 次，按优先级分四批）

### 第一批：补齐表 4（模块受控对照）— 3 次

表 4 是 3.2 节的核心，也是唯一一处直接反驳文献"HAAM 优于 SE/CBAM"论断的实验。
新划分下 HAAM 0.9260 已高于 SE 0.9228（旧划分是反的），但差 0.32 个百分点、
且 HAAM 第二个种子未完，现在还不能得出任何方向性结论——必须先把这 3 次补齐。

```
python train.py --model unet_resnet50 --attn se   --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_resnet50 --attn cbam --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_resnet50 --attn cbam --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
```

### 第二批：补齐表 5（与主流方法对比）— 8 次

`unet_vgg` / `swin_unet` 不支持 `--attn`，无注意力变体直接不加该参数。

```
python train.py --model unet_vgg  --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_vgg  --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model swin_unet --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model swin_unet --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_resnet50  --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_resnet50  --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_mobilenet --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_mobilenet --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
```

后 4 次同时充当表 3 的"DeepLabV3+ 无 HAAM"两组，不重复跑。

### 第三批：补齐表 3（放置位置消融）— 8 次

`unet_mobilenet` / `deeplabv3plus_*` 用 `--use_haam`（旧接口），
只有 `unet_resnet50` 支持 `--attn`。DeepLabV3+ 侧的 `--use_haam` 挂在 ASPP 输出端，
U-Net 侧挂在跳跃连接——这正是 3.1 节要对比的两个位置。

```
python train.py --model unet_mobilenet --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_mobilenet --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_mobilenet --use_haam --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_mobilenet --use_haam --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_mobilenet --use_haam --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_mobilenet --use_haam --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_resnet50  --use_haam --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model deeplabv3plus_resnet50  --use_haam --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
```

---

### 第四批：新增的三个近期主流对比模型 — 6 次

代码已写好并通过前向 / 单步反传自检（512 与 256 输入均可，参数量见下），三行的
共同点是**编码器主干口径与其余各行一致**（除 TransUNet，见其脚注）。

| 表 5 行 | 命令里的模型 | 参数量 | 主干权重 |
|---|---|---|---|
| Attention U-Net (ResNet50) | `unet_resnet50 --attn ag` | 45.8 M | torchvision ResNet50 IMAGENET1K_V1 |
| UNet++ (ResNet50) | `unetpp_resnet50` | 51.6 M | 同上（与 U-Net 各行共用 `ResNetBackbone`） |
| TransUNet (R50-ViT-B/16) | `transunet` | 102.6 M | timm `vit_base_r50_s16_384.orig_in21k_ft_in1k`（21k 预训练 + 1k 微调，已预下载） |

（对照：U-Net+ResNet50 无注意力 43.9 M，加 HAAM 后 60.4 M。）

```
python train.py --model unet_resnet50 --attn ag --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unet_resnet50 --attn ag --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unetpp_resnet50 --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model unetpp_resnet50 --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
python train.py --model transunet --random_seed 20260804 --split_dir umamba --train_image_set train --epochs 100
python train.py --model transunet --random_seed 20260805 --split_dir umamba --train_image_set train --epochs 100
```

三点要注意：

1. **Attention U-Net 那两次同时进表 4**。它的注意力门挂在与 HAAM/SE/CBAM
   完全相同的位置（`unetUp` 的 skip 输入端），所以表 4 的"模块受控对照"由
   3 组变成 4 组，这一批跑完不必为表 4 重复跑。
2. **TransUNet 权重已预下载**（timm `vit_base_r50_s16_384.orig_in21k_ft_in1k`，
   HF 缓存路径 `~/.cache/huggingface/hub/models--timm--vit_base_r50_s16_384.orig_in21k_ft_in1k`），
   跑训练时不会再下。选这一组而非纯 21k 那组的原因：最终监督数据是 ImageNet-1k，
   与其余各行 torchvision IMAGENET1K_V1 同源，口径更一致。
3. **TransUNet 的参数量是其余各行的 2 倍以上**。这一点我会在表 5 下方写成脚注，
   避免读成"同等容量下的比较"——它赢了不能算"Transformer 更强"，
   输了也不能算"Transformer 不行"。

---

## 时间估计

25 次 × 约 1.3 h ≈ **32 小时**（TransUNet 每轮明显更慢，102 M 参数 + 12 层
自注意力，两次合计可能要 5~6 h；ResNet50/VGG 略慢，MobileNetV2 略快）。
第一批 3 次约 4 h，跑完就能定 3.2 节的结论。

## 跑完之后我这边要做的

1. 用 `eval_pore_iou.py --exps ... --split_dir umamba` 重评孔隙类 IoU/Dice
   （已改好：`--split_dir` 默认 `umamba`、`--train_image_set` 默认 `train`，
   `detect_attn` 也已能认出 `ag`）
2. 重画图 7 / 附图 S1（换成新划分的 checkpoint，样本也要从新的 `umamba/val.txt` 里重选）
3. 重写表 3 / 表 4 / 表 5 及对应正文，2.3 节的"数据划分"段改为母图级划分
4. 4.3 节关于泄漏的局限性讨论改写为"已消除"，并补上泄漏代价的量化（约 2 个百分点）
