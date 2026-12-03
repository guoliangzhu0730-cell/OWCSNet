# OWCSNet "证明模型好" 实验执行手册

> 目标：用一套**统一、无泄漏、代码冻结**的协议重跑关键实验，产出可信的结论表。
> 你在 PyCharm 里自己跑；本文档给精确命令、跑完怎么核对、怎么填论文。

---

## 0. 背景：当前数据为什么不能用（先看审计表）

`audit_report.md` 已自动扫描全部 46 个实验，得出两个硬结论：

1. **全部实验都跑在"母图泄漏"的 `Segmentation` 划分上**（519/132，图块级随机，val 的 49 个母图里有 47 个在 train 也出现图块）。这会系统性抬高 mIoU，不能作为论文主表。
2. **注意力对照跨越了两次代码改动**：
   - HAAM 实验（exp28/38）跑在**旧代码**：`unet_resnet.py=53c1e69e8f71`
   - SE/CBAM 实验（exp42–45）跑在**新代码**：`unet_resnet.py=9d8f4a4c8229`（且 engine.py/voc.py 也变了）
   - 所以"SE(0.9312) > HAAM(0.9302)"这个结论**不可信**——不是同一个代码版本，不能比。

> 结论：要"证明 OWCSNet 好"，必须在**当前代码版本 + umamba 无泄漏划分 + 同一套种子**下重跑。当前代码 = 新版本（`9d8f4a4c8229`），就是 SE/CBAM 已经用过的版本，直接冻结它即可。

---

## 1. 冻结代码（跑之前做一次，防重蹈覆辙）

当前关键文件 md5（已帮你算好，作为 V2 基线）：

| 文件 | md5(前12位) |
|---|---|
| network/unet_resnet.py | 9d8f4a4c8229 |
| network/modeling.py | 6fdf9f931bac |
| network/haam.py | 721ada512a1e |
| network/attention.py | c204f4ea70a5 |
| utils/engine.py | 06b2107927d2 |
| utils/voc.py | 472d6ae82bbc |

**冻结方式（任选其一）：**
- `git add -A && git commit -m "freeze V2 baseline before fair re-run"`（推荐，如果你有 git）；
- 或把 `run/train/exp38/config.json` 里的 `src_md5` 段抄下来存成一个 `FROZEN_V2.md`。

> 规则：**从这一刻起到全部实验跑完，不要改 network/、utils/ 下的任何文件。** 每次跑完，`config.json` 里的 `src_md5` 会自动记录，跑完一核对就知道有没有人中途改代码。

---

## 2. 统一协议（所有实验共用）

- **划分**：`--split_dir umamba --train_image_set train`（母图级分组，train=42 母图/534 图块，val=18 母图/117 图块，**母图零重叠**）。
  - 已验证：`ImageSets/umamba/{train.txt(534),val.txt(117)}`，且 `JPEGImages/normal/` 里 1302 个 `_orig` 文件与列表 stem 完全对得上。
- **种子**：每个配置跑 **2 个种子** `--random_seed 20260804` 和 `20260805`（报告"均值 ± 单次值"）。
- **其余超参**（与之前一致）：`--num_classes 2 --output_stride 16 --epochs 100 --batch_size 8 --crop_size 512 --lr 0.01 --gpu_id 0`。
- **每次跑完**：新 exp 目录自动递增（exp46, exp47, …）。跑完一个就在 `_exps.txt` 里补一行，格式照旧。

> 通用命令模板（替换 `<MODEL>` `<ATTN>` `<SEED>`）：
> ```bash
> python train.py --model <MODEL> --attn <ATTN> --split_dir umamba --train_image_set train \
>   --num_classes 2 --output_stride 16 --epochs 100 --batch_size 8 --crop_size 512 \
>   --lr 0.01 --gpu_id 0 --random_seed <SEED>
> ```

---

## 3. 实验矩阵（按优先级）

### Phase A：注意力模块公平对照（核心，证明 OWCSNet 模块/位置有效）

同一架构 U-Net+ResNet50、同一划分、当前代码，只变跳跃连接上的注意力：

| # | 命令 | 说明 |
|---|---|---|
| A1 | `--model unet_resnet50 --attn none` | baseline（无注意力） |
| A2 | `--model unet_resnet50 --attn se` | SE 对照 |
| A3 | `--model unet_resnet50 --attn cbam` | CBAM 对照 |
| A4 | `--model unet_resnet50 --attn haam` | **OWCSNet** |

每个跑 2 个种子。**这是你论文最核心的一张表。**

### Phase B：注意力位置消融（证明"位置 > 模块"，这是你论文真正的新意）

| # | 命令 | 说明 |
|---|---|---|
| B1 | `--model deeplabv3plus_resnet50`（无 HAAM） | 位置 B baseline |
| B2 | `--model deeplabv3plus_resnet50 --use_haam` | HAAM 在 ASPP 输出端（Yang 等的原始位置） |
| B3 | `--model unet_mobilenet --attn none` / `--attn haam` | MobileNetV2 骨干复现位置结论 |
| B4 | `--model deeplabv3plus_mobilenet`（±`--use_haam`） | MobileNetV2 骨干复现位置结论 |

> 目的：证明"同一 HAAM，放跳跃连接 +3~4 个点、放 ASPP 输出端 +0.3~0.6 个点"，且结论在 ResNet50 / MobileNetV2 两个骨干上同向复现。

### Phase C：SOTA 对比（证明不输主流模型）

| # | 命令 | 说明 |
|---|---|---|
| C1 | `--model unet_vgg` | 原始 U-Net（从零训，最强基线参照） |
| C2 | `--model swin_unet` | Swin-Unet（`--crop_size` 必须 512） |
| C3 | nnU-Net | 自配置框架，走 `to_nnunet.py` 导出 + 官方训练 |
| C4 | U-Mamba | 自配置框架，参考 `WSL2_umamba_setup.md` |

> nnU-Net / U-Mamba 是自配置框架，用官方默认配置（和你之前计划一致），但要在论文里写明"自配置 vs 固定超参"这一差异，避免被质疑不公平。

### Phase D：半监督（证明数据效率）

半监督脚本 `train_fixmatch.py` 目前**硬编码 `split_dir="Segmentation"`**，需要先打一个小补丁（见 §5）才能跑在 umamba 上。补丁后：

| # | 命令 | 说明 |
|---|---|---|
| D1 | `python train_fixmatch.py --model unet_resnet50 --use_haam --split_dir umamba --unlabeled_list unlabeled_no_leak --epochs 100 --random_seed <SEED>` | 无泄漏半监督 |
| D2 | 同上，但 `--unlabeled_list ""`（扫全 unlabeled 目录，含 val 副本） | 泄漏对照，量化泄漏虚高 |

> 注意：无标注池的"no_leak"列表目前只有 `Segmentation/unlabeled_no_leak.txt`（2076 张），它是按 Segmentation 划分的。若半监督也要完全对齐 umamba，需按 umamba 的 train 母图重新生成 no_leak 列表（见 §5.3）。

### Phase E：孔隙类指标（把"好"讲在刀刃上）

训练里只写了 mIoU，但混淆矩阵含孔隙类全部信息，用现成脚本重评：

```bash
python eval_pore_iou.py --exps <A1..A4 的新 exp 号> --split_dir umamba --out pore_iou_umamba.json
```

> 输出 `IoU_pore` / `Dice_pore`。二分类里 mIoU 被背景类拉高、对孔隙不敏感；**孔隙类 IoU/Dice 才是体现 OWCSNet 边缘/小孔优势的指标**，论文里要主推这一列。

---

## 4. 跑完怎么核对（必做）

1. 打开每个新 exp 的 `config.json`，确认 `src_md5` 与 §1 冻结基线一致（尤其 `unet_resnet.py=9d8f4a4c8229`）。
2. 确认 `n_train=534`、`n_val=117`（打印或 config 里看），说明确实跑在 umamba。
3. 用 `aggregate_results.py`（见下）汇总所有新 exp 的 best mIoU + 均值，生成论文用表。
4. 用 `eval_pore_iou.py` 补孔隙类列。

---

## 5. 需要的小补丁（在 PyCharm 里改，改完立刻重新 md5 冻结）

### 5.1 `train_fixmatch.py` 增加 `--split_dir`（半监督对齐 umamba）

在 `get_labeled_dataset` 里两处 `VOCSegmentation(...)` 加 `split_dir=opts.split_dir`；并在 `__main__` 加参数：

```python
parser.add_argument("--split_dir", type=str, default="Segmentation",
                    help="ImageSets 下的 split 子目录; umamba=母图级无泄漏")
```

并把 `get_labeled_dataset` / `UnlabeledDataset` 里写死的 `"Segmentation"` 换成 `opts.split_dir`。

### 5.2 `train_fixmatch.py` 增加 `--attn`（半监督也走统一 attn 语义）

目前半监督只有 `--use_haam` 布尔。若要半监督下也对比 SE/CBAM，仿照 `train.py` 加 `--attn` 并透传给 `build_model`。

### 5.3 生成 umamba 版 no_leak 无标注列表（半监督无泄漏）

按 umamba 的 train 母图（42 个）过滤 `unlabeled/` 目录，生成 `ImageSets/umamba/unlabeled_no_leak.txt`（≈534×4 增强副本）。可复用 `split_summary.json` 里的 `train.groups` 正则 `^(.*?)_m\d+_q\d+_v\d+_` 过滤。

> 若嫌麻烦：半监督这一节可以先只做 D2（泄漏对照）来支撑你论文里"量化数据泄漏"那一段；D1 无泄漏半监督作为加分项后补。

---

## 6. 论文里最终该放的表（目标形态）

| 表 | 内容 | 划分 |
|---|---|---|
| 表1 | 注意力模块对照：none / SE / CBAM / HAAM（均值±单次值，2 种子） | umamba |
| 表2 | 注意力位置对照：U-Net跳连 vs ASPP输出，ResNet50/MobileNetV2 | umamba |
| 表3 | 与主流方法对比：U-Net(VGG) / DeepLabV3+ / Swin-Unet / nnU-Net / U-Mamba / **OWCSNet** | umamba |
| 表4 | 孔隙类 IoU / Dice（除 mIoU 外） | umamba |
| 表5 | 半监督 + 泄漏量化 | umamba / 对照 |

---

## 7. 预期结论（诚实版）

跑完后最可能的真实情况是：
- **HAAM 在跳连上确实带来显著增益**（vs 无注意力），且**位置（跳连 vs ASPP）是主因**；
- **SE 可能与 HAAM 接近甚至略高**（SE 是极强基线）。若如此，论文叙事改为：**"注意力放在跳跃连接这一位置是核心，HAAM 以可控参数（通道压缩后 16.46M，压缩比 4.62×）取得与/优于 SE/CBAM 的性能，且在边缘/小孔上更稳"**——用孔隙类 IoU/Dice 和参数量两条腿支撑，而不是死磕 mIoU 一个小数点。
- 若重跑后 SE 明显 > HAAM，**不要硬写 HAAM 更好**，诚实报告并强调位置贡献，这反而让你的论文更可信。
