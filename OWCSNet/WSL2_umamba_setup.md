# WSL2 上跑 nnU-Net / U-Mamba —— 环境搭建 checklist

目标：在 WSL2 中为论文表 5 补上 nnU-Net 与 U-Mamba 两行基线。

**先读第 3 步。** U-Mamba 依赖两个需要现场编译 CUDA kernel 的包，而 RTX 5060 Ti 是
Blackwell 架构（sm_120），官方 wheel 基本不覆盖。**编不过的概率不低，所以第 3 步是
成败闸门，务必先做，别先折腾数据。** 编不过就退回只跑 nnU-Net（纯卷积，无编译依赖）。

---

## 1. 确认 WSL2 能看到 GPU

```bash
nvidia-smi
```

要能看到 `RTX 5060 Ti` 和 CUDA 版本。看不到就先在 Windows 侧装/更新 NVIDIA 驱动
（WSL 的 GPU 支持由 Windows 驱动提供，**不要**在 WSL 里装显卡驱动）。

## 2. 建环境 + 装 PyTorch

```bash
conda create -n umamba python=3.11 -y
conda activate umamba
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
```

期望输出 `2.x.x+cu128 True (12, 0)`。`(12, 0)` 就是 sm_120，与 Windows 侧
torch 2.11.0+cu128 对齐。

## 3. 【闸门】编译 mamba 的 CUDA kernel

需要 nvcc，且版本要与 torch 的 CUDA 一致（12.8）：

```bash
conda install -c nvidia cuda-toolkit=12.8 -y
nvcc --version          # 必须显示 12.8
```

然后带上架构标志编译。`12.0` 对应 sm_120：

```bash
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=4       # 内存不够时降到 2, 否则编译会被 OOM kill
pip install causal-conv1d --no-build-isolation
pip install mamba-ssm  --no-build-isolation
```

编译很慢（每个包十几分钟到半小时）。装完立刻验一个真实前向，**光能 import 不算过**，
kernel 是懒加载的，import 成功但 forward 时报 `no kernel image is available` 很常见：

```bash
python - <<'EOF'
import torch
from mamba_ssm import Mamba
m = Mamba(d_model=64, d_state=16, d_conv=4, expand=2).cuda()
x = torch.randn(2, 128, 64).cuda()
print("forward ok:", m(x).shape)
EOF
```

打印出 `forward ok: torch.Size([2, 128, 64])` 才算过。

**编不过的处置**：放弃 U-Mamba，只跑 nnU-Net。表 5 里 U-Mamba 那行删掉，
不要留空格或写"未能复现"——写了会被问为什么。跳到第 4 步，第 6 步用
默认 trainer `nnUNetTrainer`。

## 4. 装 U-Mamba（含其自带的 nnU-Net）

```bash
cd ~
git clone https://github.com/bowang-lab/U-Mamba.git
cd U-Mamba/umamba
pip install -e .
```

U-Mamba 仓库里的 `umamba/` 是一份改过的 nnU-Net v2，装它就同时有了
`nnUNetv2_*` 全套命令，**不要另外再 pip install nnunetv2**，会冲突。

只跑 nnU-Net 的话，直接 `pip install nnunetv2` 即可，不用克隆这个仓库。

## 5. 设环境变量 + 转数据

```bash
mkdir -p ~/nnunet/{nnUNet_raw,nnUNet_preprocessed,nnUNet_results}
export nnUNet_raw=~/nnunet/nnUNet_raw
export nnUNet_preprocessed=~/nnunet/nnUNet_preprocessed
export nnUNet_results=~/nnunet/nnUNet_results
```

建议把这三行写进 `~/.bashrc`，否则每开一个 shell 都要重设，忘了会报
莫名其妙的路径错误。

转数据（脚本在 Windows 侧，WSL 里通过 `/mnt/d` 访问）：

```bash
cd "/mnt/d/MachineLearning/Deeplearning/水泥图像分割数据集/CemSNet"
python to_nnunet.py --split grouped --dataset_id 2 --dataset_name CementPoreGrouped --out_root $nnUNet_raw
```

口径已定：用 **`grouped`**（母图级划分，534 / 117，零母图重叠），与重跑后的 exp47–exp51
一致。旧的 `--split main`（519 / 132）存在母图级泄漏，已弃用，见第 8 节。

Windows 侧已经导出过一份到 `水泥图像分割数据集/nnUNet_raw/Dataset002_CementPoreGrouped`，
若 WSL 里 `$nnUNet_raw` 指向别处，直接 `cp -r` 那个目录过去也行，不必重跑脚本。

## 6. 预处理 → 覆盖划分 → 训练

**顺序不能反。** `plan_and_preprocess` 会在 `nnUNet_preprocessed` 里生成它自己的
5 折 `splits_final.json`，必须在预处理**之后**用我们的单折版本覆盖它：

```bash
nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity

cp $nnUNet_raw/Dataset002_CementPoreGrouped/splits_final.json \
   $nnUNet_preprocessed/Dataset002_CementPoreGrouped/splits_final.json

python - <<'EOF'
import json, os, re
p = os.path.join(os.environ['nnUNet_preprocessed'],
                 'Dataset002_CementPoreGrouped', 'splits_final.json')
s = json.load(open(p))
tr, va = s[0]['train'], s[0]['val']
P = lambda L: set(re.sub(r'_q\d+_v\d+_orig$', '', x) for x in L)
print('folds', len(s), 'train', len(tr), 'val', len(va))
print('母图重叠', len(P(tr) & P(va)))
EOF
```

必须打印 `folds 1 train 534 val 117` 且 `母图重叠 0`。
如果打印 `folds 5`，说明覆盖失败或顺序反了。

训练，**只跑 fold 0**：

```bash
# U-Mamba (两个变体, 论文里通常报 Bot)
nnUNetv2_train 2 2d 0 -tr nnUNetTrainerUMambaBot
nnUNetv2_train 2 2d 0 -tr nnUNetTrainerUMambaEnc

# 只跑 nnU-Net 时
nnUNetv2_train 2 2d 0
```

默认 1000 epoch × 250 iteration，2D 单卡大约 20–30 小时。想先看能不能跑通，
加 `-tr nnUNetTrainer_5epochs` 之类的短 trainer 试水，或直接 Ctrl-C 看前几个
epoch 的 loss 是否下降。

## 7. 取指标：不要直接用 nnU-Net 报的数

nnU-Net 训练完在 `$nnUNet_results/.../fold_0/validation/summary.json` 里给的是
**前景类** Dice 和 IoU，不含背景类，因此那里没有本文定义的 mIoU（式 15 是对
背景与孔隙两类求平均）。直接抄前景 IoU 填进表 5 会低估一大截，抄 Dice 更是量纲不同。

另外 nnU-Net 默认会自动搜索连通域后处理，其余各行都没有后处理，为可比应关掉：
评估时用 `validation/` 下的原始预测，不要用 `validation_postprocessed/`。

正确做法是把 fold 0 的验证集预测导出，用我们自己的评估口径（式 14–19）算：

```bash
nnUNetv2_predict -i $nnUNet_raw/Dataset002_CementPoreGrouped/imagesTr \
                 -o ~/nnunet/pred_umamba_fold0 \
                 -d 2 -c 2d -f 0 -tr nnUNetTrainerUMambaBot \
                 --disable_tta
```

注意 `-i` 给的是全部 651 张，预测完只取 val 的那 117 张来算指标（多预测的部分
是训练集，不能算进去）。`--disable_tta` 是因为其余各行都没做测试时增强。

评估脚本 `eval_nnunet_pred.py` 已写好并测过，与其余各行走同一套指标实现
（`utils/stream_metrics.py`，式 14–19）。跑完后在 Windows 侧执行：

```bash
python eval_nnunet_pred.py \
  --pred_dir <预测目录> \
  --gt_dir   ../nnUNet_raw/Dataset002_CementPoreGrouped/labelsTr \
  --splits   ../nnUNet_raw/Dataset002_CementPoreGrouped/splits_final.json \
  --out nnunet_eval_grouped.json
```

`--splits` 会把评估锁定在 fold 0 的 117 张 val 上；若预测没跑全，脚本会直接报错而
不是按少的算（那会让指标虚高）。

## 8. 划分口径（已定：`grouped`）

| 划分 | train / val | 母图重叠 | 状态 |
|---|---|---|---|
| `main`（ImageSets/Segmentation） | 519 / 132 | 47 / 49 个母图重叠 | **已弃用** |
| `grouped`（ImageSets/umamba） | 534 / 117 | 0 | **全文口径** |

`main` 存在母图级泄漏：验证集 49 个母图里 47 个的其他图块出现在训练集，而同母图
图块是同一张 SEM 图的非重叠裁块（同试样、同倍数、同抛光划痕、同亮度分布），
相关性很高，指标偏乐观。故已改用 `grouped`，所有模型正在重跑（exp47 起）。

泄漏的代价可直接量化：同为 U-Net + ResNet50 无注意力，`main` 下为 0.8877（exp27），
`grouped` 下降到 0.8642 / 0.8720（exp47 / exp48）。**两份划分的验证集不同，
指标不能并排放进同一张表**，旧划分的数字不可与新数字混用。

## 9. 协议不可比，必须在表 5 脚注里写明

即使划分锁成一样，nnU-Net / U-Mamba 与其余各行仍有系统性差异：

| 项 | 本文其余各模型 | nnU-Net / U-Mamba |
|---|---|---|
| 轮数 | 100 epoch | 1000 epoch × 250 iter |
| 学习率 | poly, lr=0.01 | 自带 poly, lr=0.01, SGD+nesterov |
| patch size | 固定 512×512 | 自动规划（可能不是 512） |
| 归一化 | ToTensor + ImageNet 固定均值方差 | 逐图 z-score（见 `to_nnunet.py` 注释） |
| 增强 | 本文流水线 | nnU-Net 自带重增强 |
| 深监督 | 无 | 有 |
| 后处理 | 无 | 默认有（按第 7 节关掉） |

因此这两行只能作为**强基线参考**，不参与 3.1 节关于注意力放置位置的结论。
表 5 脚注需明写这一点——这是我这边改论文时会加的，不用你操心。

## 10. 常见报错

| 报错 | 原因 |
|---|---|
| `no kernel image is available for execution` | mamba kernel 没为 sm_120 编译，回到第 3 步重编 |
| `nnUNet_preprocessed is not defined` | 环境变量没设，或换了 shell，见第 5 步 |
| `folds 5` 而非 `folds 1` | 覆盖 splits_final.json 的顺序反了，见第 6 步 |
| 预处理时 label 值报错 | 不会发生，mask 已是 {0,1} 单通道 L，脚本已核 |
| 编译被 kill | 内存不够，降 `MAX_JOBS=2`，或给 WSL 加内存（`.wslconfig` 里 `memory=16GB`） |
| `numTraining` 与文件数不符 | 别手动往 imagesTr 里加文件，重跑 to_nnunet.py |
