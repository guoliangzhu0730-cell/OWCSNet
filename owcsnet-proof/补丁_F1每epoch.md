# 给训练加"每 epoch 训练/验证 F1"两列 + F1 曲线 —— 补丁

> 目标：metrics.csv 每行多两列 `train_f1_pore` / `val_f1_pore`（孔隙类 F1 = 孔隙类 Dice），
> 并在每个 exp 目录自动生成 `f1_curve.png`（train/val F1 随 epoch 变化，直接用于画图）。
> 改 2 个文件：`utils/seg_metrics_logger.py`、`train.py`（半监督 `train_fixmatch.py` 同样改法）。

---

## ① `utils/seg_metrics_logger.py`

### 1.1 `SegMetricHistory` 加两个字段（在 `val_fwiou` 之后）

```python
    val_fwiou: List[float] = field(default_factory=list)
    # 新增: 孔隙类 F1 (Dice), 每 epoch
    train_f1_pore: List[float] = field(default_factory=list)
    val_f1_pore: List[float] = field(default_factory=list)
```

### 1.2 `fieldnames` 加两列

```python
            "train_pacc",
            "train_f1_pore",        # 新增
            ...
            "val_fwiou",
            "val_f1_pore",          # 新增
```

（保持 train 系列和 val 系列各自集中即可，位置灵活。）

### 1.3 `log_epoch` 签名加两个可选参数

```python
    def log_epoch(
        self,
        epoch: int,
        lr: float,
        train_loss: float,
        train_pacc: float,
        val_loss: float,
        val_score: Dict[str, float],
        mask_ratio: Optional[float] = None,
        mask_ratio_fg: Optional[float] = None,
        train_f1_pore: Optional[float] = None,   # 新增
        val_f1_pore: Optional[float] = None,     # 新增
    ) -> None:
```

row 字典里加：

```python
            "train_f1_pore": self._safe_float(train_f1_pore) if train_f1_pore is not None else "",
            "val_f1_pore": self._safe_float(val_f1_pore) if val_f1_pore is not None else "",
```

history 追加：

```python
        if train_f1_pore is not None:
            self.history.train_f1_pore.append(self._safe_float(train_f1_pore))
        if val_f1_pore is not None:
            self.history.val_f1_pore.append(self._safe_float(val_f1_pore))
```

### 1.4 `save_plots` 加 F1 曲线（第 6 张图）

```python
        # 6) 孔隙类 F1 (Dice): train vs val, 每 epoch
        if len(self.history.val_f1_pore) > 0:
            plt.figure()
            plt.plot(epochs, self.history.train_f1_pore, label="train_f1_pore", color="tab:blue")
            plt.plot(epochs, self.history.val_f1_pore, label="val_f1_pore", color="tab:red")
            plt.xlabel("epoch")
            plt.ylabel("F1 (pore Dice)")
            plt.title("Pore-Class F1 (Dice)")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(self.exp_dir, "f1_curve.png"), dpi=200)
            plt.close()
```

---

## ② `train.py`

### 2.1 创建训练用混淆矩阵（在 `metrics = build_metrics(opts)` 那行旁边）

```python
    metrics = build_metrics(opts)
    train_metrics = build_metrics(opts)   # 新增: 统计训练集混淆矩阵, 用于算训练 F1
```

### 2.2 每个 epoch 开始处重置（在 `model.train()` 之后即可）

```python
        train_metrics.reset()   # 新增: 清空上个 epoch 的训练混淆矩阵
```

### 2.3 训练循环里累计混淆矩阵（在已有的 `with torch.no_grad():` 块内、`correct_pixels` 那两行之后）

```python
            with torch.no_grad():
                preds = outputs.detach().max(dim=1)[1]
                valid_mask = (labels != 255)
                total_pixels += valid_mask.sum().item()
                correct_pixels += ((preds == labels) & valid_mask).sum().item()
                train_metrics.update(labels.cpu().numpy(), preds.cpu().numpy())   # 新增
```

> 说明：`StreamSegMetrics.update` 内部会自动过滤 label=255，无需手动掩码；每 batch 一次 numpy bincount，开销可忽略。

### 2.4 验证后算验证 F1（在 `val_score = validate(...)` 之后）

```python
        # 新增: 验证集孔隙类 F1 (从验证混淆矩阵直接算)
        cm_v = metrics.confusion_matrix
        val_f1_pore = float(2 * cm_v[1, 1] / (cm_v[1, :].sum() + cm_v[:, 1].sum()))
```

### 2.5 训练 F1（在 `train_pacc_epoch = ...` 那行附近）

```python
        # 新增: 训练集孔隙类 F1
        cm_t = train_metrics.confusion_matrix
        train_f1_pore = float(2 * cm_t[1, 1] / (cm_t[1, :].sum() + cm_t[:, 1].sum()))
```

### 2.6 `metrics_logger.log_epoch(...)` 调用末尾加两个参数

```python
        metrics_logger.log_epoch(
            epoch=epoch + 1,
            lr=lr_now,
            train_loss=train_loss_epoch,
            train_pacc=train_pacc_epoch,
            val_loss=val_loss_epoch,
            val_score=val_score,
            train_f1_pore=train_f1_pore,   # 新增
            val_f1_pore=val_f1_pore,       # 新增
        )
```

---

## ③ `train_fixmatch.py`（半监督，同样 6 处）

逻辑完全一样：建 `train_metrics`、epoch 开始 reset、labeled batch 里 `train_metrics.update(labels.cpu().numpy(), preds.cpu().numpy())`（它在 `with torch.no_grad():` 里已有 preds 计算）、验证后算 `val_f1_pore`、log_epoch 加两个参数。

---

## 改完后的效果

- metrics.csv 表头含：`..., train_pacc, train_f1_pore, ..., val_fwiou, val_f1_pore, ...`
- 每个 epoch 一行，train/val F1 都有值；
- 每个 exp 目录多一张 `f1_curve.png`（train_f1 vs val_f1 曲线，可直接放论文或补充材料）；
- 跨 exp 对比的 F1 曲线，用 `plot_loss_curves.py` 的思路读各 exp 的 metrics.csv 叠加即可（要的话我再给脚本）。

## ⚠️ 必须知道

- **改代码后必须重新训练**，历史实验（exp47–51）无法回填每 epoch F1（只有 best/last 两个 checkpoint）。
- 改代码会改变 `src_md5` → 与新实验的"冻结基线"不同，属预期；这批跑完记为 V3 基线即可。
- `train_f1_pore` 是在**带增强、训练模式**下统计的，数值会比 val 高，属正常；画图时两条线分开看，别硬比绝对值。

## 下一步（等你确认）

补丁给你了。你需要**重新训练**才有每 epoch F1 数据。请告诉我：
1. **重跑哪些实验？**（Phase A 全部 8 个？还是只重跑 HAAM/none/SE 这几个关键对比？）
2. 重跑时**建议一起跑 Phase B（位置消融）**，反正都是重跑，一次把 Phase A+B 都带上 F1。
3. 需要我把"跨 exp 叠加 F1 曲线"的画图脚本也写好吗（读多个 metrics.csv 的 train/val F1 列出图）？
