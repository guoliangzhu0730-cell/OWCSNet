# 给训练加"每 epoch 孔隙 IoU / 孔隙 Dice"两列 —— 补丁

> 改 2 个文件：`utils/seg_metrics_logger.py` 和 `train.py`（半监督脚本 `train_fixmatch.py` 同样改法）。
> 改完**重新训练**，metrics.csv 每行就有 `val_pore_iou` / `val_pore_dice` 两列。

---

## ① `utils/seg_metrics_logger.py`

### 1.1 `SegMetricHistory` 加两个字段（在 `val_fwiou` 下面）

```python
    val_fwiou: List[float] = field(default_factory=list)
    # 新增: 孔隙类 (类别1) 的 IoU 与 Dice (每 epoch 验证时计算)
    val_pore_iou: List[float] = field(default_factory=list)
    val_pore_dice: List[float] = field(default_factory=list)
```

### 1.2 `fieldnames` 加两列（在 `"val_fwiou"` 后面）

```python
            "val_fwiou",
            "val_pore_iou",
            "val_pore_dice",
            "mask_ratio",
```

### 1.3 `log_epoch` 签名加两个可选参数，并写进 row / history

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
        val_pore_iou: Optional[float] = None,     # 新增
        val_pore_dice: Optional[float] = None,    # 新增
    ) -> None:
```

row 字典里加（在 `"val_fwiou": ...` 那行后面）：

```python
            "val_pore_iou": self._safe_float(val_pore_iou) if val_pore_iou is not None else "",
            "val_pore_dice": self._safe_float(val_pore_dice) if val_pore_dice is not None else "",
```

history 追加（在 `self.history.val_fwiou.append(...)` 后面）：

```python
        if val_pore_iou is not None:
            self.history.val_pore_iou.append(self._safe_float(val_pore_iou))
        if val_pore_dice is not None:
            self.history.val_pore_dice.append(self._safe_float(val_pore_dice))
```

### 1.4 `save_plots` 里加第 5 张孔隙曲线（可选，画孔隙 IoU/Dice 随 epoch 变化）

```python
        # 5) 孔隙类 IoU / Dice (每 epoch)
        if len(self.history.val_pore_iou) > 0:
            plt.figure()
            plt.plot(epochs, self.history.val_pore_iou, label="val_pore_IoU", color="tab:red")
            plt.plot(epochs, self.history.val_pore_dice, label="val_pore_Dice", color="tab:orange")
            plt.xlabel("epoch")
            plt.ylabel("score")
            plt.title("Pore-Class IoU / Dice")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(self.exp_dir, "pore_metrics_curve.png"), dpi=200)
            plt.close()
```

---

## ② `train.py`

### 2.1 在 `val_score = validate(...)` 之后、`metrics_logger.log_epoch(...)` 之前，加两行计算：

```python
        # 孔隙类指标 (每 epoch): 类别1 = 孔隙
        cm = metrics.confusion_matrix
        val_pore_iou = float(val_score["Class IoU"][1])
        val_pore_dice = float(2 * cm[1, 1] / (cm[1, :].sum() + cm[:, 1].sum()))
```

### 2.2 把 `metrics_logger.log_epoch(...)` 调用末尾加上两个参数：

```python
        metrics_logger.log_epoch(
            epoch=epoch + 1,
            lr=lr_now,
            train_loss=train_loss_epoch,
            train_pacc=train_pacc_epoch,
            val_loss=val_loss_epoch,
            val_score=val_score,
            val_pore_iou=val_pore_iou,      # 新增
            val_pore_dice=val_pore_dice,    # 新增
        )
```

---

## ③ `train_fixmatch.py`（半监督脚本，同样的两处改法）

在它的 `metrics_logger.log_epoch(...)` 调用里同样加 `val_pore_iou=..., val_pore_dice=...`，计算代码放在它的 `val_score = validate(...)` 之后。

---

## 改完后的效果

- metrics.csv 表头变为：`epoch, lr, train_loss, train_pacc, val_loss, val_pacc, val_macc, val_miou, val_fwiou, **val_pore_iou, val_pore_dice**, mask_ratio, mask_ratio_fg`
- 每个 epoch 一行，孔隙 IoU/Dice 都有对应值；
- exp 目录还会多生成 `pore_metrics_curve.png`（孔隙指标随 epoch 曲线）。

## 注意

- 改代码会改变 `src_md5` 指纹 → 和新实验的"代码冻结基线"不同，**属预期**；跑完这批实验后，把新的 md5 记为 V3 基线即可。
- 已经跑完的 exp47–51 **无法补**每 epoch 列（只有 best/last 两个 checkpoint），只能补最终两列（eval_all_umamba 已做）。
