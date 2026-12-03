# CemSNet 实验可比性审计表

> 由 audit.py 自动扫描 run/train/exp* 生成。

> **代码版本 key = (unet_resnet.md5, engine.md5, voc.md5)**，只有 key 相同 + 划分相同 + 训练集相同 的实验才能直接比较。


## 1. 全部实验明细

| exp | 模型 | attn | 种子 | 划分 | 训练集 | n_tr/n_val | unet.md5 | eng.md5 | voc.md5 | best mIoU@ep |
|---|---|---|---|---|---|---|---|---|---|---|
| exp |  |  |  |  |  | / |  |  |  | 0.7012@1 |
| exp1 |  |  |  |  |  | / |  |  |  | 0.9068@43 |
| exp10 |  |  |  |  |  | / |  |  |  | 0.9061@20 |
| exp11 |  |  |  |  |  | / |  |  |  | 0.9128@34 |
| exp12 |  |  |  |  |  | / |  |  |  | 无 |
| exp13 |  |  |  |  |  | / |  |  |  | 0.8417@10 |
| exp14 |  |  |  |  |  | / |  |  |  | 0.9131@79 |
| exp15 |  |  |  |  |  | / |  |  |  | 0.9172@77 |
| exp16 |  |  |  |  |  | / |  |  |  | 0.9183@66 |
| exp17 |  |  |  |  |  | / |  |  |  | 0.9102@100 |
| exp18 |  |  |  |  |  | / |  |  |  | 0.8327@89 |
| exp19 |  |  |  |  |  | / |  |  |  | 0.9129@91 |
| exp2 |  |  |  |  |  | / |  |  |  | 0.6957@1 |
| exp20 |  |  |  |  |  | / |  |  |  | 0.9196@96 |
| exp21 |  |  |  |  |  | / |  |  |  | 0.8810@90 |
| exp22 |  |  |  |  |  | / |  |  |  | 0.9183@54 |
| exp23 |  |  |  |  |  | / |  |  |  | 0.9204@54 |
| exp24 |  |  |  |  |  | / |  |  |  | 0.9218@81 |
| exp25 |  |  |  |  |  | / |  |  |  | 0.9250@53 |
| exp26 |  |  |  |  |  | / |  |  |  | 0.9223@95 |
| exp27 |  |  |  |  |  | / |  |  |  | 0.8877@84 |
| exp28 |  |  |  |  |  | / |  |  |  | 0.9276@69 |
| exp29 |  |  |  |  |  | / |  |  |  | 0.9258@47 |
| exp3 |  |  |  |  |  | / |  |  |  | 0.9014@46 |
| exp30 |  |  |  |  |  | / |  |  |  | 0.8286@84 |
| exp31 |  |  |  |  |  | / |  |  |  | 0.9398@38 |
| exp32 |  |  |  |  |  | / |  |  |  | 无 |
| exp33 |  |  |  |  |  | / |  |  |  | 0.9297@45 |
| exp34 | unet_resnet50 | haam | 20260804 | (默认Segmentation) |  | 519/132 | 53c1e69e8f71 | 1985bc9c6177 | 55ba56d102c4 | 0.8588@4 |
| exp35 | unet_resnet50 | haam | 20260804 | (默认Segmentation) |  | 519/132 | 53c1e69e8f71 | 1985bc9c6177 | 55ba56d102c4 | 0.9198@93 |
| exp36 | swin_unet | none | 20260804 | (默认Segmentation) | train_split | 519/132 | 53c1e69e8f71 | 087d0eff460a | 55ba56d102c4 | 0.9300@73 |
| exp37 | swin_unet | none | 20260805 | (默认Segmentation) | train_split | 519/132 | 53c1e69e8f71 | 087d0eff460a | 55ba56d102c4 | 0.9298@65 |
| exp38 | unet_resnet50 | haam | 20260805 | (默认Segmentation) | train_split | 519/132 | 53c1e69e8f71 | 087d0eff460a | 55ba56d102c4 | 0.9302@97 |
| exp39 | unet_resnet50 | none | 20260805 | (默认Segmentation) | train_split | 519/132 | 53c1e69e8f71 | 087d0eff460a | 55ba56d102c4 | 0.8857@84 |
| exp4 |  |  |  |  |  | / |  |  |  | 无 |
| exp40 | unet_mobilenet | none | 20260805 | (默认Segmentation) | train_split | 519/132 | 53c1e69e8f71 | 087d0eff460a | 55ba56d102c4 | 0.8791@91 |
| exp41 | deeplabv3plus_resnet50 | none | 20260805 | (默认Segmentation) | train_split | 519/132 | 53c1e69e8f71 | 087d0eff460a | 55ba56d102c4 | 0.9200@76 |
| exp42 | unet_resnet50 | se | 20260805 | Segmentation | train_split | 519/132 | 9d8f4a4c8229 | 06b2107927d2 | 472d6ae82bbc | 0.9307@38 |
| exp43 | unet_resnet50 | se | 20260804 | Segmentation | train_split | 519/132 | 9d8f4a4c8229 | 06b2107927d2 | 472d6ae82bbc | 0.9317@59 |
| exp44 | unet_resnet50 | cbam | 20260804 | Segmentation | train_split | 519/132 | 9d8f4a4c8229 | 06b2107927d2 | 472d6ae82bbc | 0.9269@52 |
| exp45 | unet_resnet50 | cbam | 20260805 | Segmentation | train_split | 519/132 | 9d8f4a4c8229 | 06b2107927d2 | 472d6ae82bbc | 0.9245@70 |
| exp5 |  |  |  |  |  | / |  |  |  | 0.7037@1 |
| exp6 |  |  |  |  |  | / |  |  |  | 0.9026@49 |
| exp7 |  |  |  |  |  | / |  |  |  | 0.8951@18 |
| exp8 |  |  |  |  |  | / |  |  |  | 0.9012@20 |
| exp9 |  |  |  |  |  | / |  |  |  | 0.9105@32 |

## 2. 关键对照: U-Net+ResNet50 (Segmentation/train_split 划分)

> 注意: Segmentation 划分存在母图级泄漏 (val 47/49 母图在 train 有图块)。此表仅供说明「为什么当前结论不可比」。

| attn | 代码key(unet/eng/voc) | 实验(mIoU@ep) | 均值 |
|---|---|---|---|
| none | 53c1e69e8f71/087d0eff460a/55ba56d102c4 | exp39 (exp39:0.8857@84) | 0.8857 |
| haam | 53c1e69e8f71/1985bc9c6177/55ba56d102c4 | exp34, exp35 (exp34:0.8588@4; exp35:0.9198@93) | 0.8893 |
| haam | 53c1e69e8f71/087d0eff460a/55ba56d102c4 | exp38 (exp38:0.9302@97) | 0.9302 |
| se | 9d8f4a4c8229/06b2107927d2/472d6ae82bbc | exp42, exp43 (exp42:0.9307@38; exp43:0.9317@59) | 0.9312 |
| cbam | 9d8f4a4c8229/06b2107927d2/472d6ae82bbc | exp44, exp45 (exp44:0.9269@52; exp45:0.9245@70) | 0.9257 |