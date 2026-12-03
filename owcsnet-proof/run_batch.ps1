# run_batch.ps1 —— OWCSNet 公平重跑 批量脚本
# 用法: 在 CemSNet 目录下, 于 PowerShell 里运行:
#   powershell -ExecutionPolicy Bypass -File run_batch.ps1
# 或直接逐段复制命令到 PyCharm 终端手动跑。
#
# 注意: 跑之前先按 runbook.md §1 冻结代码; 本脚本不会改任何源码。

$ErrorActionPreference = "Stop"
Set-Location "D:\MachineLearning\Deeplearning\水泥图像分割数据集\CemSNet"

$SEEDS = @(20260804, 20260805)

# 公共 flags (umamba 无泄漏划分)
$COMMON = "--split_dir umamba --train_image_set train --num_classes 2 --output_stride 16 --epochs 100 --batch_size 8 --crop_size 512 --lr 0.01 --gpu_id 0"

Write-Host "===== Phase A: U-Net+ResNet50 注意力对照 =====" -ForegroundColor Cyan
foreach ($attn in @("none", "se", "cbam", "haam")) {
    foreach ($seed in $SEEDS) {
        Write-Host "`n>>> A: unet_resnet50 attn=$attn seed=$seed" -ForegroundColor Yellow
        python train.py --model unet_resnet50 --attn $attn $COMMON --random_seed $seed
        if ($LASTEXITCODE -ne 0) { Write-Host "FAILED attn=$attn seed=$seed" -ForegroundColor Red }
    }
}

Write-Host "`n===== Phase B: 注意力位置消融 (DeepLabV3+ / U-Net+MobileNet) =====" -ForegroundColor Cyan
# B1/B2: DeepLabV3+ ResNet50, HAAM 在 ASPP 输出端
foreach ($seed in $SEEDS) {
    Write-Host "`n>>> B: deeplabv3plus_resnet50 (无HAAM) seed=$seed" -ForegroundColor Yellow
    python train.py --model deeplabv3plus_resnet50 $COMMON --random_seed $seed
    Write-Host "`n>>> B: deeplabv3plus_resnet50 --use_haam seed=$seed" -ForegroundColor Yellow
    python train.py --model deeplabv3plus_resnet50 --use_haam $COMMON --random_seed $seed
}
# B3/B4: U-Net+MobileNetV2 / DeepLabV3+ MobileNetV2
# 注意: unet_mobilenet 只支持 --use_haam 布尔, 不支持 --attn
foreach ($seed in $SEEDS) {
    Write-Host "`n>>> B: unet_mobilenet (无HAAM) seed=$seed" -ForegroundColor Yellow
    python train.py --model unet_mobilenet $COMMON --random_seed $seed
    Write-Host "`n>>> B: unet_mobilenet --use_haam seed=$seed" -ForegroundColor Yellow
    python train.py --model unet_mobilenet --use_haam $COMMON --random_seed $seed
    Write-Host "`n>>> B: deeplabv3plus_mobilenet (无HAAM) seed=$seed" -ForegroundColor Yellow
    python train.py --model deeplabv3plus_mobilenet $COMMON --random_seed $seed
    Write-Host "`n>>> B: deeplabv3plus_mobilenet --use_haam seed=$seed" -ForegroundColor Yellow
    python train.py --model deeplabv3plus_mobilenet --use_haam $COMMON --random_seed $seed
}

Write-Host "`n===== Phase C: SOTA 对比 =====" -ForegroundColor Cyan
foreach ($seed in $SEEDS) {
    Write-Host "`n>>> C: unet_vgg seed=$seed" -ForegroundColor Yellow
    python train.py --model unet_vgg $COMMON --random_seed $seed
    Write-Host "`n>>> C: swin_unet seed=$seed" -ForegroundColor Yellow
    python train.py --model swin_unet $COMMON --random_seed $seed
}

Write-Host "`n[完成] 全部监督实验跑完。用 aggregate_results.py 汇总, 再用 eval_pore_iou.py 补孔隙类指标。" -ForegroundColor Green
