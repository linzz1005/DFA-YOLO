@echo off
REM KLD Loss 训练启动脚本
REM 自动检查环境并开始训练

echo ================================================
echo   KLD Loss 训练启动
echo ================================================
echo.

REM 检查必要文件
echo [1/3] 检查必要文件...
if not exist "obb_advanced_losses.py" (
    echo [错误] 找不到 obb_advanced_losses.py
    pause
    exit /b 1
)
if not exist "distill_config.yaml" (
    echo [错误] 找不到 distill_config.yaml
    pause
    exit /b 1
)
if not exist "cross_dataset_distill.py" (
    echo [错误] 找不到 cross_dataset_distill.py
    pause
    exit /b 1
)
echo [OK] 所有必要文件存在
echo.

REM 检查补丁状态
echo [2/3] 检查补丁状态...
findstr /C:"from obb_advanced_losses import" ultralytics\utils\loss.py >nul 2>&1
if errorlevel 1 (
    echo [警告] 补丁未应用，正在应用...
    python patch_obb_advanced_loss.py
    if errorlevel 1 (
        echo [错误] 补丁应用失败
        pause
        exit /b 1
    )
) else (
    echo [OK] 补丁已应用
)
echo.

REM 显示配置信息
echo [3/3] 训练配置:
echo     损失函数: KLD Loss
echo     蒸馏权重: alpha=0.35
echo     温度参数: temperature=5.0
echo     预热轮数: warmup_epochs=8
echo     IoU权重: iou_ratio=8.0
echo     训练轮数: 150 epochs
echo     批次大小: 16
echo.

REM 开始训练
echo ================================================
echo   开始训练...
echo   训练日志将保存在 runs/obb-distill/kld_loss_experiment/
echo ================================================
echo.

python cross_dataset_distill.py --config distill_config.yaml

echo.
echo ================================================
echo   训练完成或中断
echo ================================================
pause












