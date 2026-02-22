#!/bin/bash
# YOLO11-OBB 完整错误修复脚本 - GPU 云服务器版本

echo "🛠️ 开始应用YOLO11-OBB完整修复..."

# 1. 修复 C3k2_MLLA 错误
echo "🔧 修复 C3k2_MLLA 错误..."
if grep -q "C3k2_MLLA" ultralytics/nn/tasks.py; then
    cp ultralytics/nn/tasks.py ultralytics/nn/tasks.py.backup
    sed -i '/C3k2_MLLA/d' ultralytics/nn/tasks.py
    echo "✅ C3k2_MLLA 错误已修复"
else
    echo "✅ C3k2_MLLA 错误已经修复"
fi

# 2. 检查 VSSBlock 是否在 base_modules 中
echo "🔧 检查 VSSBlock 配置..."
if ! grep -q "VSSBlock" ultralytics/nn/tasks.py; then
    echo "❌ 需要手动添加 VSSBlock 到 base_modules，请参考修复说明"
else
    echo "✅ VSSBlock 配置正确"
fi

# 3. 验证 mamba-ssm 安装
echo "🔧 验证 mamba-ssm 安装..."
python -c "import mamba_ssm; print('✅ mamba-ssm 可用')" 2>/dev/null || {
    echo "❌ mamba-ssm 未安装或不可用"
    echo "正在尝试安装..."
    pip install mamba-ssm
}

# 4. 检查 CUDA 环境
echo "🔧 检查 CUDA 环境..."
python -c "import torch; print('CUDA可用:', torch.cuda.is_available()); print('GPU数量:', torch.cuda.device_count())"

# 5. 测试训练配置
echo "🔧 测试训练配置..."
if [ -f "distill_config.yaml" ]; then
    if grep -q 'device: "auto"' distill_config.yaml; then
        echo "⚠️ 建议将 device 设置为 '0' 而不是 'auto' 以确保使用 GPU"
    fi
    echo "✅ 训练配置文件存在"
else
    echo "❌ 找不到 distill_config.yaml 配置文件"
fi

echo "🎉 修复脚本执行完成！"
echo ""
echo "📋 下一步操作："
echo "1. 确保在 GPU 环境中运行："
echo "   python train_with_config.py --config distill_config.yaml"
echo ""
echo "2. 如果遇到设备错误，请检查："
echo "   - CUDA 是否可用"
echo "   - 配置文件中 device 设置为 '0' 或 'cuda:0'"
echo "   - 确保有足够的 GPU 内存"










































































