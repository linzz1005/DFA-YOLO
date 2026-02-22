#!/bin/bash
# 修复 C3k2_MLLA 未定义错误的补丁脚本

echo "🔧 正在应用 C3k2_MLLA 修复补丁..."

# 备份原文件
cp ultralytics/nn/tasks.py ultralytics/nn/tasks.py.backup
echo "✅ 已备份原文件到 tasks.py.backup"

# 应用修复
sed -i '/C3k2_MLLA/d' ultralytics/nn/tasks.py
echo "✅ 已从 tasks.py 中移除未定义的 C3k2_MLLA 模块"

# 验证修复
if ! grep -q "C3k2_MLLA" ultralytics/nn/tasks.py; then
    echo "🎉 修复成功！C3k2_MLLA 已从模块列表中移除"
else
    echo "❌ 修复失败，请手动检查"
    exit 1
fi

echo "📝 现在可以正常运行训练了："
echo "   python train_with_config.py --config distill_config.yaml"










































































