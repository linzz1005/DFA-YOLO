#!/bin/bash
# CUDA环境快速修复脚本

echo "🔧 YOLO11-OBB-VSS CUDA环境快速修复"
echo "=================================="

# 检查NVIDIA驱动
echo "1. 检查NVIDIA驱动..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    echo "✅ NVIDIA驱动已安装"
else
    echo "❌ NVIDIA驱动未安装"
    echo "请运行以下命令安装："
    echo "sudo apt update"
    echo "sudo apt install nvidia-driver-535"
    echo "sudo reboot"
    exit 1
fi

# 检查当前Python环境
echo -e "\n2. 检查Python环境..."
python -c "
import torch
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA版本: {torch.version.cuda}')
else:
    print('❌ PyTorch未检测到CUDA')
    if 'cpu' in torch.__version__.lower():
        print('原因: 安装的是CPU版本的PyTorch')
        print('需要重新安装CUDA版本的PyTorch')
    else:
        print('可能原因: CUDA版本不匹配或环境配置问题')
"

# 提供修复命令
echo -e "\n3. CUDA修复方案："
echo "=================================="

echo "方案A: 使用conda安装CUDA版本的PyTorch"
echo "conda uninstall pytorch torchvision torchaudio -y"
echo "conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y"

echo -e "\n方案B: 使用pip安装"
echo "pip uninstall torch torchvision torchaudio -y"
echo "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"

echo -e "\n方案C: 如果是云服务器，确保选择了GPU实例"
echo "- 确认云服务器配置包含GPU"
echo "- 检查是否正确启动了GPU实例"

echo -e "\n4. 验证修复："
echo "python diagnose_cuda_environment.py"

echo -e "\n5. 修复后重新训练："
echo "python train_with_config.py --config distill_config.yaml"





























































