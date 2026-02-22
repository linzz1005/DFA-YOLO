#!/bin/bash
# YOLO11-OBB-VSS 云服务器自动化部署脚本
# 使用方法: bash setup_cloud_training.sh

set -e  # 遇到错误时停止执行

echo "🚀 YOLO11-OBB-VSS 云服务器环境配置开始..."
echo "================================================"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查是否为root用户
check_root() {
    if [[ $EUID -eq 0 ]]; then
        log_warning "建议不要使用root用户运行此脚本"
        read -p "是否继续? (y/N): " confirm
        if [[ ! $confirm =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
}

# 检查操作系统
check_os() {
    log_info "检查操作系统..."
    if [[ ! -f /etc/os-release ]]; then
        log_error "无法检测操作系统版本"
        exit 1
    fi
    
    . /etc/os-release
    if [[ "$ID" != "ubuntu" ]]; then
        log_warning "此脚本主要为Ubuntu设计，在其他系统上可能需要手动调整"
    fi
    
    log_success "操作系统: $PRETTY_NAME"
}

# 检查GPU和CUDA
check_gpu() {
    log_info "检查GPU状态..."
    
    if ! command -v nvidia-smi &> /dev/null; then
        log_error "未检测到NVIDIA GPU驱动，请先安装NVIDIA驱动"
        log_info "参考命令: sudo apt install nvidia-driver-535"
        exit 1
    fi
    
    # 显示GPU信息
    echo "GPU信息:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    
    # 检查CUDA版本
    if command -v nvcc &> /dev/null; then
        CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
        log_success "检测到CUDA版本: $CUDA_VERSION"
    else
        log_warning "未检测到CUDA工具包，将安装CUDA兼容的PyTorch"
    fi
}

# 更新系统
update_system() {
    log_info "更新系统包..."
    sudo apt update
    sudo apt upgrade -y
    
    # 安装基础依赖
    log_info "安装基础依赖..."
    sudo apt install -y \
        wget curl git vim htop tree \
        build-essential software-properties-common \
        screen tmux unzip
    
    log_success "系统更新完成"
}

# 安装Miniconda
install_miniconda() {
    log_info "检查Miniconda安装状态..."
    
    if [ -d "$HOME/miniconda3" ]; then
        log_success "Miniconda已安装"
        return 0
    fi
    
    log_info "下载并安装Miniconda..."
    cd /tmp
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
    bash miniconda.sh -b -p $HOME/miniconda3
    
    # 添加到PATH
    echo 'export PATH="$HOME/miniconda3/bin:$PATH"' >> ~/.bashrc
    export PATH="$HOME/miniconda3/bin:$PATH"
    
    # 初始化conda
    $HOME/miniconda3/bin/conda init bash
    source ~/.bashrc
    
    log_success "Miniconda安装完成"
}

# 创建Python环境
create_environment() {
    log_info "创建Python环境: yolo-vss"
    
    # 确保conda可用
    export PATH="$HOME/miniconda3/bin:$PATH"
    source $HOME/miniconda3/etc/profile.d/conda.sh
    
    # 删除已存在的环境
    if conda env list | grep -q yolo-vss; then
        log_warning "检测到已存在的yolo-vss环境，将重新创建"
        conda env remove -n yolo-vss -y
    fi
    
    # 创建新环境
    conda create -n yolo-vss python=3.9 -y
    conda activate yolo-vss
    
    log_success "Python环境创建完成"
}

# 安装PyTorch
install_pytorch() {
    log_info "安装PyTorch (CUDA版本)..."
    
    source $HOME/miniconda3/etc/profile.d/conda.sh
    conda activate yolo-vss
    
    # 根据CUDA版本选择PyTorch
    if nvidia-smi | grep -q "CUDA Version: 12"; then
        log_info "检测到CUDA 12.x，安装PyTorch with CUDA 12.1"
        conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
    else
        log_info "安装PyTorch with CUDA 11.8"
        conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
    fi
    
    # 验证PyTorch安装
    python -c "
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA version:', torch.version.cuda)
    print('GPU count:', torch.cuda.device_count())
    print('Current GPU:', torch.cuda.get_device_name(0))
"
    
    log_success "PyTorch安装完成"
}

# 安装项目依赖
install_dependencies() {
    log_info "安装项目依赖..."
    
    source $HOME/miniconda3/etc/profile.d/conda.sh
    conda activate yolo-vss
    
    # 基础ML库
    pip install -U pip
    pip install ultralytics
    pip install einops timm
    pip install pyyaml opencv-python pillow
    pip install matplotlib seaborn
    pip install tensorboard
    
    # 安装Mamba SSM (核心组件)
    log_info "安装Mamba SSM..."
    pip install mamba-ssm
    
    # 验证关键组件
    python -c "
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    print('✅ Mamba SSM: 可用')
except Exception as e:
    print('❌ Mamba SSM: 不可用 -', e)

try:
    import ultralytics
    print('✅ Ultralytics: 可用')
except Exception as e:
    print('❌ Ultralytics: 不可用 -', e)

try:
    import torch
    print('✅ PyTorch: 可用')
    print('  - CUDA 可用:', torch.cuda.is_available())
except Exception as e:
    print('❌ PyTorch: 不可用 -', e)
"
    
    log_success "项目依赖安装完成"
}

# 创建训练脚本
create_training_scripts() {
    log_info "创建训练管理脚本..."
    
    # 创建启动脚本
    cat > start_training.sh << 'EOF'
#!/bin/bash
# YOLO11-OBB-VSS 训练启动脚本

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate yolo-vss

echo "🚀 启动YOLO11-OBB-VSS知识蒸馏训练..."
echo "时间: $(date)"
echo "GPU状态:"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv

# 启动训练
python train_with_config.py --config distill_config.yaml "$@"
EOF

    # 创建后台训练脚本
    cat > start_training_background.sh << 'EOF'
#!/bin/bash
# 后台训练脚本

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate yolo-vss

echo "🚀 启动后台训练..."
nohup python train_with_config.py --config distill_config.yaml "$@" > training_$(date +%Y%m%d_%H%M%S).log 2>&1 &

echo "训练已在后台启动，进程ID: $!"
echo "查看日志: tail -f training_*.log"
echo "查看GPU状态: watch -n 1 nvidia-smi"
EOF

    # 创建监控脚本
    cat > monitor_training.sh << 'EOF'
#!/bin/bash
# 训练监控脚本

echo "=== GPU 状态 ==="
nvidia-smi

echo -e "\n=== 训练进程 ==="
ps aux | grep "train_with_config.py" | grep -v grep

echo -e "\n=== 最新日志 (最后20行) ==="
if ls training_*.log 1> /dev/null 2>&1; then
    tail -20 $(ls -t training_*.log | head -1)
else
    echo "未找到训练日志文件"
fi

echo -e "\n=== 结果目录 ==="
if [ -d "runs" ]; then
    find runs -name "*.pt" -o -name "results.png" | head -10
else
    echo "未找到训练结果目录"
fi
EOF

    # 设置执行权限
    chmod +x start_training.sh start_training_background.sh monitor_training.sh
    
    log_success "训练脚本创建完成"
}

# 优化系统设置
optimize_system() {
    log_info "优化系统设置..."
    
    # 增加文件描述符限制
    echo "* soft nofile 65536" | sudo tee -a /etc/security/limits.conf
    echo "* hard nofile 65536" | sudo tee -a /etc/security/limits.conf
    
    # 优化内存设置
    echo "vm.swappiness=10" | sudo tee -a /etc/sysctl.conf
    
    log_success "系统优化完成"
}

# 创建环境验证脚本
create_verification_script() {
    cat > verify_environment.py << 'EOF'
#!/usr/bin/env python3
"""
环境验证脚本 - 验证YOLO11-OBB-VSS训练环境
"""

import sys
import importlib
import torch

def check_package(package_name, import_name=None):
    """检查包是否可用"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"✅ {package_name}: 可用")
        return True
    except ImportError as e:
        print(f"❌ {package_name}: 不可用 - {e}")
        return False

def main():
    print("🔍 YOLO11-OBB-VSS 环境验证")
    print("=" * 50)
    
    # Python版本检查
    print(f"Python版本: {sys.version}")
    
    # 基础包检查
    packages = [
        ("PyTorch", "torch"),
        ("torchvision", "torchvision"),
        ("Ultralytics", "ultralytics"),
        ("Mamba SSM", "mamba_ssm"),
        ("einops", "einops"),
        ("timm", "timm"),
        ("OpenCV", "cv2"),
        ("PIL", "PIL"),
        ("yaml", "yaml"),
    ]
    
    success_count = 0
    for pkg_name, import_name in packages:
        if check_package(pkg_name, import_name):
            success_count += 1
    
    print("\n🔧 硬件信息:")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  显存总量: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    
    # 特殊检查：Mamba SSM核心功能
    print("\n🧠 Mamba SSM核心功能检查:")
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        print("✅ selective_scan_fn: 可用")
    except ImportError as e:
        print(f"❌ selective_scan_fn: 不可用 - {e}")
    
    # VSS模块检查
    print("\n🔄 VSS模块检查:")
    try:
        from ultralytics.nn.AddModules.mamba_vss import C3k2_VSS, VSSBlock
        print("✅ VSS模块: 可用")
    except ImportError as e:
        print(f"❌ VSS模块: 不可用 - {e}")
    
    print(f"\n📊 总结: {success_count}/{len(packages)} 个基础包可用")
    
    if success_count == len(packages) and torch.cuda.is_available():
        print("🎉 环境验证成功！可以开始训练。")
        return 0
    else:
        print("⚠️  环境存在问题，请检查安装。")
        return 1

if __name__ == "__main__":
    sys.exit(main())
EOF
    
    chmod +x verify_environment.py
    log_success "环境验证脚本创建完成"
}

# 主执行流程
main() {
    echo "开始时间: $(date)"
    
    check_root
    check_os
    check_gpu
    update_system
    install_miniconda
    create_environment
    install_pytorch
    install_dependencies
    create_training_scripts
    optimize_system
    create_verification_script
    
    echo ""
    echo "🎉 云服务器环境配置完成！"
    echo "================================================"
    echo ""
    echo "📋 接下来的步骤："
    echo "1. 重新加载环境变量:"
    echo "   source ~/.bashrc"
    echo ""
    echo "2. 激活Python环境:"
    echo "   conda activate yolo-vss"
    echo ""
    echo "3. 验证环境:"
    echo "   python verify_environment.py"
    echo ""
    echo "4. 开始训练:"
    echo "   ./start_training.sh"
    echo "   或后台训练: ./start_training_background.sh"
    echo ""
    echo "5. 监控训练:"
    echo "   ./monitor_training.sh"
    echo "   或查看日志: tail -f training_*.log"
    echo ""
    echo "完成时间: $(date)"
}

# 捕获中断信号
trap 'log_error "脚本被中断"; exit 1' INT TERM

# 执行主函数
main "$@"





























































