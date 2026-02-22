#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CenterMask空间注意力蒸馏训练脚本
基于CenterMask的SAG-Mask (Spatial Attention-Guided Mask)机制

论文: CenterMask : Real-Time Anchor-Free Instance Segmentation
使用方法:
python train_with_centermask.py --config distill_config_centermask.yaml
"""

import argparse
import os
import sys
import yaml
from pathlib import Path
import torch
import psutil
import platform
import gc

# GPU内存优化设置
if torch.cuda.is_available():
    # 设置GPU内存分配策略，避免碎片化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # 确保数据类型一致性，避免混合精度问题
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

# 导入ultralytics
from ultralytics import YOLO

# 导入CenterMask空间注意力蒸馏配置补丁
from centermask_attention_distill import setup_centermask_attention


def load_config(config_path):
    """加载YAML配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f" 配置文件加载失败: {e}")
        sys.exit(1)


def validate_config(config):
    """验证配置参数"""
    required_keys = ['teacher_model', 'data', 'centermask_attention']
    
    for key in required_keys:
        if key not in config:
            print(f" 缺少必要配置项: {key}")
            sys.exit(1)
    
    # 检查student_model是否存在，如果不存在则使用配置文件作为学生模型
    if 'student_model' not in config:
        print("ℹ  未指定student_model，将使用配置文件作为学生模型架构")
    
    # 验证CenterMask注意力配置
    centermask_config = config.get('centermask_attention', {})
    if not centermask_config.get('enabled', False):
        print("  CenterMask空间注意力未启用")
    
    # 验证核心尺寸
    kernel_size = centermask_config.get('kernel_size', 7)
    if kernel_size not in [3, 7]:
        print(f"  无效的kernel_size: {kernel_size}, 将使用默认值7")
        centermask_config['kernel_size'] = 7
    
    print(" 配置验证通过")
    return config


def get_system_info():
    """获取系统信息"""
    info = {
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
        'gpu_available': torch.cuda.is_available(),
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    }
    
    if info['gpu_available']:
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    
    return info


def print_system_info(info):
    """打印系统信息"""
    print("\n" + "="*60)
    print("  系统信息")
    print("="*60)
    print(f"平台: {info['platform']}")
    print(f"Python版本: {info['python_version']}")
    print(f"CPU核心数: {info['cpu_count']}")
    print(f"内存: {info['memory_gb']} GB")
    
    if info['gpu_available']:
        print(f"GPU: {info['gpu_name']}")
        print(f"GPU内存: {info['gpu_memory_gb']} GB")
        print(f"GPU数量: {info['gpu_count']}")
    else:
        print("GPU: 不可用 (将使用CPU训练)")
    print("="*60)


def prepare_train_config(config, system_info):
    """根据系统配置调整训练参数"""
    
    # GPU内存优化
    if system_info['gpu_available']:
        gpu_memory_gb = system_info.get('gpu_memory_gb', 0)
        print(f"🔧 检测到GPU内存: {gpu_memory_gb}GB，优化训练参数...")
        
        # 根据GPU内存调整批次大小
        if gpu_memory_gb < 12:  # 小于12GB
            config['batch'] = min(config.get('batch', 4), 2)
            # config['imgsz'] = min(config.get('imgsz', 640), 512)
            print(f"   - 小内存GPU优化: batch={config['batch']}, imgsz={config['imgsz']}")
        elif gpu_memory_gb < 24:  # 12-24GB
            config['batch'] = min(config.get('batch', 4), 4)  
            # config['imgsz'] = min(config.get('imgsz', 640), 640)  # 注释掉自动调整图像尺寸
            print(f"   - 中等内存GPU优化: batch={config['batch']}, imgsz={config.get('imgsz', '保持配置文件设置')}")
        
        # 蒸馏训练特殊优化（需要加载两个模型）
        print(" 蒸馏训练内存优化...")
        config['cache'] = False  # 禁用缓存节省内存
        # 不强制启用混合精度，使用配置文件中的设置
        config['workers'] = min(config.get('workers', 8), 4)  # 减少工作线程
        print(f"   - 缓存: {config['cache']}, 混合精度: {config.get('amp', 'auto')}, 工作线程: {config['workers']}")
    
    # CPU训练优化
    if not system_info['gpu_available']:
        print(" 检测到CPU环境，调整训练参数...")
        config['batch'] = min(config.get('batch', 8), 2)  # 限制批次大小
        config['workers'] = min(config.get('workers', 8), 4)  # 限制线程数
        # config['imgsz'] = min(config.get('imgsz', 1024), 640)  # 降低图像尺寸
        config['cache'] = False  # 禁用缓存避免内存不足
        print(f"   - 批次大小: {config['batch']}")
        print(f"   - 工作线程: {config['workers']}")
        print(f"   - 图像尺寸: {config['imgsz']}")
        print(f"   - 缓存设置: {config['cache']}")
    
    # 内存优化
    available_memory = system_info['memory_gb']
    if available_memory < 8:
        print(f" 系统内存较低 ({available_memory}GB)，调整参数...")
        config['batch'] = min(config.get('batch', 8), 4)
        config['cache'] = False
        print(f"   - 批次大小: {config['batch']}")
        print(f"   - 缓存设置: {config['cache']}")
    
    return config


def create_training_args(config):
    """创建训练参数字典"""
    
    # 基础训练参数
    training_args = {
        'data': config['data'],
        'epochs': config.get('epochs', 150),
        'batch': config.get('batch', 8),
        'imgsz': config.get('imgsz', 1024),
        'lr0': config.get('lr0', 0.001),
        'warmup_epochs': config.get('warmup_epochs', 3),
        'momentum': config.get('momentum', 0.937),
        'weight_decay': config.get('weight_decay', 0.0005),
        'save_period': config.get('save_period', 10),
        'optimizer': config.get('optimizer', 'AdamW'),
        'close_mosaic': config.get('close_mosaic', 10),
        'device': config.get('device', ''),
        'workers': config.get('workers', 8),
        'project': config.get('project', 'runs/obb-distill-centermask'),
        'name': config.get('name', 'centermask_sag_experiment'),
        'exist_ok': config.get('exist_ok', True),
        'pretrained': config.get('pretrained', True),
        'verbose': config.get('verbose', True),
        'seed': config.get('seed', 0),
        'deterministic': config.get('deterministic', True),
        'single_cls': config.get('single_cls', False),
        'rect': config.get('rect', False),
        'cos_lr': config.get('cos_lr', False),
        'resume': config.get('resume', False),
        'amp': config.get('amp', True),
        'fraction': config.get('fraction', 1.0),
        'profile': config.get('profile', False),
        'freeze': config.get('freeze', None),
        'multi_scale': config.get('multi_scale', False),
        'overlap_mask': config.get('overlap_mask', True),
        'mask_ratio': config.get('mask_ratio', 4),
        'dropout': config.get('dropout', 0.0),
        'val': config.get('val', True),
        'plots': config.get('plots', True),
        'save_json': config.get('save_json', True),
        'save_hybrid': config.get('save_hybrid', False),
        'half': config.get('half', False),
        'dnn': config.get('dnn', False),
        'cache': config.get('cache', True),
    }
    
    # 数据增强参数
    augmentation_params = {
        'hsv_h': config.get('hsv_h', 0.015),
        'hsv_s': config.get('hsv_s', 0.7),
        'hsv_v': config.get('hsv_v', 0.4),
        'degrees': config.get('degrees', 0.0),
        'translate': config.get('translate', 0.1),
        'scale': config.get('scale', 0.5),
        'shear': config.get('shear', 0.0),
        'perspective': config.get('perspective', 0.0),
        'flipud': config.get('flipud', 0.0),
        'fliplr': config.get('fliplr', 0.5),
        'mosaic': config.get('mosaic', 1.0),
        'mixup': config.get('mixup', 0.0),
        'copy_paste': config.get('copy_paste', 0.0),
    }
    
    training_args.update(augmentation_params)
    
    return training_args


def main():
    parser = argparse.ArgumentParser(description='CenterMask空间注意力蒸馏训练')
    parser.add_argument('--config', type=str, default='distill_config_centermask.yaml',
                       help='配置文件路径')
    
    args = parser.parse_args()
    
    print(" CenterMask空间注意力蒸馏训练")
    print("=" * 60)
    print("论文: CenterMask : Real-Time Anchor-Free Instance Segmentation")
    print("技术特点: SAG-Mask空间注意力引导机制")
    print("=" * 60)
    
    # 获取系统信息
    system_info = get_system_info()
    print_system_info(system_info)
    
    # 加载配置
    print(f"\n 加载配置文件: {args.config}")
    
    # 更好的路径检查逻辑，支持相对路径
    config_path = os.path.abspath(args.config)
    if not os.path.exists(config_path):
        # 如果绝对路径不存在，尝试相对于当前工作目录的路径
        if not os.path.exists(args.config):
            print(f" 配置文件不存在: {args.config}")
            print(f"   尝试的绝对路径: {config_path}")
            print(f"   当前工作目录: {os.getcwd()}")
            sys.exit(1)
        else:
            print(f" 使用相对路径: {args.config}")
    else:
        print(f" 使用绝对路径: {config_path}")
    
    config = load_config(args.config)
    config = validate_config(config)
    
    # 根据系统配置调整参数
    config = prepare_train_config(config, system_info)
    
    # 设置CenterMask空间注意力蒸馏
    setup_centermask_attention()
    
    # 加载模型
    print("\n 加载模型...")
    try:
        teacher_model = YOLO(config['teacher_model'])
        
        # 选择学生模型：优先使用配置中的student_model，否则使用配置文件作为模型架构
        if 'student_model' in config and config['student_model']:
            student_model = YOLO(config['student_model'])
            print(f" 学生模型: {config['student_model']}")
        else:
            # 直接使用配置文件作为学生模型架构（包含C3k2_BottleneckTransformer）
            student_model = YOLO(args.config)  # 使用当前配置文件作为模型架构
            print(f" 学生模型架构: {args.config} (包含C3k2_BottleneckTransformer)")
        
        print(f" 教师模型: {config['teacher_model']}")
    except Exception as e:
        print(f" 模型加载失败: {e}")
        sys.exit(1)
    
    # 显示CenterMask配置信息
    centermask_config = config.get('centermask_attention', {})
    print(f"\n CenterMask空间注意力配置:")
    print(f"   - 启用状态: {centermask_config.get('enabled', False)}")
    print(f"   - 卷积核大小: {centermask_config.get('kernel_size', 7)}")
    print(f"   - 损失权重: {centermask_config.get('loss_weight', 0.05)}")
    
    # 准备训练参数
    training_args = create_training_args(config)
    
    # 获取蒸馏器类型
    distillation_config = config.get('distillation', {})
    distiller_type = distillation_config.get('distiller_type', 'mgd')
    
    print(f"\n 知识蒸馏配置:")
    print(f"   - 蒸馏器类型: {distiller_type}")
    print(f"   - 启用状态: {distillation_config.get('enabled', True)}")
    
    print(f"\n 开始训练...")
    print(f"   - 数据集: {config['data']}")
    print(f"   - 训练轮数: {training_args['epochs']}")
    print(f"   - 批次大小: {training_args['batch']}")
    print(f"   - 图像尺寸: {training_args['imgsz']}")
    print(f"   - 学习率: {training_args['lr0']}")
    print(f"   - 输出目录: {training_args['project']}/{training_args['name']}")
    
    # 将CenterMask配置存储到全局变量中，供蒸馏补丁使用
    import builtins
    builtins._centermask_config = {
        'distillation': teacher_model.model,
        'loss_type': distiller_type,
        'centermask_attention': config.get('centermask_attention', {})
    }
    
    # 训练前清理GPU内存
    if torch.cuda.is_available():
        print(" 清理GPU内存...")
        torch.cuda.empty_cache()
        gc.collect()
        
        # 显示GPU内存状态
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_allocated = torch.cuda.memory_allocated(0) / 1e9  
        gpu_reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"   GPU内存状态: 总计{gpu_memory:.1f}GB, 已分配{gpu_allocated:.1f}GB, 已保留{gpu_reserved:.1f}GB")

    try:
        # 开始训练
        results = student_model.train(
            distillation=teacher_model.model,  # 教师模型
            loss_type=distiller_type,         # 蒸馏类型
            **training_args                   # 其他训练参数
        )
        
        print("\n 训练完成!")
        print(f" 训练结果已保存到: {training_args['project']}/{training_args['name']}")
        
        # 显示训练结果摘要
        if hasattr(results, 'results_dict'):
            print("\n 训练结果摘要:")
            for key, value in results.results_dict.items():
                if isinstance(value, (int, float)):
                    print(f"   - {key}: {value:.4f}")
        
    except KeyboardInterrupt:
        print("\n  训练被用户中断")
        sys.exit(0)
    except torch.cuda.OutOfMemoryError as e:
        print(f"\n GPU内存不足: {e}")
        print("\n 内存优化建议:")
        print("   1. 进一步降低batch size (如改为2或1)")
        print("   2. 降低图像尺寸 (如改为512或448)")  
        print("   3. 考虑使用梯度累积代替大batch size")
        print("   4. 使用更小的教师模型 (如yolo11m-obb.pt)")
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            print(" 已清理GPU内存")
        sys.exit(1)
        
    except Exception as e:
        print(f"\n 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        
        # 清理资源
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        sys.exit(1)
    
    print("\n CenterMask空间注意力蒸馏程序执行完成")


if __name__ == "__main__":
    main()