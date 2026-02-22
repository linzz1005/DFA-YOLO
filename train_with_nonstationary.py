#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于Nonstationary Transformers注意力的YOLO11-OBB跨数据集知识蒸馏训练脚本

使用方法:
python train_with_nonstationary.py --config distill_config_nonstationary.yaml
python train_with_nonstationary.py --config distill_config_nonstationary.yaml --experiment_name my_experiment
"""

import os
import sys
import yaml
import argparse
import tempfile
import json
import time
from pathlib import Path
from datetime import datetime

# 导入Nonstationary注意力蒸馏配置
from nonstationary_attention_distill import setup_nonstationary_attention

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# 导入ultralytics模块
from ultralytics.utils import SETTINGS
from ultralytics import YOLO
import torch


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def setup_environment(config: dict):
    """设置训练环境"""
    current_dir = os.getcwd()
    SETTINGS['datasets_dir'] = current_dir
    os.environ['YOLO_DATASETS_DIR'] = current_dir
    
    # 设置设备
    device_config = config['training'].get('device', 'auto')
    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_config)
    
    return device


def get_next_run_name(base_name: str, project_dir: str) -> str:
    """获取下一个可用的实验名称"""
    from ultralytics.utils.files import increment_path
    from pathlib import Path
    
    path = Path(project_dir) / base_name
    new_path = increment_path(path, exist_ok=False)
    return new_path.name


def prepare_train_config(config: dict, data_yaml_path: str, device: torch.device) -> dict:
    """准备训练配置"""
    training_cfg = config['training']
    output_cfg = config['output']
    
    # 根据设备调整批量大小
    batch_size = training_cfg['batch_size']
    if device.type == 'cpu':
        batch_size = min(batch_size, 4)  # Nonstationary注意力在CPU上的批量大小
        print(f"CPU设备检测到，批量大小调整为: {batch_size}")
    
    # 获取自动递增的实验名称
    base_name = output_cfg['name']
    project_dir = output_cfg['project']
    
    if not hasattr(output_cfg, 'name_specified') or not output_cfg['name_specified']:
        output_cfg['name'] = get_next_run_name(base_name, project_dir)
        print(f" 自动生成实验名称: {output_cfg['name']}")
    
    train_config = {
        "model": config['student']['model_config'],
        "data": data_yaml_path,
        "epochs": training_cfg['epochs'],
        "imgsz": training_cfg['img_size'],
        "batch": batch_size,
        "device": str(device),
        "optimizer": training_cfg.get('optimizer', 'AdamW'),
        "lr0": training_cfg.get('lr0', 0.0007),
        "lrf": training_cfg.get('lrf', 0.007),
        "weight_decay": training_cfg.get('weight_decay', 0.001),
        "warmup_epochs": training_cfg.get('warmup_epochs', 10),
        "cos_lr": training_cfg.get('cos_lr', True),
        "cache": training_cfg.get('cache', True),
        "patience": training_cfg.get('patience', 50),
        "save_period": training_cfg.get('save_period', 30),
        "val": training_cfg.get('val', True),
        "plots": training_cfg.get('plots', True),
        "project": output_cfg['project'],
        "name": output_cfg['name'],
        "verbose": output_cfg.get('verbose', True),
        "pretrained": training_cfg.get('pretrained', True),
        "exist_ok": True
    }
    
    # 数据增强配置
    aug_config = training_cfg.get('augmentation', {})
    if aug_config:
        if 'mosaic' in aug_config:
            train_config['mosaic'] = aug_config['mosaic']
        if 'mixup' in aug_config:
            train_config['mixup'] = aug_config['mixup']
        if 'copy_paste' in aug_config:
            train_config['copy_paste'] = aug_config['copy_paste']
        if 'degrees' in aug_config:
            train_config['degrees'] = aug_config['degrees']
        if 'translate' in aug_config:
            train_config['translate'] = aug_config['translate']
        if 'scale' in aug_config:
            train_config['scale'] = aug_config['scale']
        if 'shear' in aug_config:
            train_config['shear'] = aug_config['shear']
    
    return train_config


def print_nonstationary_config(config: dict):
    """打印Nonstationary注意力配置"""
    ns_config = config['distillation'].get('nonstationary_attention', {})
    
    print(f"\n Nonstationary注意力配置:")
    print(f"  启用状态: {ns_config.get('enabled', False)}")
    if ns_config.get('enabled', False):
        print(f"  注意力类型: {ns_config.get('attention_type', 'ds')}")
        print(f"  De-stationary注意力: {ns_config.get('use_ds_attention', True)}")
        print(f"  概率注意力: {ns_config.get('use_prob_attention', False)}")
        print(f"  时序建模: {ns_config.get('use_temporal_modeling', True)}")
        print(f"  损失权重: {ns_config.get('loss_weight', 0.07)}")
        print(f"  多头数量: {ns_config.get('n_heads', 8)}")
        print(f"  模型维度: {ns_config.get('d_model', 256)}")
        print(f"  tau可学习: {ns_config.get('tau_learnable', True)}")
        print(f"  delta可学习: {ns_config.get('delta_learnable', True)}")
        print(f"  时序编码: {ns_config.get('temporal_encoding', True)}")
        print(f"  位置编码: {ns_config.get('position_encoding', 'learned')}")


def save_experiment_info(config: dict, run_dir: Path, args):
    """保存实验信息"""
    experiment_info = {
        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
        "attention_type": "Nonstationary Transformers (De-stationary Attention)",
        "config_file": str(args.config),
        "teacher_weights": config['teacher']['weights'],
        "student_model": config['student']['model_config'],
        "training_epochs": config['training']['epochs'],
        "batch_size": config['training']['batch_size'],
        "learning_rate": config['training'].get('lr0', 0.0007),
        "nonstationary_config": config['distillation'].get('nonstationary_attention', {}),
        "distillation_config": config['distillation']
    }
    
    with open(run_dir / 'experiment_info.json', 'w', encoding='utf-8') as f:
        json.dump(experiment_info, f, indent=2, ensure_ascii=False)


def main():
    """主训练函数"""
    parser = argparse.ArgumentParser(description='Nonstationary注意力YOLO11-OBB蒸馏训练')
    parser.add_argument('--config', type=str, default='distill_config_nonstationary.yaml', help='配置文件路径')
    parser.add_argument('--experiment_name', type=str, help='实验名称（覆盖配置文件中的名称）')
    
    args = parser.parse_args()
    
    print(f" Nonstationary注意力蒸馏训练启动")
    print(f"  配置文件: {args.config}")
    
    # 加载和验证配置
    config = load_config(args.config)
    device = setup_environment(config)
    
    print(f" 设备: {device}")
    
    # 实验名称处理
    if args.experiment_name:
        config['output']['name'] = args.experiment_name
        config['output']['name_specified'] = True
        print(f" 实验名称已覆盖: {args.experiment_name}")
        
    print(f"\n 输出配置:")
    print(f"  项目目录: {config['output']['project']}")
    print(f"  实验基础名称: {config['output']['name']}")
    
    # 验证教师模型权重文件
    teacher_weights = config['teacher']['weights']
    if not os.path.exists(teacher_weights):
        print(f" 教师模型权重文件不存在: {teacher_weights}")
        return
    
    print(f" 教师模型: {teacher_weights}")
    print(f" 学生数据集: {config['student']['dataset']['path']}")
    
    # 使用自定义数据配置文件
    data_yaml_path = "ultralytics/cfg/datasets/split_multiple_data_new.yaml"
    print(f" 学生数据配置: {data_yaml_path}")
    
    # 打印Nonstationary注意力配置
    print_nonstationary_config(config)
    
    # Nonstationary注意力配置将在模型加载后设置
    ns_config = config['distillation'].get('nonstationary_attention', {})
    print(" Nonstationary注意力配置已准备，将在模型加载后应用")
    
    try:
        # 准备训练配置
        train_config = prepare_train_config(config, data_yaml_path, device)
        
        # 显示关键训练参数
        print(f"\n 训练参数:")
        print(f"  Epochs: {train_config['epochs']}")
        print(f"  Batch Size: {train_config['batch']}")
        print(f"  Image Size: {train_config['imgsz']}")
        print(f"  Learning Rate: {train_config['lr0']}")
        print(f"  Optimizer: {train_config['optimizer']}")
        
        # 显示蒸馏参数
        distill_config = config['distillation']
        print(f"\n 蒸馏参数:")
        print(f"  Alpha: {distill_config['alpha']}")
        print(f"  Temperature: {distill_config['temperature']}")
        print(f"  Progressive: {distill_config['progressive']['enabled']}")
        if distill_config['progressive']['enabled']:
            prog_cfg = distill_config['progressive']
            print(f"  Initial Weight: {prog_cfg['initial_weight']}")
            print(f"  Final Weight: {prog_cfg['final_weight']}")
            print(f"  Warmup Epochs: {prog_cfg['warmup_epochs']}")
        
        # 初始化训练器
        print(f"\n 初始化Nonstationary注意力训练器...")
        
        training_args = train_config
        
        # 加载学生模型
        student_model = YOLO(config['student']['model_config'])
        
        # 加载教师模型
        teacher_model = YOLO(teacher_weights)
        print(f"[Nonstationary蒸馏] 教师模型加载完成: {type(teacher_model).__name__}")
        print(f"[Nonstationary蒸馏] 学生模型加载完成: {type(student_model).__name__}")
        
        # 在模型加载后设置Nonstationary注意力
        if ns_config.get('enabled', False):
            try:
                student_model, ns_modules = setup_nonstationary_attention(student_model, ns_config)
                print(f" Nonstationary注意力模块已设置，共添加 {len(ns_modules)} 个模块")
            except Exception as e:
                print(f" Nonstationary注意力设置失败: {e}")
                print("继续使用标准蒸馏训练...")
        else:
            print(" Nonstationary注意力未启用，使用标准蒸馏")
        
        # 配置蒸馏参数
        distiller_type = distill_config.get('distiller_type', 'mgd')
        print(f"[Nonstationary蒸馏] 使用蒸馏方法: {distiller_type} + Nonstationary注意力")
        
        # 开始训练
        print(f"\n 开始Nonstationary注意力蒸馏训练...")
        
        try:
            # 使用YOLO内置的知识蒸馏功能训练（Nonstationary注意力将自动集成）
            results = student_model.train(
                distillation=teacher_model.model,  # 教师模型
                loss_type=distiller_type,         # 蒸馏类型
                **training_args                   # 其他训练参数
            )
            print(f"\n Nonstationary注意力蒸馏训练成功完成！")
            
            # 获取实际输出目录
            run_dir = Path(results.save_dir)
            
            # 记录训练结果
            with open(run_dir / "nonstationary_training_completed.log", 'w', encoding='utf-8') as f:
                f.write(f"Nonstationary注意力蒸馏训练完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"使用的注意力机制: Nonstationary Transformers\n")
                f.write(f"注意力组件: DSAttention + MultiHeadDSAttention + TemporalAwareModule\n")
                if ns_config.get('use_prob_attention', False):
                    f.write(f"概率注意力: DSProbAttention\n")
                if ns_config.get('use_temporal_modeling', True):
                    f.write(f"时序建模: 启用\n")
                f.write(f"训练结果: {results}\n")
                
        except Exception as e:
            print(f" 训练过程出现错误: {e}")
            # 创建错误日志目录
            error_dir = Path(train_config["project"]) / f"{train_config['name']}_error"
            os.makedirs(error_dir, exist_ok=True)
            
            with open(error_dir / "nonstationary_training_error.log", 'w', encoding='utf-8') as f:
                f.write(f"Nonstationary蒸馏训练错误时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"错误: {str(e)}\n")
                import traceback
                f.write(traceback.format_exc())
            raise
        
        print(f"\ Nonstationary注意力蒸馏训练完成！")
        
        # 保存结果
        print(f"[输出目录] 所有结果保存在: {run_dir}")
        
        # 保存实验信息
        save_experiment_info(config, run_dir, args)
        
        # 输出结果信息
        print(f"\n 训练结果:")
        print(f" 结果目录: {run_dir}")
        print(f" 最佳权重: {run_dir / 'weights' / 'best.pt'}")
        print(f" 最后权重: {run_dir / 'weights' / 'last.pt'}")
        print(f" 训练曲线: {run_dir / 'results.png'}")
        print(f" 实验信息: {run_dir / 'experiment_info.json'}")
        print(f" Nonstationary注意力日志: {run_dir / 'nonstationary_attention_distill.log'}")
        
        # 显示实验描述
        if 'experiment' in config and 'description' in config['experiment']:
            print(f"\n 实验描述: {config['experiment']['description']}")
        
    except Exception as e:
        print(f" 训练过程出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理资源
        torch.cuda.empty_cache()
        print("[Nonstationary蒸馏] 资源清理完成")
        print(f"\n Nonstationary注意力蒸馏程序执行完成")


if __name__ == "__main__":
    main()