#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于EMA高效多尺度注意力的YOLO11-OBB跨数据集知识蒸馏训练脚本

使用方法:
python train_with_ema.py --config distill_config_ema.yaml
python train_with_ema.py --config distill_config_ema.yaml --teacher_weights path/to/teacher.pt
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

# 导入EMA注意力蒸馏配置
from ema_attention_distill import setup_ema_attention

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# 导入简化蒸馏脚本的类
from simple_cross_dataset_distill import SimpleCrossDatasetKD, ImprovedFeatureTap
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils import SETTINGS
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


def create_data_config(student_dataset_config: dict) -> str:
    """创建临时数据配置文件"""
    tmp_data = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False)
    yaml.safe_dump(student_dataset_config, tmp_data, allow_unicode=True)
    tmp_data.close()
    return tmp_data.name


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
        batch_size = min(batch_size, 4)  # EMA注意力在CPU上需要更小的批量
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
        "device": device.type,
        "name": output_cfg['name'],
        "project": output_cfg['project'],
        "pretrained": training_cfg['pretrained'],
        "patience": training_cfg['patience'],
        "optimizer": training_cfg['optimizer'],
        "lr0": training_cfg['lr0'],
        "lrf": training_cfg['lrf'],
        "cos_lr": training_cfg['cos_lr'],
        "weight_decay": training_cfg['weight_decay'],
        "warmup_epochs": training_cfg['warmup_epochs'],
        "label_smoothing": training_cfg['label_smoothing'],
        "cache": training_cfg['cache'],
        "save_period": training_cfg['save_period'],
        "val": training_cfg['val'],
        "plots": training_cfg['plots'],
        "exist_ok": True,
    }
    
    return train_config


def save_experiment_info(config: dict, run_dir: Path, args):
    """保存实验信息"""
    experiment_info = {
        "timestamp": datetime.now().isoformat(),
        "config_file": str(args.config),
        "teacher_weights": args.teacher_weights or config['teacher']['weights'],
        "attention_type": "EMA高效多尺度注意力",
        "experiment": config.get('experiment', {}),
        "ema_config": config['distillation'].get('ema_attention', {}),
        "config": config
    }
    
    info_path = run_dir / "experiment_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(experiment_info, f, indent=2, ensure_ascii=False)
    
    print(f" 实验信息已保存: {info_path}")


def print_ema_config(config: dict):
    """打印EMA注意力配置信息"""
    ema_config = config['distillation'].get('ema_attention', {})
    
    print(f"\n EMA高效多尺度注意力配置:")
    print(f"  启用状态: {ema_config.get('enabled', True)}")
    print(f"  分组因子: {ema_config.get('factor', 32)}")
    print(f"  跨空间学习: {ema_config.get('use_cross_spatial', True)}")
    print(f"  双路径交叉学习: {ema_config.get('use_dual_path', True)}")
    print(f"  自适应分组: {ema_config.get('adaptive_factor', True)}")
    print(f"  最小分组因子: {ema_config.get('min_factor', 8)}")
    print(f"  最大分组因子: {ema_config.get('max_factor', 64)}")
    print(f"  空间注意力权重: {ema_config.get('spatial_weight', 0.6)}")
    print(f"  通道注意力权重: {ema_config.get('channel_weight', 0.4)}")
    print(f"  EMA损失权重: {ema_config.get('loss_weight', 0.08)}")


def main():
    # 设置EMA高效多尺度注意力蒸馏
    setup_ema_attention()
    
    parser = argparse.ArgumentParser(description="YOLO11-OBB EMA高效多尺度注意力蒸馏训练")
    parser.add_argument("--config", type=str, default="distill_config_ema.yaml", 
                       help="配置文件路径")
    parser.add_argument("--teacher_weights", type=str, default=None,
                       help="教师模型权重路径（覆盖配置文件中的设置）")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="输出目录（覆盖配置文件中的设置）")
    parser.add_argument("--experiment_name", type=str, default=None,
                       help="实验名称（覆盖配置文件中的output.name设置）")
    
    args = parser.parse_args()
    
    print(f"\n===== YOLO11-OBB EMA高效多尺度注意力蒸馏训练 =====")
    print(f"配置文件: {args.config}")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 加载配置
    if not os.path.exists(args.config):
        print(f" 配置文件不存在: {args.config}")
        return
    
    config = load_config(args.config)
    print(f" 配置文件加载成功")
    
    # 设置环境
    device = setup_environment(config)
    print(f" 设备: {device}")
    
    # 覆盖配置
    if args.teacher_weights:
        config['teacher']['weights'] = args.teacher_weights
        print(f" 教师模型权重路径已覆盖: {args.teacher_weights}")
    
    if args.output_dir:
        config['output']['project'] = args.output_dir
        print(f" 输出目录已覆盖: {args.output_dir}")
        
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
    
    # 打印EMA注意力配置
    print_ema_config(config)
    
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
        print(f"\n🎓 蒸馏参数:")
        print(f"  Alpha: {distill_config['alpha']}")
        print(f"  Temperature: {distill_config['temperature']}")
        print(f"  Progressive: {distill_config['progressive']['enabled']}")
        if distill_config['progressive']['enabled']:
            prog_cfg = distill_config['progressive']
            print(f"  Initial Weight: {prog_cfg['initial_weight']}")
            print(f"  Final Weight: {prog_cfg['final_weight']}")
            print(f"  Warmup Epochs: {prog_cfg['warmup_epochs']}")
        
        # 初始化训练器
        print(f"\n 初始化EMA注意力训练器...")
        trainer = OBBTrainer(overrides=train_config)
        print(" 训练器初始化完成")
        
        # 使用YOLOv11原生的蒸馏功能配合EMA注意力
        print(f"\n 准备使用YOLOv11蒸馏 + EMA高效多尺度注意力...")
        
        from ultralytics import YOLO
        
        training_args = train_config
        
        # 加载学生模型
        student_model = YOLO(config['student']['model_config'])
        
        # 加载教师模型
        teacher_model = YOLO(teacher_weights)
        print(f"[EMA蒸馏] 教师模型加载完成: {type(teacher_model).__name__}")
        print(f"[EMA蒸馏] 学生模型加载完成: {type(student_model).__name__}")
        
        # 配置蒸馏参数
        distiller_type = distill_config.get('distiller_type', 'mgd')
        print(f"[EMA蒸馏] 使用蒸馏方法: {distiller_type} + EMA高效多尺度注意力")
        
        # 开始训练
        print(f"\n 开始EMA高效多尺度注意力蒸馏训练...")
        
        try:
            # 使用YOLO内置的知识蒸馏功能训练（EMA注意力将自动集成）
            results = student_model.train(
                distillation=teacher_model.model,  # 教师模型
                loss_type=distiller_type,         # 蒸馏类型
                **training_args                   # 其他训练参数
            )
            print(f"\n EMA高效多尺度注意力蒸馏训练成功完成！")
            
            # 获取实际输出目录
            run_dir = Path(results.save_dir)
            
            # 记录训练结果
            with open(run_dir / "ema_training_completed.log", 'w', encoding='utf-8') as f:
                f.write(f"EMA高效多尺度注意力蒸馏训练完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"使用的注意力机制: EMA高效多尺度注意力\n")
                f.write(f"注意力组件: 跨空间学习 + 双路径交叉学习 + 分组归一化\n")
                f.write(f"分组因子: {config['distillation']['ema_attention'].get('factor', 32)}\n")
                f.write(f"空间注意力权重: {config['distillation']['ema_attention'].get('spatial_weight', 0.6)}\n")
                f.write(f"通道注意力权重: {config['distillation']['ema_attention'].get('channel_weight', 0.4)}\n")
                f.write(f"训练结果: {results}\n")
                
        except Exception as e:
            print(f" 训练过程出现错误: {e}")
            # 创建错误日志目录
            error_dir = Path(train_config["project"]) / f"{train_config['name']}_error"
            os.makedirs(error_dir, exist_ok=True)
            
            with open(error_dir / "ema_training_error.log", 'w', encoding='utf-8') as f:
                f.write(f"EMA蒸馏训练错误时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"错误: {str(e)}\n")
                import traceback
                f.write(traceback.format_exc())
            raise
        
        print(f"\n EMA高效多尺度注意力蒸馏训练完成！")
        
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
        print(f" EMA注意力日志: {run_dir / 'ema_attention_distill.log'}")
        
        # 显示实验描述
        if 'experiment' in config and 'description' in config['experiment']:
            print(f"\n 实验描述: {config['experiment']['description']}")
        
        # 显示EMA模块的技术优势
        print(f"\n EMA注意力技术优势:")
        print(f"   高效的多尺度空间注意力机制")
        print(f"   跨空间学习增强特征表达")
        print(f"   双路径交叉学习提升模型性能")
        print(f"   分组归一化提高训练稳定性")
        print(f"   自适应分组因子优化计算效率")
        
    except Exception as e:
        print(f" 训练过程出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理资源
        torch.cuda.empty_cache()
        print("[EMA蒸馏] 资源清理完成")
        print(f"\n EMA高效多尺度注意力蒸馏程序执行完成")


if __name__ == "__main__":
    main()