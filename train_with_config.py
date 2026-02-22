#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于配置文件的YOLO11-OBB跨数据集知识蒸馏训练脚本

使用方法:
python train_with_config.py --config distill_config.yaml
python train_with_config.py --config distill_config.yaml --teacher_weights path/to/teacher.pt
"""

print(" 脚本启动...")

import os
import sys
print(" 基础模块导入完成...")

import yaml
import argparse
import tempfile
import json
import time
from pathlib import Path
from datetime import datetime
print(" 工具模块导入完成...")

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
print(" 项目路径设置完成...")

# 导入简化蒸馏脚本的类
print(" 准备导入simple_cross_dataset_distill...")
from simple_cross_dataset_distill import SimpleCrossDatasetKD, ImprovedFeatureTap
print(" simple_cross_dataset_distill导入完成...")

print(" 准备导入ultralytics模块...")
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils import SETTINGS
import torch
print(" ultralytics模块导入完成...")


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
    
    # 详细的GPU检测信息
    print(f" PyTorch版本: {torch.__version__}")
    print(f" CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f" CUDA版本: {torch.version.cuda}")
        print(f" GPU数量: {torch.cuda.device_count()}")
        print(f" 当前GPU: {torch.cuda.get_device_name()}")
    print(f" 最终设备: {device}")
    
    return device


def create_data_config(student_dataset_config: dict) -> str:
    """创建临时数据配置文件"""
    tmp_data = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False)
    yaml.safe_dump(student_dataset_config, tmp_data, allow_unicode=True)
    tmp_data.close()
    return tmp_data.name


def get_next_run_name(base_name: str, project_dir: str) -> str:
    """获取下一个可用的实验名称，直接使用ultralytics的increment_path函数"""
    # 直接导入并使用ultralytics的increment_path函数
    from ultralytics.utils.files import increment_path
    from pathlib import Path
    
    # 创建完整路径
    path = Path(project_dir) / base_name
    
    # 使用ultralytics的increment_path函数
    new_path = increment_path(path, exist_ok=False)
    
    # 返回只有名称部分
    return new_path.name


def prepare_train_config(config: dict, data_yaml_path: str, device: torch.device) -> dict:
    """准备训练配置"""
    import os
    training_cfg = config['training']
    output_cfg = config['output']
    
    # 根据设备调整批量大小
    batch_size = training_cfg['batch_size']
    if device.type == 'cpu':
        batch_size = min(batch_size, 8)
        print(f"  WARNING: CPU设备检测到，批量大小调整为: {batch_size}")
        print(f"  如果云服务器有GPU，请检查CUDA安装和PyTorch版本")
    else:
        print(f" GPU设备检测成功，批量大小保持: {batch_size}")
    
    # 获取自动递增的实验名称
    base_name = output_cfg['name']
    project_dir = output_cfg['project']
    
    # 只有在未明确指定实验名称时才自动生成
    if not hasattr(output_cfg, 'name_specified') or not output_cfg['name_specified']:
        output_cfg['name'] = get_next_run_name(base_name, project_dir)
        print(f" 自动生成实验名称: {output_cfg['name']}")
    
    # 获取损失函数改进配置
    loss_improvements = training_cfg.get('loss_improvements', {})
    
    # 获取混合损失配置（NWD损失）
    hybrid_loss = config.get('hybrid_loss', {})
    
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
        "exist_ok": True,  # 设置为True，避免YOLO框架再次创建新目录
        
        # 标准损失函数权重参数
        "box": loss_improvements.get('iou_ratio', 7.5),  # IoU损失权重
        "cls": 0.5,  # 分类损失权重
        "dfl": loss_improvements.get('dfl_ratio', 1.5),  # DFL损失权重
    }
    
    # 添加IoU类型配置支持（WIoU等）- 通过环境变量传递
    iou_type = loss_improvements.get('iou_type', 'CIoU')
    os.environ['YOLO_IOU_TYPE'] = iou_type
    if iou_type and iou_type.upper() != 'CIOU':
        print(f" 自定义IoU类型: {iou_type}")
    
    # 处理混合损失配置（NWD损失）- 通过环境变量传递，避免YOLO参数验证错误
    if hybrid_loss.get('enabled', False):
        # 通过环境变量传递NWD配置到损失函数
        os.environ['YOLO_NWD_WEIGHT'] = str(hybrid_loss.get('nwd_weight', 0.25))
        os.environ['YOLO_NWD_CONSTANT'] = str(hybrid_loss.get('nwd_constant', 12.8))
        os.environ['YOLO_NWD_PROGRESSIVE'] = str(hybrid_loss.get('progressive', {}).get('enabled', False))
        os.environ['YOLO_NWD_INITIAL_WEIGHT'] = str(hybrid_loss.get('progressive', {}).get('initial_nwd_weight', 0.1))
        os.environ['YOLO_NWD_FINAL_WEIGHT'] = str(hybrid_loss.get('progressive', {}).get('final_nwd_weight', 0.35))
        os.environ['YOLO_NWD_WARMUP_EPOCHS'] = str(hybrid_loss.get('progressive', {}).get('warmup_epochs', 30))
        os.environ['YOLO_NWD_STUDENT_TARGET_RATIO'] = str(hybrid_loss.get('nwd_params', {}).get('student_target_ratio', 0.6))
        os.environ['YOLO_NWD_STUDENT_TEACHER_RATIO'] = str(hybrid_loss.get('nwd_params', {}).get('student_teacher_ratio', 0.4))
        
        # 打印混合损失配置信息
        print(f"\n 混合损失函数配置 (NWD + 标准CIoU):")
        print(f"   NWD损失已启用")
        print(f"  NWD损失权重: {hybrid_loss.get('nwd_weight', 0.25)}")
        print(f"  NWD常数参数: {hybrid_loss.get('nwd_constant', 12.8)}")
        print(f"  标准CIoU权重: {hybrid_loss.get('focaler_weight', 0.75)}")
        
        if hybrid_loss.get('progressive', {}).get('enabled', False):
            print(f"  渐进式权重调整已启用:")
            print(f"    初始NWD权重: {hybrid_loss.get('progressive', {}).get('initial_nwd_weight', 0.1)}")
            print(f"    最终NWD权重: {hybrid_loss.get('progressive', {}).get('final_nwd_weight', 0.35)}")
            print(f"    预热轮数: {hybrid_loss.get('progressive', {}).get('warmup_epochs', 30)}")
        
        print(f"  学生-真实标签比率: {hybrid_loss.get('nwd_params', {}).get('student_target_ratio', 0.6)}")
        print(f"  学生-教师比率: {hybrid_loss.get('nwd_params', {}).get('student_teacher_ratio', 0.4)}")
    else:
        # 打印标准损失函数配置信息
        iou_type_display = train_config.get('iou_type', 'CIoU')
        print(f"\n🔧 损失函数配置:")
        print(f"  IoU类型: {iou_type_display}")
        print(f"  IoU损失权重: {train_config['box']}")
        print(f"  分类损失权重: {train_config['cls']}")
        print(f"  DFL损失权重: {train_config['dfl']}")
    
    return train_config


def save_experiment_info(config: dict, run_dir: Path, args):
    """保存实验信息"""
    experiment_info = {
        "timestamp": datetime.now().isoformat(),
        "config_file": str(args.config),
        "teacher_weights": args.teacher_weights or config['teacher']['weights'],
        "experiment": config.get('experiment', {}),
        "config": config
    }
    
    info_path = run_dir / "experiment_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(experiment_info, f, indent=2, ensure_ascii=False)
    
    print(f" 实验信息已保存: {info_path}")


def main():
    print(" 脚本开始执行...")
    
    parser = argparse.ArgumentParser(description="YOLO11-OBB跨数据集知识蒸馏训练")
    parser.add_argument("--config", type=str, default="distill_config.yaml", 
                       help="配置文件路径")
    parser.add_argument("--teacher_weights", type=str, default=None,
                       help="教师模型权重路径（覆盖配置文件中的设置）")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="输出目录（覆盖配置文件中的设置）")
    parser.add_argument("--experiment_name", type=str, default=None,
                       help="实验名称（覆盖配置文件中的output.name设置）")
    
    args = parser.parse_args()
    
    print(f"\n===== YOLO11-OBB跨数据集知识蒸馏训练 =====")
    print(f"配置文件: {args.config}")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)
    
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
        config['output']['name_specified'] = True  # 标记实验名称已指定
        print(f" 实验名称已覆盖: {args.experiment_name}")
        
    print(f"\n 输出配置:")
    print(f"  项目目录: {config['output']['project']}")
    print(f"  实验基础名称: {config['output']['name']}")
    print(f"  注意: 最终路径将在训练开始时自动生成，确保结果保存在不同目录")
    
    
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
        print(f"\n 初始化训练器...")
        trainer = OBBTrainer(overrides=train_config)
        print(" 训练器初始化完成")
        
        # 使用YOLOv11原生的蒸馏功能
        print(f"\n 准备使用YOLOv11原生知识蒸馏...")
        
        # 初始化YOLO对象
        from ultralytics import YOLO
        
        # 直接使用我们已经配置好的train_config字典
        training_args = train_config
        
        # 加载学生模型
        student_model = YOLO(config['student']['model_config'])
        
        # 加载教师模型
        teacher_model = YOLO(teacher_weights)
        print(f"[蒸馏] 教师模型加载完成: {type(teacher_model).__name__}")
        print(f"[蒸馏] 学生模型加载完成: {type(student_model).__name__}")
        
        # 配置蒸馏参数
        distiller_type = distill_config.get('distiller_type', 'mgd')  # 默认使用mgd(可选MGD，CWD，AT，ATM，SKD，PKD，DKD，QF)
        feature_layers = distill_config.get('feature_layers', None)   # 获取feature_layers配置
        print(f"[蒸馏] 使用蒸馏方法: {distiller_type}")
        
        # 处理feature_layers配置 - 修复层数匹配问题
        if feature_layers is not None and len(feature_layers) > 0:
            # 直接使用配置文件中指定的特征层
            actual_layers = [str(layer) for layer in feature_layers]
            os.environ['YOLO_FEATURE_LAYERS'] = ','.join(actual_layers)
            print(f"[蒸馏] 使用配置的特征层: {actual_layers}")
        else:
            # 使用适合当前模型的默认层
            os.environ['YOLO_FEATURE_LAYERS'] = '4,6,8'
            print(f"[蒸馏] 使用默认特征层: [4, 6, 8]")
        
        # 使用YOLOv11的原生蒸馏方式训练
        print(f"\n 开始训练使用YOLOv11原生蒸馏...")
        
        try:
            # 使用YOLO内置的知识蒸馏功能训练
            # YOLO的train方法会自动创建输出目录
            results = student_model.train(
                distillation=teacher_model.model,  # 教师模型
                loss_type=distiller_type,         # 蒸馏类型
                **training_args                   # 其他训练参数
            )
            print(f"\n 训练成功完成！")
            
            # 获取YOLO创建的实际输出目录
            run_dir = Path(results.save_dir)
            
            # 记录训练结果
            with open(run_dir / "training_completed.log", 'w') as f:
                f.write(f"训练完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"训练结果: {results}\n")
        except Exception as e:
            print(f" 训练过程出现错误: {e}")
            # 创建错误日志目录
            error_dir = Path(train_config["project"]) / f"{train_config['name']}_error"
            os.makedirs(error_dir, exist_ok=True)
            
            with open(error_dir / "training_error.log", 'w') as f:
                f.write(f"训练错误时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"错误: {str(e)}\n")
                import traceback
                f.write(traceback.format_exc())
            raise
        
        # 在这里我们已经使用了YOLOv11原生的蒸馏方法训练，不再需要使用自定义的蒸馏器
        
        print(f"\n 训练完成！")
        
        # 保存结果
        # 这里不需要重新定义run_dir，使用已经存在的变量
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
        
        # YOLOv11的蒸馏数据已自动保存在输出目录中
        print(f" YOLOv11原生蒸馏统计数据已保存在训练输出目录中")
        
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
        print("[蒸馏] 资源清理完成")
        
        # 使用固定配置文件，不需要清理
        print(" 使用固定配置文件，无需清理")
        
        print(f"\n✨ 程序执行完成")


if __name__ == "__main__":
    print("🔧 模块加载完成，开始执行main函数...")
    main()