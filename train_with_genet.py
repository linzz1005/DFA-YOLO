#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于GENet注意力的YOLO11-OBB跨数据集知识蒸馏训练脚本

使用方法:
python train_with_genet.py --config distill_config_genet.yaml
python train_with_genet.py --config distill_config_genet.yaml --teacher_weights path/to/teacher.pt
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

# 导入GENet注意力蒸馏配置
from genet_attention_distill import setup_genet_attention

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# 导入ultralytics模块
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils import SETTINGS
import torch

# 设置日志
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('genet_training.log')
    ]
)
logger = logging.getLogger("GENet训练")


def load_config(config_path):
    """加载YAML配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"成功加载配置文件: {config_path}")
        return config
    except Exception as e:
        logger.error(f"加载配置文件失败: {str(e)}")
        raise


def create_data_config(student_dataset_config):
    """创建临时数据配置文件"""
    tmp_data = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8')
    yaml.safe_dump(student_dataset_config, tmp_data, allow_unicode=True)
    tmp_data.close()
    return tmp_data.name


def setup_environment(config):
    """设置训练环境"""
    try:
        # 设置设备
        device_config = config['training'].get('device', 'auto')
        if device_config == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(device_config)
        
        logger.info(f"使用设备: {device}")
        
        # 创建输出目录
        output_dir = Path(config['output']['project']) / config['output']['name']
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"输出目录: {output_dir}")
        
        # 保存配置文件副本到输出目录
        config_backup = output_dir / "config_backup.yaml"
        with open(config_backup, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        return device, output_dir
        
    except Exception as e:
        logger.error(f"环境设置失败: {str(e)}")
        raise


def validate_config(config):
    """验证配置文件完整性"""
    required_sections = ['teacher', 'student', 'distillation', 'training', 'output']
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"配置文件缺少必需的部分: {section}")
    
    # 验证GENet配置
    genet_config = config['distillation'].get('genet_attention', {})
    if not genet_config.get('enabled', False):
        logger.warning("GENet注意力未启用，将使用基础蒸馏")
    
    # 验证文件路径
    teacher_weights = config['teacher'].get('weights')
    if teacher_weights and not Path(teacher_weights).exists():
        raise FileNotFoundError(f"教师模型权重文件不存在: {teacher_weights}")
    
    logger.info("配置文件验证通过")




def setup_genet_distillation(config):
    """设置GENet蒸馏"""
    try:
        # 配置GENet注意力
        from genet_attention_distill import configure_genet_attention
        configure_genet_attention(config['distillation'])
        
        # 设置GENet蒸馏（替换原有的蒸馏损失函数）
        original_loss_class = setup_genet_attention()
        
        logger.info("GENet注意力蒸馏设置完成")
        return original_loss_class
        
    except Exception as e:
        logger.error(f"设置GENet蒸馏失败: {str(e)}")
        # 如果GENet设置失败，继续使用标准蒸馏
        logger.warning("将使用标准蒸馏方法")
        return None


def train_with_genet_distillation(config_path):
    """使用GENet注意力进行蒸馏训练"""
    try:
        # 加载配置
        config = load_config(config_path)
        
        # 验证配置
        validate_config(config)
        
        # 设置环境
        device, output_dir = setup_environment(config)
        
        # 检查GENet注意力是否启用
        genet_config = config['distillation'].get('genet_attention', {})
        if not genet_config.get('enabled', False):
            logger.error("GENet注意力未启用，请在配置文件中设置 distillation.genet_attention.enabled: true")
            return False
        
        # 设置GENet蒸馏
        original_loss_class = setup_genet_distillation(config)
        
        logger.info("开始GENet注意力蒸馏训练...")
        logger.info(f"GENet配置: {genet_config}")
        
        # 加载教师模型
        teacher_weights = config['teacher']['weights']
        if not Path(teacher_weights).exists():
            raise FileNotFoundError(f"教师模型权重文件不存在: {teacher_weights}")
        
        from ultralytics import YOLO
        teacher_model = YOLO(teacher_weights)
        logger.info(f"教师模型加载完成: {teacher_weights}")
        
        # 创建学生模型
        student_model_config = config['student']['model_config']
        student_model = YOLO(student_model_config)
        logger.info(f"学生模型创建完成: {student_model_config}")
        
        # 创建数据配置
        student_dataset = config['student']['dataset']
        data_config = create_data_config(student_dataset)
        
        # 准备训练参数
        training_cfg = config['training']
        output_cfg = config['output']
        
        # 根据设备调整批量大小
        batch_size = training_cfg['batch_size']
        if device.type == 'cpu':
            batch_size = min(batch_size, 8)  # GENet在CPU上的批量大小
            print(f"CPU设备检测到，批量大小调整为: {batch_size}")
        
        # 蒸馏参数
        distillation_cfg = config['distillation']
        loss_type = distillation_cfg.get('distiller_type', 'mgd')  # 默认使用MGD
        
        # 训练参数
        train_kwargs = {
            "data": data_config,
            "epochs": training_cfg['epochs'],
            "batch": batch_size,
            "imgsz": training_cfg['img_size'],
            "device": str(device),  # 使用实际的设备值，不是'auto'
            "optimizer": training_cfg.get('optimizer', 'AdamW'),
            "lr0": training_cfg.get('lr0', 0.0008),
            "lrf": training_cfg.get('lrf', 0.01),
            "cos_lr": training_cfg.get('cos_lr', True),
            "weight_decay": training_cfg.get('weight_decay', 0.0005),
            "warmup_epochs": training_cfg.get('warmup_epochs', 8),
            "pretrained": training_cfg.get('pretrained', True),
            "patience": training_cfg.get('patience', 45),
            "cache": training_cfg.get('cache', True),
            "save_period": training_cfg.get('save_period', 25),
            "val": training_cfg.get('val', True),
            "plots": training_cfg.get('plots', True),
            "project": output_cfg['project'],
            "name": output_cfg['name'],
            "verbose": output_cfg.get('verbose', True),
            # 蒸馏参数
            "distillation": teacher_model.model,  # 传递教师模型
            "loss_type": loss_type,  # 传递蒸馏方法
        }
        
        logger.info(f"训练参数: epochs={train_kwargs['epochs']}, batch={train_kwargs['batch']}, loss_type={loss_type}")
        
        # 开始蒸馏训练
        results = student_model.train(**train_kwargs)
        
        logger.info("训练完成！")
        logger.info(f"训练结果保存在: {output_dir}")
        
        # 清理临时文件
        try:
            os.unlink(data_config)
        except:
            pass
        
        # 保存训练统计
        if config['output'].get('save_stats', True):
            stats_file = output_dir / "training_stats.yaml"
            with open(stats_file, 'w') as f:
                yaml.dump({
                    'config': config,
                    'final_metrics': str(results) if results else "Training completed",
                    'genet_enabled': True,
                    'loss_type': loss_type
                }, f, default_flow_style=False)
            logger.info(f"训练统计保存到: {stats_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"训练过程出错: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return False
    
    finally:
        # 清理资源
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("资源清理完成")
        except:
            pass


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='GENet注意力蒸馏训练')
    parser.add_argument(
        '--config', 
        type=str, 
        default='distill_config_genet.yaml',
        help='配置文件路径 (默认: distill_config_genet.yaml)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='启用调试模式'
    )
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("调试模式已启用")
    
    # 检查配置文件
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"配置文件不存在: {config_path}")
        return 1
    
    # 显示启动信息
    logger.info("=" * 60)
    logger.info("GENet注意力蒸馏训练启动")
    logger.info(f"配置文件: {config_path}")
    logger.info(f"PyTorch版本: {torch.__version__}")
    logger.info(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA设备数: {torch.cuda.device_count()}")
    logger.info("=" * 60)
    
    # 开始训练
    success = train_with_genet_distillation(config_path)
    
    if success:
        logger.info("训练成功完成！")
        return 0
    else:
        logger.error("训练失败！")
        return 1


if __name__ == "__main__":
    sys.exit(main())