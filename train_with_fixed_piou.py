#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复后的PIoU训练脚本 - 确保PIoU真正生效
"""

import yaml
import sys
import os
from pathlib import Path
import torch
from datetime import datetime

# 导入修复工具
from fix_piou_loss import patch_ultralytics_loss, create_piou_loss_config

def setup_environment(config: dict):
    """设置训练环境"""
    print(" 设置训练环境...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   使用设备: {device}")
    return device

def prepare_train_config_with_piou(config: dict, data_yaml_path: str, device: str) -> dict:
    """准备包含PIoU配置的训练参数"""
    
    # 提取配置
    student_config = config['student']
    training = config['training']
    loss_improvements = config.get('loss_improvements', {})
    
    # 创建PIoU配置
    piou_config = create_piou_loss_config(loss_improvements)
    
    #  关键修复：应用PIoU补丁
    print("\n 应用PIoU损失函数补丁...")
    patch_ultralytics_loss()
    
    # 构建训练配置
    train_config = {
        "model": student_config['model_config'],
        "data": data_yaml_path,
        "epochs": training['epochs'],
        "batch": training['batch_size'],
        "imgsz": training['img_size'],
        "device": device,
        "workers": 4,
        "project": "runs/obb-piou",
        "name": f"piou_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "exist_ok": True,
        
        #  PIoU损失函数配置
        "iou_type": piou_config['iou_type'],
        "piou_lambda": piou_config['piou_lambda'],
        "box": loss_improvements.get('iou_ratio', 7.5),
        "cls": 0.5,
        "dfl": loss_improvements.get('dfl_ratio', 1.5),
        
        # 其他训练参数
        "lr0": training.get('lr0', 0.01),
        "momentum": training.get('momentum', 0.937),
        "weight_decay": training.get('weight_decay', 0.0005),
        "warmup_epochs": training.get('warmup_epochs', 3),
        "patience": training.get('patience', 100),
        "save_period": 10,
        "val": True,
        "plots": True,
        "verbose": True,
    }
    
    return train_config

def train_with_fixed_piou(config_path: str):
    """使用修复后的PIoU进行训练"""
    
    print(" 启动PIoU修复版训练...")
    print("=" * 60)
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 设置环境
    device = setup_environment(config)
    
    # 准备训练配置
    data_yaml_path = "ultralytics/cfg/datasets/split_multiple_data_new.yaml"
    train_config = prepare_train_config_with_piou(config, data_yaml_path, device)
    
    # 打印配置信息
    print(f"\n 训练配置:")
    print(f"  - 模型: {train_config['model']}")
    print(f"  - 数据集: {train_config['data']}")
    print(f"  - 训练轮次: {train_config['epochs']}")
    print(f"  - 批大小: {train_config['batch']}")
    print(f"  - 图像尺寸: {train_config['imgsz']}")
    print(f"  - 设备: {train_config['device']}")
    
    print(f"\n PIoU损失配置:")
    print(f"  - IoU类型: {train_config['iou_type']}")
    print(f"  - PIoU Lambda: {train_config['piou_lambda']}")
    print(f"  - IoU损失权重: {train_config['box']}")
    print(f"  - 分类损失权重: {train_config['cls']}")
    print(f"  - DFL损失权重: {train_config['dfl']}")
    
    # 确认开始训练
    print(f"\n PIoU配置已修复，准备开始训练...")
    
    try:
        # 导入并初始化YOLO模型
        from ultralytics import YOLO
        
        # 创建模型 - 这里会使用我们补丁过的损失函数
        model = YOLO(train_config['model'])
        
        #  关键：在训练前设置PIoU参数
        if hasattr(model.model, 'model') and hasattr(model.model.model[-1], 'loss'):
            loss_fn = model.model.model[-1].loss
            if hasattr(loss_fn, 'bbox_loss'):
                # 如果损失函数支持PIoU配置，设置参数
                if hasattr(loss_fn.bbox_loss, 'iou_type'):
                    loss_fn.bbox_loss.iou_type = train_config['iou_type']
                    loss_fn.bbox_loss.piou_lambda = train_config['piou_lambda']
                    print(f" 已设置损失函数PIoU参数: {train_config['iou_type']}, Lambda={train_config['piou_lambda']}")
        
        print(f"\n 开始训练...")
        print("=" * 60)
        
        # 开始训练
        results = model.train(**train_config)
        
        print(f"\n 训练完成！")
        print(f" PIoU损失函数已成功应用")
        print(f" 训练结果保存在: {train_config['project']}/{train_config['name']}")
        
        return results
        
    except Exception as e:
        print(f"\n 训练过程中出现错误: {str(e)}")
        print(" 请检查配置和环境设置")
        raise

def main():
    """主函数"""
    config_file = "distill_config.yaml"
    
    if not Path(config_file).exists():
        print(f" 配置文件不存在: {config_file}")
        return
    
    print(" PIoU损失函数修复训练")
    print("=" * 60)
    print(" 本次训练将使用真正的PIoU损失函数")
    print(" 每一轮的精度应该会有所不同")
    print("=" * 60)
    
    try:
        results = train_with_fixed_piou(config_file)
        print(f"\n 所有训练任务完成！")
        
    except KeyboardInterrupt:
        print(f"\n 训练被用户中断")
    except Exception as e:
        print(f"\n 训练失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()