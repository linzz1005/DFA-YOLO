#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Focaler-CIoU知识蒸馏训练启动脚本
一键启动集成Focaler-CIoU的知识蒸馏训练
"""

import os
import sys
import yaml
import torch
from pathlib import Path
from focaler_ciou_integration import apply_focaler_ciou_patch


def setup_training_environment():
    """设置训练环境"""
    print(" 设置训练环境...")
    
    # 检测CUDA可用性
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        print(f"    GPU可用: {device_name} ({gpu_count}个GPU)")
        print(f"    推荐配置: 批次大小16, 启用缓存, 8个工作进程")
    else:
        print("     仅CPU可用，将自动调整参数以适配CPU训练")
        print("    CPU配置: 批次大小8, 关闭缓存, 4个工作进程")
    
    # 检查必要文件
    required_files = [
        'distill_config.yaml',
        'focaler_ciou_loss.py',
        'focaler_ciou_integration.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"    缺少必要文件: {missing_files}")
        return False
    
    print("    所有必要文件检查通过")
    return True


def validate_config(config_path='distill_config.yaml'):
    """验证配置文件"""
    print(" 验证配置文件...")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 检查关键配置项
        required_keys = {
            'teacher.weights': config.get('teacher', {}).get('weights'),
            'student.model_config': config.get('student', {}).get('model_config'),
            'training.loss_improvements.iou_type': config.get('training', {}).get('loss_improvements', {}).get('iou_type'),
            'distillation.alpha': config.get('distillation', {}).get('alpha'),
            'distillation.temperature': config.get('distillation', {}).get('temperature')
        }
        
        print("   配置检查结果:")
        for key, value in required_keys.items():
            if value is not None:
                print(f"    {key}: {value}")
            else:
                print(f"     {key}: 未配置")
        
        # 检查Focaler-CIoU配置
        focaler_config = config.get('training', {}).get('loss_improvements', {}).get('focaler_ciou', {})
        if focaler_config.get('enabled', False):
            print(f"    Focaler-CIoU已启用")
            print(f"      - 上阈值: {focaler_config.get('upper_threshold', 0.95)}")
            print(f"      - 下阈值: {focaler_config.get('lower_threshold', 0.00)}")
            print(f"      - 自适应阈值: {focaler_config.get('adaptive_thresholds', True)}")
        else:
            print(f"    Focaler-CIoU未启用，请检查配置")
            return False
        
        # 检查文件路径
        teacher_weights = config.get('teacher', {}).get('weights')
        if teacher_weights and not os.path.exists(teacher_weights):
            print(f"     教师模型权重文件不存在: {teacher_weights}")
        
        student_config = config.get('student', {}).get('model_config')
        if student_config and not os.path.exists(student_config):
            print(f"     学生模型配置文件不存在: {student_config}")
        
        return True
        
    except Exception as e:
        print(f"    配置文件验证失败: {e}")
        return False


def start_training():
    """启动训练"""
    print(" 启动Focaler-CIoU知识蒸馏训练...")
    
    # 应用Focaler-CIoU补丁
    trainer = apply_focaler_ciou_patch('distill_config.yaml')
    
    if not trainer:
        print(" Focaler-CIoU补丁应用失败")
        return False
        
    print(" Focaler-CIoU补丁应用成功")
    
    # 获取训练摘要
    summary = trainer.get_training_summary()
    print(f" 训练配置摘要:")
    print(f"   - Focaler-CIoU启用: {summary['focaler_ciou_enabled']}")
    print(f"   - 配置参数: {summary['focaler_ciou_config']}")
    
    try:
        # 这里集成实际的训练代码
        print(" 开始训练过程...")
        
        # 模拟训练过程
        print("  模拟模式：请将此处替换为实际训练代码")
        print("   建议集成步骤:")
        print("   1. 导入训练器类")
        print("   2. 初始化训练器并传入config")
        print("   3. 在训练循环中调用trainer.train_step_callback()")
        print("   4. 监控Focaler-CIoU统计信息")
        
        # 实际训练代码示例框架:
        """
        from your_trainer import YOLODistillationTrainer
        
        # 初始化训练器
        yolo_trainer = YOLODistillationTrainer(config='distill_config.yaml')
        
        # 训练循环
        for epoch in range(config['training']['epochs']):
            for batch_idx, batch in enumerate(train_dataloader):
                # 前向传播
                loss_dict = yolo_trainer.train_step(batch)
                
                # Focaler-CIoU回调
                trainer.train_step_callback(yolo_trainer, batch_idx, loss_dict)
                
                # 反向传播和优化
                yolo_trainer.backward_and_step()
        """
        
        return True
        
    except Exception as e:
        print(f" 训练过程中出现错误: {e}")
        return False
        
    finally:
        # 清理资源
        print(" 清理训练资源...")
        trainer.cleanup()


def main():
    """主函数"""
    print("=" * 60)
    print(" Focaler-CIoU知识蒸馏训练启动器")
    print("=" * 60)
    
    # 1. 环境检查
    if not setup_training_environment():
        print(" 环境检查失败，请检查必要文件")
        return
    
    # 2. 配置验证
    if not validate_config():
        print(" 配置验证失败，请检查配置文件")
        return
    
    # 3. 启动训练
    if start_training():
        print(" 训练启动成功")
    else:
        print(" 训练启动失败")
    
    print("=" * 60)


def create_sample_training_script():
    """创建示例训练脚本模板"""
    template = '''#!/usr/bin/env python3
# 具体训练脚本示例

import torch
from ultralytics import YOLO
from focaler_ciou_integration import apply_focaler_ciou_patch

def train_with_focaler_ciou():
    """使用Focaler-CIoU的训练函数"""
    
    # 1. 应用Focaler-CIoU补丁
    focaler_trainer = apply_focaler_ciou_patch('distill_config.yaml')
    
    # 2. 初始化YOLO模型
    model = YOLO('yolo11n-obb.pt')  # 或模型配置
    
    # 3. 开始训练
    results = model.train(
        data='distill_config.yaml',
        epochs=150,
        batch=16,
        imgsz=1024,
        # 其他训练参数...
    )
    
    # 4. 清理资源
    focaler_trainer.cleanup()
    
    return results

if __name__ == "__main__":
    train_with_focaler_ciou()
'''
    
    with open('train_focaler_ciou_example.py', 'w', encoding='utf-8') as f:
        f.write(template)
    
    print(" 已创建示例训练脚本: train_focaler_ciou_example.py")


if __name__ == "__main__":
    main()
    
    # 创建示例脚本
    create_sample_training_script()
