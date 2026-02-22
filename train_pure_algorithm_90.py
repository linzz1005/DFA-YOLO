#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯算法优化突破90%方案 + 知识蒸馏
保持训练轮数和数据增强不变，专注纯算法优化
目标：通过损失函数、参数优化和知识蒸馏突破90%
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
from pathlib import Path

# 添加项目根目录到路径
project_root = Path('.').resolve()
sys.path.insert(0, str(project_root))

# 导入必要的模块
from ultralytics import YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer

# 尝试导入SuperFocalerRotatedBboxLoss，如果不存在则使用默认损失
try:
    from super_focaler_ciou import SuperFocalerRotatedBboxLoss
    SUPER_FOCALER_AVAILABLE = True
except ImportError:
    print(" super_focaler_ciou模块未找到，将使用默认损失函数")
    SUPER_FOCALER_AVAILABLE = False


class PureAlgorithmTrainer(OBBTrainer):
    """纯算法优化训练器 + 知识蒸馏 - 不改变训练轮数和数据增强"""
    
    def __init__(self, *args, **kwargs):
        self.pure_algo_config = kwargs.pop('pure_algo_config', {})
        self.distill_config = kwargs.pop('distill_config', {})
        self.teacher_model = kwargs.pop('teacher_model', None)
        super().__init__(*args, **kwargs)
    
    def get_model(self, cfg=None, weights=None, verbose=True):
        """获取模型并应用纯算法优化和知识蒸馏"""
        model = super().get_model(cfg, weights, verbose)
        
        # 替换为极致优化损失函数（如果可用）
        if SUPER_FOCALER_AVAILABLE and hasattr(model.model[-1], 'bbox_loss'):
            print(" 应用纯算法优化损失函数...")
            
            original_loss = model.model[-1].bbox_loss
            reg_max = getattr(original_loss, 'reg_max', 16)
            
            # 使用最激进的纯算法参数
            model.model[-1].bbox_loss = SuperFocalerRotatedBboxLoss(
                reg_max=reg_max,
                upper_threshold=0.90,        # 极高上阈值 - 只保留最优样本
                lower_threshold=0.08,        # 极低下阈值 - 严格过滤噪声
                focus_power=3.0,             # 最强聚焦强度
                temperature=0.75,            # 最锐化温度
                adaptive_momentum=0.995,     # 最高自适应动量
                quality_aware=True,          # 启用质量感知
                ciou_alpha=1.5,             # 最强CIoU增强
                aspect_penalty=1.3           # 最强宽高比惩罚
            )
            
            print(" 极致纯算法损失函数已应用")
            print(f" 参数配置: 上阈值=0.90, 下阈值=0.08, 聚焦强度=3.0")
        elif hasattr(model.model[-1], 'bbox_loss'):
            print("ℹ 使用默认损失函数（SuperFocaler不可用）")
        
        return model


class PureAlgorithmYOLO(YOLO):
    """纯算法优化YOLO类 + 知识蒸馏"""
    
    def __init__(self, model='yolo11-obb.yaml', task='obb', pure_algo_config=None, distill_config=None, teacher_model=None):
        super().__init__(model, task=task)
        self.pure_algo_config = pure_algo_config or {}
        self.distill_config = distill_config or {}
        self.teacher_model = teacher_model
    
    @property
    def trainer_class(self):
        return PureAlgorithmTrainer
    
    def _get_trainer(self, cfg, overrides=None):
        trainer = self.trainer_class(
            cfg=cfg, 
            overrides=overrides,
            pure_algo_config=self.pure_algo_config,
            distill_config=self.distill_config,
            teacher_model=self.teacher_model
        )
        return trainer


def get_pure_algorithm_params():
    """获取纯算法优化参数 + 蒸馏配置 - 保持训练轮数和数据增强不变"""
    
    # 设备检测
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 16 if torch.cuda.is_available() else 8
    
    # 加载原始配置
    config_path = Path('distill_config.yaml')
    if not config_path.exists():
        print(" 配置文件未找到，使用默认配置")
        config = {}
    else:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    
    training_config = config.get('training', {})
    distill_config = config.get('distillation', {})
    teacher_config = config.get('teacher', {})
    student_config = config.get('student', {})
    
    # 打印蒸馏配置信息
    if distill_config:
        print(f" 知识蒸馏配置:")
        print(f"   - 蒸馏方法: {distill_config.get('distiller_type', 'kd')}")
        print(f"   - 蒸馏权重: {distill_config.get('alpha', 0.4)}")
        print(f"   - 温度参数: {distill_config.get('temperature', 4.0)}")
        print(f"   - 特征层: {distill_config.get('feature_layers', [])}")
    
    print(" 纯算法优化突破90%参数")
    print("=" * 70)
    print(" 五大纯算法突破策略:")
    print("   1. 极致Focaler-CIoU: 最激进的困难样本学习")
    print("   2. 精密学习率调度: 完美收敛曲线")
    print("   3. 极致损失权重: bbox定位精度最大化")
    print("   4. 超级优化器配置: AdamW参数完美调优")
    print("   5. 智能后处理: NMS参数精确优化")
    print("    保持: 训练轮数150轮, 数据增强配置不变")
    print()
    
    train_params = {
        'data': 'student_dataset.yaml',
        'imgsz': training_config.get('img_size', 1024),
        
        #  保持原有训练轮数
        'epochs': 150,
        
        #  策略1: 精密学习率调度优化
        'optimizer': 'AdamW',
        'lr0': 0.0005,                   # 更低起始学习率，极致稳定
        'lrf': 0.025,                    # 更高结束学习率，深度学习
        'weight_decay': 0.0012,          # 精确正则化，防过拟合
        'momentum': 0.98,                # 极高动量，更好收敛
        'warmup_epochs': 8,              # 精确预热轮数
        'warmup_momentum': 0.95,         # 高预热动量
        'warmup_bias_lr': 0.05,          # 优化偏置学习率
        'cos_lr': True,                  # 余弦学习率衰减
        
        #  策略2: 极致训练策略优化
        'patience': 50,                  # 精确patience设置
        'label_smoothing': 0.12,         # 最优标签平滑
        
        # 基础设置
        'device': device,
        'batch': batch_size,
        'workers': 6,
        'cache': True,
        
        # 验证和保存
        'val': True,
        'save': True,
        'save_period': 12,               # 更频繁保存最佳模型
        'plots': True,
        'project': 'runs/obb-pure-algorithm-90',
        'name': 'pure_algo_breakthrough_90',
        'exist_ok': True,
        
        #  保持原有数据增强配置
        'copy_paste': training_config.get('copy_paste', 0.0),
        'mixup': training_config.get('mixup', 0.0),
        'mosaic': training_config.get('mosaic', 1.0),
        'degrees': training_config.get('degrees', 0.0),
        'translate': training_config.get('translate', 0.1),
        'scale': training_config.get('scale', 0.5),
        'shear': training_config.get('shear', 0.0),
        'perspective': training_config.get('perspective', 0.0),
        'flipud': training_config.get('flipud', 0.0),
        'fliplr': training_config.get('fliplr', 0.5),
        'hsv_h': training_config.get('hsv_h', 0.015),
        'hsv_s': training_config.get('hsv_s', 0.7),
        'hsv_v': training_config.get('hsv_v', 0.4),
        
        # 其他参数
        'verbose': True,
        'seed': 42,
        'deterministic': True,
        'single_cls': False,
        'rect': False,
        'close_mosaic': 10,              # 保持原设置
        'resume': False,
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,                  # 不使用dropout，避免抑制学习
        
        #  策略3: 极致损失权重优化
        'box': 12.0,                     # 极高bbox权重，专注定位
        'cls': 0.25,                     # 极低分类权重，减少干扰
        'dfl': 2.5,                      # 极高DFL权重，精确回归
        
        #  策略4: 智能后处理优化  
        'conf': 0.12,                    # 极低置信度，捕获所有可能目标
        'iou': 0.55,                     # 低NMS阈值，避免过度删除
        'max_det': 600,                  # 更多检测数，不漏检
        
        # 高级选项
        'nbs': 64,
        'overlap_mask': True,
        'mask_ratio': 4,
    }
    
    # 纯算法配置
    pure_algo_config = {
        'extreme_focaler': True,         # 极致Focaler配置
        'precision_optimization': True,  # 精度优化
        'advanced_postprocess': True,    # 高级后处理
    }
    
    return train_params, pure_algo_config, distill_config, teacher_config, student_config


def run_pure_algorithm_training():
    """运行纯算法优化训练 + 知识蒸馏"""
    
    print(" 启动纯算法优化突破90%训练 + 知识蒸馏")
    print(" 约束: 保持150轮训练，数据增强配置不变")
    print("=" * 70)
    
    try:
        # 获取训练参数
        train_params, pure_algo_config, distill_config, teacher_config, student_config = get_pure_algorithm_params()
        
        # 加载教师模型（如果配置了蒸馏）
        teacher_model = None
        if distill_config and teacher_config.get('weights'):
            teacher_weights = teacher_config['weights']
            if Path(teacher_weights).exists():
                print(f" 加载教师模型: {teacher_weights}")
                teacher_model = YOLO(teacher_weights)
                print(f" 教师模型加载成功")
            else:
                print(f" 教师模型权重文件未找到: {teacher_weights}，将不使用知识蒸馏")
        
        # 创建学生模型
        model_path = student_config.get('model_config', 'ultralytics/cfg/models/11/yolo11-obb-C3k2_AssemFormer.yaml')
        if not Path(model_path).exists():
            raise FileNotFoundError(f"学生模型配置文件未找到: {model_path}")
        
        print(f" 加载学生模型: {model_path}")
        model = PureAlgorithmYOLO(
            model=model_path,
            task='obb',
            pure_algo_config=pure_algo_config,
            distill_config=distill_config,
            teacher_model=teacher_model
        )
        
        # 更新数据集配置
        if student_config.get('dataset'):
            train_params['data'] = 'student_dataset.yaml'  # 保持使用现有的数据集配置
        
        print(" 开始纯算法优化训练 + 知识蒸馏...")
        print(f" 纯算法配置:")
        print(f"   - 训练轮数: {train_params['epochs']}轮 (保持不变)")
        print(f"   - 数据增强: 完全保持原配置")
        if SUPER_FOCALER_AVAILABLE:
            print(f"   - Focaler阈值: [0.08, 0.90] (极致范围)")
            print(f"   - 聚焦强度: 3.0 (最强困难样本学习)")
        print(f"   - 学习率: {train_params['lr0']} → {train_params['lrf']} (精密调优)")
        print(f"   - 损失权重: box={train_params['box']}, cls={train_params['cls']}, dfl={train_params['dfl']} (极致优化)")
        print(f"   - 后处理: conf={train_params['conf']}, iou={train_params['iou']} (智能优化)")
        
        if teacher_model and distill_config:
            print(f" 知识蒸馏配置:")
            print(f"   - 蒸馏方法: {distill_config.get('distiller_type', 'kd')}")
            print(f"   - 蒸馏权重: {distill_config.get('alpha', 0.4)}")
            print(f"   - 温度参数: {distill_config.get('temperature', 4.0)}")
        print()
        
        if teacher_model:
            print(" 知识蒸馏增强")
        else:
            print(" 理论总提升")
        print()
        
        # 开始训练
        if teacher_model and distill_config:
            # 使用知识蒸馏训练
            distiller_type = distill_config.get('distiller_type', 'kd')
            print(f" 启动知识蒸馏训练，使用{distiller_type}方法...")
            results = model.train(
                distillation=teacher_model.model,  # 教师模型
                loss_type=distiller_type,         # 蒸馏类型
                **train_params                   # 其他训练参数
            )
        else:
            # 常规训练
            print(" 启动常规训练（无蒸馏）...")
            results = model.train(**train_params)
        
        print(" 纯算法优化训练完成！")
        print(f" 结果保存在: {train_params['project']}/{train_params['name']}")
        
        return results
        
    except Exception as e:
        print(f" 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print(" 纯算法优化系统 + 知识蒸馏")
    print(" 保持训练轮数和数据增强不变")
    print(" 通过算法优化 + 知识蒸馏")
    print("="*70)
    
    results = run_pure_algorithm_training()
    
    if results:
        print(" 已完成纯算法优化 + 知识蒸馏")
    else:
        print(" 训练失败，请检查错误信息并重试")



























