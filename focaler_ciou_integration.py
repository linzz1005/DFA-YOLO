#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Focaler-CIoU知识蒸馏集成模块
将Focaler-CIoU损失函数集成到现有的知识蒸馏流程中
"""

import os
import sys
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
import importlib.util

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from focaler_ciou_loss import (
    FocalerCIoULoss, 
    FocalerCIoURotatedBboxLoss, 
    KnowledgeDistillationFocalerCIoU,
    create_focaler_ciou_loss
)


# 全局级别的补丁类定义（解决pickle序列化问题）
class PatchedRotatedBboxLoss(nn.Module):
    """补丁后的旋转边界框损失类"""
    def __init__(self, reg_max: int = 16, focaler_config: dict = None):
        super().__init__()
        if focaler_config is None:
            focaler_config = {}
        
        self.focaler_loss = FocalerCIoURotatedBboxLoss(
            reg_max=reg_max,
            upper_threshold=focaler_config.get('upper_threshold', 0.95),
            lower_threshold=focaler_config.get('lower_threshold', 0.00),
            adaptive_thresholds=focaler_config.get('adaptive_thresholds', True),
            temperature=focaler_config.get('temperature', 1.0)
        )
    
    def forward(self, *args, **kwargs):
        return self.focaler_loss(*args, **kwargs)
    
    def get_statistics(self):
        return self.focaler_loss.get_statistics()


class PatchedBboxLoss(nn.Module):
    """补丁后的标准边界框损失类"""
    def __init__(self, reg_max: int = 16, focaler_config: dict = None):
        super().__init__()
        if focaler_config is None:
            focaler_config = {}
            
        self.focaler_loss = FocalerCIoULoss(
            reg_max=reg_max,
            upper_threshold=focaler_config.get('upper_threshold', 0.95),
            lower_threshold=focaler_config.get('lower_threshold', 0.00),
            adaptive_thresholds=focaler_config.get('adaptive_thresholds', True),
            temperature=focaler_config.get('temperature', 1.0)
        )
    
    def forward(self, *args, **kwargs):
        return self.focaler_loss(*args, **kwargs)
    
    def get_statistics(self):
        return self.focaler_loss.get_statistics()


class FocalerCIoUDistillationPatch:
    """Focaler-CIoU知识蒸馏补丁类"""
    
    def __init__(self, config: Dict):
        """
        初始化补丁
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.loss_config = config.get('training', {}).get('loss_improvements', {})
        self.distill_config = config.get('distillation', {})
        self.is_enabled = self._check_if_enabled()
        
        # 损失函数实例
        self.focaler_loss = None
        self.original_loss_fn = None
        
        if self.is_enabled:
            self._initialize_loss_function()
    
    def _check_if_enabled(self) -> bool:
        """检查是否启用Focaler-CIoU"""
        return (
            self.loss_config.get('iou_type') == 'Focaler-CIoU' or
            self.loss_config.get('focaler_ciou', {}).get('enabled', False)
        )
    
    def _initialize_loss_function(self):
        """初始化Focaler-CIoU损失函数"""
        try:
            # 合并配置
            loss_config = {
                'reg_max': 16,  # 默认值
                'focaler_ciou': self.loss_config.get('focaler_ciou', {}),
                'distillation': self.distill_config,
                'task': 'obb' if 'obb' in self.config.get('output', {}).get('project', '') else 'detect'
            }
            
            # 创建损失函数
            self.focaler_loss = create_focaler_ciou_loss(loss_config)
            print(f" Focaler-CIoU损失函数初始化成功")
            print(f"   - 配置: {loss_config['focaler_ciou']}")
            
        except Exception as e:
            print(f" Focaler-CIoU初始化失败: {e}")
            self.is_enabled = False
    
    def patch_ultralytics_loss(self):
        """
        补丁Ultralytics损失函数
        """
        if not self.is_enabled:
            print(" Focaler-CIoU未启用，跳过补丁")
            return
        
        try:
            # 导入Ultralytics损失模块
            from ultralytics.utils import loss as ultralytics_loss
            
            # 保存原始损失函数
            if hasattr(ultralytics_loss, 'RotatedBboxLoss'):
                self.original_loss_fn = ultralytics_loss.RotatedBboxLoss
                # 替换为Focaler-CIoU版本
                ultralytics_loss.RotatedBboxLoss = self._create_patched_loss_class()
                print(" 已将RotatedBboxLoss替换为FocalerCIoURotatedBboxLoss")
            
            elif hasattr(ultralytics_loss, 'BboxLoss'):
                self.original_loss_fn = ultralytics_loss.BboxLoss
                # 替换为标准Focaler-CIoU版本
                ultralytics_loss.BboxLoss = self._create_patched_bbox_loss_class()
                print(" 已将BboxLoss替换为FocalerCIoULoss")
            
        except ImportError as e:
            print(f" 导入Ultralytics模块失败: {e}")
        except Exception as e:
            print(f" 补丁Ultralytics损失函数失败: {e}")
    
    def _create_patched_loss_class(self):
        """创建补丁后的旋转边界框损失类"""
        focaler_config = self.loss_config.get('focaler_ciou', {})
        
        # 使用全局类并传入配置
        def create_patched_class(reg_max: int = 16):
            return PatchedRotatedBboxLoss(reg_max, focaler_config)
        
        return create_patched_class
    
    def _create_patched_bbox_loss_class(self):
        """创建补丁后的标准边界框损失类"""
        focaler_config = self.loss_config.get('focaler_ciou', {})
        
        # 使用全局类并传入配置
        def create_patched_class(reg_max: int = 16):
            return PatchedBboxLoss(reg_max, focaler_config)
        
        return create_patched_class
    
    def restore_original_loss(self):
        """恢复原始损失函数"""
        if not self.original_loss_fn:
            return
        
        try:
            from ultralytics.utils import loss as ultralytics_loss
            
            if hasattr(ultralytics_loss, 'RotatedBboxLoss') and self.original_loss_fn:
                ultralytics_loss.RotatedBboxLoss = self.original_loss_fn
                print(" 已恢复原始RotatedBboxLoss")
            elif hasattr(ultralytics_loss, 'BboxLoss') and self.original_loss_fn:
                ultralytics_loss.BboxLoss = self.original_loss_fn
                print(" 已恢复原始BboxLoss")
                
        except Exception as e:
            print(f" 恢复原始损失函数失败: {e}")


class FocalerCIoUDistillationTrainer:
    """集成Focaler-CIoU的知识蒸馏训练器"""
    
    def __init__(self, config_path: str):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
        """
        import yaml
        
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 初始化补丁
        self.patch = FocalerCIoUDistillationPatch(self.config)
        
        # 统计信息
        self.loss_stats = {
            'total_batches': 0,
            'focaler_diou_stats': None
        }
    
    def setup_training(self):
        """设置训练环境"""
        print(" 开始设置Focaler-CIoU知识蒸馏训练...")
        
        # 应用损失函数补丁
        self.patch.patch_ultralytics_loss()
        
        # 设置其他训练参数
        self._setup_distillation_hooks()
        
        print(" Focaler-CIoU知识蒸馏训练设置完成")
    
    def _setup_distillation_hooks(self):
        """设置蒸馏钩子函数"""
        # 这里可以添加额外的蒸馏逻辑
        pass
    
    def train_step_callback(self, trainer, batch_idx: int, loss_dict: Dict):
        """
        训练步骤回调函数
        
        Args:
            trainer: 训练器实例
            batch_idx: 批次索引
            loss_dict: 损失字典
        """
        self.loss_stats['total_batches'] += 1
        
        # 每100个批次统计一次
        if batch_idx % 100 == 0 and hasattr(trainer.model, 'model'):
            try:
                # 尝试获取损失统计信息
                for module in trainer.model.model.modules():
                    if hasattr(module, 'get_statistics'):
                        stats = module.get_statistics()
                        if stats['total_samples'] > 0:
                            self.loss_stats['focaler_diou_stats'] = stats
                            print(f" Focaler-CIoU统计 (Batch {batch_idx}):")
                            print(f"   - 完美匹配率: {stats['perfect_match_ratio']:.3f}")
                            print(f"   - 困难样本率: {stats['poor_match_ratio']:.3f}")
                            print(f"   - 普通样本率: {stats['normal_match_ratio']:.3f}")
                            print(f"   - 上阈值: {stats['upper_threshold']:.3f}")
                            print(f"   - 下阈值: {stats['lower_threshold']:.3f}")
                            break
            except Exception as e:
                print(f" 获取Focaler-CIoU统计信息失败: {e}")
    
    def cleanup(self):
        """清理资源"""
        print(" 清理Focaler-CIoU训练资源...")
        self.patch.restore_original_loss()
        print(" 清理完成")
    
    def get_training_summary(self) -> Dict:
        """获取训练摘要"""
        return {
            'total_batches': self.loss_stats['total_batches'],
            'focaler_ciou_enabled': self.patch.is_enabled,
            'focaler_ciou_config': self.patch.loss_config.get('focaler_ciou', {}),
            'final_stats': self.loss_stats.get('focaler_ciou_stats')
        }


def apply_focaler_ciou_patch(config_path: str = 'distill_config.yaml'):
    """
    应用Focaler-CIoU补丁的便捷函数
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        trainer: 训练器实例
    """
    if not os.path.exists(config_path):
        print(f" 配置文件不存在: {config_path}")
        return None
    
    try:
        trainer = FocalerCIoUDistillationTrainer(config_path)
        trainer.setup_training()
        return trainer
        
    except Exception as e:
        print(f" 应用Focaler-CIoU补丁失败: {e}")
        return None


# 使用示例
if __name__ == "__main__":
    # 测试补丁应用
    trainer = apply_focaler_ciou_patch()
    
    if trainer:
        print(" Focaler-CIoU补丁应用成功！")
        print(f" 训练摘要: {trainer.get_training_summary()}")
        
        # 清理资源
        trainer.cleanup()
    else:
        print(" Focaler-CIoU补丁应用失败")
