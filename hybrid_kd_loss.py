#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混合知识蒸馏损失函数实现
集成NWD（Normalized Wasserstein Distance）损失和FocalerCIoU损失
专为YOLO11-OBB知识蒸馏优化设计
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.ops import xywh2xyxy

# 导入现有的FocalerCIoU损失
from focaler_ciou_loss import FocalerCIoULoss, KnowledgeDistillationFocalerCIoU


def wasserstein_loss(pred, target, eps=1e-7, constant=12.8):
    r"""Implementation of Normalized Wasserstein Distance Loss.
    
    基于论文 `Enhancing Geometric Factors into Model Learning and Inference 
    for Object Detection and Instance Segmentation <https://arxiv.org/abs/2005.03572>`_.
    
    Args:
        pred (Tensor): Predicted bboxes of format (x_center, y_center, w, h),
            shape (n, 4).
        target (Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid numerical issues.
        constant (float): Constant to control sensitivity.
    Return:
        Tensor: NWD loss tensor.
    """
    center1 = pred[:, :2]
    center2 = target[:, :2]

    whs = center1[:, :2] - center2[:, :2]

    center_distance = whs[:, 0] * whs[:, 0] + whs[:, 1] * whs[:, 1] + eps

    w1 = pred[:, 2] + eps
    h1 = pred[:, 3] + eps
    w2 = target[:, 2] + eps
    h2 = target[:, 3] + eps

    wh_distance = ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4

    wasserstein_2 = center_distance + wh_distance
    return torch.exp(-torch.sqrt(wasserstein_2) / constant)


class NWDLoss(nn.Module):
    """Normalized Wasserstein Distance Loss for Object Detection"""
    
    def __init__(self, constant=12.8, eps=1e-7):
        """
        Initialize NWD Loss
        
        Args:
            constant: Control parameter for loss sensitivity
            eps: Small value to avoid numerical issues
        """
        super().__init__()
        self.constant = constant
        self.eps = eps
    
    def forward(self, pred_bboxes, target_bboxes, fg_mask):
        """
        Compute NWD loss
        
        Args:
            pred_bboxes: Predicted bounding boxes
            target_bboxes: Target bounding boxes  
            fg_mask: Foreground mask
            
        Returns:
            nwd_loss: Normalized Wasserstein Distance loss
        """
        if not fg_mask.any():
            return torch.tensor(0.0, device=pred_bboxes.device, requires_grad=True)
        
        # Extract foreground predictions and targets
        pred_fg = pred_bboxes[fg_mask]
        target_fg = target_bboxes[fg_mask]
        
        # Compute NWD loss
        nwd_values = wasserstein_loss(pred_fg, target_fg, self.eps, self.constant)
        
        # Return 1 - NWD (so we minimize the loss)
        return (1.0 - nwd_values).mean()


class HybridKDLoss(nn.Module):
    """混合知识蒸馏损失：FocalerCIoU + NWD
    
    结合FocalerCIoU的困难样本学习能力和NWD的几何对齐优势
    """
    
    def __init__(
        self, 
        nwd_weight: float = 0.3, 
        focaler_weight: float = 0.7,
        temperature: float = 4.0,
        alpha: float = 0.7,
        nwd_constant: float = 12.8,
        adaptive_weights: bool = True,
        **focaler_kwargs
    ):
        """
        初始化混合知识蒸馏损失
        
        Args:
            nwd_weight: NWD损失权重
            focaler_weight: FocalerCIoU损失权重  
            temperature: 蒸馏温度
            alpha: 软硬标签平衡参数
            nwd_constant: NWD常数参数
            adaptive_weights: 是否启用自适应权重调整
            **focaler_kwargs: FocalerCIoU参数
        """
        super().__init__()
        self.nwd_weight = nwd_weight
        self.focaler_weight = focaler_weight
        self.temperature = temperature
        self.alpha = alpha
        self.adaptive_weights = adaptive_weights
        
        # Initialize component losses
        self.focaler_loss = FocalerCIoULoss(temperature=temperature, **focaler_kwargs)
        self.nwd_loss = NWDLoss(constant=nwd_constant)
        
        # Statistics tracking
        self.register_buffer('total_samples', torch.tensor(0))
        self.register_buffer('nwd_loss_sum', torch.tensor(0.0))
        self.register_buffer('focaler_loss_sum', torch.tensor(0.0))
        self.register_buffer('epoch_count', torch.tensor(0))
        
        # Adaptive weight parameters
        if adaptive_weights:
            self.register_buffer('nwd_loss_history', torch.zeros(10))
            self.register_buffer('focaler_loss_history', torch.zeros(10))
    
    def _update_adaptive_weights(self, nwd_loss_val: float, focaler_loss_val: float):
        """动态调整损失权重"""
        if not self.adaptive_weights:
            return
        
        # 更新损失历史
        idx = self.epoch_count % 10
        self.nwd_loss_history[idx] = nwd_loss_val
        self.focaler_loss_history[idx] = focaler_loss_val
        
        # 如果有足够历史数据，调整权重
        if self.epoch_count >= 10:
            nwd_std = self.nwd_loss_history.std()
            focaler_std = self.focaler_loss_history.std()
            
            # 标准差大的损失需要更高权重
            total_std = nwd_std + focaler_std + 1e-8
            self.nwd_weight = 0.2 + 0.6 * (nwd_std / total_std)
            self.focaler_weight = 1.0 - self.nwd_weight
    
    def forward(
        self,
        student_pred_bboxes: torch.Tensor,
        teacher_pred_bboxes: torch.Tensor,
        target_bboxes: torch.Tensor,
        fg_mask: torch.Tensor,
        target_scores_sum: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算混合知识蒸馏损失
        
        Returns:
            total_loss: 总损失
            hard_loss: 硬标签损失（学生-真实标签）
            soft_loss: 软标签损失（学生-教师）
            nwd_loss: NWD几何对齐损失
        """
        # FocalerCIoU损失计算（处理困难样本）
        student_iou = self.focaler_loss.compute_focaler_ciou(
            student_pred_bboxes, target_bboxes, fg_mask
        )
        hard_loss = (1.0 - student_iou).mean()
        
        # FocalerCIoU软标签损失（学生模型 vs 教师模型）
        with torch.no_grad():
            teacher_iou = bbox_iou(
                teacher_pred_bboxes[fg_mask],
                target_bboxes[fg_mask],
                xywh=False,
                CIoU=True
            )
            if teacher_iou.numel() > 0:
                teacher_soft = F.softmax(teacher_iou / self.temperature, dim=0)
            else:
                teacher_soft = torch.tensor([], device=student_iou.device)
        
        if student_iou.numel() > 0 and teacher_soft.numel() > 0:
            student_soft = F.log_softmax(student_iou / self.temperature, dim=0)
            soft_loss = F.kl_div(student_soft, teacher_soft, reduction='mean') * (self.temperature ** 2)
        else:
            soft_loss = torch.tensor(0.0, device=student_pred_bboxes.device)
        
        # NWD几何对齐损失
        nwd_student_target = self.nwd_loss(student_pred_bboxes, target_bboxes, fg_mask)
        nwd_student_teacher = self.nwd_loss(student_pred_bboxes, teacher_pred_bboxes, fg_mask)
        nwd_loss = 0.6 * nwd_student_target + 0.4 * nwd_student_teacher
        
        # FocalerCIoU总损失
        focaler_total = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        # 动态调整权重
        self._update_adaptive_weights(nwd_loss.item(), focaler_total.item())
        
        # 混合总损失
        total_loss = self.focaler_weight * focaler_total + self.nwd_weight * nwd_loss
        
        # 更新统计信息
        with torch.no_grad():
            self.total_samples += 1
            self.nwd_loss_sum += nwd_loss.item()
            self.focaler_loss_sum += focaler_total.item()
        
        return total_loss, hard_loss, soft_loss, nwd_loss
    
    def epoch_end(self):
        """每个epoch结束时调用"""
        self.epoch_count += 1
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取损失统计信息"""
        total = max(self.total_samples.item(), 1)
        return {
            'avg_nwd_loss': self.nwd_loss_sum.item() / total,
            'avg_focaler_loss': self.focaler_loss_sum.item() / total,
            'current_nwd_weight': self.nwd_weight,
            'current_focaler_weight': self.focaler_weight,
            'total_samples': total,
            'epoch_count': self.epoch_count.item(),
            'adaptive_weights_enabled': self.adaptive_weights
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self.total_samples.zero_()
        self.nwd_loss_sum.zero_()
        self.focaler_loss_sum.zero_()


class ProgressiveHybridKDLoss(HybridKDLoss):
    """渐进式混合知识蒸馏损失
    
    在训练过程中动态调整FocalerCIoU和NWD的权重比例
    """
    
    def __init__(
        self,
        initial_nwd_weight: float = 0.1,
        final_nwd_weight: float = 0.4,
        initial_focaler_weight: float = 0.9,
        final_focaler_weight: float = 0.6,
        warmup_epochs: int = 30,
        total_epochs: int = 150,
        **kwargs
    ):
        """
        初始化渐进式混合损失
        
        Args:
            initial_nwd_weight: NWD损失初始权重
            final_nwd_weight: NWD损失最终权重
            initial_focaler_weight: FocalerCIoU初始权重
            final_focaler_weight: FocalerCIoU最终权重
            warmup_epochs: 权重渐变的预热期
            total_epochs: 总训练轮数
        """
        super().__init__(
            nwd_weight=initial_nwd_weight,
            focaler_weight=initial_focaler_weight,
            adaptive_weights=False,  # 禁用自适应权重，使用渐进式调整
            **kwargs
        )
        
        self.initial_nwd_weight = initial_nwd_weight
        self.final_nwd_weight = final_nwd_weight
        self.initial_focaler_weight = initial_focaler_weight
        self.final_focaler_weight = final_focaler_weight
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
    
    def update_weights(self, current_epoch: int):
        """根据当前epoch更新权重"""
        if current_epoch < self.warmup_epochs:
            # 预热期：逐渐增加NWD权重
            progress = current_epoch / self.warmup_epochs
            self.nwd_weight = self.initial_nwd_weight + progress * (self.final_nwd_weight - self.initial_nwd_weight)
            self.focaler_weight = self.initial_focaler_weight + progress * (self.final_focaler_weight - self.initial_focaler_weight)
        else:
            # 稳定期：保持最终权重
            self.nwd_weight = self.final_nwd_weight
            self.focaler_weight = self.final_focaler_weight


class HybridRotatedBboxKDLoss(HybridKDLoss):
    """旋转边界框混合知识蒸馏损失
    
    专门处理OBB（Oriented Bounding Box）格式的混合损失
    """
    
    def __init__(self, **kwargs):
        """初始化旋转边界框混合损失"""
        super().__init__(**kwargs)
    
    def forward(
        self,
        student_pred_bboxes: torch.Tensor,
        teacher_pred_bboxes: torch.Tensor,
        target_bboxes: torch.Tensor,
        fg_mask: torch.Tensor,
        target_scores_sum: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        旋转边界框前向传播
        
        处理5维边界框 (x, y, w, h, angle)
        """
        # 提取前4维用于损失计算
        student_pred_4d = student_pred_bboxes[..., :4]
        teacher_pred_4d = teacher_pred_bboxes[..., :4]
        target_4d = target_bboxes[..., :4]
        
        return super().forward(
            student_pred_4d, teacher_pred_4d, target_4d, fg_mask, target_scores_sum
        )


def create_hybrid_kd_loss(config: Dict[str, Any]) -> nn.Module:
    """
    根据配置创建混合知识蒸馏损失函数
    
    Args:
        config: 损失函数配置字典
        
    Returns:
        loss_fn: 损失函数实例
    """
    hybrid_config = config.get('hybrid_loss', {})
    
    # 基础参数
    nwd_weight = hybrid_config.get('nwd_weight', 0.3)
    focaler_weight = hybrid_config.get('focaler_weight', 0.7)
    temperature = config.get('distillation', {}).get('temperature', 4.0)
    alpha = config.get('distillation', {}).get('alpha', 0.7)
    nwd_constant = hybrid_config.get('nwd_constant', 12.8)
    
    # FocalerCIoU参数
    focaler_config = config.get('loss_improvements', {}).get('focaler_ciou', {})
    
    # 判断损失类型
    is_rotated = config.get('task', 'detect') == 'obb'
    is_progressive = hybrid_config.get('progressive', {}).get('enabled', False)
    
    if is_progressive:
        # 渐进式混合损失
        progressive_config = hybrid_config.get('progressive', {})
        loss_class = ProgressiveHybridKDLoss
        loss_kwargs = {
            'initial_nwd_weight': progressive_config.get('initial_nwd_weight', 0.1),
            'final_nwd_weight': progressive_config.get('final_nwd_weight', 0.4),
            'initial_focaler_weight': progressive_config.get('initial_focaler_weight', 0.9),
            'final_focaler_weight': progressive_config.get('final_focaler_weight', 0.6),
            'warmup_epochs': progressive_config.get('warmup_epochs', 30),
            'total_epochs': config.get('training', {}).get('epochs', 150)
        }
    elif is_rotated:
        # 旋转边界框混合损失
        loss_class = HybridRotatedBboxKDLoss
        loss_kwargs = {}
    else:
        # 标准混合损失
        loss_class = HybridKDLoss 
        loss_kwargs = {
            'adaptive_weights': hybrid_config.get('adaptive_weights', True)
        }
    
    return loss_class(
        nwd_weight=nwd_weight,
        focaler_weight=focaler_weight,
        temperature=temperature,
        alpha=alpha,
        nwd_constant=nwd_constant,
        **loss_kwargs,
        **focaler_config
    )


# 使用示例和测试函数
if __name__ == "__main__":
    def test_hybrid_kd_loss():
        """测试混合知识蒸馏损失函数"""
        
        # 创建测试数据
        batch_size, num_boxes = 4, 50
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模拟预测和目标数据
        student_pred = torch.randn(batch_size, num_boxes, 4).to(device)
        teacher_pred = torch.randn(batch_size, num_boxes, 4).to(device)
        target_bboxes = torch.randn(batch_size, num_boxes, 4).to(device)
        fg_mask = torch.randint(0, 2, (batch_size, num_boxes)).bool().to(device)
        target_scores_sum = torch.tensor(10.0).to(device)
        
        # 测试标准混合损失
        print("测试标准混合知识蒸馏损失...")
        hybrid_loss = HybridKDLoss()
        hybrid_loss.to(device)
        
        total_loss, hard_loss, soft_loss, nwd_loss = hybrid_loss(
            student_pred, teacher_pred, target_bboxes, fg_mask, target_scores_sum
        )
        
        print(f"总损失: {total_loss.item():.4f}")
        print(f"硬标签损失: {hard_loss.item():.4f}")
        print(f"软标签损失: {soft_loss.item():.4f}")
        print(f"NWD损失: {nwd_loss.item():.4f}")
        print(f"统计信息: {hybrid_loss.get_statistics()}")
        
        # 测试渐进式混合损失
        print("\n测试渐进式混合知识蒸馏损失...")
        progressive_loss = ProgressiveHybridKDLoss()
        progressive_loss.to(device)
        
        # 模拟训练过程
        for epoch in range(5):
            progressive_loss.update_weights(epoch)
            total_loss, hard_loss, soft_loss, nwd_loss = progressive_loss(
                student_pred, teacher_pred, target_bboxes, fg_mask, target_scores_sum
            )
            print(f"Epoch {epoch}: NWD权重={progressive_loss.nwd_weight:.3f}, "
                  f"Focaler权重={progressive_loss.focaler_weight:.3f}, "
                  f"总损失={total_loss.item():.4f}")
        
        # 测试配置创建
        print("\n测试配置创建...")
        config = {
            'task': 'obb',
            'hybrid_loss': {
                'enabled': True,
                'nwd_weight': 0.25,
                'focaler_weight': 0.75,
                'nwd_constant': 10.0,
                'progressive': {
                    'enabled': True,
                    'initial_nwd_weight': 0.1,
                    'final_nwd_weight': 0.3,
                    'warmup_epochs': 20
                }
            },
            'distillation': {
                'temperature': 3.0,
                'alpha': 0.8
            },
            'training': {
                'epochs': 100
            },
            'loss_improvements': {
                'focaler_ciou': {
                    'upper_threshold': 0.9,
                    'lower_threshold': 0.1
                }
            }
        }
        
        loss_fn = create_hybrid_kd_loss(config)
        print(f"创建的损失类型: {type(loss_fn).__name__}")
        print(f"损失统计: {loss_fn.get_statistics()}")
    
    test_hybrid_kd_loss()





























