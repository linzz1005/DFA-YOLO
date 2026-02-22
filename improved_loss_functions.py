#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进的损失函数实现 - 用于提升OBB检测精度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple


class ImprovedRotatedBboxLoss(nn.Module):
    """改进的旋转边界框损失函数"""
    
    def __init__(self, reg_max: int = 16, iou_type: str = "CIoU", angle_weight: float = 0.05):
        """
        初始化改进的旋转边界框损失
        
        Args:
            reg_max: 回归最大值
            iou_type: IoU类型 ("IoU", "GIoU", "DIoU", "CIoU", "EIoU", "SIoU")
            angle_weight: 角度损失权重
        """
        super().__init__()
        self.reg_max = reg_max
        self.iou_type = iou_type
        self.angle_weight = angle_weight
        
    def compute_ciou(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """计算CIoU损失（Complete IoU）"""
        # 计算基础IoU
        iou = self.compute_base_iou(pred_boxes, target_boxes)
        
        # 计算中心点距离
        pred_center = pred_boxes[..., :2]
        target_center = target_boxes[..., :2]
        center_distance = torch.sum((pred_center - target_center) ** 2, dim=-1)
        
        # 计算外接矩形对角线距离
        pred_w, pred_h = pred_boxes[..., 2], pred_boxes[..., 3]
        target_w, target_h = target_boxes[..., 2], target_boxes[..., 3]
        
        c2 = (torch.max(pred_center[..., 0] + pred_w/2, target_center[..., 0] + target_w/2) - 
              torch.min(pred_center[..., 0] - pred_w/2, target_center[..., 0] - target_w/2)) ** 2 + \
             (torch.max(pred_center[..., 1] + pred_h/2, target_center[..., 1] + target_h/2) - 
              torch.min(pred_center[..., 1] - pred_h/2, target_center[..., 1] - target_h/2)) ** 2
        
        # 避免除零
        c2 = torch.clamp(c2, min=1e-7)
        
        # 计算宽高比一致性
        v = (4 / (math.pi ** 2)) * torch.pow(
            torch.atan(target_w / (target_h + 1e-7)) - torch.atan(pred_w / (pred_h + 1e-7)), 2
        )
        
        alpha = v / (1 - iou + v + 1e-7)
        
        # CIoU = IoU - (center_distance / c2) - alpha * v
        ciou = iou - center_distance / c2 - alpha * v
        
        return ciou
    
    def compute_base_iou(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """计算基础IoU"""
        # 这里应该实现旋转框的IoU计算
        # 简化版本，实际应该使用更复杂的旋转框IoU计算
        pred_area = pred_boxes[..., 2] * pred_boxes[..., 3]
        target_area = target_boxes[..., 2] * target_boxes[..., 3]
        
        # 简化的重叠面积计算（实际应该考虑旋转）
        min_w = torch.min(pred_boxes[..., 2], target_boxes[..., 2])
        min_h = torch.min(pred_boxes[..., 3], target_boxes[..., 3])
        overlap_area = min_w * min_h
        
        union_area = pred_area + target_area - overlap_area
        iou = overlap_area / (union_area + 1e-7)
        
        return torch.clamp(iou, min=0.0, max=1.0)
    
    def compute_angle_loss(self, pred_angle: torch.Tensor, target_angle: torch.Tensor) -> torch.Tensor:
        """计算角度损失"""
        # 角度差异
        angle_diff = torch.abs(pred_angle - target_angle)
        
        # 考虑角度的周期性（0度和180度是等价的）
        angle_diff = torch.min(angle_diff, math.pi - angle_diff)
        
        # 使用smooth L1损失
        angle_loss = F.smooth_l1_loss(angle_diff, torch.zeros_like(angle_diff), reduction='none')
        
        return angle_loss
    
    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor, 
                pred_angle: torch.Tensor = None, target_angle: torch.Tensor = None) -> torch.Tensor:
        """前向传播"""
        
        # 计算改进的IoU损失
        if self.iou_type == "CIoU":
            iou = self.compute_ciou(pred_boxes, target_boxes)
        else:
            iou = self.compute_base_iou(pred_boxes, target_boxes)
        
        # IoU损失
        iou_loss = 1.0 - iou
        
        # 角度损失（如果提供了角度信息）
        total_loss = iou_loss
        if pred_angle is not None and target_angle is not None:
            angle_loss = self.compute_angle_loss(pred_angle, target_angle)
            total_loss = iou_loss + self.angle_weight * angle_loss
        
        return total_loss


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class QualityFocalLoss(nn.Module):
    """Quality Focal Loss for object detection"""
    
    def __init__(self, beta: float = 2.0):
        super().__init__()
        self.beta = beta
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        # Quality Focal Loss implementation
        weight = torch.abs(score - pred) ** self.beta
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none') * weight
        return loss.mean()


class AdaptiveLossWeighting(nn.Module):
    """自适应损失权重调整"""
    
    def __init__(self, initial_weights: dict = None):
        super().__init__()
        if initial_weights is None:
            initial_weights = {'box': 7.5, 'cls': 0.5, 'dfl': 1.5}
        
        # 可学习的权重参数
        self.box_weight = nn.Parameter(torch.tensor(initial_weights['box']))
        self.cls_weight = nn.Parameter(torch.tensor(initial_weights['cls']))
        self.dfl_weight = nn.Parameter(torch.tensor(initial_weights['dfl']))
    
    def forward(self, box_loss: torch.Tensor, cls_loss: torch.Tensor, dfl_loss: torch.Tensor) -> torch.Tensor:
        # 应用自适应权重
        total_loss = (self.box_weight * box_loss + 
                     self.cls_weight * cls_loss + 
                     self.dfl_weight * dfl_loss)
        
        return total_loss, {
            'box_weight': self.box_weight.item(),
            'cls_weight': self.cls_weight.item(), 
            'dfl_weight': self.dfl_weight.item()
        }


class KnowledgeDistillationLoss(nn.Module):
    """知识蒸馏损失优化"""
    
    def __init__(self, temperature: float = 4.0, alpha: float = 0.4):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, 
                ground_truth: torch.Tensor) -> torch.Tensor:
        """
        计算知识蒸馏损失
        
        Args:
            student_logits: 学生模型输出
            teacher_logits: 教师模型输出  
            ground_truth: 真实标签
        """
        # 软标签损失（知识蒸馏）
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        
        # 硬标签损失（原始任务）
        hard_loss = F.cross_entropy(student_logits, ground_truth)
        
        # 组合损失
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss, soft_loss, hard_loss


# 使用示例
def create_improved_loss_config():
    """创建改进的损失函数配置"""
    return {
        'bbox_loss': ImprovedRotatedBboxLoss(iou_type="CIoU", angle_weight=0.05),
        'cls_loss': FocalLoss(alpha=0.25, gamma=1.5),
        'quality_loss': QualityFocalLoss(beta=2.0),
        'adaptive_weights': AdaptiveLossWeighting(),
        'distill_loss': KnowledgeDistillationLoss(temperature=4.0, alpha=0.4)
    }


if __name__ == "__main__":
    print(" 改进的损失函数模块已加载")
    print(" 可用的损失函数改进:")
    print("  - ImprovedRotatedBboxLoss: CIoU + 角度损失")
    print("  - FocalLoss: 解决类别不平衡")
    print("  - QualityFocalLoss: 质量感知分类")
    print("  - AdaptiveLossWeighting: 自适应权重调整")
    print("  - KnowledgeDistillationLoss: 优化知识蒸馏")