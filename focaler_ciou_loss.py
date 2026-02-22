#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Focaler-DIoU损失函数实现
针对知识蒸馏优化的DIoU损失，集成焦点机制增强困难样本学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.ops import xywh2xyxy


class FocalerCIoULoss(nn.Module):
    """Focaler-CIoU损失函数 - 集成焦点机制的CIoU损失"""
    
    def __init__(
        self, 
        reg_max: int = 16, 
        upper_threshold: float = 0.95, 
        lower_threshold: float = 0.00,
        adaptive_thresholds: bool = True,
        temperature: float = 1.0
    ):
        """
        初始化Focaler-CIoU损失函数
        
        Args:
            reg_max: DFL回归最大值
            upper_threshold: 上阈值，IoU > u时视为完美匹配
            lower_threshold: 下阈值，IoU < d时视为完全不匹配  
            adaptive_thresholds: 是否启用自适应阈值调整
            temperature: 温度参数，用于知识蒸馏场景
        """
        super().__init__()
        self.reg_max = reg_max
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.adaptive_thresholds = adaptive_thresholds
        self.temperature = temperature
        
        # DFL损失函数
        if reg_max > 1:
            from ultralytics.utils.loss import DFLoss
            self.dfl_loss = DFLoss(reg_max)
        else:
            self.dfl_loss = None
            
        # 自适应阈值参数（可学习）
        if adaptive_thresholds:
            self.upper_param = nn.Parameter(torch.tensor(upper_threshold))
            self.lower_param = nn.Parameter(torch.tensor(lower_threshold))
        
        # 统计信息
        self.register_buffer('total_samples', torch.tensor(0))
        self.register_buffer('perfect_matches', torch.tensor(0))
        self.register_buffer('poor_matches', torch.tensor(0))
    
    def compute_focaler_ciou(
        self, 
        pred_bboxes: torch.Tensor, 
        target_bboxes: torch.Tensor, 
        fg_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        计算Focaler-CIoU
        
        Args:
            pred_bboxes: 预测边界框
            target_bboxes: 目标边界框
            fg_mask: 前景掩码
            
        Returns:
            focaler_iou: 经过焦点变换的CIoU值
        """
        # 计算CIoU
        iou = bbox_iou(
            pred_bboxes[fg_mask], 
            target_bboxes[fg_mask], 
            xywh=False, 
            CIoU=True
        )
        
        # 获取阈值
        if self.adaptive_thresholds:
            u = torch.sigmoid(self.upper_param) * 0.3 + 0.7  # 0.7-1.0
            d = torch.sigmoid(self.lower_param) * 0.3         # 0.0-0.3
        else:
            u = self.upper_threshold
            d = self.lower_threshold
        
        # 应用Focaler变换
        focaler_iou = self._apply_focaler_transform(iou, u, d)
        
        # 更新统计信息
        with torch.no_grad():
            self.total_samples += iou.numel()
            self.perfect_matches += (iou > u).sum()
            self.poor_matches += (iou < d).sum()
        
        return focaler_iou
    
    def _apply_focaler_transform(
        self, 
        iou: torch.Tensor, 
        u: float, 
        d: float
    ) -> torch.Tensor:
        """
        应用Focaler变换
        
        Args:
            iou: 原始IoU值
            u: 上阈值
            d: 下阈值
            
        Returns:
            transformed_iou: 变换后的IoU值
        """
        # 创建掩码
        perfect_mask = iou > u
        poor_mask = iou < d
        normal_mask = ~(perfect_mask | poor_mask)
        
        # 初始化结果张量
        result = torch.zeros_like(iou)
        
        # 应用变换
        result[perfect_mask] = 1.0
        result[poor_mask] = 0.0
        
        # 中间区域线性变换
        if normal_mask.any():
            normal_iou = iou[normal_mask]
            result[normal_mask] = ((normal_iou - d) / (u - d)).clamp(0, 1)
        
        return result
    
    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播计算损失
        
        Args:
            pred_dist: 预测分布
            pred_bboxes: 预测边界框
            anchor_points: 锚点
            target_bboxes: 目标边界框
            target_scores: 目标分数
            target_scores_sum: 目标分数总和
            fg_mask: 前景掩码
            
        Returns:
            loss_iou: Focaler-DIoU损失
            loss_dfl: DFL损失
        """
        # 计算权重
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        
        # 计算Focaler-CIoU
        focaler_iou = self.compute_focaler_ciou(pred_bboxes, target_bboxes, fg_mask)
        
        # 计算IoU损失
        loss_iou = ((1.0 - focaler_iou) * weight).sum() / target_scores_sum
        
        # 计算DFL损失
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), 
                target_ltrb[fg_mask]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl
    
    def get_statistics(self) -> dict:
        """获取损失函数统计信息"""
        total = max(self.total_samples.item(), 1)
        return {
            'total_samples': total,
            'perfect_match_ratio': self.perfect_matches.item() / total,
            'poor_match_ratio': self.poor_matches.item() / total,
            'normal_match_ratio': 1.0 - (self.perfect_matches.item() + self.poor_matches.item()) / total,
            'upper_threshold': self.upper_param.item() if self.adaptive_thresholds else self.upper_threshold,
            'lower_threshold': self.lower_param.item() if self.adaptive_thresholds else self.lower_threshold
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self.total_samples.zero_()
        self.perfect_matches.zero_()
        self.poor_matches.zero_()


class FocalerCIoURotatedBboxLoss(FocalerCIoULoss):
    """旋转边界框的Focaler-CIoU损失函数"""
    
    def __init__(self, **kwargs):
        """初始化旋转边界框Focaler-CIoU损失"""
        super().__init__(**kwargs)
    
    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        旋转边界框前向传播
        
        处理5维边界框 (x, y, w, h, angle)
        """
        # 提取前4维用于IoU计算
        pred_bboxes_4d = pred_bboxes[..., :4]
        target_bboxes_4d = target_bboxes[..., :4]
        
        # 计算权重
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        
        # 使用4维边界框计算Focaler-CIoU
        focaler_iou = self.compute_focaler_ciou(pred_bboxes_4d, target_bboxes_4d, fg_mask)
        
        # 计算IoU损失
        loss_iou = ((1.0 - focaler_iou) * weight).sum() / target_scores_sum
        
        # 计算DFL损失（仅针对前4维）
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes_4d), self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), 
                target_ltrb[fg_mask]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class KnowledgeDistillationFocalerCIoU(nn.Module):
    """知识蒸馏专用的Focaler-CIoU损失"""
    
    def __init__(
        self, 
        temperature: float = 4.0,
        alpha: float = 0.7,
        **focaler_kwargs
    ):
        """
        初始化知识蒸馏Focaler-CIoU损失
        
        Args:
            temperature: 蒸馏温度
            alpha: 软硬标签平衡参数
            **focaler_kwargs: Focaler-CIoU参数
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.focaler_loss = FocalerCIoULoss(temperature=temperature, **focaler_kwargs)
        
    def forward(
        self,
        student_pred_bboxes: torch.Tensor,
        teacher_pred_bboxes: torch.Tensor,
        target_bboxes: torch.Tensor,
        fg_mask: torch.Tensor,
        target_scores_sum: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算知识蒸馏Focaler-CIoU损失
        
        Returns:
            total_loss: 总损失
            hard_loss: 硬标签损失（学生-真实标签）
            soft_loss: 软标签损失（学生-教师）
        """
        # 计算硬标签损失（学生模型 vs 真实标签）
        student_iou = self.focaler_loss.compute_focaler_ciou(
            student_pred_bboxes, target_bboxes, fg_mask
        )
        hard_loss = (1.0 - student_iou).mean()
        
        # 计算软标签损失（学生模型 vs 教师模型）
        with torch.no_grad():
            teacher_iou = bbox_iou(
                teacher_pred_bboxes[fg_mask],
                target_bboxes[fg_mask],
                xywh=False,
                CIoU=True
            )
            # 教师软标签
            teacher_soft = F.softmax(teacher_iou / self.temperature, dim=0)
        
        # 学生预测的软标签
        student_soft = F.log_softmax(student_iou / self.temperature, dim=0)
        
        # KL散度损失
        soft_loss = F.kl_div(student_soft, teacher_soft, reduction='mean') * (self.temperature ** 2)
        
        # 组合损失
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss, hard_loss, soft_loss


def create_focaler_ciou_loss(config: dict):
    """
    根据配置创建Focaler-CIoU损失函数
    
    Args:
        config: 损失函数配置字典
        
    Returns:
        loss_fn: 损失函数实例
    """
    loss_config = config.get('focaler_ciou', {})
    
    # 提取参数
    reg_max = config.get('reg_max', 16)
    upper_threshold = loss_config.get('upper_threshold', 0.95)
    lower_threshold = loss_config.get('lower_threshold', 0.00)
    adaptive_thresholds = loss_config.get('adaptive_thresholds', True)
    temperature = loss_config.get('temperature', 1.0)
    
    # 判断是否为旋转边界框
    is_rotated = config.get('task', 'detect') == 'obb'
    
    # 判断是否为知识蒸馏模式
    is_distillation = config.get('distillation', {}).get('enabled', False)
    
    if is_distillation:
        # 知识蒸馏模式
        distill_config = config.get('distillation', {})
        return KnowledgeDistillationFocalerCIoU(
            temperature=distill_config.get('temperature', 4.0),
            alpha=distill_config.get('alpha', 0.7),
            reg_max=reg_max,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            adaptive_thresholds=adaptive_thresholds
        )
    elif is_rotated:
        # 旋转边界框模式
        return FocalerCIoURotatedBboxLoss(
            reg_max=reg_max,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            adaptive_thresholds=adaptive_thresholds,
            temperature=temperature
        )
    else:
        # 标准模式
        return FocalerCIoULoss(
            reg_max=reg_max,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            adaptive_thresholds=adaptive_thresholds,
            temperature=temperature
        )


# 使用示例和测试函数
if __name__ == "__main__":
    def test_focaler_ciou():
        """测试Focaler-CIoU损失函数"""
        import torch
        
        # 创建测试数据
        batch_size, num_boxes = 4, 100
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模拟预测和目标数据
        pred_bboxes = torch.randn(batch_size, num_boxes, 4).to(device)
        target_bboxes = torch.randn(batch_size, num_boxes, 4).to(device)
        fg_mask = torch.randint(0, 2, (batch_size, num_boxes)).bool().to(device)
        target_scores = torch.rand(batch_size, num_boxes, 1).to(device)
        target_scores_sum = target_scores.sum()
        
        # 测试标准Focaler-CIoU
        loss_fn = FocalerCIoULoss()
        loss_fn.to(device)
        
        # 模拟前向传播
        pred_dist = torch.randn(batch_size, num_boxes, 16).to(device)
        anchor_points = torch.randn(num_boxes, 2).to(device)
        
        loss_iou, loss_dfl = loss_fn(
            pred_dist, pred_bboxes, anchor_points,
            target_bboxes, target_scores, target_scores_sum, fg_mask
        )
        
        print(f"Focaler-CIoU损失: {loss_iou.item():.4f}")
        print(f"DFL损失: {loss_dfl.item():.4f}")
        print(f"统计信息: {loss_fn.get_statistics()}")
        
        # 测试知识蒸馏版本
        kd_loss_fn = KnowledgeDistillationFocalerCIoU()
        kd_loss_fn.to(device)
        
        teacher_pred_bboxes = torch.randn(batch_size, num_boxes, 4).to(device)
        total_loss, hard_loss, soft_loss = kd_loss_fn(
            pred_bboxes, teacher_pred_bboxes, target_bboxes, fg_mask, target_scores_sum
        )
        
        print(f"\n知识蒸馏 - 总损失: {total_loss.item():.4f}")
        print(f"硬标签损失: {hard_loss.item():.4f}")
        print(f"软标签损失: {soft_loss.item():.4f}")
    
    test_focaler_ciou()
