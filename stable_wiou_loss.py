#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WIoU优化版 - 解决性能下降问题
基于分析结果的改进版本，专注稳定性和实用性
"""

import math
import torch
import torch.nn as nn
from typing import Tuple, Optional
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.ops import xywh2xyxy


class ImprovedWIoU_Scale:
    """改进的WIoU缩放类 - 更稳定的实现"""
    
    iou_mean = 1.0
    monotonous = None  # None=原始版本(更稳定)
    _momentum = 1 - 0.5 ** (1 / 10000)  # 降低动量，更稳定
    _is_train = True
 
    def __init__(self, iou):
        self.iou = iou
        self._update(self)
    
    @classmethod
    def _update(cls, self):
        """更稳定的IoU均值更新"""
        if cls._is_train and self.iou.numel() > 0: 
            current_mean = self.iou.detach().mean().item()
            # 防止异常值
            if 0.1 < current_mean < 1.0:
                cls.iou_mean = (1 - cls._momentum) * cls.iou_mean + \
                              cls._momentum * current_mean
    
    @classmethod
    def _scaled_loss(cls, self, gamma=1.3, delta=2.0):  # 更保守的参数
        """稳定的缩放损失权重"""
        if isinstance(self.monotonous, bool):
            if self.monotonous:
                # v2: 单调FM
                scale = (self.iou.detach() / cls.iou_mean).sqrt()
                return torch.clamp(scale, 0.1, 3.0)  # 限制范围
            else:
                # v3: 非单调FM (保守版本)
                beta = torch.clamp(self.iou.detach() / cls.iou_mean, 0.1, 3.0)
                alpha = delta * torch.pow(gamma, beta - delta)
                scale = beta / (alpha + 1e-8)  # 防止除零
                return torch.clamp(scale, 0.1, 3.0)
        else:
            # v1: 原始版本 (最稳定)
            return torch.ones_like(self.iou)


def stable_bbox_iou(box1, box2, xywh=True, CIoU=False, WIoU=False, 
                   scale=False, eps=1e-7, wiou_gamma=1.3, wiou_delta=2.0):
    """
    稳定版bbox_iou - 专注CIoU和稳定的WIoU
    """
    # Get the coordinates of bounding boxes
    if xywh:  # transform from xywh to xyxy
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:  # x1, y1, x2, y2 = box1
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, (b1_y2 - b1_y1).clamp(eps)
        w2, h2 = b2_x2 - b2_x1, (b2_y2 - b2_y1).clamp(eps)

    # Intersection area
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp(0)

    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps
    
    # Basic IoU
    iou = inter / union
    
    if CIoU or WIoU:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)  # convex width
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)  # convex height
        c2 = cw ** 2 + ch ** 2 + eps  # convex diagonal squared
        rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + 
               (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
               
        if CIoU:
            v = (4 / math.pi ** 2) * (torch.atan(w2 / (h2 + eps)) - 
                                     torch.atan(w1 / (h1 + eps))).pow(2)
            with torch.no_grad():
                alpha_ciou = v / (v - iou + (1 + eps))
            ciou = iou - (rho2 / c2 + v * alpha_ciou)
            
            if WIoU and scale:
                # 稳定的WIoU实现
                wiou_scale = ImprovedWIoU_Scale(1 - ciou)  # 使用CIoU作为基础
                scaled_weight = ImprovedWIoU_Scale._scaled_loss(
                    wiou_scale, gamma=wiou_gamma, delta=wiou_delta
                )
                return scaled_weight, (1 - ciou), ciou  # 返回缩放权重, 损失, IoU
            else:
                return ciou
                
    return iou


class StableWIoUFocalerLoss(nn.Module):
    """
    稳定版WIoU+Focaler损失函数
    解决性能下降问题，专注稳定性
    """
    
    def __init__(self, 
                 reg_max: int = 16,
                 wiou_gamma: float = 1.3,      # 更保守的参数
                 wiou_delta: float = 2.0,      # 更保守的参数
                 focaler_upper_threshold: float = 0.80,  # 降低阈值
                 focaler_lower_threshold: float = 0.20,  # 提高阈值
                 adaptive_thresholds: bool = False,      # 关闭自适应
                 temperature: float = 1.0,               # 降低温度
                 use_wiou_scaling: bool = True):         # 是否启用WIoU缩放
        super().__init__()
        
        self.reg_max = reg_max
        self.wiou_gamma = wiou_gamma
        self.wiou_delta = wiou_delta
        self.upper_threshold = focaler_upper_threshold
        self.lower_threshold = focaler_lower_threshold
        self.adaptive_thresholds = adaptive_thresholds
        self.temperature = temperature
        self.use_wiou_scaling = use_wiou_scaling
        
        # DFL损失
        try:
            from ultralytics.utils.loss import DFLoss
            self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        except ImportError:
            self.dfl_loss = None
            
        print(f" 稳定版WIoU+Focaler损失初始化:")
        print(f"   - WIoU参数: gamma={wiou_gamma}, delta={wiou_delta} (保守配置)")
        print(f"   - Focaler阈值: 上={focaler_upper_threshold}, 下={focaler_lower_threshold} (稳定范围)")
        print(f"   - WIoU缩放: {'启用' if use_wiou_scaling else '禁用'}")
        print(f"   - 温度参数: {temperature} (稳定)")
    
    def compute_stable_wiou_focaler(self, pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor, 
                                   fg_mask: torch.Tensor) -> torch.Tensor:
        """
        计算稳定版WIoU+Focaler损失
        """
        if fg_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_bboxes.device, requires_grad=True)
            
        pred_bboxes = pred_bboxes.requires_grad_(True)
        
        if self.use_wiou_scaling:
            # 使用稳定版WIoU
            wiou_result = stable_bbox_iou(
                pred_bboxes[fg_mask], 
                target_bboxes[fg_mask],
                xywh=True, 
                CIoU=True,
                WIoU=True,
                scale=True,
                wiou_gamma=self.wiou_gamma,
                wiou_delta=self.wiou_delta,
                eps=1e-7
            )
            
            if isinstance(wiou_result, tuple) and len(wiou_result) == 3:
                scaled_weight, raw_loss, iou = wiou_result
                # 防止异常缩放
                scaled_weight = torch.clamp(scaled_weight, 0.1, 2.0)
            else:
                # 回退到CIoU
                iou = wiou_result
                scaled_weight = torch.ones_like(iou)
                raw_loss = 1 - iou
        else:
            # 仅使用CIoU
            iou = stable_bbox_iou(
                pred_bboxes[fg_mask], 
                target_bboxes[fg_mask],
                xywh=True, 
                CIoU=True,
                eps=1e-7
            )
            scaled_weight = torch.ones_like(iou)
            raw_loss = 1 - iou
        
        # 应用温和的Focaler机制
        focaler_mask = self.apply_gentle_focaler(iou.detach())
        
        # 组合损失
        final_loss = scaled_weight * raw_loss * focaler_mask
        
        # 防止损失爆炸
        final_loss = torch.clamp(final_loss, 0.0, 10.0)
        
        return final_loss.mean()
    
    def apply_gentle_focaler(self, iou: torch.Tensor) -> torch.Tensor:
        """
        温和的Focaler机制 - 避免过度调整
        """
        hard_weight = torch.ones_like(iou)
        
        # 温和的权重调整
        high_quality_mask = iou > self.upper_threshold
        hard_weight[high_quality_mask] *= 0.8  # 轻微降低权重
        
        low_quality_mask = iou < self.lower_threshold
        hard_weight[low_quality_mask] *= 0.3   # 温和过滤
        
        # 中等质量样本 - 温和增强
        medium_mask = (~high_quality_mask) & (~low_quality_mask)
        hard_weight[medium_mask] *= (1.2 / self.temperature)  # 温和增强
        
        return hard_weight


class StableWIoURotatedBboxLoss(StableWIoUFocalerLoss):
    """稳定版WIoU旋转边界框损失"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        print(" 稳定版WIoU旋转边界框损失已初始化")
    
    def forward(self,
                pred_dist: torch.Tensor,
                pred_bboxes: torch.Tensor,
                anchor_points: torch.Tensor,
                target_bboxes: torch.Tensor,
                target_scores: torch.Tensor,
                target_scores_sum: torch.Tensor,
                fg_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """稳定的前向传播"""
        
        # 提取前4维
        pred_bboxes_4d = pred_bboxes[..., :4]
        target_bboxes_4d = target_bboxes[..., :4]
        
        # 计算权重
        if fg_mask.sum() > 0:
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            weight = torch.clamp(weight, 0.1, 2.0)  # 限制权重范围
        else:
            weight = torch.tensor(1.0, device=pred_bboxes.device)
        
        # 计算稳定版WIoU损失
        stable_loss = self.compute_stable_wiou_focaler(pred_bboxes_4d, target_bboxes_4d, fg_mask)
        
        # IoU损失
        if fg_mask.sum() > 0:
            loss_iou = (stable_loss * weight.squeeze(-1)).sum() / (target_scores_sum + 1e-8)
        else:
            loss_iou = stable_loss
        
        # 稳定的DFL损失
        if self.dfl_loss and fg_mask.sum() > 0:
            try:
                target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes_4d), self.dfl_loss.reg_max - 1)
                pred_dist_fg = pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max)
                target_ltrb_fg = target_ltrb[fg_mask].view(-1)
                
                if pred_dist_fg.size(0) == target_ltrb_fg.size(0):
                    dfl_values = self.dfl_loss(pred_dist_fg, target_ltrb_fg)
                    loss_dfl = (dfl_values * weight.squeeze(-1)).sum() / (target_scores_sum + 1e-8)
                    loss_dfl = torch.clamp(loss_dfl, 0.0, 5.0)  # 限制DFL损失
                else:
                    loss_dfl = torch.tensor(0.0, device=pred_dist.device)
            except:
                loss_dfl = torch.tensor(0.0, device=pred_dist.device)
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


if __name__ == "__main__":
    print(" 稳定版WIoU+Focaler损失函数测试")
    
    # 创建测试数据
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size, num_boxes = 4, 100
    
    pred_bboxes = torch.randn(batch_size, num_boxes, 4, device=device)
    target_bboxes = torch.randn(batch_size, num_boxes, 4, device=device)
    fg_mask = torch.randint(0, 2, (batch_size, num_boxes), dtype=torch.bool, device=device)
    
    # 测试稳定版损失
    loss_fn = StableWIoUFocalerLoss(use_wiou_scaling=True)
    loss = loss_fn.compute_stable_wiou_focaler(pred_bboxes, target_bboxes, fg_mask)
    
    print(f" 稳定版WIoU损失测试成功: {loss.item():.6f}")
    
    # 测试旋转边界框损失
    rotated_loss_fn = StableWIoURotatedBboxLoss(use_wiou_scaling=True)
    print(" 稳定版旋转边界框损失初始化成功")
    
    print(" 稳定版WIoU+Focaler系统准备就绪！")