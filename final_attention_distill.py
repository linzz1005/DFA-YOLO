"""
最终版双注意力蒸馏实现
直接修改YOLOv11的训练循环，确保双注意力机制能够正确应用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import logging
from pathlib import Path
import copy

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("双注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import feature_norm
from ultralytics.engine.trainer import BaseTrainer

# 全局变量
_ATTENTION_ENABLED = False
_ATTENTION_LOGS = []

class DoubleAttentionLayer(nn.Module):
    """双注意力网络层"""
    def __init__(self, in_channels, c_m, c_n, reconstruct=True):
        super(DoubleAttentionLayer, self).__init__()
        # 确保通道数合理
        self.c_m = min(max(c_m, 4), in_channels)
        self.c_n = min(max(c_n, 2), in_channels)
        self.in_channels = in_channels
        self.reconstruct = reconstruct
        
        # 初始化卷积层
        self.convA = nn.Conv2d(in_channels, self.c_m, kernel_size=1)
        self.convB = nn.Conv2d(in_channels, self.c_n, kernel_size=1)
        self.convV = nn.Conv2d(in_channels, self.c_n, kernel_size=1)
        
        # 重建层
        if self.reconstruct:
            self.conv_reconstruct = nn.Conv2d(self.c_m, in_channels, kernel_size=1)
    
    def forward(self, x):
        batch_size, c, h, w = x.size()
        
        # 生成三个特征分支
        A = self.convA(x)  # [B, c_m, h, w]
        B = self.convB(x)  # [B, c_n, h, w]
        V = self.convV(x)  # [B, c_n, h, w]
        
        # 重塑特征
        tmpA = A.view(batch_size, self.c_m, h * w)  # [B, c_m, h*w]
        attention_maps = B.view(batch_size, self.c_n, h * w)  # [B, c_n, h*w]
        attention_vectors = V.view(batch_size, self.c_n, h * w)  # [B, c_n, h*w]
        
        # 第一步: 空间注意力
        attention_maps = F.softmax(attention_maps, dim=-1)  # 在空间维度上的softmax
        
        # 第二步: 特征聚合
        global_descriptors = torch.bmm(tmpA, attention_maps.permute(0, 2, 1))  # [B, c_m, c_n]
        
        # 第三步: 特征分布
        attention_vectors = F.softmax(attention_vectors, dim=1)  # 在通道维度上的softmax
        tmpZ = global_descriptors.matmul(attention_vectors)  # [B, c_m, h*w]
        tmpZ = tmpZ.view(batch_size, self.c_m, h, w)  # [B, c_m, h, w]
        
        # 如果需要重建回原始通道数
        if self.reconstruct:
            tmpZ = self.conv_reconstruct(tmpZ)  # [B, C, h, w]
        
        return tmpZ


def apply_double_attention(student_feats, teacher_feats, device=None):
    """应用双注意力机制
    
    Args:
        student_feats: 学生模型特征列表
        teacher_feats: 教师模型特征列表
        device: 计算设备
        
    Returns:
        双注意力损失
    """
    global _ATTENTION_LOGS
    
    # 检查特征
    if not student_feats or not teacher_feats:
        _ATTENTION_LOGS.append("特征为空")
        return torch.tensor(0.0, requires_grad=True, device=device)
    
    if len(student_feats) != len(teacher_feats):
        _ATTENTION_LOGS.append(f"特征数量不匹配: 学生={len(student_feats)}, 教师={len(teacher_feats)}")
        return torch.tensor(0.0, requires_grad=True, device=device)
    
    # 总损失
    total_loss = 0.0
    valid_layers = 0
    
    # 静态变量，存储双注意力层
    if not hasattr(apply_double_attention, "da_layers"):
        apply_double_attention.da_layers = {}
        apply_double_attention.layer_stats = {}
        apply_double_attention.call_count = 0
    
    # 更新调用计数
    apply_double_attention.call_count += 1
    
    # 处理每一层
    for i, (s, t) in enumerate(zip(student_feats, teacher_feats)):
        try:
            # 跳过形状不匹配的层
            if s.shape != t.shape:
                continue
            
            # 获取特征维度
            B, C, H, W = s.shape
            
            # 创建双注意力层（如果不存在）
            if i not in apply_double_attention.da_layers:
                c_m = max(C // 8, 8)
                c_n = max(C // 16, 4)
                apply_double_attention.da_layers[i] = DoubleAttentionLayer(C, c_m, c_n).to(s.device)
                
                # 初始化该层的统计信息
                apply_double_attention.layer_stats[i] = {
                    "shape": (B, C, H, W),
                    "calls": 0,
                    "avg_loss": 0.0
                }
                
                _ATTENTION_LOGS.append(f"为层 {i} 创建双注意力层: 输入通道={C}, c_m={c_m}, c_n={c_n}")
            
            # 更新调用次数
            apply_double_attention.layer_stats[i]["calls"] += 1
            valid_layers += 1
            
            # 应用双注意力增强
            s_enhanced = apply_double_attention.da_layers[i](s)
            t_enhanced = t.detach()
            
            # 特征归一化
            s_norm = feature_norm(s_enhanced)
            t_norm = feature_norm(t_enhanced)
            
            # 计算MSE损失
            layer_loss = F.mse_loss(s_norm, t_norm, reduction='mean')
            total_loss += layer_loss
            
            # 更新该层的平均损失
            apply_double_attention.layer_stats[i]["avg_loss"] = (
                (apply_double_attention.layer_stats[i]["avg_loss"] * 
                 (apply_double_attention.layer_stats[i]["calls"] - 1) + layer_loss.item())
                / apply_double_attention.layer_stats[i]["calls"]
            )
            
        except Exception as e:
            _ATTENTION_LOGS.append(f"处理层 {i} 时出错: {str(e)}")
            continue
    
    # 如果没有有效层
    if valid_layers == 0:
        _ATTENTION_LOGS.append("没有有效的特征层")
        return torch.tensor(0.0, requires_grad=True, device=device)
    
    # 每100次调用打印一次统计信息
    if apply_double_attention.call_count % 100 == 0:
        stats_msg = f"双注意力蒸馏 第 {apply_double_attention.call_count} 次调用统计:"
        stats_msg += f" 处理特征层数量: {len(apply_double_attention.da_layers)}"
        stats_msg += f" 当前总损失: {total_loss.item():.6f}"
        
        _ATTENTION_LOGS.append(stats_msg)
        logger.info(stats_msg)
    
    # 返回加权损失
    return total_loss * 0.03  # 应用权重


def setup_final_attention():
    """设置最终版双注意力蒸馏"""
    global _ATTENTION_ENABLED
    
    # 修改YOLOv8DistillationLoss的蒸馏层映射关系
    import ultralytics.engine.distillation as dist_module
    
    # 使用更少的层，避免层不匹配问题
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_get_loss = dist_module.YOLOv8DistillationLoss.get_loss
    
    # 定义新的get_loss方法
    def enhanced_get_loss(self):
        """增强版get_loss方法，添加双注意力蒸馏"""
        # 调用原始方法
        base_loss = original_get_loss(self)
        
        # 如果启用了双注意力蒸馏，添加双注意力损失
        if _ATTENTION_ENABLED and hasattr(self, 'student_feats') and hasattr(self, 'teacher_feats'):
            try:
                # 应用双注意力机制
                da_loss = apply_double_attention(
                    self.student_feats.copy(), 
                    self.teacher_feats.copy(),
                    device=self.student_feats[0].device if self.student_feats else None
                )
                
                # 返回组合损失
                return base_loss + da_loss
            except Exception as e:
                logger.error(f"应用双注意力机制时出错: {str(e)}")
        
        return base_loss
    
    # 替换方法
    dist_module.YOLOv8DistillationLoss.get_loss = enhanced_get_loss
    
    # 备份原始方法
    original_train = BaseTrainer.train
    
    # 定义新的train方法
    def enhanced_train(self):
        """增强版train方法，添加双注意力蒸馏日志"""
        global _ATTENTION_ENABLED, _ATTENTION_LOGS
        
        # 启用双注意力蒸馏
        _ATTENTION_ENABLED = True
        _ATTENTION_LOGS = []
        
        # 创建日志文件
        if hasattr(self, 'save_dir'):
            log_file = Path(self.save_dir) / "final_attention_distill.log"
            
            # 写入初始日志
            with open(log_file, "w") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 最终版双注意力蒸馏日志\n")
                f.write(f"学生模型: {type(self.model).__name__}\n")
                if hasattr(self, 'distillation'):
                    f.write(f"教师模型: {type(self.distillation).__name__}\n")
                if hasattr(self, 'loss_type'):
                    f.write(f"蒸馏类型: {self.loss_type}\n")
                f.write("="*50 + "\n")
            
            logger.info(f"双注意力蒸馏日志文件: {log_file}")
        
        # 打印明显的开始标记
        print("\n" + "="*50)
        print(" 最终版双注意力蒸馏机制已启用")
        print(" 将在训练过程中直接应用双注意力增强")
        print(" 详细日志将保存在训练输出目录中")
        print("="*50)
        
        # 调用原始方法
        result = original_train(self)
        
        # 训练结束后，保存日志
        if hasattr(self, 'save_dir'):
            log_file = Path(self.save_dir) / "final_attention_distill.log"
            
            # 写入日志
            with open(log_file, "a") as f:
                f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 训练完成\n")
                f.write(f"双注意力蒸馏日志:\n")
                for log in _ATTENTION_LOGS:
                    f.write(f"- {log}\n")
                
                # 写入统计信息
                if hasattr(apply_double_attention, "layer_stats"):
                    f.write("\n双注意力层统计:\n")
                    for i, stats in apply_double_attention.layer_stats.items():
                        f.write(f"层 {i}: 形状={stats['shape']}, 调用={stats['calls']}, 平均损失={stats['avg_loss']:.6f}\n")
        
        # 禁用双注意力蒸馏
        _ATTENTION_ENABLED = False
        
        return result
    
    # 替换方法
    BaseTrainer.train = enhanced_train
    
    logger.info("最终版双注意力蒸馏设置完成")
    print("\n" + "="*50)
    print(" 最终版双注意力蒸馏机制设置完成")
    print(" 将在训练过程中直接应用双注意力增强")
    print(" 详细日志将保存在训练输出目录中")
    print("="*50)


if __name__ == "__main__":
    setup_final_attention()
    print("最终版双注意力蒸馏模块已准备就绪，可以开始训练")

