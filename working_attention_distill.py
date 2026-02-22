"""
工作版双注意力蒸馏实现
直接修改trainer的_setup_train方法，确保我们的实现被使用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from pathlib import Path
import time

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("双注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer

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


class WorkingAttentionDistillationLoss(YOLOv8DistillationLoss):
    """工作版双注意力蒸馏损失"""
    def __init__(self, model_s, model_t, distiller="mgd", device=None):
        """初始化"""
        # 调用父类初始化
        super(WorkingAttentionDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # 双注意力层
        self.da_layers = {}
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_da_loss = 0
        
        # 创建日志文件
        self.log_file = None
        
        # 打印信息
        # 静默启用双注意力蒸馏
        
        # 静默初始化，只在必要时记录日志
        logger.debug("工作版双注意力蒸馏损失已初始化")
        logger.debug(f"蒸馏类型: {distiller}")
        logger.debug(f"学生模型: {type(model_s).__name__}")
        logger.debug(f"教师模型: {type(model_t).__name__}")
    
    def get_loss(self):
        """计算蒸馏损失"""
        # 更新调用计数
        self.call_count += 1
        
        # 检查特征
        if not hasattr(self, 'student_feats') or not hasattr(self, 'teacher_feats'):
            if self.call_count % 100 == 0:
                logger.warning("特征属性不存在")
            return super().get_loss()
        
        if not self.student_feats or not self.teacher_feats:
            if self.call_count % 100 == 0:
                logger.warning("特征列表为空")
            return super().get_loss()
        
        try:
            # **关键修复**: 在调用super().get_loss()之前就备份特征
            # 因为super().get_loss()会清空self.student_feats和self.teacher_feats
            s_feats = [f.clone() for f in self.student_feats]
            t_feats = [f.clone() for f in self.teacher_feats]
            
            # 获取基础蒸馏损失（这会清空原始特征列表）
            base_loss = super().get_loss()
            
            # 计算双注意力蒸馏损失（使用备份的特征）
            da_loss = self._compute_da_loss(s_feats, t_feats)
            
            # 更新统计信息
            self.total_base_loss += base_loss.item()
            self.total_da_loss += da_loss.item()
            
            # 每200次打印一次汇总信息
            if self.call_count % 200 == 0:
                avg_base = self.total_base_loss / self.call_count
                avg_da = self.total_da_loss / self.call_count
                avg_total = avg_base + avg_da
                
                stats_msg = f"双注意力蒸馏汇总 第 {self.call_count} 次调用:"
                stats_msg += f" 平均基础损失={avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)"
                stats_msg += f" 平均双注意力损失={avg_da:.6f} ({(avg_da/avg_total*100):.2f}%)"
                
                # 定期汇总统计（仅记录在日志文件中）
                logger.debug(stats_msg)
                
                # 写入日志文件
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding='utf-8') as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                    except Exception as e:
                        logger.error(f"写入日志文件失败: {str(e)}")
            
            # 返回组合损失
            return base_loss + da_loss
        
        except Exception as e:
            logger.error(f"计算双注意力蒸馏损失时出错: {str(e)}")
            return super().get_loss()
    
    def _compute_da_loss(self, s_feats, t_feats):
        """计算双注意力蒸馏损失"""
        # 初始化损失
        loss = 0.0
        valid_layers = 0
        
        # 遍历所有特征层
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    continue
                
                # 获取特征维度
                B, C, H, W = s.shape
                
                # 创建双注意力层（如果不存在）
                if i not in self.da_layers:
                    c_m = max(C // 8, 8)
                    c_n = max(C // 16, 4)
                    self.da_layers[i] = DoubleAttentionLayer(C, c_m, c_n).to(s.device)
                
                valid_layers += 1
                
                # 应用双注意力增强
                s_enhanced = self.da_layers[i](s)
                t_enhanced = t
                
                # 特征归一化
                s_norm = feature_norm(s_enhanced)
                t_norm = feature_norm(t_enhanced)
                
                # 计算MSE损失
                layer_loss = F.mse_loss(s_norm, t_norm, reduction='mean')
                loss += layer_loss
                
            except Exception as e:
                logger.error(f"处理层 {i} 时出错: {str(e)}")
                continue
        
        # 如果没有有效层
        if valid_layers == 0:
            logger.warning("没有有效的特征层")
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        
        # 返回加权损失
        return loss * 0.03  # 应用权重


def setup_working_attention():
    """设置工作版双注意力蒸馏"""
    # 修改YOLOv8蒸馏层映射关系
    import ultralytics.engine.distillation as dist_module
    
    # 使用更少的层，避免层不匹配问题
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    # 定义新的_setup_train方法
    def working_setup_train(self, world_size=1):
        """工作版训练设置"""
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，强制替换为我们的实现
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 静默设置，仅在必要时记录日志
                
                # 强制替换为我们的实现
                self.kd_loss = WorkingAttentionDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "working_attention_distill.log"
                    self.kd_loss.log_file = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w") as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 工作版双注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write("="*50 + "\n")
                    
                    # 日志文件已创建
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = working_setup_train
    
    print(" 双注意力蒸馏机制已设置完成")


if __name__ == "__main__":
    setup_working_attention()