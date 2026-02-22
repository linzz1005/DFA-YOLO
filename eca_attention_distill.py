"""
ECA注意力蒸馏实现
使用ECANet-master里的注意力模块替换原有的注意力机制
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from pathlib import Path
import time

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ECA注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer


class ECALayer(nn.Module):
    """ECA注意力模块 - 来自ECANet
    
    Args:
        channel: 输入特征图的通道数
        k_size: 自适应核大小选择
        gamma: 通道维度计算参数
        b: 通道维度计算参数
    """
    def __init__(self, channel, k_size=3, gamma=2, b=1):
        super(ECALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 自动计算卷积核大小
        if k_size == "auto":
            t = int(abs((math.log(channel, 2) + b) / gamma))
            k = t if t % 2 else t + 1
        else:
            k = k_size
        
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
        # 存储参数以便调试
        self.k_size = k
        self.channel = channel

    def forward(self, x):
        # 全局平均池化获取全局空间信息
        y = self.avg_pool(x)

        # ECA模块的两个不同分支
        # 将 (B, C, 1, 1) 转换为 (B, 1, C) 进行1D卷积
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # 多尺度信息融合
        y = self.sigmoid(y)

        return x * y.expand_as(x)


class AdaptiveECALayer(nn.Module):
    """自适应ECA注意力层"""
    def __init__(self, channel, use_adaptive=True):
        super(AdaptiveECALayer, self).__init__()
        self.channel = channel
        self.use_adaptive = use_adaptive
        
        if use_adaptive:
            # 自适应核大小
            self.eca = ECALayer(channel, k_size="auto")
        else:
            # 根据通道数选择合适的核大小
            if channel <= 64:
                k_size = 3
            elif channel <= 256:
                k_size = 5
            else:
                k_size = 7
            self.eca = ECALayer(channel, k_size=k_size)

    def forward(self, x):
        return self.eca(x)


class EnhancedECALayer(nn.Module):
    """增强的ECA注意力层，增加空间注意力"""
    def __init__(self, channel, use_spatial=True):
        super(EnhancedECALayer, self).__init__()
        self.use_spatial = use_spatial
        
        # 通道注意力
        self.channel_attention = AdaptiveECALayer(channel)
        
        # 空间注意力（可选）
        if use_spatial:
            self.spatial_attention = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
                nn.Sigmoid()
            )
    
    def forward(self, x):
        # 通道注意力
        x = self.channel_attention(x)
        
        # 空间注意力
        if self.use_spatial:
            avg_out = torch.mean(x, dim=1, keepdim=True)
            max_out, _ = torch.max(x, dim=1, keepdim=True)
            spatial_attention = self.spatial_attention(torch.cat([avg_out, max_out], dim=1))
            x = x * spatial_attention
        
        return x


class MultiScaleECALayer(nn.Module):
    """多尺度ECA注意力层"""
    def __init__(self, channel, scales=[3, 5, 7]):
        super(MultiScaleECALayer, self).__init__()
        self.scales = scales
        self.channel = channel
        
        # 多个不同尺度的ECA层
        self.eca_layers = nn.ModuleList([
            ECALayer(channel, k_size=k) for k in scales
        ])
        
        # 融合权重
        self.fusion_weights = nn.Parameter(torch.ones(len(scales)) / len(scales))
        
    def forward(self, x):
        outputs = []
        for eca_layer in self.eca_layers:
            outputs.append(eca_layer(x))
        
        # 加权融合
        weighted_output = sum(w * out for w, out in zip(F.softmax(self.fusion_weights, dim=0), outputs))
        return weighted_output


class ECAAttentionDistillationLoss(YOLOv8DistillationLoss):
    """ECA注意力蒸馏损失"""
    def __init__(self, model_s, model_t, distiller="mgd", device=None, eca_config=None):
        """初始化ECA注意力蒸馏损失
        
        Args:
            model_s: 学生模型
            model_t: 教师模型
            distiller: 蒸馏类型
            device: 设备
            eca_config: ECA配置参数
        """
        super(ECAAttentionDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # ECA配置
        self.eca_config = eca_config or {
            'use_adaptive': True,
            'use_spatial': True,
            'use_multiscale': False,
            'loss_weight': 0.05,
            'scales': [3, 5, 7]
        }
        
        # ECA注意力层
        self.eca_layers = {}
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_eca_loss = 0
        
        # 创建日志文件
        self.log_file = None
        
        logger.debug("ECA注意力蒸馏损失已初始化")
        logger.debug(f"蒸馏类型: {distiller}")
        logger.debug(f"学生模型: {type(model_s).__name__}")
        logger.debug(f"教师模型: {type(model_t).__name__}")
        logger.debug(f"ECA配置: {self.eca_config}")
    
    def get_loss(self):
        """计算ECA注意力蒸馏损失"""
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
            # 备份特征（在super().get_loss()调用前）
            s_feats = [f.clone() for f in self.student_feats]
            t_feats = [f.clone() for f in self.teacher_feats]
            
            # 获取基础蒸馏损失
            base_loss = super().get_loss()
            
            # 计算ECA注意力蒸馏损失
            eca_loss = self._compute_eca_loss(s_feats, t_feats)
            
            # 更新统计信息
            self.total_base_loss += base_loss.item()
            self.total_eca_loss += eca_loss.item()
            
            # 每200次打印汇总信息
            if self.call_count % 200 == 0:
                avg_base = self.total_base_loss / self.call_count
                avg_eca = self.total_eca_loss / self.call_count
                avg_total = avg_base + avg_eca
                
                stats_msg = f"ECA注意力蒸馏汇总 第 {self.call_count} 次调用:"
                stats_msg += f" 平均基础损失={avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)"
                stats_msg += f" 平均ECA损失={avg_eca:.6f} ({(avg_eca/avg_total*100):.2f}%)"
                
                logger.debug(stats_msg)
                
                # 写入日志文件
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding='utf-8') as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                    except Exception as e:
                        logger.error(f"写入日志文件失败: {str(e)}")
            
            return base_loss + eca_loss
        
        except Exception as e:
            logger.error(f"计算ECA注意力蒸馏损失时出错: {str(e)}")
            return super().get_loss()
    
    def _compute_eca_loss(self, s_feats, t_feats):
        """计算ECA注意力蒸馏损失"""
        loss = 0.0
        valid_layers = 0
        
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    continue
                
                B, C, H, W = s.shape
                
                # 创建ECA注意力层
                if i not in self.eca_layers:
                    if self.eca_config['use_multiscale']:
                        # 多尺度ECA
                        self.eca_layers[i] = MultiScaleECALayer(
                            channel=C,
                            scales=self.eca_config['scales']
                        ).to(s.device)
                    else:
                        # 增强ECA或基础ECA
                        if self.eca_config['use_spatial']:
                            self.eca_layers[i] = EnhancedECALayer(
                                channel=C,
                                use_spatial=True
                            ).to(s.device)
                        else:
                            self.eca_layers[i] = AdaptiveECALayer(
                                channel=C,
                                use_adaptive=self.eca_config['use_adaptive']
                            ).to(s.device)
                
                valid_layers += 1
                
                # 应用ECA注意力增强
                s_enhanced = self.eca_layers[i](s)
                t_enhanced = t  # 教师特征保持原样
                
                # 特征归一化
                s_norm = feature_norm(s_enhanced)
                t_norm = feature_norm(t_enhanced)
                
                # 计算MSE损失
                layer_loss = F.mse_loss(s_norm, t_norm, reduction='mean')
                loss += layer_loss
                
            except Exception as e:
                logger.error(f"处理层 {i} 时出错: {str(e)}")
                continue
        
        if valid_layers == 0:
            logger.warning("没有有效的特征层")
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        
        # 返回加权损失
        return loss * self.eca_config['loss_weight']


def setup_eca_attention(eca_config=None):
    """设置ECA注意力蒸馏
    
    Args:
        eca_config: ECA配置参数
    """
    import ultralytics.engine.distillation as dist_module
    
    # 使用合适的蒸馏层
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    def eca_setup_train(self, world_size=1):
        """ECA注意力训练设置"""
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，替换为ECA注意力实现
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 替换为ECA注意力蒸馏实现
                self.kd_loss = ECAAttentionDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device,
                    eca_config=eca_config
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "eca_attention_distill.log"
                    self.kd_loss.log_file = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w", encoding='utf-8') as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ECA注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write(f"ECA配置: {eca_config}\n")
                        f.write("="*50 + "\n")
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = eca_setup_train
    
    print("✅ ECA注意力蒸馏机制已设置完成")
    if eca_config:
        print(f"   配置: {eca_config}")


if __name__ == "__main__":
    # 默认配置
    default_config = {
        'use_adaptive': True,
        'use_spatial': True,
        'use_multiscale': False,
        'loss_weight': 0.05,
        'scales': [3, 5, 7]
    }
    setup_eca_attention(default_config)

