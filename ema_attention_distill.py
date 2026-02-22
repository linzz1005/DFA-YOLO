"""
EMA注意力蒸馏实现
使用EMA-attention-module-main里的注意力模块替换原有的注意力机制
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
logger = logging.getLogger("EMA注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer


class EMA(nn.Module):
    """EMA注意力模块 - 来自EMA-attention-module-main
    
    高效多尺度注意力模块，通过跨空间学习实现高效的注意力机制
    
    Args:
        channels: 输入特征图的通道数
        c2: 输出通道数（未使用，保持兼容性）
        factor: 分组因子，控制分组数量，默认32
    """
    def __init__(self, channels, c2=None, factor=32):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

        # 存储参数以便调试
        self.channels = channels
        self.factor = factor

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # b*g,c//g,h,w
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


class AdaptiveEMA(nn.Module):
    """自适应EMA注意力层
    
    根据通道数自适应调整分组因子
    """
    def __init__(self, channels, use_adaptive=True, min_factor=8, max_factor=64):
        super(AdaptiveEMA, self).__init__()
        self.channels = channels
        self.use_adaptive = use_adaptive
        
        if use_adaptive:
            # 根据通道数自适应选择分组因子
            if channels <= 64:
                factor = min_factor
            elif channels <= 256:
                factor = 16
            elif channels <= 512:
                factor = 32
            else:
                factor = max_factor
        else:
            factor = 32  # 默认分组因子
        
        self.ema = EMA(channels, factor=factor)
        self.factor = factor

    def forward(self, x):
        return self.ema(x)


class EnhancedEMA(nn.Module):
    """增强的EMA注意力层
    
    结合空间注意力增强EMA的表达能力
    """
    def __init__(self, channels, use_spatial=True, factor=32):
        super(EnhancedEMA, self).__init__()
        self.use_spatial = use_spatial
        
        # EMA通道注意力
        self.channel_attention = EMA(channels, factor=factor)
        
        # 空间注意力（可选）
        if use_spatial:
            self.spatial_attention = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
                nn.Sigmoid()
            )
    
    def forward(self, x):
        # EMA通道注意力
        x = self.channel_attention(x)
        
        # 空间注意力
        if self.use_spatial:
            avg_out = torch.mean(x, dim=1, keepdim=True)
            max_out, _ = torch.max(x, dim=1, keepdim=True)
            spatial_attention = self.spatial_attention(torch.cat([avg_out, max_out], dim=1))
            x = x * spatial_attention
        
        return x


class MultiScaleEMA(nn.Module):
    """多尺度EMA注意力层
    
    使用不同分组因子的多个EMA层进行多尺度特征融合
    """
    def __init__(self, channels, factors=[8, 16, 32]):
        super(MultiScaleEMA, self).__init__()
        self.factors = factors
        self.channels = channels
        
        # 多个不同分组因子的EMA层
        self.ema_layers = nn.ModuleList([
            EMA(channels, factor=factor) for factor in factors
        ])
        
        # 融合权重
        self.fusion_weights = nn.Parameter(torch.ones(len(factors)) / len(factors))
        
        # 特征融合卷积
        self.fusion_conv = nn.Conv2d(channels * len(factors), channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        outputs = []
        for ema_layer in self.ema_layers:
            outputs.append(ema_layer(x))
        
        # 特征拼接和融合
        concat_features = torch.cat(outputs, dim=1)
        fused_features = self.bn(self.fusion_conv(concat_features))
        
        # 加权融合（可选的残差连接）
        weighted_output = sum(w * out for w, out in zip(F.softmax(self.fusion_weights, dim=0), outputs))
        
        # 结合拼接融合和加权融合
        return fused_features + weighted_output


class CrossSpatialEMA(nn.Module):
    """跨空间学习EMA注意力层
    
    增强跨空间学习机制，提供更强的空间建模能力
    """
    def __init__(self, channels, factor=32, spatial_weight=0.6, channel_weight=0.4):
        super(CrossSpatialEMA, self).__init__()
        self.spatial_weight = spatial_weight
        self.channel_weight = channel_weight
        
        # 基础EMA模块
        self.ema = EMA(channels, factor=factor)
        
        # 增强的跨空间学习
        self.cross_spatial_h = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.cross_spatial_w = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 通道间交互
        self.channel_interaction = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 基础EMA注意力
        ema_out = self.ema(x)
        
        # 跨空间注意力
        spatial_h = self.cross_spatial_h(x)
        spatial_w = self.cross_spatial_w(x)
        spatial_att = spatial_h * spatial_w
        
        # 通道注意力
        channel_att = self.channel_interaction(x)
        
        # 加权融合
        spatial_enhanced = x * spatial_att * self.spatial_weight
        channel_enhanced = x * channel_att * self.channel_weight
        
        # 最终融合
        return ema_out + spatial_enhanced + channel_enhanced


class EMAAttentionDistillationLoss(YOLOv8DistillationLoss):
    """EMA注意力蒸馏损失"""
    def __init__(self, model_s, model_t, distiller="mgd", device=None, ema_config=None):
        """初始化EMA注意力蒸馏损失
        
        Args:
            model_s: 学生模型
            model_t: 教师模型
            distiller: 蒸馏类型
            device: 设备
            ema_config: EMA配置参数
        """
        super(EMAAttentionDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # EMA配置
        self.ema_config = ema_config or {
            'factor': 32,
            'use_cross_spatial': True,
            'use_dual_path': True,
            'use_group_norm': True,
            'loss_weight': 0.08,
            'adaptive_factor': True,
            'min_factor': 8,
            'max_factor': 64,
            'spatial_weight': 0.6,
            'channel_weight': 0.4,
            'use_multiscale': False,
            'factors': [8, 16, 32]
        }
        
        # EMA注意力层
        self.ema_layers = {}
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_ema_loss = 0
        
        # 创建日志文件
        self.log_file = None
        
        logger.debug("EMA注意力蒸馏损失已初始化")
        logger.debug(f"蒸馏类型: {distiller}")
        logger.debug(f"学生模型: {type(model_s).__name__}")
        logger.debug(f"教师模型: {type(model_t).__name__}")
        logger.debug(f"EMA配置: {self.ema_config}")
    
    def get_loss(self):
        """计算EMA注意力蒸馏损失"""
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
            
            # 计算EMA注意力蒸馏损失
            ema_loss = self._compute_ema_loss(s_feats, t_feats)
            
            # 更新统计信息
            self.total_base_loss += base_loss.item()
            self.total_ema_loss += ema_loss.item()
            
            # 每200次打印汇总信息
            if self.call_count % 200 == 0:
                avg_base = self.total_base_loss / self.call_count
                avg_ema = self.total_ema_loss / self.call_count
                avg_total = avg_base + avg_ema
                
                stats_msg = f"EMA注意力蒸馏汇总 第 {self.call_count} 次调用:"
                stats_msg += f" 平均基础损失={avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)"
                stats_msg += f" 平均EMA损失={avg_ema:.6f} ({(avg_ema/avg_total*100):.2f}%)"
                
                logger.debug(stats_msg)
                
                # 写入日志文件
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding='utf-8') as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                    except Exception as e:
                        logger.error(f"写入日志文件失败: {str(e)}")
            
            return base_loss + ema_loss
        
        except Exception as e:
            logger.error(f"计算EMA注意力蒸馏损失时出错: {str(e)}")
            return super().get_loss()
    
    def _compute_ema_loss(self, s_feats, t_feats):
        """计算EMA注意力蒸馏损失"""
        loss = 0.0
        valid_layers = 0
        
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    continue
                
                B, C, H, W = s.shape
                
                # 创建EMA注意力层
                if i not in self.ema_layers:
                    if self.ema_config['use_multiscale']:
                        # 多尺度EMA
                        self.ema_layers[i] = MultiScaleEMA(
                            channels=C,
                            factors=self.ema_config['factors']
                        ).to(s.device)
                    elif self.ema_config['use_cross_spatial']:
                        # 跨空间学习EMA
                        self.ema_layers[i] = CrossSpatialEMA(
                            channels=C,
                            factor=self.ema_config['factor'],
                            spatial_weight=self.ema_config['spatial_weight'],
                            channel_weight=self.ema_config['channel_weight']
                        ).to(s.device)
                    elif self.ema_config['adaptive_factor']:
                        # 自适应EMA
                        self.ema_layers[i] = AdaptiveEMA(
                            channels=C,
                            use_adaptive=True,
                            min_factor=self.ema_config['min_factor'],
                            max_factor=self.ema_config['max_factor']
                        ).to(s.device)
                    else:
                        # 基础EMA
                        self.ema_layers[i] = EMA(
                            channels=C,
                            factor=self.ema_config['factor']
                        ).to(s.device)
                
                valid_layers += 1
                
                # 应用EMA注意力增强
                s_enhanced = self.ema_layers[i](s)
                t_enhanced = t  # 教师特征保持原样
                
                # 特征归一化
                s_norm = feature_norm(s_enhanced)
                t_norm = feature_norm(t_enhanced)
                
                # 计算MSE损失
                layer_loss = F.mse_loss(s_norm, t_norm, reduction='mean')
                loss += layer_loss
                
                # 添加EMA特有的双路径交叉学习损失
                if self.ema_config.get('use_dual_path', True):
                    # 计算交叉注意力损失
                    cross_loss = self._compute_cross_attention_loss(s, t, s_enhanced)
                    loss += cross_loss * 0.1  # 交叉损失权重
                
            except Exception as e:
                logger.error(f"处理层 {i} 时出错: {str(e)}")
                continue
        
        if valid_layers == 0:
            logger.warning("没有有效的特征层")
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        
        # 返回加权损失
        return loss * self.ema_config['loss_weight']
    
    def _compute_cross_attention_loss(self, s, t, s_enhanced):
        """计算双路径交叉学习损失"""
        try:
            # 计算学生特征的注意力权重
            s_att = torch.mean(s_enhanced, dim=1, keepdim=True)
            t_att = torch.mean(t, dim=1, keepdim=True)
            
            # 归一化注意力图
            s_att = F.softmax(s_att.view(s_att.size(0), -1), dim=1).view_as(s_att)
            t_att = F.softmax(t_att.view(t_att.size(0), -1), dim=1).view_as(t_att)
            
            # 计算注意力分布差异
            cross_loss = F.kl_div(s_att.log(), t_att, reduction='batchmean')
            
            return cross_loss
            
        except Exception as e:
            logger.error(f"计算交叉注意力损失时出错: {str(e)}")
            return torch.tensor(0.0, requires_grad=True, device=self.device)


def setup_ema_attention(ema_config=None):
    """设置EMA注意力蒸馏
    
    Args:
        ema_config: EMA配置参数
    """
    import ultralytics.engine.distillation as dist_module
    
    # 使用合适的蒸馏层
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    def ema_setup_train(self, world_size=1):
        """EMA注意力训练设置"""
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，替换为EMA注意力实现
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 替换为EMA注意力蒸馏实现
                self.kd_loss = EMAAttentionDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device,
                    ema_config=ema_config
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "ema_attention_distill.log"
                    self.kd_loss.log_file = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w", encoding='utf-8') as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] EMA注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write(f"EMA配置: {ema_config}\n")
                        f.write("="*50 + "\n")
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = ema_setup_train
    
    print("✅ EMA注意力蒸馏机制已设置完成")
    if ema_config:
        print(f"   配置: {ema_config}")


if __name__ == "__main__":
    # 默认配置
    default_config = {
        'factor': 32,
        'use_cross_spatial': True,
        'use_dual_path': True,
        'use_group_norm': True,
        'loss_weight': 0.08,
        'adaptive_factor': True,
        'min_factor': 8,
        'max_factor': 64,
        'spatial_weight': 0.6,
        'channel_weight': 0.4,
        'use_multiscale': False,
        'factors': [8, 16, 32]
    }
    setup_ema_attention(default_config)









































