"""
CBAM注意力蒸馏实现
使用External-Attention-pytorch-master里的CBAM注意力模块替换原有的注意力机制
CBAM: Convolutional Block Attention Module
结合通道注意力和空间注意力的双重注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from pathlib import Path
import time

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("CBAM注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer


class ChannelAttention(nn.Module):
    """CBAM中的通道注意力模块"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.se = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        max_result = self.maxpool(x)
        avg_result = self.avgpool(x)
        max_out = self.se(max_result)
        avg_out = self.se(avg_result)
        output = self.sigmoid(max_out + avg_out)
        return output


class SpatialAttention(nn.Module):
    """CBAM中的空间注意力模块"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        result = torch.cat([max_result, avg_result], 1)
        output = self.conv(result)
        output = self.sigmoid(output)
        return output


class CBAMBlock(nn.Module):
    """
    CBAM: Convolutional Block Attention Module
    论文: "CBAM: Convolutional Block Attention Module"
    
    结合通道注意力和空间注意力的双重注意力机制：
    1. 通道注意力：关注"什么"特征是有意义的
    2. 空间注意力：关注"哪里"是信息丰富的区域
    
    Args:
        channel: 输入通道数
        reduction: 通道注意力的降维比例
        kernel_size: 空间注意力的卷积核大小
    """
    def __init__(self, channel, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channel=channel, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)
        
        # 自适应权重参数
        self.alpha = nn.Parameter(torch.ones(1) * 0.1)
        
        # 初始化权重
        self.init_weights()

    def init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播过程：
        1. 输入特征图
        2. 通过通道注意力得到通道权重
        3. 应用通道注意力权重
        4. 通过空间注意力得到空间权重
        5. 应用空间注意力权重
        6. 与残差连接
        """
        residual = x
        
        # 通道注意力
        out = x * self.ca(x)
        
        # 空间注意力
        out = out * self.sa(out)
        
        # 残差连接with learnable weight
        return residual + self.alpha * out


class CBAMAttentionLayer(nn.Module):
    """CBAM注意力层，适配YOLO特征"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAMAttentionLayer, self).__init__()
        self.in_channels = in_channels
        
        # 根据通道数自适应调整参数
        if in_channels < 32:
            # 小通道数使用简化版本
            self.use_full_cbam = False
            self.simple_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, max(in_channels // 4, 1), 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(in_channels // 4, 1), in_channels, 1),
                nn.Sigmoid()
            )
        else:
            # 大通道数使用完整CBAM
            self.use_full_cbam = True
            # 自适应调整reduction比例
            reduction = min(reduction, in_channels // 2)
            reduction = max(reduction, 1)
            
            self.cbam = CBAMBlock(
                channel=in_channels,
                reduction=reduction,
                kernel_size=kernel_size
            )
        
    def forward(self, x):
        if not self.use_full_cbam:
            # 简化注意力版本
            b, c, h, w = x.size()
            attention = self.simple_attention(x)
            return x * attention
        else:
            # 完整CBAM注意力
            return self.cbam(x)


class CBAMAttentionDistillationLoss(YOLOv8DistillationLoss):
    """CBAM注意力蒸馏损失"""
    def __init__(self, model_s, model_t, distiller="mgd", device=None):
        """初始化"""
        super(CBAMAttentionDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # CBAM注意力层
        self.cbam_layers = {}
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_cbam_loss = 0
        
        # 创建日志文件
        self.log_file = None
        
        logger.debug("CBAM双重注意力蒸馏损失已初始化")
        logger.debug(f"蒸馏类型: {distiller}")
        logger.debug(f"学生模型: {type(model_s).__name__}")
        logger.debug(f"教师模型: {type(model_t).__name__}")
    
    def get_loss(self):
        """计算CBAM注意力蒸馏损失"""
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
            
            # 计算CBAM注意力蒸馏损失
            cbam_loss = self._compute_cbam_loss(s_feats, t_feats)
            
            # 更新统计信息
            self.total_base_loss += base_loss.item()
            self.total_cbam_loss += cbam_loss.item()
            
            # 每200次打印汇总信息
            if self.call_count % 200 == 0:
                avg_base = self.total_base_loss / self.call_count
                avg_cbam = self.total_cbam_loss / self.call_count
                avg_total = avg_base + avg_cbam
                
                stats_msg = f"CBAM注意力蒸馏汇总 第 {self.call_count} 次调用:"
                stats_msg += f" 平均基础损失={avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)"
                stats_msg += f" 平均CBAM损失={avg_cbam:.6f} ({(avg_cbam/avg_total*100):.2f}%)"
                
                logger.debug(stats_msg)
                
                # 写入日志文件
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding='utf-8') as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                    except Exception as e:
                        logger.error(f"写入日志文件失败: {str(e)}")
            
            return base_loss + cbam_loss
        
        except Exception as e:
            logger.error(f"计算CBAM注意力蒸馏损失时出错: {str(e)}")
            return super().get_loss()
    
    def _compute_cbam_loss(self, s_feats, t_feats):
        """计算CBAM注意力蒸馏损失"""
        loss = 0.0
        valid_layers = 0
        
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    continue
                
                B, C, H, W = s.shape
                
                # 创建CBAM注意力层
                if i not in self.cbam_layers:
                    # 根据特征尺寸自适应调整参数
                    reduction = min(16, max(2, C // 8))  # 自适应reduction
                    kernel_size = min(7, min(H, W))      # 自适应kernel size
                    if kernel_size % 2 == 0:             # 确保奇数kernel size
                        kernel_size += 1
                    
                    self.cbam_layers[i] = CBAMAttentionLayer(
                        in_channels=C,
                        reduction=reduction,
                        kernel_size=kernel_size
                    ).to(s.device)
                
                valid_layers += 1
                
                # 应用CBAM双重注意力增强
                s_enhanced = self.cbam_layers[i](s)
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
        return loss * 0.05  # CBAM注意力权重


def setup_cbam_attention():
    """设置CBAM双重注意力蒸馏"""
    import ultralytics.engine.distillation as dist_module
    
    # 使用合适的蒸馏层
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    def cbam_setup_train(self, world_size=1):
        """CBAM注意力训练设置"""
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，替换为CBAM注意力实现
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 替换为CBAM注意力蒸馏实现
                self.kd_loss = CBAMAttentionDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "cbam_attention_distill.log"
                    self.kd_loss.log_file = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w", encoding='utf-8') as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] CBAM双重注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write("="*50 + "\n")
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = cbam_setup_train
    
    print("✅ CBAM双重注意力蒸馏机制已设置完成")


if __name__ == "__main__":
    setup_cbam_attention()

