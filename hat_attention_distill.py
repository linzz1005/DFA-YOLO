"""
HAT混合注意力蒸馏实现
使用HAT-main里的注意力模块替换原有的注意力机制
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
logger = logging.getLogger("HAT注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer


def to_2tuple(x):
    """转换为2元组"""
    if isinstance(x, (list, tuple)):
        return x
    return (x, x)


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """截断正态分布初始化"""
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.
    
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class ChannelAttention(nn.Module):
    """HAT中的通道注意力模块"""
    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        y = self.attention(x)
        return x * y


class CAB(nn.Module):
    """HAT中的卷积注意力块"""
    def __init__(self, num_feat, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor)
        )

    def forward(self, x):
        return self.cab(x)


class WindowAttention(nn.Module):
    """HAT中的窗口注意力模块"""
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # 相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, rpi=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            rpi: relative position index
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # 如果有相对位置索引，则使用
        if rpi is not None:
            relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
                self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            attn = attn + relative_position_bias.unsqueeze(0)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def window_partition(x, window_size):
    """将特征图分割成窗口"""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """将窗口合并回特征图"""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class HybridAttentionLayer(nn.Module):
    """混合注意力层，结合HAT中的多种注意力机制"""
    def __init__(self, in_channels, window_size=7, num_heads=8, compress_ratio=3, squeeze_factor=30):
        super(HybridAttentionLayer, self).__init__()
        self.in_channels = in_channels
        self.window_size = window_size
        self.num_heads = min(num_heads, in_channels // 8)  # 确保合理的头数
        
        # 卷积注意力块
        self.conv_block = CAB(num_feat=in_channels, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor)
        
        # 窗口注意力（如果通道数足够）
        if in_channels >= 64:
            self.window_attn = WindowAttention(
                dim=in_channels,
                window_size=to_2tuple(window_size),
                num_heads=self.num_heads,
                qkv_bias=True,
                qk_scale=None,
                attn_drop=0.0,
                proj_drop=0.0
            )
            self.norm1 = nn.LayerNorm(in_channels)
            self.use_window_attn = True
        else:
            self.use_window_attn = False
        
        # 混合权重
        self.conv_scale = 0.01
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 卷积注意力分支
        conv_x = self.conv_block(x)
        
        if self.use_window_attn and H >= self.window_size and W >= self.window_size:
            # 窗口注意力分支
            shortcut = x
            x_norm = x.permute(0, 2, 3, 1)  # B H W C
            x_norm = self.norm1(x_norm)
            
            # 窗口分割
            if H % self.window_size != 0 or W % self.window_size != 0:
                # 如果尺寸不能被窗口大小整除，使用padding
                pad_h = (self.window_size - H % self.window_size) % self.window_size
                pad_w = (self.window_size - W % self.window_size) % self.window_size
                x_norm = F.pad(x_norm, (0, 0, 0, pad_w, 0, pad_h), mode='reflect')
                H_pad, W_pad = H + pad_h, W + pad_w
            else:
                H_pad, W_pad = H, W
            
            x_windows = window_partition(x_norm, self.window_size)  # nW*B, window_size, window_size, C
            x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C
            
            # 窗口注意力
            attn_windows = self.window_attn(x_windows)
            
            # 合并窗口
            attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
            x_attn = window_reverse(attn_windows, self.window_size, H_pad, W_pad)  # B H W C
            
            # 移除padding
            if H % self.window_size != 0 or W % self.window_size != 0:
                x_attn = x_attn[:, :H, :W, :]
            
            x_attn = x_attn.permute(0, 3, 1, 2)  # B C H W
            
            # 混合两个注意力
            result = shortcut + x_attn + conv_x * self.conv_scale
        else:
            # 只使用卷积注意力
            result = x + conv_x * self.conv_scale
            
        return result


class HATAttentionDistillationLoss(YOLOv8DistillationLoss):
    """HAT混合注意力蒸馏损失"""
    def __init__(self, model_s, model_t, distiller="mgd", device=None):
        """初始化"""
        super(HATAttentionDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # HAT注意力层
        self.hat_layers = {}
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_hat_loss = 0
        
        # 创建日志文件
        self.log_file = None
        
        logger.debug("HAT混合注意力蒸馏损失已初始化")
        logger.debug(f"蒸馏类型: {distiller}")
        logger.debug(f"学生模型: {type(model_s).__name__}")
        logger.debug(f"教师模型: {type(model_t).__name__}")
    
    def get_loss(self):
        """计算HAT注意力蒸馏损失"""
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
            
            # 计算HAT注意力蒸馏损失
            hat_loss = self._compute_hat_loss(s_feats, t_feats)
            
            # 更新统计信息
            self.total_base_loss += base_loss.item()
            self.total_hat_loss += hat_loss.item()
            
            # 每200次打印汇总信息
            if self.call_count % 200 == 0:
                avg_base = self.total_base_loss / self.call_count
                avg_hat = self.total_hat_loss / self.call_count
                avg_total = avg_base + avg_hat
                
                stats_msg = f"HAT注意力蒸馏汇总 第 {self.call_count} 次调用:"
                stats_msg += f" 平均基础损失={avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)"
                stats_msg += f" 平均HAT损失={avg_hat:.6f} ({(avg_hat/avg_total*100):.2f}%)"
                
                logger.debug(stats_msg)
                
                # 写入日志文件
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding='utf-8') as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                    except Exception as e:
                        logger.error(f"写入日志文件失败: {str(e)}")
            
            return base_loss + hat_loss
        
        except Exception as e:
            logger.error(f"计算HAT注意力蒸馏损失时出错: {str(e)}")
            return super().get_loss()
    
    def _compute_hat_loss(self, s_feats, t_feats):
        """计算HAT注意力蒸馏损失"""
        loss = 0.0
        valid_layers = 0
        
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    continue
                
                B, C, H, W = s.shape
                
                # 创建HAT混合注意力层
                if i not in self.hat_layers:
                    # 根据特征尺寸调整参数
                    window_size = min(7, min(H, W))  # 确保窗口尺寸不超过特征图尺寸
                    num_heads = max(2, min(8, C // 8))  # 确保合理的头数
                    
                    self.hat_layers[i] = HybridAttentionLayer(
                        in_channels=C,
                        window_size=window_size,
                        num_heads=num_heads,
                        compress_ratio=3,
                        squeeze_factor=30
                    ).to(s.device)
                
                valid_layers += 1
                
                # 应用HAT混合注意力增强
                s_enhanced = self.hat_layers[i](s)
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
        return loss * 0.05  # HAT注意力权重


def setup_hat_attention():
    """设置HAT混合注意力蒸馏"""
    import ultralytics.engine.distillation as dist_module
    
    # 使用合适的蒸馏层
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    def hat_setup_train(self, world_size=1):
        """HAT注意力训练设置"""
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，替换为HAT注意力实现
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 替换为HAT注意力蒸馏实现
                self.kd_loss = HATAttentionDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "hat_attention_distill.log"
                    self.kd_loss.log_file = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w", encoding='utf-8') as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] HAT混合注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write("="*50 + "\n")
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = hat_setup_train
    
    print("✅ HAT混合注意力蒸馏机制已设置完成")


if __name__ == "__main__":
    setup_hat_attention()

