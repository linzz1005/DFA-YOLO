"""
BiFormer双层路由注意力蒸馏实现
使用BiFormer-public_release里的注意力模块替换原有的注意力机制
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from pathlib import Path
import time
from typing import Tuple
from einops import rearrange

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("BiFormer注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer


class TopkRouting(nn.Module):
    """
    BiFormer核心组件：可微分的topk路由
    Args:
        qk_dim: query和key的特征维度
        topk: 选择的top-k数量
        qk_scale: softmax的温度参数
        param_routing: 是否在路由单元中加入可学习参数
        diff_routing: 是否让路由可微分
    """
    def __init__(self, qk_dim, topk=4, qk_scale=None, param_routing=False, diff_routing=False):
        super().__init__()
        self.topk = topk
        self.qk_dim = qk_dim
        self.scale = qk_scale or qk_dim ** -0.5
        self.diff_routing = diff_routing
        
        self.emb = nn.Linear(qk_dim, qk_dim) if param_routing else nn.Identity()
        self.routing_act = nn.Softmax(dim=-1)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query, key: (n, p^2, c) tensor
        Return:
            r_weight, topk_index: (n, p^2, topk) tensor
        """
        if not self.diff_routing:
            query, key = query.detach(), key.detach()
        
        query_hat, key_hat = self.emb(query), self.emb(key)
        attn_logit = (query_hat * self.scale) @ key_hat.transpose(-2, -1)
        topk_attn_logit, topk_index = torch.topk(attn_logit, k=self.topk, dim=-1)
        r_weight = self.routing_act(topk_attn_logit)
        
        return r_weight, topk_index


class KVGather(nn.Module):
    """根据路由索引收集键值对"""
    def __init__(self, mul_weight='soft'):
        super().__init__()
        assert mul_weight in ['none', 'soft', 'hard']
        self.mul_weight = mul_weight

    def forward(self, r_idx: torch.Tensor, r_weight: torch.Tensor, kv: torch.Tensor):
        """
        Args:
            r_idx: (n, p^2, topk) 路由索引
            r_weight: (n, p^2, topk) 路由权重  
            kv: (n, p^2, w^2, c_kv) 键值对
        Return:
            (n, p^2, topk, w^2, c_kv) 收集后的键值对
        """
        n, p2, w2, c_kv = kv.size()
        topk = r_idx.size(-1)
        
        # 根据路由索引收集kv
        topk_kv = torch.gather(
            kv.view(n, 1, p2, w2, c_kv).expand(-1, p2, -1, -1, -1),
            dim=2,
            index=r_idx.view(n, p2, topk, 1, 1).expand(-1, -1, -1, w2, c_kv)
        )

        if self.mul_weight == 'soft':
            topk_kv = r_weight.view(n, p2, topk, 1, 1) * topk_kv

        return topk_kv


class QKVLinear(nn.Module):
    """BiFormer的QKV线性变换"""
    def __init__(self, dim, qk_dim, bias=True):
        super().__init__()
        self.dim = dim
        self.qk_dim = qk_dim
        self.qkv = nn.Linear(dim, qk_dim + qk_dim + dim, bias=bias)
    
    def forward(self, x):
        q, k, v = self.qkv(x).split([self.qk_dim, self.qk_dim, self.dim], dim=-1)
        return q, k, v


class BiLevelRoutingAttention(nn.Module):
    """
    BiFormer核心：双层路由注意力机制
    
    Args:
        dim: 输入特征维度
        num_heads: 注意力头数
        n_win: 窗口大小
        qk_dim: query/key维度
        qk_scale: 缩放因子
        topk: top-k路由数量
        side_dwconv: 侧边深度可分离卷积大小
    """
    def __init__(self, dim, num_heads=8, n_win=7, qk_dim=None, qk_scale=None, 
                 topk=4, side_dwconv=5, auto_pad=True):
        super().__init__()
        
        # 参数设置
        self.dim = dim
        self.n_win = n_win
        self.num_heads = num_heads
        self.qk_dim = qk_dim or dim
        self.scale = qk_scale or self.qk_dim ** -0.5
        self.topk = topk
        self.auto_pad = auto_pad
        
        # 确保合理的参数
        self.topk = min(topk, n_win * n_win)
        
        # 核心组件
        self.qkv = QKVLinear(dim, self.qk_dim)
        self.router = TopkRouting(qk_dim=self.qk_dim, topk=self.topk, 
                                diff_routing=True)
        self.kv_gather = KVGather(mul_weight='soft')
        
        # 输出投影
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)
        
        # 位置编码（侧边DW卷积）
        if side_dwconv > 0:
            self.lepe = nn.Conv2d(dim, dim, kernel_size=side_dwconv, 
                                stride=1, padding=side_dwconv//2, groups=dim)
        else:
            self.lepe = None
    
    def forward(self, x):
        """
        Args:
            x: (B, H, W, C) tensor
        Return:
            output: (B, H, W, C) tensor
        """
        B, H, W, C = x.shape
        
        # 自动填充到窗口大小的整数倍
        if self.auto_pad:
            pad_h = (self.n_win - H % self.n_win) % self.n_win
            pad_w = (self.n_win - W % self.n_win) % self.n_win
            if pad_h > 0 or pad_w > 0:
                x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h), mode='reflect')
                H_pad, W_pad = H + pad_h, W + pad_w
            else:
                H_pad, W_pad = H, W
        else:
            H_pad, W_pad = H, W
        
        # 窗口分割
        n_h, n_w = H_pad // self.n_win, W_pad // self.n_win
        x_win = rearrange(x, 'b (nh wh) (nw ww) c -> (b nh nw) (wh ww) c', 
                         wh=self.n_win, ww=self.n_win, nh=n_h, nw=n_w)
        
        # QKV变换
        q, k, v = self.qkv(x_win)  # (b*nh*nw, wh*ww, c)
        
        # 双层路由
        # 1. 区域级路由
        q_win = q.mean(dim=1, keepdim=True)  # (b*nh*nw, 1, c)
        k_win = k.mean(dim=1, keepdim=True)  # (b*nh*nw, 1, c)
        
        # 重塑为region间的交互
        q_region = rearrange(q_win, '(b nh nw) 1 c -> b (nh nw) c', nh=n_h, nw=n_w)
        k_region = rearrange(k_win, '(b nh nw) 1 c -> b (nh nw) c', nh=n_h, nw=n_w)
        
        # Topk路由
        r_weight, r_idx = self.router(q_region, k_region)
        
        # 2. Token级注意力
        # 重塑kv用于gather操作
        kv = torch.cat([k, v], dim=-1)  # (b*nh*nw, wh*ww, 2c)
        kv_region = rearrange(kv, '(b nh nw) t c -> b (nh nw) t c', nh=n_h, nw=n_w)
        
        # 根据路由收集相关的kv
        topk_kv = self.kv_gather(r_idx, r_weight, kv_region)  # (b, nh*nw, topk, wh*ww, 2c)
        
        # 拆分k, v并进行attention计算
        topk_k, topk_v = torch.split(topk_kv, [self.qk_dim, C], dim=-1)
        
        # 重塑回窗口格式进行attention
        q_reshaped = rearrange(q_region, 'b (nh nw) c -> b (nh nw) 1 c', nh=n_h, nw=n_w)
        
        # 简化的attention计算
        attn = torch.einsum('bnqc,bnktc->bnqkt', q_reshaped, topk_k) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.einsum('bnqkt,bnktc->bnqc', attn, topk_v)
        out = rearrange(out, 'b (nh nw) 1 c -> (b nh nw) c', nh=n_h, nw=n_w)
        
        # 扩展到所有token
        out = out.unsqueeze(1).expand(-1, self.n_win * self.n_win, -1)
        
        # 窗口还原
        output = rearrange(out, '(b nh nw) (wh ww) c -> b (nh wh) (nw ww) c',
                          nh=n_h, nw=n_w, wh=self.n_win, ww=self.n_win)
        
        # 位置编码
        if self.lepe is not None:
            lepe = self.lepe(rearrange(output, 'b h w c -> b c h w'))
            output = output + rearrange(lepe, 'b c h w -> b h w c')
        
        # 移除填充
        if self.auto_pad and (pad_h > 0 or pad_w > 0):
            output = output[:, :H, :W, :]
        
        # 输出投影
        output = self.proj(output)
        output = self.proj_drop(output)
        
        return output


class BiFormerAttentionLayer(nn.Module):
    """BiFormer注意力层，适配YOLO特征"""
    def __init__(self, in_channels, num_heads=8, n_win=7, topk=4):
        super(BiFormerAttentionLayer, self).__init__()
        self.in_channels = in_channels
        self.num_heads = min(num_heads, in_channels // 32)  # 确保合理的头数
        
        # 根据通道数调整参数
        if in_channels < 64:
            # 小通道数使用简化注意力
            self.use_biformer = False
            self.simple_attn = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 1),
                nn.GELU(),
                nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
                nn.Conv2d(in_channels, in_channels, 1)
            )
        else:
            # 大通道数使用BiFormer注意力
            self.use_biformer = True
            self.norm = nn.LayerNorm(in_channels, eps=1e-6)
            self.biformer_attn = BiLevelRoutingAttention(
                dim=in_channels,
                num_heads=self.num_heads,
                n_win=n_win,
                topk=topk,
                side_dwconv=5
            )
        
        # 残差连接权重
        self.alpha = nn.Parameter(torch.ones(1) * 0.1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        if not self.use_biformer:
            # 简化注意力分支
            return x + self.alpha * self.simple_attn(x)
        else:
            # BiFormer注意力分支
            shortcut = x
            
            # 转换为NHWC格式
            x_nhwc = x.permute(0, 2, 3, 1)  # B H W C
            x_norm = self.norm(x_nhwc)
            
            # BiFormer注意力
            attn_out = self.biformer_attn(x_norm)
            
            # 转换回NCHW格式
            attn_out = attn_out.permute(0, 3, 1, 2)  # B C H W
            
            return shortcut + self.alpha * attn_out


class BiFormerAttentionDistillationLoss(YOLOv8DistillationLoss):
    """BiFormer双层路由注意力蒸馏损失"""
    def __init__(self, model_s, model_t, distiller="mgd", device=None):
        """初始化"""
        super(BiFormerAttentionDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # BiFormer注意力层
        self.biformer_layers = {}
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_biformer_loss = 0
        
        # 创建日志文件
        self.log_file = None
        
        logger.debug("BiFormer双层路由注意力蒸馏损失已初始化")
        logger.debug(f"蒸馏类型: {distiller}")
        logger.debug(f"学生模型: {type(model_s).__name__}")
        logger.debug(f"教师模型: {type(model_t).__name__}")
    
    def get_loss(self):
        """计算BiFormer注意力蒸馏损失"""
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
            
            # 计算BiFormer注意力蒸馏损失
            biformer_loss = self._compute_biformer_loss(s_feats, t_feats)
            
            # 更新统计信息
            self.total_base_loss += base_loss.item()
            self.total_biformer_loss += biformer_loss.item()
            
            # 每200次打印汇总信息
            if self.call_count % 200 == 0:
                avg_base = self.total_base_loss / self.call_count
                avg_biformer = self.total_biformer_loss / self.call_count
                avg_total = avg_base + avg_biformer
                
                stats_msg = f"BiFormer注意力蒸馏汇总 第 {self.call_count} 次调用:"
                stats_msg += f" 平均基础损失={avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)"
                stats_msg += f" 平均BiFormer损失={avg_biformer:.6f} ({(avg_biformer/avg_total*100):.2f}%)"
                
                logger.debug(stats_msg)
                
                # 写入日志文件
                if self.log_file:
                    try:
                        with open(self.log_file, "a", encoding='utf-8') as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                    except Exception as e:
                        logger.error(f"写入日志文件失败: {str(e)}")
            
            return base_loss + biformer_loss
        
        except Exception as e:
            logger.error(f"计算BiFormer注意力蒸馏损失时出错: {str(e)}")
            return super().get_loss()
    
    def _compute_biformer_loss(self, s_feats, t_feats):
        """计算BiFormer注意力蒸馏损失"""
        loss = 0.0
        valid_layers = 0
        
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    continue
                
                B, C, H, W = s.shape
                
                # 创建BiFormer注意力层
                if i not in self.biformer_layers:
                    # 根据特征尺寸调整参数
                    n_win = min(7, min(H, W))  # 确保窗口尺寸不超过特征图尺寸
                    num_heads = max(2, min(8, C // 32))  # 确保合理的头数
                    topk = min(4, max(1, (n_win * n_win) // 4))  # 自适应topk
                    
                    self.biformer_layers[i] = BiFormerAttentionLayer(
                        in_channels=C,
                        num_heads=num_heads,
                        n_win=n_win,
                        topk=topk
                    ).to(s.device)
                
                valid_layers += 1
                
                # 应用BiFormer双层路由注意力增强
                s_enhanced = self.biformer_layers[i](s)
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
        return loss * 0.04  # BiFormer注意力权重


def setup_biformer_attention():
    """设置BiFormer双层路由注意力蒸馏"""
    import ultralytics.engine.distillation as dist_module
    
    # 使用合适的蒸馏层
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    def biformer_setup_train(self, world_size=1):
        """BiFormer注意力训练设置"""
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，替换为BiFormer注意力实现
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 替换为BiFormer注意力蒸馏实现
                self.kd_loss = BiFormerAttentionDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "biformer_attention_distill.log"
                    self.kd_loss.log_file = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w", encoding='utf-8') as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] BiFormer双层路由注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write("="*50 + "\n")
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = biformer_setup_train
    
    print("✅ BiFormer双层路由注意力蒸馏机制已设置完成")


if __name__ == "__main__":
    setup_biformer_attention()

