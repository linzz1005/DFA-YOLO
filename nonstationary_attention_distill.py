"""
Nonstationary Transformers Attention for Knowledge Distillation
将Nonstationary Transformers中的De-stationary注意力机制集成到YOLOv11的知识蒸馏框架中
基于论文: "Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting" (NeurIPS 2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import logging
from math import sqrt
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Nonstationary蒸馏")


class DSAttention(nn.Module):
    """
    De-stationary Attention - 非平稳注意力机制
    适配到计算机视觉任务，用于2D特征图处理
    """
    def __init__(self, dim, mask_flag=False, factor=5, scale=None, attention_dropout=0.1, 
                 output_attention=True, tau_learnable=True, delta_learnable=True):
        """
        Parameters
        ----------
        dim: 输入特征维度
        mask_flag: 是否使用掩码（目标检测通常不需要）
        factor: 注意力因子
        scale: 缩放因子
        attention_dropout: 注意力dropout率
        output_attention: 是否输出注意力权重
        tau_learnable: tau参数是否可学习
        delta_learnable: delta参数是否可学习
        """
        super(DSAttention, self).__init__()
        self.dim = dim
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        
        # De-stationary参数
        self.tau_learnable = tau_learnable
        self.delta_learnable = delta_learnable
        
        if tau_learnable:
            self.tau = nn.Parameter(torch.ones(1))  # 可学习的tau参数
        else:
            self.register_buffer('tau', torch.tensor(1.0))
            
        if delta_learnable:
            self.delta = nn.Parameter(torch.zeros(1))  # 可学习的delta参数
        else:
            self.register_buffer('delta', torch.tensor(0.0))
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化参数"""
        if self.tau_learnable:
            nn.init.constant_(self.tau, 1.0)
        if self.delta_learnable:
            nn.init.constant_(self.delta, 0.0)

    def forward(self, queries, keys, values, attn_mask=None):
        """
        前向传播
        
        Args:
            queries: [B, L, H, E] 查询张量
            keys: [B, S, H, E] 键张量  
            values: [B, S, H, D] 值张量
            attn_mask: 注意力掩码
            
        Returns:
            output: [B, L, H, D] 输出张量
            attention: 注意力权重（可选）
        """
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        # De-stationary参数处理
        tau = self.tau.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [1, 1, 1, 1]
        delta = self.delta.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [1, 1, 1, 1]
        
        # De-stationary Attention核心计算
        # 使用可学习的tau和delta参数重新调整注意力分数
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) * tau + delta

        if self.mask_flag and attn_mask is not None:
            scores.masked_fill_(attn_mask, -np.inf)

        # 应用softmax和dropout
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class DSProbAttention(nn.Module):
    """
    De-stationary ProbAttention - 非平稳概率注意力
    结合稀疏注意力机制，提高计算效率
    """
    def __init__(self, dim, mask_flag=False, factor=5, scale=None, attention_dropout=0.1, 
                 output_attention=True, tau_learnable=True, delta_learnable=True):
        super(DSProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        
        # De-stationary参数
        self.tau_learnable = tau_learnable
        self.delta_learnable = delta_learnable
        
        if tau_learnable:
            self.tau = nn.Parameter(torch.ones(1))
        else:
            self.register_buffer('tau', torch.tensor(1.0))
            
        if delta_learnable:
            self.delta = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer('delta', torch.tensor(0.0))

    def _prob_QK(self, Q, K, sample_k, n_top):
        """概率注意力的QK计算"""
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # 计算采样的Q_K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k), device=K.device)
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        # 找到具有稀疏性度量的Top_k查询
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]

        # 使用降维的Q计算Q_K
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))

        return Q_K, M_top

    def forward(self, queries, keys, values, attn_mask=None):
        """前向传播"""
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        # 重塑为适合概率注意力的形状
        queries = queries.transpose(1, 2)  # [B, H, L, E]
        keys = keys.transpose(1, 2)        # [B, H, S, E]
        values = values.transpose(1, 2)    # [B, H, S, D]

        # 概率注意力参数
        U_part = self.factor * np.ceil(np.log(S)).astype('int').item()
        u = self.factor * np.ceil(np.log(L)).astype('int').item()

        scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)
        
        # De-stationary调整
        tau = self.tau.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        delta = self.delta.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        scores_top = scores_top * tau + delta

        # 添加剩余的全注意力
        scale = self.scale or 1. / sqrt(E)
        if self.mask_flag and attn_mask is not None:
            scores_top.masked_fill_(attn_mask, -np.inf)

        attn = torch.softmax(scale * scores_top, dim=-1)
        attn = self.dropout(attn)

        # 计算输出
        context = torch.matmul(attn, values.transpose(1, 2))  # [B, H, u, D]
        
        # 扩展到完整序列长度
        output = context.new_zeros(B, H, L, D)
        output[:, :, index, :] = context
        
        output = output.transpose(1, 2)  # [B, L, H, D]

        if self.output_attention:
            return output.contiguous(), attn
        else:
            return output.contiguous(), None


class MultiHeadDSAttention(nn.Module):
    """
    多头De-stationary注意力
    """
    def __init__(self, dim, n_heads=8, attention_type="ds", **kwargs):
        super(MultiHeadDSAttention, self).__init__()
        assert dim % n_heads == 0, f"dim {dim} should be divisible by n_heads {n_heads}"
        
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.attention_type = attention_type
        
        # 线性投影层
        self.query_projection = nn.Linear(dim, dim)
        self.key_projection = nn.Linear(dim, dim)
        self.value_projection = nn.Linear(dim, dim)
        self.output_projection = nn.Linear(dim, dim)
        
        # 选择注意力机制
        if attention_type == "ds":
            self.attention = DSAttention(self.head_dim, **kwargs)
        elif attention_type == "ds_prob":
            self.attention = DSProbAttention(self.head_dim, **kwargs)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in [self.query_projection, self.key_projection, 
                  self.value_projection, self.output_projection]:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播
        
        Args:
            x: [B, C, H, W] 输入特征图
            
        Returns:
            output: [B, C, H, W] 输出特征图
            attention: 注意力权重（可选）
        """
        B, C, H, W = x.shape
        
        # 重塑为序列格式
        x_seq = x.view(B, C, H * W).transpose(1, 2)  # [B, H*W, C]
        
        # 线性投影
        Q = self.query_projection(x_seq)  # [B, H*W, C]
        K = self.key_projection(x_seq)    # [B, H*W, C]
        V = self.value_projection(x_seq)  # [B, H*W, C]
        
        # 重塑为多头格式
        Q = Q.view(B, H * W, self.n_heads, self.head_dim)  # [B, H*W, n_heads, head_dim]
        K = K.view(B, H * W, self.n_heads, self.head_dim)  # [B, H*W, n_heads, head_dim]
        V = V.view(B, H * W, self.n_heads, self.head_dim)  # [B, H*W, n_heads, head_dim]
        
        # 应用注意力
        attn_output, attention_weights = self.attention(Q, K, V)
        
        # 重塑并投影输出
        attn_output = attn_output.view(B, H * W, C)  # [B, H*W, C]
        output = self.output_projection(attn_output)  # [B, H*W, C]
        
        # 重塑回特征图格式
        output = output.transpose(1, 2).view(B, C, H, W)  # [B, C, H, W]
        
        return output, attention_weights


class TemporalAwareModule(nn.Module):
    """
    时序感知模块 - 增强对序列信息的建模
    """
    def __init__(self, dim, seq_len=None):
        super(TemporalAwareModule, self).__init__()
        self.dim = dim
        self.seq_len = seq_len
        
        # 时序编码
        if seq_len is not None:
            self.temporal_encoding = nn.Parameter(torch.randn(seq_len, dim))
        
        # 时序建模层
        self.temporal_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_activation = nn.GELU()
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: [B, C, H, W] 输入特征图
            
        Returns:
            output: [B, C, H, W] 时序增强的特征图
        """
        B, C, H, W = x.shape
        
        # 重塑为序列格式
        x_seq = x.view(B, C, H * W).transpose(1, 2)  # [B, H*W, C]
        
        # 添加时序编码（如果有）
        if hasattr(self, 'temporal_encoding') and self.temporal_encoding.size(0) == H * W:
            x_seq = x_seq + self.temporal_encoding.unsqueeze(0)
        
        # 时序卷积
        x_temp = x_seq.transpose(1, 2)  # [B, C, H*W]
        x_temp = self.temporal_conv(x_temp)
        x_temp = x_temp.transpose(1, 2)  # [B, H*W, C]
        
        # 层归一化和激活
        x_temp = self.temporal_norm(x_temp)
        x_temp = self.temporal_activation(x_temp)
        
        # 残差连接
        output = x_seq + x_temp
        
        # 重塑回特征图格式
        output = output.transpose(1, 2).view(B, C, H, W)  # [B, C, H, W]
        
        return output


class NonstationaryDistillationLoss(nn.Module):
    """
    Nonstationary注意力增强的蒸馏损失
    结合De-stationary注意力机制的特征蒸馏损失计算
    """
    def __init__(self, alpha=0.4, temperature=4.0, nonstationary_config=None):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.nonstationary_config = nonstationary_config or {}
        
        # Nonstationary注意力损失权重
        self.ns_loss_weight = self.nonstationary_config.get('loss_weight', 0.07)
        self.temporal_weight = self.nonstationary_config.get('temporal_weight', 0.4)
        self.nonstationary_weight = self.nonstationary_config.get('nonstationary_weight', 0.3)
        
        # 基础蒸馏损失
        self.base_loss = YOLOv8DistillationLoss(alpha, temperature)
        
        # 距离度量
        self.mse_loss = nn.MSELoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        self.cosine_similarity = nn.CosineSimilarity(dim=1)
        
        # 统计信息
        self.stats = {
            'total_loss': [],
            'ns_attention_loss': [],
            'temporal_loss': [],
            'nonstationary_loss': [],
            'base_loss': []
        }
    
    def compute_nonstationary_attention_loss(self, student_features, teacher_features, ns_attention_maps):
        """
        计算Nonstationary注意力相关的蒸馏损失
        
        Args:
            student_features: 学生网络特征 [B, C, H, W]
            teacher_features: 教师网络特征 [B, C, H, W]
            ns_attention_maps: Nonstationary注意力图
        """
        losses = {}
        
        # 特征对齐
        if student_features.shape != teacher_features.shape:
            student_features = F.adaptive_avg_pool2d(student_features, teacher_features.shape[2:])
        
        # Nonstationary加权的特征蒸馏损失
        if ns_attention_maps is not None:
            weighted_student = student_features * ns_attention_maps
            weighted_teacher = teacher_features * ns_attention_maps
        else:
            weighted_student = student_features
            weighted_teacher = teacher_features
        
        # MSE损失
        mse_loss = self.mse_loss(
            feature_norm(weighted_student), 
            feature_norm(weighted_teacher)
        )
        
        # 注意力图的KL散度损失
        student_attn_flat = F.log_softmax(
            weighted_student.view(weighted_student.size(0), -1) / self.temperature, dim=1
        )
        teacher_attn_flat = F.softmax(
            weighted_teacher.view(weighted_teacher.size(0), -1) / self.temperature, dim=1
        )
        kl_loss = self.kl_loss(student_attn_flat, teacher_attn_flat)
        
        # 时序一致性损失
        temporal_loss = self.compute_temporal_consistency_loss(
            weighted_student, weighted_teacher
        )
        
        # 非平稳性损失
        nonstationary_loss = self.compute_nonstationary_loss(
            weighted_student, weighted_teacher
        )
        
        losses['mse'] = mse_loss
        losses['kl'] = kl_loss
        losses['temporal'] = temporal_loss
        losses['nonstationary'] = nonstationary_loss
        
        return losses
    
    def compute_temporal_consistency_loss(self, student_feat, teacher_feat):
        """
        计算时序一致性损失
        确保学生网络的时序模式与教师网络一致
        """
        # 将特征图重塑为序列格式
        B, C, H, W = student_feat.shape
        student_seq = student_feat.view(B, C, H * W).transpose(1, 2)  # [B, H*W, C]
        teacher_seq = teacher_feat.view(B, C, H * W).transpose(1, 2)  # [B, H*W, C]
        
        # 计算时序相关性
        student_temporal = torch.mean(student_seq, dim=2)  # [B, H*W]
        teacher_temporal = torch.mean(teacher_seq, dim=2)  # [B, H*W]
        
        # 归一化
        student_temporal = F.softmax(student_temporal, dim=1)
        teacher_temporal = F.softmax(teacher_temporal, dim=1)
        
        # KL散度
        student_temporal_log = F.log_softmax(student_temporal, dim=1)
        temporal_loss = self.kl_loss(student_temporal_log, teacher_temporal)
        
        return temporal_loss
    
    def compute_nonstationary_loss(self, student_feat, teacher_feat):
        """
        计算非平稳性损失
        度量特征分布的变化模式
        """
        # 计算特征的统计量
        student_mean = torch.mean(student_feat, dim=[2, 3], keepdim=True)  # [B, C, 1, 1]
        teacher_mean = torch.mean(teacher_feat, dim=[2, 3], keepdim=True)  # [B, C, 1, 1]
        
        student_std = torch.std(student_feat, dim=[2, 3], keepdim=True)   # [B, C, 1, 1]
        teacher_std = torch.std(teacher_feat, dim=[2, 3], keepdim=True)   # [B, C, 1, 1]
        
        # 统计量的差异
        mean_loss = self.mse_loss(student_mean, teacher_mean)
        std_loss = self.mse_loss(student_std, teacher_std)
        
        # 分布差异
        student_normalized = (student_feat - student_mean) / (student_std + 1e-6)
        teacher_normalized = (teacher_feat - teacher_mean) / (teacher_std + 1e-6)
        
        distribution_loss = self.mse_loss(student_normalized, teacher_normalized)
        
        # 组合非平稳性损失
        nonstationary_loss = mean_loss + std_loss + distribution_loss
        
        return nonstationary_loss
    
    def forward(self, student_outputs, teacher_outputs, targets=None, ns_features=None):
        """
        前向传播计算总损失
        
        Args:
            student_outputs: 学生网络输出
            teacher_outputs: 教师网络输出  
            targets: 目标标签
            ns_features: Nonstationary注意力特征字典
                - 'attention_maps': 注意力图
                - 'student_features': 学生特征
                - 'teacher_features': 教师特征
        """
        # 基础蒸馏损失
        base_loss = self.base_loss(student_outputs, teacher_outputs, targets)
        
        total_loss = base_loss
        
        # Nonstationary注意力损失
        if ns_features is not None:
            attention_maps = ns_features.get('attention_maps')
            student_features = ns_features.get('student_features')
            teacher_features = ns_features.get('teacher_features')
            
            if all(x is not None for x in [student_features, teacher_features]):
                # 计算Nonstationary注意力损失
                ns_losses = self.compute_nonstationary_attention_loss(
                    student_features, teacher_features, attention_maps
                )
                
                # 加权求和
                ns_attention_loss = (
                    ns_losses['mse'] + 
                    ns_losses['kl'] + 
                    self.temporal_weight * ns_losses['temporal'] +
                    self.nonstationary_weight * ns_losses['nonstationary']
                )
                
                total_loss += self.ns_loss_weight * ns_attention_loss
                
                # 记录统计信息
                self.stats['ns_attention_loss'].append(ns_attention_loss.item())
                self.stats['temporal_loss'].append(ns_losses['temporal'].item())
                self.stats['nonstationary_loss'].append(ns_losses['nonstationary'].item())
        
        # 记录总损失
        self.stats['total_loss'].append(total_loss.item())
        self.stats['base_loss'].append(base_loss.item())
        
        return total_loss


def setup_nonstationary_attention(model, ns_config):
    """
    为模型设置Nonstationary注意力模块
    
    Args:
        model: YOLO模型
        ns_config: Nonstationary配置参数
    
    Returns:
        配置后的模型和Nonstationary注意力模块字典
    """
    logger.info("正在设置Nonstationary注意力模块...")
    
    ns_modules = {}
    
    # 获取Nonstationary配置参数
    attention_type = ns_config.get('attention_type', 'ds')
    n_heads = ns_config.get('n_heads', 8)
    use_temporal = ns_config.get('temporal_encoding', True)
    
    # 遍历模型的backbone层
    for name, module in model.model.named_modules():
        if hasattr(module, 'cv2') and hasattr(module.cv2, 'conv'):  # 找到卷积层
            in_channels = module.cv2.conv.in_channels
            
            # 为合适的层添加Nonstationary注意力
            if in_channels >= 128:  # 只为较大的特征图添加注意力
                # 多头De-stationary注意力
                ns_attention = MultiHeadDSAttention(
                    dim=in_channels,
                    n_heads=min(n_heads, in_channels // 32),  # 确保head_dim >= 32
                    attention_type=attention_type,
                    **{k: v for k, v in ns_config.items() 
                       if k in ['mask_flag', 'factor', 'scale', 'attention_dropout', 
                               'tau_learnable', 'delta_learnable']}
                )
                
                # 注册Nonstationary模块
                ns_modules[name] = ns_attention
                
                # 如果启用时序建模，添加时序感知模块
                if use_temporal:
                    temporal_module = TemporalAwareModule(in_channels)
                    ns_modules[f"{name}_temporal"] = temporal_module
                
                logger.info(f"为层 {name} (channels={in_channels}) 添加Nonstationary注意力")
    
    # 将Nonstationary模块移到合适的设备
    device = next(model.parameters()).device
    for name, ns_module in ns_modules.items():
        ns_modules[name] = ns_module.to(device)
    
    logger.info(f"Nonstationary注意力设置完成，共添加 {len(ns_modules)} 个模块")
    
    return model, ns_modules


def create_nonstationary_distillation_loss(config):
    """
    创建Nonstationary蒸馏损失函数
    
    Args:
        config: 配置字典
    
    Returns:
        Nonstationary蒸馏损失实例
    """
    distill_config = config.get('distillation', {})
    ns_config = distill_config.get('nonstationary_attention', {})
    
    loss = NonstationaryDistillationLoss(
        alpha=distill_config.get('alpha', 0.4),
        temperature=distill_config.get('temperature', 4.0),
        nonstationary_config=ns_config
    )
    
    logger.info("Nonstationary蒸馏损失函数创建完成")
    logger.info(f"Alpha: {distill_config.get('alpha', 0.4)}")
    logger.info(f"Temperature: {distill_config.get('temperature', 4.0)}")
    logger.info(f"Nonstationary损失权重: {ns_config.get('loss_weight', 0.07)}")
    
    return loss


def apply_nonstationary_attention_to_features(features, ns_modules):
    """
    将Nonstationary注意力应用到特征图上
    
    Args:
        features: 输入特征图字典
        ns_modules: Nonstationary注意力模块字典
    
    Returns:
        增强后的特征图和注意力图
    """
    enhanced_features = {}
    attention_maps = {}
    
    for layer_name, feature in features.items():
        if layer_name in ns_modules:
            ns_module = ns_modules[layer_name]
            
            # 应用Nonstationary注意力
            enhanced_feature, attention_map = ns_module(feature)
            
            enhanced_features[layer_name] = enhanced_feature
            if attention_map is not None:
                attention_maps[layer_name] = attention_map
            
            # 如果有时序模块，也应用它
            temporal_name = f"{layer_name}_temporal"
            if temporal_name in ns_modules:
                temporal_module = ns_modules[temporal_name]
                enhanced_features[layer_name] = temporal_module(enhanced_features[layer_name])
        else:
            enhanced_features[layer_name] = feature
    
    return enhanced_features, attention_maps


# 性能统计函数
def log_nonstationary_performance_stats(loss_fn, epoch, batch_idx, total_batches):
    """记录Nonstationary性能统计信息"""
    if hasattr(loss_fn, 'stats') and batch_idx % 100 == 0:
        stats = loss_fn.stats
        
        if stats['total_loss']:
            avg_total = sum(stats['total_loss'][-100:]) / len(stats['total_loss'][-100:])
            avg_base = sum(stats['base_loss'][-100:]) / len(stats['base_loss'][-100:])
            
            logger.info(f"Epoch [{epoch}] Batch [{batch_idx}/{total_batches}]")
            logger.info(f"  平均总损失: {avg_total:.4f}")
            logger.info(f"  平均基础损失: {avg_base:.4f}")
            
            if stats['ns_attention_loss']:
                avg_ns = sum(stats['ns_attention_loss'][-100:]) / len(stats['ns_attention_loss'][-100:])
                logger.info(f"  平均Nonstationary注意力损失: {avg_ns:.4f}")
            
            if stats['temporal_loss']:
                avg_temporal = sum(stats['temporal_loss'][-100:]) / len(stats['temporal_loss'][-100:])
                logger.info(f"  平均时序一致性损失: {avg_temporal:.4f}")
                
            if stats['nonstationary_loss']:
                avg_nonstat = sum(stats['nonstationary_loss'][-100:]) / len(stats['nonstationary_loss'][-100:])
                logger.info(f"  平均非平稳性损失: {avg_nonstat:.4f}")


if __name__ == "__main__":
    # 测试Nonstationary注意力模块
    print("测试Nonstationary注意力模块...")
    
    # 创建测试输入
    batch_size, channels, height, width = 2, 256, 32, 32
    x = torch.randn(batch_size, channels, height, width)
    
    # 测试DSAttention
    print("测试DSAttention...")
    ds_attention = DSAttention(channels // 8)  # head_dim
    Q = K = V = torch.randn(batch_size, height * width, 8, channels // 8)
    output, attn = ds_attention(Q, K, V)
    print(f"DSAttention输入形状: {Q.shape}, 输出形状: {output.shape}")
    
    # 测试MultiHeadDSAttention
    print("测试MultiHeadDSAttention...")
    mh_ds_attention = MultiHeadDSAttention(channels, n_heads=8, attention_type="ds")
    output, attn = mh_ds_attention(x)
    print(f"MultiHeadDSAttention输入形状: {x.shape}, 输出形状: {output.shape}")
    
    # 测试TemporalAwareModule
    print("测试TemporalAwareModule...")
    temporal_module = TemporalAwareModule(channels, seq_len=height * width)
    output = temporal_module(x)
    print(f"TemporalAwareModule输入形状: {x.shape}, 输出形状: {output.shape}")
    
    # 测试Nonstationary蒸馏损失
    print("测试NonstationaryDistillationLoss...")
    loss_fn = NonstationaryDistillationLoss(alpha=0.4, temperature=4.0)
    
    # 模拟学生和教师输出
    student_out = torch.randn(2, 1000)
    teacher_out = torch.randn(2, 1000)
    
    # 模拟Nonstationary特征
    ns_features = {
        'attention_maps': torch.sigmoid(torch.randn_like(x)),
        'student_features': x,
        'teacher_features': x + 0.1 * torch.randn_like(x)
    }
    
    loss = loss_fn(student_out, teacher_out, ns_features=ns_features)
    print(f"Nonstationary蒸馏损失: {loss.item():.4f}")
    
    print("Nonstationary注意力模块测试完成！")




































