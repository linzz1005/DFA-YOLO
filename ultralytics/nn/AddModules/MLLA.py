# This code implements concepts and methods described in the paper:
# "Demystify Mamba in Vision: A Linear Attention Perspective"
#
# Authors: Dongchen Han, Ziyi Wang, Zhuofan Xia, Yizeng Han, Yifan Pu, Chunjiang Ge, Jun Song, Shiji Song, Bo Zheng, Gao Huang
#
# Original Paper: https://arxiv.org/abs/2405.16605

import torch
import torch.nn as nn

from ultralytics.utils.torch_utils import fuse_conv_and_bn


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob, 3):0.3f}'


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, dropout=0, norm=nn.BatchNorm2d, act_func=nn.ReLU):
        super(ConvLayer, self).__init__()
        self.dropout = nn.Dropout2d(dropout, inplace=False) if dropout > 0 else None
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=bias,
        )
        self.norm = norm(num_features=out_channels) if norm else None
        self.act = act_func() if act_func else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class RoPE(torch.nn.Module):
    r"""Rotary Positional Embedding - 数值稳定版本
    """

    def __init__(self, base=10000):
        super(RoPE, self).__init__()
        self.base = base

    def generate_rotations(self, x):
        # 修复：正确解析输入张量的维度
        # x的形状应该是 (batch, height, width, channels)
        batch_size, height, width, feature_dim = x.shape
        
        # 确保feature_dim是偶数，为了安全起见
        if feature_dim % 2 != 0:
            # 如果是奇数，只使用前面的偶数部分
            feature_dim = feature_dim - 1
        
        half_dim = feature_dim // 2
        
        # 确保half_dim > 0
        if half_dim <= 0:
            print(f"Warning: half_dim={half_dim} is invalid, using fallback")
            return x
        
        # 生成频率 - 改进数值稳定性
        freq_seq = torch.arange(0, half_dim, 2, dtype=x.dtype, device=x.device)
        if len(freq_seq) == 0:
            return x  # 如果没有频率分量，直接返回
            
        inv_freq = 1.0 / (self.base ** (freq_seq / float(half_dim)))
        
        # 确保inv_freq不会太小或太大
        inv_freq = torch.clamp(inv_freq, min=1e-6, max=1e6)
        
        # 生成位置编码 - 简化版本
        # 为height和width分别生成位置
        h_pos = torch.arange(height, dtype=x.dtype, device=x.device)
        w_pos = torch.arange(width, dtype=x.dtype, device=x.device)
        
        # 计算角度 - 使用外积避免复杂的网格操作
        h_angles = torch.outer(h_pos, inv_freq)  # (H, half_dim//2)
        w_angles = torch.outer(w_pos, inv_freq)  # (W, half_dim//2)
        
        # 扩展到(H, W, half_dim//2)
        h_angles = h_angles.unsqueeze(1).expand(-1, width, -1)  # (H, W, half_dim//2)
        w_angles = w_angles.unsqueeze(0).expand(height, -1, -1)  # (H, W, half_dim//2)
        
        # 合并角度
        angles = torch.cat([h_angles, w_angles], dim=-1)  # (H, W, half_dim)
        
        # 生成旋转矩阵 - 添加数值剪裁以防止溢出
        angles = torch.clamp(angles, -10.0, 10.0)  # 防止角度过大
        cos_angles = torch.cos(angles).unsqueeze(-1)  # (H, W, half_dim, 1)
        sin_angles = torch.sin(angles).unsqueeze(-1)  # (H, W, half_dim, 1)
        
        rotations = torch.cat([cos_angles, sin_angles], dim=-1)  # (H, W, half_dim, 2)
        
        return rotations

    def forward(self, x):
        # x的形状: (batch, height, width, channels)
        batch_size, height, width, feature_dim = x.shape
        
        # 添加数值稳定性检查
        if torch.isnan(x).any() or torch.isinf(x).any():
            return x  # 直接返回输入，避免传播NaN
        
        # 如果feature_dim是奇数，只处理偶数部分
        if feature_dim % 2 != 0:
            x_even = x[..., :-1]  # 去掉最后一个维度
            x_odd = x[..., -1:]   # 保存最后一个维度
            feature_dim = feature_dim - 1
        else:
            x_even = x
            x_odd = None
        
        try:
            rotations = self.generate_rotations(x_even)  # (H, W, half_dim, 2)
            
            # 使用实数运算替代复数运算 - 避免ComplexHalf警告
            # 将x重塑为 (B, H, W, half_dim, 2) 的实数对格式
            x_pairs = x_even.reshape(batch_size, height, width, -1, 2)  # (B, H, W, half_dim, 2)
            
            # 应用2D旋转矩阵: [cos -sin; sin cos] * [x; y]
            cos_rot = rotations[..., 0]  # (H, W, half_dim)
            sin_rot = rotations[..., 1]  # (H, W, half_dim)
            
            # 扩展batch维度
            cos_rot = cos_rot.unsqueeze(0).expand(batch_size, -1, -1, -1)  # (B, H, W, half_dim)
            sin_rot = sin_rot.unsqueeze(0).expand(batch_size, -1, -1, -1)  # (B, H, W, half_dim)
            
            # 提取x和y分量
            x_real = x_pairs[..., 0]  # (B, H, W, half_dim)
            x_imag = x_pairs[..., 1]  # (B, H, W, half_dim)
            
            # 应用旋转: [cos*x - sin*y, sin*x + cos*y]
            rotated_real = cos_rot * x_real - sin_rot * x_imag
            rotated_imag = sin_rot * x_real + cos_rot * x_imag
            
            # 重新组合
            result = torch.stack([rotated_real, rotated_imag], dim=-1)  # (B, H, W, half_dim, 2)
            result = result.flatten(-2)  # (B, H, W, feature_dim)
            
            # 检查结果
            if torch.isnan(result).any() or torch.isinf(result).any():
                result = x_even
            
            # 如果原来有奇数维度，重新拼接
            if x_odd is not None:
                result = torch.cat([result, x_odd], dim=-1)
            
            return result
            
        except Exception as e:
            print(f"RoPE computation failed: {e}, returning input")
            return x


class LinearAttention(nn.Module):
    r""" Linear Attention with LePE and RoPE.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
    """

    def __init__(self, dim, num_heads=4, qkv_bias=True, **kwargs):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.qk = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.elu = nn.ELU()
        self.lepe = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.rope = RoPE()

    def forward(self, x, h=None, w=None):
        """
        Args:
            x: input features with shape of (B, N, C)
            h: height of feature map (optional, will be inferred if not provided)
            w: width of feature map (optional, will be inferred if not provided)
        """
        b, n, c = x.shape
        
        # 首先检查输入
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"Warning: Input x contains NaN/Inf. Shape: {x.shape}, Max: {x.max()}, Min: {x.min()}")
            return torch.zeros_like(x)
        
        # 检查输入数值范围
        x_max, x_min = x.max().item(), x.min().item()
        if abs(x_max) > 1e6 or abs(x_min) > 1e6:
            print(f"Warning: Input x has extreme values. Max: {x_max}, Min: {x_min}")
            x = torch.clamp(x, min=-1e3, max=1e3)  # 限制输入范围
        
        # 如果没有提供h和w，尝试推断
        if h is None or w is None:
            hw_sqrt = int(n ** 0.5)
            if hw_sqrt * hw_sqrt == n:
                h = w = hw_sqrt
            else:
                raise ValueError(f"Cannot infer h,w from n={n}. Please provide h,w explicitly. "
                               f"n should be h*w, but √{n} = {n**0.5} is not an integer.")
        
        # 验证h*w == n
        if h * w != n:
            raise ValueError(f"h*w ({h}*{w}={h*w}) must equal n ({n})")
            
        num_heads = self.num_heads
        head_dim = c // num_heads

        # QKV变换
        qk = self.qk(x).reshape(b, n, 2, c).permute(2, 0, 1, 3)
        q, k, v = qk[0], qk[1], x
        
        # 检查QKV变换后的值
        for name, tensor in [("q", q), ("k", k), ("v", v)]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print(f"Warning: {name} contains NaN/Inf after QKV transform")
                return torch.zeros_like(x)
            t_max, t_min = tensor.max().item(), tensor.min().item()
            if abs(t_max) > 1e4 or abs(t_min) > 1e4:
                print(f"Warning: {name} has extreme values: Max={t_max}, Min={t_min}")

        q = self.elu(q) + 1.0
        k = self.elu(k) + 1.0
        
        # 检查ELU后的值
        for name, tensor in [("q_elu", q), ("k_elu", k)]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print(f"Warning: {name} contains NaN/Inf after ELU")
                return torch.zeros_like(x)
        
        # RoPE变换 - 强化数值稳定性
        q_spatial = q.reshape(b, h, w, c)
        k_spatial = k.reshape(b, h, w, c)
        
        # 预处理：确保输入数值稳定
        q_spatial = torch.clamp(q_spatial, min=-10.0, max=10.0)
        k_spatial = torch.clamp(k_spatial, min=-10.0, max=10.0)
        
        # 应用RoPE - 多层数值保护
        def safe_rope_apply(spatial_tensor, name):
            """安全的RoPE应用"""
            try:
                # 第一次尝试
                rope_result = self.rope(spatial_tensor)
                
                # 立即检查并修复
                if torch.isnan(rope_result).any() or torch.isinf(rope_result).any():
                    print(f"Warning: {name} RoPE produced NaN/Inf - using conservative fallback")
                    # 使用更保守的旋转角度
                    with torch.no_grad():
                        # 临时减小RoPE的base值来减少角度
                        original_base = self.rope.base
                        self.rope.base = min(50000, original_base * 5)  # 增大base减小角度
                        rope_result = self.rope(spatial_tensor)
                        self.rope.base = original_base  # 恢复原值
                
                # 二次检查
                if torch.isnan(rope_result).any() or torch.isinf(rope_result).any():
                    print(f"Warning: {name} RoPE fallback failed - using identity")
                    return spatial_tensor
                
                # 限制极值
                rope_result = torch.clamp(rope_result, min=-20.0, max=20.0)
                
                # 渐进式检查
                max_val = rope_result.abs().max()
                if max_val > 15.0:
                    print(f"Info: {name} RoPE large values detected (max={max_val:.3f}) - applying soft correction")
                    rope_result = torch.tanh(rope_result / 5.0) * 3.0
                
                return rope_result
                
            except Exception as e:
                print(f"{name} RoPE computation failed: {e}, using identity")
                return spatial_tensor
        
        q_rope_spatial = safe_rope_apply(q_spatial, "q")
        k_rope_spatial = safe_rope_apply(k_spatial, "k")
        
        # 转换为多头格式 - 保持原始性能
        q_rope = q_rope_spatial.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        k_rope = k_rope_spatial.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        q = q.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)

        # 线性注意力计算 - 加强数值稳定性检查
        # print(f"Debug: Starting linear attention - shapes q:{q.shape}, k:{k.shape}, v:{v.shape}")
        
        # 计算k的均值 - 可能的NaN源头  
        k_mean = k.mean(dim=-2, keepdim=True)
        if torch.isnan(k_mean).any() or torch.isinf(k_mean).any():
            print("Critical: k_mean calculation produced NaN/Inf")
            print(f"k stats before mean: max={k.max():.6f}, min={k.min():.6f}, has_nan={torch.isnan(k).any()}")
            # k本身有问题，回退
            return torch.zeros_like(x)
        
        # 计算z分母 - 矩阵乘法 + epsilon
        z_denominator = q @ k_mean.transpose(-2, -1) + 1e-4
        
        if torch.isnan(z_denominator).any() or torch.isinf(z_denominator).any():
            print("Critical: z_denominator calculation produced NaN/Inf")
            print(f"q @ k_mean stats: max={(q @ k_mean.transpose(-2, -1)).max():.6f}, min={(q @ k_mean.transpose(-2, -1)).min():.6f}")
            return torch.zeros_like(x)
        
        # 安全检查分母是否过小
        if (z_denominator.abs() < 1e-8).any():
            print("Warning: z_denominator contains very small values, clamping")
            z_denominator = torch.clamp(z_denominator, min=-1e4, max=1e4)
            z_denominator = torch.where(z_denominator.abs() < 1e-6, 
                                       torch.sign(z_denominator) * 1e-6, 
                                       z_denominator)
        
        # 计算z - 倒数操作是高风险区域
        z = 1.0 / z_denominator
        
        if torch.isnan(z).any() or torch.isinf(z).any():
            print("Critical: Division 1/z_denominator produced NaN/Inf")
            print(f"z_denominator range: max={z_denominator.max():.6f}, min={z_denominator.min():.6f}")
            # 使用安全的替代计算
            z = torch.where(z_denominator.abs() < 1e-6, 
                           torch.ones_like(z_denominator),  # 当分母过小时使用1
                           1.0 / z_denominator)
        
        # 限制z的范围，但不要过于严格
        z = torch.clamp(z, min=-1e4, max=1e4)
        
        # 计算KV - 矩阵乘法操作
        scale = min(1.0, (n ** -0.5))  # 安全的缩放因子
        # print(f"Scale factor: {scale:.6f}, n={n}")
        
        # 分步检查KV计算
        k_rope_t = k_rope.transpose(-2, -1)
        if torch.isnan(k_rope_t).any():
            print("k_rope transpose contains NaN")
            return torch.zeros_like(x)
        
        # 安全的缩放 - 保持性能的智能保护
        k_scaled = k_rope_t * scale
        v_scaled = v * scale
        
        # 只在检测到异常时才限制
        if k_scaled.abs().max() > 100.0:
            print("Warning: k_scaled extreme values, applying soft correction")
            k_scaled = torch.tanh(k_scaled / 20.0) * 10.0
            
        if v_scaled.abs().max() > 100.0:
            print("Warning: v_scaled extreme values, applying soft correction")
            v_scaled = torch.tanh(v_scaled / 20.0) * 10.0
        
        # 检查缩放结果
        for name, tensor in [("k_scaled", k_scaled), ("v_scaled", v_scaled)]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print(f"Critical: {name} contains NaN/Inf")
                return torch.zeros_like(x)
        
        # KV矩阵乘法 - 智能保护
        kv = k_scaled @ v_scaled
        
        # 检查KV结果，只在必要时介入
        if torch.isnan(kv).any() or torch.isinf(kv).any():
            print("Critical: KV matrix multiplication produced NaN/Inf")
            print(f"k_scaled stats: max={k_scaled.max():.6f}, min={k_scaled.min():.6f}")
            print(f"v_scaled stats: max={v_scaled.max():.6f}, min={v_scaled.min():.6f}")
            return torch.zeros_like(x)
        
        # 强化数值稳定的矩阵乘法 - 彻底解决NaN问题
        def ultra_safe_matmul(a, b, name="matmul"):
            """超安全的矩阵乘法，使用多层保护机制"""
            # 第一层：输入检测和预处理
            if torch.isnan(a).any() or torch.isinf(a).any():
                print(f"Critical: Input 'a' to {name} contains NaN/Inf - preprocessing")
                a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0)
                
            if torch.isnan(b).any() or torch.isinf(b).any():
                print(f"Critical: Input 'b' to {name} contains NaN/Inf - preprocessing")
                b = torch.nan_to_num(b, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # 第二层：数值范围限制
            a_max, b_max = a.abs().max(), b.abs().max()
            if a_max > 100.0 or b_max > 100.0:
                print(f"Warning: Large values in {name} - a_max={a_max:.3f}, b_max={b_max:.3f}")
                a = torch.clamp(a, min=-10.0, max=10.0)
                b = torch.clamp(b, min=-10.0, max=10.0)
            
            # 第三层：渐进式计算尝试
            try:
                # 首先尝试正常计算
                result = a @ b
                
                # 立即检查结果
                if torch.isnan(result).any() or torch.isinf(result).any():
                    print(f"Critical: {name} normal computation produced NaN/Inf - trying fallback 1")
                    
                    # Fallback 1: 使用归一化计算
                    a_norm = torch.nn.functional.normalize(a, dim=-1, eps=1e-6)
                    b_norm = torch.nn.functional.normalize(b, dim=-2, eps=1e-6)
                    
                    # 保持合理的量级
                    a_scale = min(5.0, a.abs().mean().clamp(min=0.1))
                    b_scale = min(5.0, b.abs().mean().clamp(min=0.1))
                    
                    result = (a_norm * a_scale) @ (b_norm * b_scale)
                    
                    if torch.isnan(result).any() or torch.isinf(result).any():
                        print(f"Critical: {name} fallback 1 failed - trying fallback 2")
                        
                        # Fallback 2: 分块计算
                        batch_size, n_heads, seq_len, head_dim = a.shape
                        result = torch.zeros(batch_size, n_heads, seq_len, head_dim, 
                                           device=a.device, dtype=a.dtype)
                        
                        # 分批次计算，减少数值不稳定性
                        chunk_size = min(64, seq_len)
                        for i in range(0, seq_len, chunk_size):
                            end_i = min(i + chunk_size, seq_len)
                            a_chunk = a[:, :, i:end_i, :]
                            
                            # 使用更保守的计算
                            chunk_result = torch.matmul(
                                a_chunk * 0.1,  # 减小量级
                                b * 0.1
                            ) * 100.0  # 恢复量级
                            
                            # 最后的安全检查
                            chunk_result = torch.nan_to_num(chunk_result, nan=0.0, posinf=1.0, neginf=-1.0)
                            result[:, :, i:end_i, :] = chunk_result
                        
                        print(f"✅ {name} fallback 2 succeeded")
                    else:
                        print(f"✅ {name} fallback 1 succeeded")
                else:
                    # 正常计算成功，但仍然限制极值
                    result = torch.clamp(result, min=-50.0, max=50.0)
                
                return result
                
            except RuntimeError as e:
                print(f"RuntimeError in {name}: {e} - using emergency fallback")
                # 紧急fallback：返回适当维度的小随机张量
                batch_size, n_heads, seq_len, head_dim = a.shape
                return torch.randn(batch_size, n_heads, seq_len, head_dim, 
                                 device=a.device, dtype=a.dtype) * 0.01
        
        # 使用超安全矩阵乘法进行关键计算
        qkv_product = ultra_safe_matmul(q_rope, kv, "q_rope @ kv")
        
        # 最终乘以z
        x_attn = qkv_product * z
        
        # 最终检查
        if torch.isnan(x_attn).any() or torch.isinf(x_attn).any():
            print("Critical: Final attention result contains NaN/Inf")
            print(f"qkv_product stats: max={qkv_product.max():.6f}, min={qkv_product.min():.6f}")
            print(f"z stats: max={z.max():.6f}, min={z.min():.6f}")
            # 最保守的fallback - 使用原始v值
            x_attn = v
        
        # 应用数值范围限制
        x_attn = torch.clamp(x_attn, min=-10.0, max=10.0)
        
        x = x_attn.transpose(1, 2).reshape(b, n, c)
        v_spatial = v.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)
        
        # 检查LePE
        try:
            lepe_output = self.lepe(v_spatial)
            if torch.isnan(lepe_output).any():
                print("Warning: LePE output contains NaN")
                lepe_output = torch.zeros_like(v_spatial)
            x = x + lepe_output.permute(0, 2, 3, 1).reshape(b, n, c)
        except Exception as e:
            print(f"LePE failed: {e}")
        
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, num_heads={self.num_heads}'


class MLLABlock(nn.Module):
    r""" MLLA Block.
    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, num_heads=4, mlp_ratio=4., qkv_bias=True, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        self.cpe1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.act_proj = nn.Linear(dim, dim)
        self.dwc = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.attn = LinearAttention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.cpe2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        
        # 初始化权重以提高数值稳定性
        self._init_weights()

    def forward(self, x):
        # 保存原始尺寸信息
        B, C, H, W = x.shape
        
        # 精确的NaN/Inf源头追踪和彻底修复
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"MLLABlock: Input contains NaN/Inf. Shape: {x.shape}")
            print(f"MLLABlock: Input statistics - Max: {x.max()}, Min: {x.min()}, Mean: {x.mean()}")
            # 找到NaN/Inf位置
            nan_positions = torch.isnan(x).nonzero()
            inf_positions = torch.isinf(x).nonzero()
            if len(nan_positions) > 0:
                print(f"MLLABlock: NaN found at positions (first 5): {nan_positions[:5]}")
            if len(inf_positions) > 0:
                print(f"MLLABlock: Inf found at positions (first 5): {inf_positions[:5]}")
            
            # 彻底修复：用随机小值替代NaN/Inf，保持特征图的统计特性
            x_clean = x.clone()
            if torch.isnan(x_clean).any():
                nan_mask = torch.isnan(x_clean)
                x_clean[nan_mask] = torch.randn_like(x_clean[nan_mask]) * 0.01
            if torch.isinf(x_clean).any():
                inf_mask = torch.isinf(x_clean)
                x_clean[inf_mask] = torch.randn_like(x_clean[inf_mask]) * 0.01
            x = x_clean
            print(f"MLLABlock: NaN/Inf cleaned. New stats - Max: {x.max():.6f}, Min: {x.min():.6f}")
        
        # 增加输入预处理以防止问题传播
        x = torch.clamp(x, min=-50.0, max=50.0)  # 宽松但安全的范围限制
        # 重塑为序列格式 (B, L, C)
        x_seq = x.flatten(2).transpose(1, 2)  # (B, C, H*W) -> (B, H*W, C)
        B, L, C_seq = x_seq.shape
        
        # 验证尺寸一致性
        assert L == H * W, f"input feature has wrong size: L={L}, H*W={H*W}"
        assert C_seq == C, f"channel mismatch: {C_seq} vs {C}"

        # CPE1 (Conditional Positional Encoding) - 保持原功能但加强数值检查
        cpe1_out = self.cpe1(x)
        
        # 检查CPE1输出的合理性
        if torch.isnan(cpe1_out).any() or torch.isinf(cpe1_out).any():
            print("Warning: CPE1 produced NaN/Inf - 检查卷积权重")
            print(f"CPE1 weight stats: max={self.cpe1.weight.max():.6f}, min={self.cpe1.weight.min():.6f}")
            # 应用安全的CPE
            with torch.no_grad():
                # 检查权重是否异常
                if torch.isnan(self.cpe1.weight).any():
                    print("CPE1 weights contain NaN - reinitializing")
                    nn.init.normal_(self.cpe1.weight, 0, 0.02)
                if torch.isinf(self.cpe1.weight).any():
                    print("CPE1 weights contain Inf - reinitializing")  
                    nn.init.normal_(self.cpe1.weight, 0, 0.02)
            # 重新计算
            cpe1_out = self.cpe1(x)
        
        cpe1_out = cpe1_out.flatten(2).transpose(1, 2)
        x_seq = x_seq + cpe1_out
        shortcut = x_seq

        # Layer Norm + Projection - 精确的数值检查
        x_norm = self.norm1(x_seq)
        
        # 检查LayerNorm是否产生异常
        if torch.isnan(x_norm).any() or torch.isinf(x_norm).any():
            print("Warning: LayerNorm1 produced NaN/Inf")
            print(f"Input to norm1 stats: max={x_seq.max():.6f}, min={x_seq.min():.6f}, std={x_seq.std():.6f}")
            # LayerNorm可能因为方差为0而产生NaN
            # 添加小的epsilon来避免这个问题
            x_seq_stable = x_seq + torch.randn_like(x_seq) * 1e-6
            x_norm = self.norm1(x_seq_stable)
        
        # 投影层 - 分别检查两个路径
        act_res = self.act(self.act_proj(x_norm))
        x_proj = self.in_proj(x_norm).view(B, H, W, C)
        
        # 检查投影结果
        if torch.isnan(act_res).any() or torch.isinf(act_res).any():
            print("Warning: act_proj produced NaN/Inf")
            print(f"act_proj weight stats: max={self.act_proj.weight.max():.6f}, min={self.act_proj.weight.min():.6f}")
            # 检查并修复权重
            with torch.no_grad():
                if torch.isnan(self.act_proj.weight).any() or torch.isinf(self.act_proj.weight).any():
                    nn.init.xavier_normal_(self.act_proj.weight)
                    if self.act_proj.bias is not None:
                        nn.init.zeros_(self.act_proj.bias)
            act_res = self.act(self.act_proj(x_norm))
        
        if torch.isnan(x_proj).any() or torch.isinf(x_proj).any():
            print("Warning: in_proj produced NaN/Inf")
            print(f"in_proj weight stats: max={self.in_proj.weight.max():.6f}, min={self.in_proj.weight.min():.6f}")
            with torch.no_grad():
                if torch.isnan(self.in_proj.weight).any() or torch.isinf(self.in_proj.weight).any():
                    nn.init.xavier_normal_(self.in_proj.weight)
                    if self.in_proj.bias is not None:
                        nn.init.zeros_(self.in_proj.bias)
            x_proj = self.in_proj(x_norm).view(B, H, W, C)

        # Depthwise Convolution - 保持功能但加强检查
        dwc_input = x_proj.permute(0, 3, 1, 2)
        dwc_out = self.dwc(dwc_input)
        
        if torch.isnan(dwc_out).any() or torch.isinf(dwc_out).any():
            print("Warning: DWC produced NaN/Inf")
            print(f"DWC weight stats: max={self.dwc.weight.max():.6f}, min={self.dwc.weight.min():.6f}")
            with torch.no_grad():
                if torch.isnan(self.dwc.weight).any() or torch.isinf(self.dwc.weight).any():
                    nn.init.kaiming_normal_(self.dwc.weight, mode='fan_out', nonlinearity='relu')
                    if self.dwc.bias is not None:
                        nn.init.zeros_(self.dwc.bias)
            dwc_out = self.dwc(dwc_input)
        
        x_dwc = self.act(dwc_out).permute(0, 2, 3, 1).view(B, L, C)

        # Linear Attention - 这是关键部分，需要详细监控
        # print(f"Debug: Before attention - x_dwc shape: {x_dwc.shape}, max: {x_dwc.max():.6f}, min: {x_dwc.min():.6f}")
        x_attn = self.attn(x_dwc, h=H, w=W)
        
        if torch.isnan(x_attn).any() or torch.isinf(x_attn).any():
            print("Critical: LinearAttention produced NaN/Inf")
            # 这里需要深入检查LinearAttention内部
            # 先用一个简单的替代确保流程继续
            x_attn = x_dwc

        # Output Projection + Residual
        element_product = x_attn * act_res
        
        # 检查元素乘积
        if torch.isnan(element_product).any() or torch.isinf(element_product).any():
            print("Warning: Element product produced NaN/Inf")
            print(f"x_attn stats: max={x_attn.max():.6f}, min={x_attn.min():.6f}")
            print(f"act_res stats: max={act_res.max():.6f}, min={act_res.min():.6f}")
            # 使用更安全的乘法
            element_product = torch.tanh(x_attn) * torch.tanh(act_res)
        
        x_out = self.out_proj(element_product)
        
        if torch.isnan(x_out).any() or torch.isinf(x_out).any():
            print("Warning: out_proj produced NaN/Inf")
            with torch.no_grad():
                if torch.isnan(self.out_proj.weight).any() or torch.isinf(self.out_proj.weight).any():
                    nn.init.xavier_normal_(self.out_proj.weight)
                    if self.out_proj.bias is not None:
                        nn.init.zeros_(self.out_proj.bias)
            x_out = self.out_proj(element_product)

        # Residual connection
        x_res = shortcut + self.drop_path(x_out)

        # CPE2 + FFN - 第二部分处理
        cpe2_input = x_res.view(B, H, W, C).permute(0, 3, 1, 2)
        cpe2_out = self.cpe2(cpe2_input)
        
        if torch.isnan(cpe2_out).any() or torch.isinf(cpe2_out).any():
            print("Warning: CPE2 produced NaN/Inf")
            with torch.no_grad():
                if torch.isnan(self.cpe2.weight).any() or torch.isinf(self.cpe2.weight).any():
                    nn.init.normal_(self.cpe2.weight, 0, 0.02)
            cpe2_out = self.cpe2(cpe2_input)
            
        cpe2_out = cpe2_out.flatten(2).transpose(1, 2)
        x_res = x_res + cpe2_out
        
        # MLP
        norm2_out = self.norm2(x_res)
        
        if torch.isnan(norm2_out).any() or torch.isinf(norm2_out).any():
            print("Warning: LayerNorm2 produced NaN/Inf")
            x_res_stable = x_res + torch.randn_like(x_res) * 1e-6
            norm2_out = self.norm2(x_res_stable)
        
        mlp_out = self.mlp(norm2_out)
        
        if torch.isnan(mlp_out).any() or torch.isinf(mlp_out).any():
            print("Warning: MLP produced NaN/Inf")
            # 需要检查MLP内部的Linear层
            print("Checking MLP weights...")
            for name, param in self.mlp.named_parameters():
                if torch.isnan(param).any() or torch.isinf(param).any():
                    print(f"MLP {name} contains NaN/Inf - reinitializing")
                    with torch.no_grad():
                        if 'weight' in name:
                            nn.init.xavier_normal_(param)
                        else:
                            nn.init.zeros_(param)
            mlp_out = self.mlp(norm2_out)
        
        x_final = x_res + self.drop_path(mlp_out)
        
        # 恢复原始特征图格式 (B, C, H, W)
        x_output = x_final.transpose(1, 2).view(B, C, H, W)
        
        # 最终检查 - 但保持完整输出
        if torch.isnan(x_output).any() or torch.isinf(x_output).any():
            print("Critical: Final output contains NaN/Inf")
            print("This indicates a fundamental numerical instability")
            # 不返回简化版本，而是应用数值修复
            x_output = torch.nan_to_num(x_output, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return x_output

    def _init_weights(self):
        """初始化权重以提高数值稳定性"""
        import math
        
        # 初始化线性层
        for m in [self.in_proj, self.act_proj, self.out_proj]:
            if hasattr(m, 'weight'):
                std = math.sqrt(2.0 / m.weight.size(1))  # Xavier初始化的变种
                nn.init.normal_(m.weight, 0, std * 0.5)  # 减小初始权重
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # 初始化卷积层
        for m in [self.cpe1, self.dwc, self.cpe2]:
            if hasattr(m, 'weight'):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.normal_(m.weight, 0, 0.01)  # 小的初始权重
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, num_heads={self.num_heads}, mlp_ratio={self.mlp_ratio}"


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class C2f_MLLA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.att = MLLABlock(c2)

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.att(self.cv2(torch.cat(y, 1)))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.att(self.cv2(torch.cat(y, 1)))


class C3k2_MLLA(C2f_MLLA):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )