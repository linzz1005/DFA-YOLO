"""
LSKNet (Large Selective Kernel) Attention for Knowledge Distillation
将Large Selective Kernel注意力机制集成到YOLOv11的知识蒸馏框架中
基于论文: "Large Selective Kernel Network for Remote Sensing Object Detection" (arXiv 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import logging
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("LSK蒸馏")


class LSKblock(nn.Module):
    """
    Large Selective Kernel Block - LSK注意力的核心模块
    实现了动态大选择性核机制，能够根据输入特征自适应选择合适的感受野
    """
    def __init__(self, dim, kernel_size=5, spatial_kernel=7, dilation=3):
        """
        Parameters
        ----------
        dim: 输入通道数
        kernel_size: 标准卷积核大小
        spatial_kernel: 空间注意力卷积核大小
        dilation: 膨胀卷积的膨胀率
        """
        super().__init__()
        self.dim = dim
        
        # 标准卷积分支
        self.conv0 = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size//2, groups=dim)
        
        # 大核空间卷积分支 (核心创新)
        self.conv_spatial = nn.Conv2d(
            dim, dim, spatial_kernel, 
            stride=1, padding=spatial_kernel//2 + (dilation-1)*spatial_kernel//2, 
            groups=dim, dilation=dilation
        )
        
        # 通道降维
        self.conv1 = nn.Conv2d(dim, dim//2, 1)
        self.conv2 = nn.Conv2d(dim, dim//2, 1)
        
        # 空间注意力压缩
        self.conv_squeeze = nn.Conv2d(2, 2, spatial_kernel, padding=spatial_kernel//2)
        
        # 最终输出
        self.conv = nn.Conv2d(dim//2, dim, 1)
        
        # 初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):   
        # 标准卷积分支
        attn1 = self.conv0(x)
        
        # 大核空间卷积分支
        attn2 = self.conv_spatial(attn1)

        # 通道降维
        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)
        
        # 拼接特征
        attn = torch.cat([attn1, attn2], dim=1)
        
        # 空间注意力机制
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)
        
        # 生成空间权重
        sig = self.conv_squeeze(agg).sigmoid()
        
        # 选择性特征融合
        attn = attn1 * sig[:,0,:,:].unsqueeze(1) + attn2 * sig[:,1,:,:].unsqueeze(1)
        
        # 最终输出
        attn = self.conv(attn)
        
        # 残差连接
        return x * attn


class LSKAttention(nn.Module):
    """
    完整的LSK注意力模块
    包含投影、激活、空间门控等完整流程
    """
    def __init__(self, dim, kernel_size=5, spatial_kernel=7, dilation=3):
        super().__init__()
        
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LSKblock(dim, kernel_size, spatial_kernel, dilation)
        self.proj_2 = nn.Conv2d(dim, dim, 1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x):
        shortcut = x.clone()
        
        # 第一次投影
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # LSK空间门控
        x = self.spatial_gating_unit(x)
        
        # 第二次投影
        x = self.proj_2(x)
        
        # 残差连接
        return x + shortcut


class MultiScaleLSKAttention(nn.Module):
    """
    多尺度LSK注意力模块
    在不同尺度上应用LSK注意力，增强多尺度特征提取能力
    """
    def __init__(self, dim, scales=None):
        super().__init__()
        if scales is None:
            scales = [(5, 7, 1), (5, 7, 3), (7, 9, 3)]  # (kernel_size, spatial_kernel, dilation)
        
        self.scales = scales
        self.lsk_modules = nn.ModuleList([
            LSKAttention(dim, k, s, d) for k, s, d in scales
        ])
        
        # 特征融合
        self.fusion = nn.Conv2d(dim * len(scales), dim, 1)
        self.norm = nn.BatchNorm2d(dim)
    
    def forward(self, x):
        # 多尺度LSK特征
        scale_features = []
        for lsk_module in self.lsk_modules:
            scale_features.append(lsk_module(x))
        
        # 特征拼接
        fused = torch.cat(scale_features, dim=1)
        
        # 特征融合
        out = self.fusion(fused)
        out = self.norm(out)
        
        return out


class LSKDistillationLoss(nn.Module):
    """
    LSK注意力增强的蒸馏损失
    结合LSK注意力机制的特征蒸馏损失计算
    """
    def __init__(self, alpha=0.4, temperature=4.0, lsk_config=None):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.lsk_config = lsk_config or {}
        
        # LSK注意力损失权重
        self.lsk_loss_weight = self.lsk_config.get('loss_weight', 0.06)
        self.spatial_weight = self.lsk_config.get('spatial_weight', 0.3)
        
        # 基础蒸馏损失
        self.base_loss = YOLOv8DistillationLoss(alpha, temperature)
        
        # 距离度量
        self.mse_loss = nn.MSELoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        
        # 统计信息
        self.stats = {
            'total_loss': [],
            'lsk_attention_loss': [],
            'spatial_loss': [],
            'base_loss': []
        }
    
    def compute_lsk_attention_loss(self, student_features, teacher_features, lsk_attention_maps):
        """
        计算LSK注意力相关的蒸馏损失
        
        Args:
            student_features: 学生网络特征 [B, C, H, W]
            teacher_features: 教师网络特征 [B, C, H, W]
            lsk_attention_maps: LSK注意力图 [B, C, H, W]
        """
        losses = {}
        
        # 特征对齐
        if student_features.shape != teacher_features.shape:
            student_features = F.adaptive_avg_pool2d(student_features, teacher_features.shape[2:])
        
        # LSK加权的特征蒸馏损失
        weighted_student = student_features * lsk_attention_maps
        weighted_teacher = teacher_features * lsk_attention_maps
        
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
        
        # 空间一致性损失
        spatial_loss = self.compute_spatial_consistency_loss(
            weighted_student, weighted_teacher
        )
        
        losses['mse'] = mse_loss
        losses['kl'] = kl_loss
        losses['spatial'] = spatial_loss
        
        return losses
    
    def compute_spatial_consistency_loss(self, student_feat, teacher_feat):
        """
        计算空间一致性损失
        确保学生网络的空间注意力模式与教师网络一致
        """
        # 空间注意力图
        student_spatial = torch.mean(student_feat, dim=1, keepdim=True)  # [B, 1, H, W]
        teacher_spatial = torch.mean(teacher_feat, dim=1, keepdim=True)  # [B, 1, H, W]
        
        # 归一化
        student_spatial = F.softmax(student_spatial.view(student_spatial.size(0), -1), dim=1)
        teacher_spatial = F.softmax(teacher_spatial.view(teacher_spatial.size(0), -1), dim=1)
        
        # KL散度
        student_spatial_log = F.log_softmax(student_spatial, dim=1)
        spatial_loss = self.kl_loss(student_spatial_log, teacher_spatial)
        
        return spatial_loss
    
    def forward(self, student_outputs, teacher_outputs, targets=None, lsk_features=None):
        """
        前向传播计算总损失
        
        Args:
            student_outputs: 学生网络输出
            teacher_outputs: 教师网络输出  
            targets: 目标标签
            lsk_features: LSK注意力特征字典
                - 'attention_maps': 注意力图
                - 'student_features': 学生特征
                - 'teacher_features': 教师特征
        """
        # 基础蒸馏损失
        base_loss = self.base_loss(student_outputs, teacher_outputs, targets)
        
        total_loss = base_loss
        
        # LSK注意力损失
        if lsk_features is not None:
            attention_maps = lsk_features.get('attention_maps')
            student_features = lsk_features.get('student_features')
            teacher_features = lsk_features.get('teacher_features')
            
            if all(x is not None for x in [attention_maps, student_features, teacher_features]):
                # 计算LSK注意力损失
                lsk_losses = self.compute_lsk_attention_loss(
                    student_features, teacher_features, attention_maps
                )
                
                # 加权求和
                lsk_attention_loss = (
                    lsk_losses['mse'] + 
                    lsk_losses['kl'] + 
                    self.spatial_weight * lsk_losses['spatial']
                )
                
                total_loss += self.lsk_loss_weight * lsk_attention_loss
                
                # 记录统计信息
                self.stats['lsk_attention_loss'].append(lsk_attention_loss.item())
                self.stats['spatial_loss'].append(lsk_losses['spatial'].item())
        
        # 记录总损失
        self.stats['total_loss'].append(total_loss.item())
        self.stats['base_loss'].append(base_loss.item())
        
        return total_loss


def setup_lsk_attention(model, lsk_config):
    """
    为模型设置LSK注意力模块
    
    Args:
        model: YOLO模型
        lsk_config: LSK配置参数
    
    Returns:
        配置后的模型和LSK注意力模块字典
    """
    logger.info("正在设置LSK注意力模块...")
    
    lsk_modules = {}
    
    # 获取LSK配置参数
    use_large_kernel = lsk_config.get('use_large_kernel', True)
    use_selective = lsk_config.get('use_selective', True)
    use_multiscale = lsk_config.get('use_multiscale', False)
    
    kernel_sizes = lsk_config.get('kernel_sizes', [5, 7])
    dilation_rates = lsk_config.get('dilation_rates', [1, 3])
    spatial_kernel = lsk_config.get('spatial_kernel', 7)
    
    # 遍历模型的backbone层
    for name, module in model.model.named_modules():
        if hasattr(module, 'cv2') and hasattr(module.cv2, 'conv'):  # 找到卷积层
            in_channels = module.cv2.conv.in_channels
            
            # 为合适的层添加LSK注意力
            if in_channels >= 128:  # 只为较大的特征图添加注意力
                if use_multiscale:
                    # 多尺度LSK注意力
                    scales = [(k, spatial_kernel, d) for k in kernel_sizes for d in dilation_rates]
                    lsk_attention = MultiScaleLSKAttention(in_channels, scales)
                else:
                    # 单尺度LSK注意力
                    lsk_attention = LSKAttention(
                        in_channels, 
                        kernel_sizes[0] if kernel_sizes else 5,
                        spatial_kernel,
                        dilation_rates[0] if dilation_rates else 1
                    )
                
                # 注册LSK模块
                lsk_modules[name] = lsk_attention
                
                logger.info(f"为层 {name} (channels={in_channels}) 添加LSK注意力")
    
    # 将LSK模块移到合适的设备
    device = next(model.parameters()).device
    for name, lsk_module in lsk_modules.items():
        lsk_modules[name] = lsk_module.to(device)
    
    logger.info(f"LSK注意力设置完成，共添加 {len(lsk_modules)} 个LSK模块")
    
    return model, lsk_modules


def create_lsk_distillation_loss(config):
    """
    创建LSK蒸馏损失函数
    
    Args:
        config: 配置字典
    
    Returns:
        LSK蒸馏损失实例
    """
    distill_config = config.get('distillation', {})
    lsk_config = distill_config.get('lsk_attention', {})
    
    loss = LSKDistillationLoss(
        alpha=distill_config.get('alpha', 0.4),
        temperature=distill_config.get('temperature', 4.0),
        lsk_config=lsk_config
    )
    
    logger.info("LSK蒸馏损失函数创建完成")
    logger.info(f"Alpha: {distill_config.get('alpha', 0.4)}")
    logger.info(f"Temperature: {distill_config.get('temperature', 4.0)}")
    logger.info(f"LSK损失权重: {lsk_config.get('loss_weight', 0.06)}")
    
    return loss


def apply_lsk_attention_to_features(features, lsk_modules):
    """
    将LSK注意力应用到特征图上
    
    Args:
        features: 输入特征图字典
        lsk_modules: LSK注意力模块字典
    
    Returns:
        增强后的特征图和注意力图
    """
    enhanced_features = {}
    attention_maps = {}
    
    for layer_name, feature in features.items():
        if layer_name in lsk_modules:
            lsk_module = lsk_modules[layer_name]
            
            # 应用LSK注意力
            enhanced_feature = lsk_module(feature)
            
            # 生成注意力图
            attention_map = enhanced_feature - feature  # 注意力差值
            attention_map = torch.sigmoid(attention_map)  # 归一化到[0,1]
            
            enhanced_features[layer_name] = enhanced_feature
            attention_maps[layer_name] = attention_map
        else:
            enhanced_features[layer_name] = feature
    
    return enhanced_features, attention_maps


# 性能统计函数
def log_lsk_performance_stats(loss_fn, epoch, batch_idx, total_batches):
    """记录LSK性能统计信息"""
    if hasattr(loss_fn, 'stats') and batch_idx % 100 == 0:
        stats = loss_fn.stats
        
        if stats['total_loss']:
            avg_total = sum(stats['total_loss'][-100:]) / len(stats['total_loss'][-100:])
            avg_base = sum(stats['base_loss'][-100:]) / len(stats['base_loss'][-100:])
            
            logger.info(f"Epoch [{epoch}] Batch [{batch_idx}/{total_batches}]")
            logger.info(f"  平均总损失: {avg_total:.4f}")
            logger.info(f"  平均基础损失: {avg_base:.4f}")
            
            if stats['lsk_attention_loss']:
                avg_lsk = sum(stats['lsk_attention_loss'][-100:]) / len(stats['lsk_attention_loss'][-100:])
                logger.info(f"  平均LSK注意力损失: {avg_lsk:.4f}")
            
            if stats['spatial_loss']:
                avg_spatial = sum(stats['spatial_loss'][-100:]) / len(stats['spatial_loss'][-100:])
                logger.info(f"  平均空间一致性损失: {avg_spatial:.4f}")


if __name__ == "__main__":
    # 测试LSK注意力模块
    print("测试LSK注意力模块...")
    
    # 创建测试输入
    batch_size, channels, height, width = 2, 256, 32, 32
    x = torch.randn(batch_size, channels, height, width)
    
    # 测试LSKblock
    print("测试LSKblock...")
    lsk_block = LSKblock(channels)
    output = lsk_block(x)
    print(f"LSKblock输入形状: {x.shape}, 输出形状: {output.shape}")
    
    # 测试LSKAttention
    print("测试LSKAttention...")
    lsk_attention = LSKAttention(channels)
    output = lsk_attention(x)
    print(f"LSKAttention输入形状: {x.shape}, 输出形状: {output.shape}")
    
    # 测试MultiScaleLSKAttention
    print("测试MultiScaleLSKAttention...")
    ms_lsk = MultiScaleLSKAttention(channels)
    output = ms_lsk(x)
    print(f"MultiScaleLSKAttention输入形状: {x.shape}, 输出形状: {output.shape}")
    
    # 测试LSK蒸馏损失
    print("测试LSKDistillationLoss...")
    loss_fn = LSKDistillationLoss(alpha=0.4, temperature=4.0)
    
    # 模拟学生和教师输出
    student_out = torch.randn(2, 1000)
    teacher_out = torch.randn(2, 1000)
    
    # 模拟LSK特征
    lsk_features = {
        'attention_maps': torch.sigmoid(torch.randn_like(x)),
        'student_features': x,
        'teacher_features': x + 0.1 * torch.randn_like(x)
    }
    
    loss = loss_fn(student_out, teacher_out, lsk_features=lsk_features)
    print(f"LSK蒸馏损失: {loss.item():.4f}")
    
    print("LSK注意力模块测试完成！")






































