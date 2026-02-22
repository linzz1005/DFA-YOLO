"""
GENet (Gather-Excite) Attention for Knowledge Distillation
将Gather-Excite注意力机制集成到YOLOv11的知识蒸馏框架中
基于论文: "Gather-Excite: Exploiting Feature Context in Convolutional Neural Networks" (NeurIPS 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import logging
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("GENet蒸馏")


class GatherExciteLayer(nn.Module):
    """
    Gather-Excite注意力层
    实现了GENet论文中的Gather-Excite机制
    """
    def __init__(self, in_channels, gather_size=None, excite_size=None, extent=0, extra_params=True):
        """
        Parameters
        ----------
        in_channels: 输入通道数
        gather_size: gather操作的输出大小，默认为spatial size
        excite_size: excite操作的输出大小，默认等于gather_size
        extent: 是否使用扩展模式
        extra_params: 是否使用额外参数
        """
        super(GatherExciteLayer, self).__init__()
        self.in_channels = in_channels
        self.gather_size = gather_size
        self.excite_size = excite_size or gather_size
        self.extent = extent
        self.extra_params = extra_params
        
        # Gather操作：将空间信息聚合
        if gather_size is not None:
            self.gather = nn.Conv2d(in_channels, gather_size, kernel_size=1)
        else:
            self.gather = nn.AdaptiveAvgPool2d(1)  # 简化版本，使用全局平均池化
            
        # Excite操作：生成注意力权重
        if self.excite_size:
            self.excite = nn.Sequential(
                nn.Linear(gather_size if gather_size else in_channels, self.excite_size),
                nn.ReLU(inplace=True),
                nn.Linear(self.excite_size, in_channels),
                nn.Sigmoid()
            )
        else:
            self.excite = nn.Sequential(
                nn.Linear(gather_size if gather_size else in_channels, in_channels // 16),
                nn.ReLU(inplace=True),
                nn.Linear(in_channels // 16, in_channels),
                nn.Sigmoid()
            )
            
        print(f"[GE注意力层] 创建完成: in_channels={in_channels}, gather_size={gather_size}, excite_size={self.excite_size}")

    def forward(self, x):
        """
        前向传播
        x: [B, C, H, W]
        """
        batch_size, channels, height, width = x.size()
        
        # Gather操作
        if hasattr(self.gather, 'weight'):  # Conv2d
            gathered = self.gather(x)  # [B, gather_size, H, W]
            gathered = F.adaptive_avg_pool2d(gathered, 1)  # [B, gather_size, 1, 1]
            gathered = gathered.view(batch_size, -1)  # [B, gather_size]
        else:  # AdaptiveAvgPool2d
            gathered = self.gather(x)  # [B, C, 1, 1]
            gathered = gathered.view(batch_size, -1)  # [B, C]
        
        # Excite操作：生成通道注意力权重
        excitation = self.excite(gathered)  # [B, C]
        excitation = excitation.view(batch_size, channels, 1, 1)  # [B, C, 1, 1]
        
        # 应用注意力权重
        output = x * excitation
        return output


class SpatialGatherExciteLayer(nn.Module):
    """
    空间Gather-Excite层，处理空间维度的注意力
    """
    def __init__(self, in_channels, spatial_size=7):
        super(SpatialGatherExciteLayer, self).__init__()
        self.in_channels = in_channels
        self.spatial_size = spatial_size
        
        # 空间聚合
        self.spatial_gather = nn.Conv2d(in_channels, 1, kernel_size=1)
        
        # 空间激励
        self.spatial_excite = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=spatial_size, padding=spatial_size//2),
            nn.Sigmoid()
        )
        
        print(f"[空间GE层] 创建完成: in_channels={in_channels}, spatial_size={spatial_size}")

    def forward(self, x):
        """
        前向传播
        x: [B, C, H, W]
        """
        batch_size, channels, height, width = x.size()
        
        # 空间聚合
        spatial_context = self.spatial_gather(x)  # [B, 1, H, W]
        
        # 空间激励
        spatial_attention = self.spatial_excite(spatial_context)  # [B, 1, H, W]
        
        # 应用空间注意力
        output = x * spatial_attention
        return output


class MultiScaleGELayer(nn.Module):
    """
    多尺度Gather-Excite层
    """
    def __init__(self, in_channels, scales=[1, 3, 5]):
        super(MultiScaleGELayer, self).__init__()
        self.in_channels = in_channels
        self.scales = scales
        
        # 为每个尺度创建GE层
        self.ge_layers = nn.ModuleList([
            GatherExciteLayer(in_channels, gather_size=in_channels//len(scales))
            for _ in scales
        ])
        
        # 融合不同尺度的特征
        self.fusion = nn.Conv2d(in_channels * len(scales), in_channels, kernel_size=1)
        
        print(f"[多尺度GE层] 创建完成: in_channels={in_channels}, scales={scales}")

    def forward(self, x):
        """
        前向传播
        """
        # 应用不同尺度的GE层
        multi_scale_feats = []
        for i, ge_layer in enumerate(self.ge_layers):
            # 可以在这里添加不同尺度的处理
            feat = ge_layer(x)
            multi_scale_feats.append(feat)
        
        # 融合多尺度特征
        combined = torch.cat(multi_scale_feats, dim=1)
        output = self.fusion(combined)
        
        return output


class GENetAttentionDistillationLoss(YOLOv8DistillationLoss):
    """
    GENet注意力增强的蒸馏损失
    """
    def __init__(self, teacher_config, student_config, genet_config=None):
        super().__init__(teacher_config, student_config)
        self.logger = logging.getLogger("GENetAttention")
        
        # GENet配置
        self.genet_config = genet_config or {}
        self.use_channel_ge = self.genet_config.get('use_channel_ge', True)
        self.use_spatial_ge = self.genet_config.get('use_spatial_ge', False)
        self.use_multiscale_ge = self.genet_config.get('use_multiscale_ge', False)
        self.ge_loss_weight = self.genet_config.get('loss_weight', 0.05)
        
        # 创建GE层字典
        self.ge_layers = {}
        
        self.logger.info(f"GENet注意力蒸馏损失初始化完成")
        self.logger.info(f"配置: channel_ge={self.use_channel_ge}, spatial_ge={self.use_spatial_ge}")
        self.logger.info(f"配置: multiscale_ge={self.use_multiscale_ge}, loss_weight={self.ge_loss_weight}")

    def _get_or_create_ge_layer(self, channels, layer_name, device):
        """获取或创建GE层"""
        if layer_name not in self.ge_layers:
            if self.use_multiscale_ge:
                ge_layer = MultiScaleGELayer(channels)
            elif self.use_spatial_ge:
                ge_layer = SpatialGatherExciteLayer(channels)
            else:
                ge_layer = GatherExciteLayer(channels)
            
            # 移动到正确的设备
            self.ge_layers[layer_name] = ge_layer.to(device)
            self.logger.info(f"创建GE层: {layer_name}, 通道数: {channels}")
        
        return self.ge_layers[layer_name]

    def _apply_ge_attention(self, student_feat, teacher_feat, layer_idx):
        """应用GE注意力机制"""
        try:
            device = student_feat.device
            channels = student_feat.shape[1]
            layer_name = f"ge_layer_{layer_idx}_{channels}"
            
            # 获取或创建GE层
            ge_layer = self._get_or_create_ge_layer(channels, layer_name, device)
            
            # 应用GE注意力
            enhanced_student = ge_layer(student_feat)
            enhanced_teacher = ge_layer(teacher_feat.detach())
            
            return enhanced_student, enhanced_teacher
            
        except Exception as e:
            self.logger.error(f"应用GE注意力时出错 (层 {layer_idx}): {str(e)}")
            return student_feat, teacher_feat

    def _compute_ge_attention_loss(self, enhanced_student, enhanced_teacher):
        """计算GE注意力损失"""
        try:
            # 特征归一化
            enhanced_student_norm = feature_norm(enhanced_student)
            enhanced_teacher_norm = feature_norm(enhanced_teacher)
            
            # 计算MSE损失
            mse_loss = F.mse_loss(enhanced_student_norm, enhanced_teacher_norm)
            
            # 计算余弦相似度损失
            cos_sim = F.cosine_similarity(
                enhanced_student_norm.view(enhanced_student_norm.size(0), -1),
                enhanced_teacher_norm.view(enhanced_teacher_norm.size(0), -1),
                dim=1
            )
            cos_loss = (1 - cos_sim).mean()
            
            # 组合损失
            total_loss = 0.7 * mse_loss + 0.3 * cos_loss
            
            return total_loss
            
        except Exception as e:
            self.logger.error(f"计算GE注意力损失时出错: {str(e)}")
            return torch.tensor(0.0, device=enhanced_student.device)

    def forward(self, student_outputs, teacher_outputs):
        """
        前向传播，计算GENet增强的蒸馏损失
        """
        # 基础蒸馏损失
        base_loss = super().forward(student_outputs, teacher_outputs)
        
        if not hasattr(self, 'student_feats') or not hasattr(self, 'teacher_feats'):
            return base_loss
        
        ge_loss = 0
        processed_layers = 0
        
        try:
            # 遍历学生和教师特征
            min_layers = min(len(self.student_feats), len(self.teacher_feats))
            
            for i in range(min_layers):
                if i < len(self.student_feats) and i < len(self.teacher_feats):
                    student_feat = self.student_feats[i]
                    teacher_feat = self.teacher_feats[i]
                    
                    # 确保特征尺寸匹配
                    if student_feat.shape != teacher_feat.shape:
                        continue
                    
                    # 应用GE注意力
                    enhanced_student, enhanced_teacher = self._apply_ge_attention(
                        student_feat, teacher_feat, i
                    )
                    
                    # 计算GE注意力损失
                    layer_loss = self._compute_ge_attention_loss(enhanced_student, enhanced_teacher)
                    ge_loss += layer_loss
                    processed_layers += 1
            
            # 平均化损失
            if processed_layers > 0:
                ge_loss = ge_loss / processed_layers
            
            # 记录损失信息
            if processed_layers > 0:
                self.logger.debug(f"GE注意力损失: {ge_loss.item():.6f}, 处理层数: {processed_layers}")
            
            # 返回组合损失
            total_loss = base_loss + self.ge_loss_weight * ge_loss
            return total_loss
            
        except Exception as e:
            self.logger.error(f"GENet蒸馏前向传播出错: {str(e)}")
            return base_loss

    def cleanup_resources(self):
        """清理资源"""
        try:
            for layer_name, layer in self.ge_layers.items():
                if hasattr(layer, 'cpu'):
                    layer.cpu()
                del layer
            self.ge_layers.clear()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.logger.info("GENet蒸馏资源清理完成")
            
        except Exception as e:
            self.logger.error(f"清理GENet资源时出错: {e}")


def setup_genet_attention():
    """设置GENet注意力蒸馏"""
    import ultralytics.engine.distillation as dist_module
    
    # 修改蒸馏层配置，使其适应OBB模型
    # 从模型概要可以看出，需要使用较少的层避免层不匹配问题
    original_layers = dist_module._YOLOV8_DISTILL_LAYER
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8", "10"]  # 使用较少的层
    
    # 备份原始类
    original_loss_class = dist_module.YOLOv8DistillationLoss
    
    # 替换为GENet增强版本
    def create_genet_loss(teacher_config, student_config, distiller="mgd", device=None):
        # 从全局配置中获取GENet配置（如果有的话）
        genet_global_config = getattr(dist_module, '_genet_config', {})
        return GENetAttentionDistillationLoss(teacher_config, student_config, genet_global_config)
    
    # 替换构造函数
    dist_module.YOLOv8DistillationLoss = create_genet_loss
    
    logger.info("已将YOLOv8DistillationLoss替换为GENetAttentionDistillationLoss")
    logger.info(f"蒸馏层配置从 {original_layers} 修改为 {dist_module._YOLOV8_DISTILL_LAYER}")
    
    return original_loss_class


def configure_genet_attention(config):
    """配置GENet注意力参数"""
    import ultralytics.engine.distillation as dist_module
    
    # 将配置存储到全局变量中
    genet_config = config.get('genet_attention', {})
    dist_module._genet_config = genet_config
    
    logger.info(f"GENet注意力配置已设置: {genet_config}")


if __name__ == "__main__":
    # 测试GE注意力层
    print("测试GENet注意力层...")
    
    # 测试基础GE层
    ge_layer = GatherExciteLayer(256)
    test_input = torch.randn(2, 256, 32, 32)
    output = ge_layer(test_input)
    print(f"基础GE层输出形状: {output.shape}")
    
    # 测试空间GE层
    spatial_ge = SpatialGatherExciteLayer(256)
    spatial_output = spatial_ge(test_input)
    print(f"空间GE层输出形状: {spatial_output.shape}")
    
    # 测试多尺度GE层
    multiscale_ge = MultiScaleGELayer(256)
    multiscale_output = multiscale_ge(test_input)
    print(f"多尺度GE层输出形状: {multiscale_output.shape}")
    
    print("GENet注意力层测试完成！")
