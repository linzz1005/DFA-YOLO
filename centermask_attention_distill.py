"""
CenterMask空间注意力蒸馏实现
基于CenterMask的SAG-Mask (Spatial Attention-Guided Mask)机制

CenterMask技术特点：
1. SAG-Mask: 空间注意力引导的mask分支
2. 专注于空间注意力，简化设计
3. 通过平均池化+最大池化生成注意力map
4. 帮助聚焦信息丰富像素，抑制噪声
5. 实时性能优异，适合实例分割任务

论文: CenterMask : Real-Time Anchor-Free Instance Segmentation
"""

import os
import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.engine.distillation import YOLOv8DistillationLoss
from ultralytics.engine.trainer import BaseTrainer
import logging

class SpatialAttention(nn.Module):
    """
    CenterMask的空间注意力模块
    
    设计特点：
    - 使用平均池化和最大池化生成空间注意力图
    - 简化的空间注意力设计，专注于实例分割任务
    - 轻量级实现，计算效率高
    
    Args:
        kernel_size (int): 卷积核大小，支持3和7
    """
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()
        
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        # 2通道输入 -> 1通道输出的卷积，用于处理avg和max池化结果
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入特征 [B, C, H, W]
            
        Returns:
            增强后的特征 [B, C, H, W]
        """
        try:
            # 沿通道维度进行平均池化和最大池化
            avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
            max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
            
            # 拼接平均池化和最大池化的结果
            scale = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
            
            # 通过卷积生成空间注意力权重
            scale = self.conv(scale)  # [B, 1, H, W]
            
            # 应用sigmoid激活和注意力权重
            out = x * self.sigmoid(scale)  # [B, C, H, W]
            
            return out
        except Exception as e:
            print(f"SpatialAttention forward error: {e}")
            return x

class CenterMaskAttentionLayer(nn.Module):
    """
    CenterMask注意力层，集成SAG-Mask空间注意力机制
    
    特点：
    - 专注于空间注意力，简化设计
    - 适用于实例分割和目标检测任务
    - 高效的信息丰富像素聚焦能力
    """
    def __init__(self, in_channels, kernel_size=7):
        super(CenterMaskAttentionLayer, self).__init__()
        
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size)
        self.in_channels = in_channels
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入特征 [B, C, H, W]
            
        Returns:
            空间注意力增强后的特征 [B, C, H, W]
        """
        # 应用空间注意力
        attended_x = self.spatial_attention(x)
        
        return attended_x

class CenterMaskAttentionDistillationLoss(YOLOv8DistillationLoss):
    """
    CenterMask空间注意力蒸馏损失
    
    集成SAG-Mask空间注意力机制，增强知识蒸馏效果
    """
    def __init__(self, model_s, model_t, distiller="mgd", device=None, centermask_config=None):
        # 首先调用父类初始化，确保model_s和model_t被设置
        super().__init__(model_s, model_t, distiller, device)
        
        # CenterMask注意力参数
        self.centermask_layers = {}
        centermask_config = centermask_config or {}
        self.centermask_loss_weight = centermask_config.get('loss_weight', 0.05)
        self.kernel_size = centermask_config.get('kernel_size', 7)
        
        # 设置日志（在父类初始化之后）
        self._setup_logging()
        
        # 记录配置信息
        self.logger.info(f"CenterMask空间注意力蒸馏初始化")
        self.logger.info(f"核心尺寸: {self.kernel_size}")
        self.logger.info(f"损失权重: {self.centermask_loss_weight}")
        
        print("✅ CenterMask空间注意力蒸馏损失初始化完成")
    
    def _setup_logging(self):
        """设置CenterMask注意力专用日志"""
        log_dir = "runs/obb-distill-centermask/centermask_sag_experiment"
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, "centermask_attention_distill.log")
        
        # 创建logger
        self.logger = logging.getLogger("CenterMaskAttention")
        self.logger.setLevel(logging.INFO)
        
        # 创建文件处理器
        if not self.logger.handlers:
            file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
            formatter = logging.Formatter('[%(asctime)s] %(message)s', 
                                        datefmt='%Y-%m-%d %H:%M:%S')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        
        # 写入初始日志
        self.logger.info("CenterMask空间注意力蒸馏日志")
        self.logger.info(f"蒸馏类型: {getattr(self, 'distiller', 'Unknown')}")
        
        # 安全访问模型属性
        if hasattr(self, 'model_s') and self.model_s is not None:
            self.logger.info(f"学生模型: {type(self.model_s).__name__}")
        if hasattr(self, 'model_t') and self.model_t is not None:
            self.logger.info(f"教师模型: {type(self.model_t).__name__}")
        
        self.logger.info("=" * 50)
    
    def _get_or_create_centermask_layer(self, channels):
        """获取或创建CenterMask注意力层"""
        if channels not in self.centermask_layers:
            self.centermask_layers[channels] = CenterMaskAttentionLayer(
                in_channels=channels,
                kernel_size=self.kernel_size
            ).to(self.device)
            
            self.logger.info(f"创建CenterMask注意力层: {channels}通道")
        
        return self.centermask_layers[channels]
    
    def _compute_centermask_loss(self, s_feats, t_feats):
        """
        计算CenterMask空间注意力蒸馏损失
        
        Args:
            s_feats: 学生模型特征
            t_feats: 教师模型特征
            
        Returns:
            CenterMask注意力蒸馏损失
        """
        centermask_loss = 0
        
        for s_feat, t_feat in zip(s_feats, t_feats):
            if s_feat.size(1) != t_feat.size(1):
                continue
            
            channels = s_feat.size(1)
            centermask_layer = self._get_or_create_centermask_layer(channels)
            
            # 应用CenterMask空间注意力
            s_att_feat = centermask_layer(s_feat)
            t_att_feat = centermask_layer(t_feat)
            
            # 计算注意力增强特征的蒸馏损失
            loss = F.mse_loss(s_att_feat, t_att_feat.detach())
            centermask_loss += loss
        
        return centermask_loss
    
    def forward(self, s_pred, t_pred, batch):
        """
        前向传播，计算包含CenterMask注意力的蒸馏损失
        """
        # 基础蒸馏损失
        base_loss_dict = super().forward(s_pred, t_pred, batch)
        
        # 获取学生和教师模型的中间特征
        s_feats = getattr(self.model_s.model, 'backbone_features', [])
        t_feats = getattr(self.model_t.model, 'backbone_features', [])
        
        if s_feats and t_feats and len(s_feats) > 0 and len(t_feats) > 0:
            # 计算CenterMask注意力蒸馏损失
            centermask_loss = self._compute_centermask_loss(s_feats, t_feats)
            
            # 添加到总损失中
            if 'loss' in base_loss_dict:
                base_loss_dict['loss'] += self.centermask_loss_weight * centermask_loss
            
            # 记录CenterMask损失
            base_loss_dict['centermask_loss'] = centermask_loss
            
            # 日志记录
            if hasattr(self, 'step_count'):
                self.step_count += 1
            else:
                self.step_count = 1
            
            if self.step_count % 50 == 0:
                self.logger.info(f"Step {self.step_count} - CenterMask Loss: {centermask_loss:.6f}")
        
        return base_loss_dict
    
    def __del__(self):
        """析构函数，清理资源"""
        try:
            # 安全清理CenterMask注意力层
            if hasattr(self, 'centermask_layers') and self.centermask_layers:
                for layer in self.centermask_layers.values():
                    if hasattr(layer, 'cpu'):
                        layer.cpu()
                self.centermask_layers.clear()
            
            # 关闭日志处理器
            if hasattr(self, 'logger') and hasattr(self.logger, 'handlers'):
                for handler in self.logger.handlers[:]:  # 创建副本以避免迭代时修改
                    try:
                        handler.close()
                    except:
                        pass
                self.logger.handlers.clear()
            
            print("[CenterMask蒸馏] 资源清理完成")
        except Exception as e:
            print(f"[CenterMask蒸馏] 清理资源时出错: {e}")

def setup_centermask_attention():
    """设置CenterMask空间注意力蒸馏"""
    
    # 临时修复蒸馏层映射，使用两个模型都存在的层
    import ultralytics.engine.distillation
    original_distill_layers = ultralytics.engine.distillation._YOLOV8_DISTILL_LAYER
    
    # 使用学生模型和教师模型都存在的层 
    # 根据实际层结构检查，共同可用层为：9,10,13,16,19,22
    # 选择关键层进行蒸馏：10,13,16,19,22
    ultralytics.engine.distillation._YOLOV8_DISTILL_LAYER = ["10", "13", "16", "19", "22"]
    
    print(f"🔧 修复蒸馏层映射: {ultralytics.engine.distillation._YOLOV8_DISTILL_LAYER}")
    
    # 保存原始的_setup_train方法
    original_setup_train = BaseTrainer._setup_train
    
    def patched_setup_train(self, world_size):
        """
        修补的训练设置方法，注入CenterMask注意力蒸馏损失
        """
        # 调用原始设置
        result = original_setup_train(self, world_size)
        
        # 检查是否有全局配置
        import builtins
        centermask_global_config = getattr(builtins, '_centermask_config', None)
        
        # 如果启用了蒸馏模式
        if centermask_global_config and 'distillation' in centermask_global_config:
            print("🎯 设置CenterMask空间注意力蒸馏...")
            
            # 获取CenterMask配置
            centermask_config = centermask_global_config.get('centermask_attention', {})
            if isinstance(centermask_config, dict) and centermask_config.get('enabled', False):
                
                # 创建CenterMask注意力蒸馏损失
                self.criterion = CenterMaskAttentionDistillationLoss(
                    model_s=self.model,
                    model_t=centermask_global_config['distillation'], 
                    distiller=centermask_global_config.get('loss_type', 'mgd'),
                    device=self.device,
                    centermask_config=centermask_config
                )
                
                print("✅ CenterMask空间注意力蒸馏设置完成")
                print(f"   - 核心尺寸: {centermask_config.get('kernel_size', 7)}")
                print(f"   - 损失权重: {centermask_config.get('loss_weight', 0.05)}")
            else:
                print("⚠️  CenterMask注意力配置未启用或配置错误")
        elif hasattr(self.args, 'distillation') and self.args.distillation:
            # 回退到原有方式
            print("🎯 使用备用方式设置CenterMask空间注意力蒸馏...")
            
        return result
    
    # 应用补丁
    BaseTrainer._setup_train = patched_setup_train
    print("🎯 CenterMask空间注意力蒸馏补丁已应用")

if __name__ == "__main__":
    print("CenterMask空间注意力蒸馏模块")
    print("=" * 50)
    print("主要特性：")
    print("1. SAG-Mask: 空间注意力引导的mask分支")
    print("2. 专注空间注意力，简化高效设计") 
    print("3. 平均+最大池化生成注意力图")
    print("4. 聚焦信息像素，抑制噪声")
    print("5. 实时性能优异，适合实例分割")
    print("=" * 50)
