"""
双注意力蒸馏 - 直接集成版
这个版本直接替换YOLOv11的蒸馏损失计算，而不是通过补丁方式
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import logging
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("双注意力蒸馏")

# 导入ultralytics模块
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm
from ultralytics.engine.trainer import BaseTrainer

# 全局变量，用于存储双注意力蒸馏的统计信息
_DA_STATS = {
    "enabled": False,
    "log_file": None,
    "total_calls": 0,
    "layer_stats": {},
}

class DoubleAttentionLayer(nn.Module):
    """
    双注意力网络层 (Double Attention Network, NIPS 2018)
    用于增强特征表示
    """
    def __init__(self, in_channels, c_m, c_n, reconstruct=True):
        """初始化双注意力层
        
        Args:
            in_channels: 输入特征通道数
            c_m: 第一个注意力分支的通道数
            c_n: 第二个注意力分支的通道数
            reconstruct: 是否重建回原始通道数
        """
        super(DoubleAttentionLayer, self).__init__()
        # 确保通道数合理
        self.c_m = min(max(c_m, 4), in_channels)  # 不能超过输入通道数，且至少为4
        self.c_n = min(max(c_n, 2), in_channels)  # 不能超过输入通道数，且至少为2
        self.in_channels = in_channels
        self.reconstruct = reconstruct
        
        # 初始化卷积层
        self.convA = nn.Conv2d(in_channels, self.c_m, kernel_size=1)
        self.convB = nn.Conv2d(in_channels, self.c_n, kernel_size=1)
        self.convV = nn.Conv2d(in_channels, self.c_n, kernel_size=1)
        
        # 重建层
        if self.reconstruct:
            self.conv_reconstruct = nn.Conv2d(self.c_m, in_channels, kernel_size=1)
        
        logger.info(f"创建双注意力层: in_channels={in_channels}, c_m={self.c_m}, c_n={self.c_n}, reconstruct={reconstruct}")
    
    def forward(self, x):
        """前向传播
        
        Args:
            x: 输入特征图 [B, C, H, W]
            
        Returns:
            增强后的特征图
        """
        batch_size, c, h, w = x.size()
        assert c == self.in_channels, f'输入通道不匹配: 预期{self.in_channels}, 实际{c}'
        
        # 生成三个特征分支
        A = self.convA(x)  # [B, c_m, h, w]
        B = self.convB(x)  # [B, c_n, h, w]
        V = self.convV(x)  # [B, c_n, h, w]
        
        # 重塑特征
        tmpA = A.view(batch_size, self.c_m, h * w)  # [B, c_m, h*w]
        attention_maps = B.view(batch_size, self.c_n, h * w)  # [B, c_n, h*w]
        attention_vectors = V.view(batch_size, self.c_n, h * w)  # [B, c_n, h*w]
        
        # 第一步: 空间注意力
        attention_maps = F.softmax(attention_maps, dim=-1)  # 在空间维度上的softmax
        
        # 第二步: 特征聚合
        global_descriptors = torch.bmm(tmpA, attention_maps.permute(0, 2, 1))  # [B, c_m, c_n]
        
        # 第三步: 特征分布
        attention_vectors = F.softmax(attention_vectors, dim=1)  # 在通道维度上的softmax
        tmpZ = global_descriptors.matmul(attention_vectors)  # [B, c_m, h*w]
        tmpZ = tmpZ.view(batch_size, self.c_m, h, w)  # [B, c_m, h, w]
        
        # 如果需要重建回原始通道数
        if self.reconstruct:
            tmpZ = self.conv_reconstruct(tmpZ)  # [B, C, h, w]
        
        # 随机记录一些统计信息，避免日志过多
        if torch.rand(1).item() < 0.005:  # 0.5%的概率
            with torch.no_grad():
                logger.info(f"双注意力层统计: 输入形状={x.shape}, 输出形状={tmpZ.shape}")
                logger.info(f"双注意力层值域: 输入={x.min().item():.4f}~{x.max().item():.4f}, "
                           f"输出={tmpZ.min().item():.4f}~{tmpZ.max().item():.4f}")
        
        return tmpZ


class DAFeatureDistillLoss(nn.Module):
    """双注意力特征蒸馏损失
    
    结合双注意力网络增强特征表示，实现更有效的知识蒸馏
    """
    def __init__(self, loss_weight=0.03, device=None):
        """初始化
        
        Args:
            loss_weight: 损失权重
            device: 计算设备
        """
        super(DAFeatureDistillLoss, self).__init__()
        self.loss_weight = loss_weight
        self.mse = nn.MSELoss(reduction='mean')
        self.da_layers = {}  # 存储双注意力层
        self.device = device
        
        # 统计信息
        self.total_calls = 0
        self.layer_stats = {}
        
        logger.info(f"初始化双注意力特征蒸馏损失: 权重={loss_weight}")
    
    def forward(self, s_feats, t_feats):
        """计算双注意力特征蒸馏损失
        
        Args:
            s_feats: 学生模型特征列表
            t_feats: 教师模型特征列表
            
        Returns:
            损失值
        """
        # 检查特征是否有效
        if not s_feats or not t_feats:
            logger.warning(f"特征为空: 学生={bool(s_feats)}, 教师={bool(t_feats)}")
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        
        if len(s_feats) != len(t_feats):
            logger.warning(f"特征数量不匹配: 学生={len(s_feats)}, 教师={len(t_feats)}")
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        
        # 初始化损失
        loss = 0.0
        layer_losses = []
        valid_layers = 0
        
        # 更新调用计数
        self.total_calls += 1
        _DA_STATS["total_calls"] += 1
        
        # 遍历所有特征层
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过形状不匹配的层
                if s.shape != t.shape:
                    if self.total_calls % 100 == 0:
                        logger.info(f"跳过形状不匹配的层 {i}: 学生={s.shape}, 教师={t.shape}")
                    continue
                
                # 获取特征维度
                B, C, H, W = s.shape
                
                # 创建或获取双注意力层
                if i not in self.da_layers:
                    # 设置注意力通道数
                    c_m = max(C // 8, 8)  # 第一个注意力分支通道数
                    c_n = max(C // 16, 4)  # 第二个注意力分支通道数
                    
                    # 创建双注意力层
                    self.da_layers[i] = DoubleAttentionLayer(
                        C, c_m, c_n, reconstruct=True
                    ).to(s.device)
                    
                    # 初始化该层的统计信息
                    self.layer_stats[i] = {
                        "shape": (B, C, H, W),
                        "calls": 0,
                        "avg_loss": 0.0
                    }
                    
                    # 全局统计信息
                    _DA_STATS["layer_stats"][i] = {
                        "shape": (B, C, H, W),
                        "calls": 0,
                        "avg_loss": 0.0
                    }
                
                # 更新调用次数
                self.layer_stats[i]["calls"] += 1
                _DA_STATS["layer_stats"][i]["calls"] += 1
                valid_layers += 1
                
                # 应用双注意力增强
                s_enhanced = self.da_layers[i](s)
                t_enhanced = t.detach()  # 教师特征不需要梯度
                
                # 特征归一化
                s_norm = feature_norm(s_enhanced)
                t_norm = feature_norm(t_enhanced)
                
                # 计算MSE损失
                layer_loss = self.mse(s_norm, t_norm)
                loss += layer_loss
                layer_losses.append(layer_loss.item())
                
                # 更新该层的平均损失
                curr_loss = layer_loss.item()
                self.layer_stats[i]["avg_loss"] = (
                    (self.layer_stats[i]["avg_loss"] * (self.layer_stats[i]["calls"] - 1) + curr_loss) 
                    / self.layer_stats[i]["calls"]
                )
                
                # 更新全局统计
                _DA_STATS["layer_stats"][i]["avg_loss"] = (
                    (_DA_STATS["layer_stats"][i]["avg_loss"] * (_DA_STATS["layer_stats"][i]["calls"] - 1) + curr_loss)
                    / _DA_STATS["layer_stats"][i]["calls"]
                )
                
            except Exception as e:
                logger.error(f"处理层 {i} 时出错: {str(e)}")
                continue
        
        # 检查是否有有效层
        if valid_layers == 0:
            logger.warning("没有有效的特征层可以处理")
            # 返回一个需要梯度的零张量，避免训练中断
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        
        # 每100次调用打印一次统计信息
        if self.total_calls % 100 == 0:
            stats_msg = f"\n双注意力蒸馏 第 {self.total_calls} 次调用统计:\n"
            stats_msg += f"- 处理特征层数量: {len(self.da_layers)}\n"
            
            for i, stats in self.layer_stats.items():
                stats_msg += f"- 层 {i}: 形状={stats['shape']}, 调用={stats['calls']}, 平均损失={stats['avg_loss']:.6f}\n"
            
            stats_msg += f"- 当前批次各层损失: {[f'{l:.6f}' for l in layer_losses]}\n"
            stats_msg += f"- 总损失: {loss.item():.6f} (加权前), {(loss * self.loss_weight).item():.6f} (加权后)"
            
            logger.info(stats_msg)
            
            # 写入日志文件
            if _DA_STATS["log_file"] is not None:
                try:
                    with open(_DA_STATS["log_file"], "a") as f:
                        f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                except Exception as e:
                    logger.error(f"写入日志文件失败: {str(e)}")
        
        # 返回加权损失
        return loss * self.loss_weight


class EnhancedDistillationLoss(YOLOv8DistillationLoss):
    """增强版知识蒸馏损失
    
    在YOLOv8DistillationLoss基础上集成双注意力特征蒸馏
    """
    def __init__(self, model_s, model_t, distiller="mgd", device=None):
        """初始化
        
        Args:
            model_s: 学生模型
            model_t: 教师模型
            distiller: 蒸馏类型
            device: 计算设备
        """
        # 调用父类初始化
        super(EnhancedDistillationLoss, self).__init__(model_s, model_t, distiller, device)
        
        # 添加双注意力蒸馏损失
        self.da_loss = DAFeatureDistillLoss(loss_weight=0.03, device=device)
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_da_loss = 0
        
        # 特征缓存
        self.cached_student_feats = []
        self.cached_teacher_feats = []
        
        # 设置日志文件
        _DA_STATS["enabled"] = True
        
        logger.info(f"初始化增强版知识蒸馏损失:")
        logger.info(f"- 基础蒸馏类型: {self.distiller}")
        logger.info(f"- 学生模型: {type(model_s).__name__}")
        logger.info(f"- 教师模型: {type(model_t).__name__}")
        
        # 修改原始hook方法
        self._original_hook = self._hook
        self._hook = self._enhanced_hook
    
    def _enhanced_hook(self, features_list):
        """增强版hook方法，同时缓存特征
        
        Args:
            features_list: 特征列表
            
        Returns:
            hook函数
        """
        def hook(module, input, output):
            # 调用原始hook逻辑
            if isinstance(output, torch.Tensor):
                features_list.append(output.detach())
                
                # 同时缓存特征
                if features_list is self.student_feats:
                    self.cached_student_feats.append(output.detach())
                elif features_list is self.teacher_feats:
                    self.cached_teacher_feats.append(output.detach())
        return hook
    
    def get_loss(self):
        """计算组合的蒸馏损失
        
        Returns:
            总蒸馏损失
        """
        # 更新调用计数
        self.call_count += 1
        
        # 清空缓存的特征
        self.cached_student_feats = []
        self.cached_teacher_feats = []
        
        # 获取基础蒸馏损失（这会触发特征收集）
        base_loss = super().get_loss()
        
        # 使用缓存的特征进行双注意力蒸馏
        if self.cached_student_feats and self.cached_teacher_feats:
            try:
                # 获取双注意力蒸馏损失
                da_loss = self.da_loss(self.cached_student_feats, self.cached_teacher_feats)
                
                # 更新统计信息
                self.total_base_loss += base_loss.item()
                self.total_da_loss += da_loss.item()
                
                # 每50次打印一次汇总信息
                if self.call_count % 50 == 0:
                    avg_base = self.total_base_loss / self.call_count
                    avg_da = self.total_da_loss / self.call_count
                    avg_total = avg_base + avg_da
                    
                    stats_msg = f"\n双注意力蒸馏汇总 第 {self.call_count} 次调用:\n"
                    stats_msg += f"- 平均基础损失: {avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)\n"
                    stats_msg += f"- 平均双注意力损失: {avg_da:.6f} ({(avg_da/avg_total*100):.2f}%)\n"
                    stats_msg += f"- 平均总损失: {avg_total:.6f}\n"
                    stats_msg += f"- 当前批次: 基础={base_loss.item():.6f}, 双注意力={da_loss.item():.6f}, 总计={base_loss.item() + da_loss.item():.6f}"
                    
                    logger.info(stats_msg)
                    
                    # 写入日志文件
                    if _DA_STATS["log_file"] is not None:
                        try:
                            with open(_DA_STATS["log_file"], "a") as f:
                                f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stats_msg}\n")
                        except Exception as e:
                            logger.error(f"写入日志文件失败: {str(e)}")
                
                # 返回组合损失
                return base_loss + da_loss
            except Exception as e:
                logger.error(f"双注意力蒸馏计算失败: {str(e)}")
                return base_loss
        else:
            if self.call_count % 100 == 0:
                s_len = len(self.cached_student_feats)
                t_len = len(self.cached_teacher_feats)
                logger.warning(f"特征为空或长度为0: 学生={s_len}, 教师={t_len}, 仅使用基础损失")
            return base_loss


def setup_enhanced_distillation():
    """设置增强版知识蒸馏
    
    修改YOLOv11的训练流程，使用增强版知识蒸馏损失
    """
    # 修改YOLOv8DistillationLoss的蒸馏层映射关系
    import ultralytics.engine.distillation as dist_module
    
    # 使用更少的层，避免层不匹配问题
    dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
    
    # 备份原始方法
    original_setup_train = BaseTrainer._setup_train
    
    # 定义新的_setup_train方法
    def enhanced_setup_train(self, world_size=1):
        """增强版训练设置
        
        Args:
            world_size: 分布式训练的世界大小
            
        Returns:
            原始_setup_train的返回值
        """
        # 调用原始方法
        result = original_setup_train(self, world_size)
        
        # 如果启用了蒸馏，替换为增强版蒸馏损失
        if hasattr(self, 'distillation') and self.distillation is not None:
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                # 获取蒸馏类型
                distiller_type = getattr(self, 'loss_type', 'mgd')
                
                # 创建增强版蒸馏损失
                self.kd_loss = EnhancedDistillationLoss(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device
                )
                
                # 设置日志文件
                if hasattr(self, 'save_dir'):
                    log_file = Path(self.save_dir) / "double_attention_distill.log"
                    _DA_STATS["log_file"] = str(log_file)
                    
                    # 写入初始日志
                    with open(log_file, "w") as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 双注意力蒸馏日志\n")
                        f.write(f"蒸馏类型: {distiller_type}\n")
                        f.write(f"学生模型: {type(self.model).__name__}\n")
                        f.write(f"教师模型: {type(self.distillation).__name__}\n")
                        f.write("="*50 + "\n")
                    
                    logger.info(f"双注意力蒸馏日志文件: {log_file}")
                
                logger.info(f"已启用双注意力蒸馏机制")
                logger.info(f"蒸馏类型: {distiller_type}")
                logger.info(f"学生模型: {type(self.model).__name__}")
                logger.info(f"教师模型: {type(self.distillation).__name__}")
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = enhanced_setup_train
    
    # 备份原始方法
    original_do_train = BaseTrainer._do_train
    
    # 定义新的_do_train方法
    def enhanced_do_train(self, world_size=1):
        """增强版训练过程
        
        Args:
            world_size: 分布式训练的世界大小
            
        Returns:
            原始_do_train的返回值
        """
        # 打印明显的开始标记
        print("\n" + "="*50)
        print("🔍 双注意力蒸馏机制已启用")
        print("="*50)
        
        # 调用原始方法
        result = original_do_train(self, world_size)
        
        # 训练结束后，保存统计信息
        if _DA_STATS["enabled"] and _DA_STATS["log_file"] is not None:
            try:
                with open(_DA_STATS["log_file"], "a") as f:
                    f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 训练完成统计:\n")
                    f.write(f"总调用次数: {_DA_STATS['total_calls']}\n")
                    f.write("\n层统计信息:\n")
                    for i, stats in _DA_STATS["layer_stats"].items():
                        f.write(f"层 {i}: 形状={stats['shape']}, 调用={stats['calls']}, 平均损失={stats['avg_loss']:.6f}\n")
            except Exception as e:
                logger.error(f"保存统计信息失败: {str(e)}")
        
        return result
    
    # 替换方法
    BaseTrainer._do_train = enhanced_do_train
    
    logger.info("双注意力蒸馏设置完成")
    print("\n" + "="*50)
    print(" 双注意力蒸馏机制设置完成")
    print(" 将在训练过程中自动应用双注意力增强")
    print(" 详细日志将保存在训练输出目录中")
    print("="*50)


if __name__ == "__main__":
    setup_enhanced_distillation()
    print("双注意力蒸馏模块已准备就绪，可以开始训练")
