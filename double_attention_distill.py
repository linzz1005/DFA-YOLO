"""
Double Attention Network for知识蒸馏
将Double Attention机制集成到YOLOv11的知识蒸馏框架中
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from ultralytics.engine.distillation import YOLOv8DistillationLoss, feature_norm


class DoubleAttentionLayer(nn.Module):
    """
    Implementation of Double Attention Network. NIPS 2018
    双注意力网络层，用于特征增强
    """
    def __init__(self, in_channels: int, c_m: int, c_n: int, reconstruct=True):
        """
        Parameters
        ----------
        in_channels: 输入通道数
        c_m: 第一个注意力分支的通道数
        c_n: 第二个注意力分支的通道数
        reconstruct: 是否重建为原始通道数
        """
        super(DoubleAttentionLayer, self).__init__()
        # 确保通道数合理
        self.c_m = min(c_m, in_channels)  # 不能超过输入通道数
        self.c_n = min(c_n, in_channels)  # 不能超过输入通道数
        self.in_channels = in_channels
        self.reconstruct = reconstruct
        
        # 初始化卷积层
        self.convA = nn.Conv2d(in_channels, self.c_m, kernel_size=1)
        self.convB = nn.Conv2d(in_channels, self.c_n, kernel_size=1)
        self.convV = nn.Conv2d(in_channels, self.c_n, kernel_size=1)
        
        # 重建层
        if self.reconstruct:
            self.conv_reconstruct = nn.Conv2d(self.c_m, in_channels, kernel_size=1)
            
        print(f"[双注意力层] 创建完成: in_channels={in_channels}, c_m={self.c_m}, c_n={self.c_n}, reconstruct={reconstruct}")

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x: `torch.Tensor` of shape (B, C, H, W)

        Returns
        -------
        增强后的特征图
        """
        batch_size, c, h, w = x.size()
        assert c == self.in_channels, 'input channel not equal!'
        
        # 打印输入特征信息
        if torch.rand(1).item() < 0.01:  # 随机1%的概率打印，避免日志过多
            print(f"[双注意力层] 输入特征: 形状={x.shape}, 均值={x.mean().item():.4f}, 标准差={x.std().item():.4f}")
        
        A = self.convA(x)  # (B, c_m, h, w) because kernel size is 1
        B = self.convB(x)  # (B, c_n, h, w)
        V = self.convV(x)  # (B, c_n, h, w)
        tmpA = A.view(batch_size, self.c_m, h * w)
        attention_maps = B.view(batch_size, self.c_n, h * w)
        attention_vectors = V.view(batch_size, self.c_n, h * w)
        
        # 注意力映射
        attention_maps = F.softmax(attention_maps, dim=-1)  # softmax on the last dimension to create attention maps
        
        # step 1: 特征聚合
        global_descriptors = torch.bmm(tmpA, attention_maps.permute(0, 2, 1))  # (B, c_m, c_n)
        
        # step 2: 特征分布
        attention_vectors = F.softmax(attention_vectors, dim=1)  # (B, c_n, h * w) attention on c_n dimension
        tmpZ = global_descriptors.matmul(attention_vectors)  # B, self.c_m, h * w
        tmpZ = tmpZ.view(batch_size, self.c_m, h, w)
        
        if self.reconstruct: 
            tmpZ = self.conv_reconstruct(tmpZ)
            
        # 打印输出特征信息
        if torch.rand(1).item() < 0.01:  # 随机1%的概率打印
            print(f"[双注意力层] 输出特征: 形状={tmpZ.shape}, 均值={tmpZ.mean().item():.4f}, 标准差={tmpZ.std().item():.4f}")
            attention_max = attention_maps.max().item()
            attention_mean = attention_maps.mean().item()
            print(f"[双注意力层] 注意力统计: 最大值={attention_max:.4f}, 均值={attention_mean:.4f}")
            
        return tmpZ


class DAFeatureDistillLoss(nn.Module):
    """
    基于双注意力机制的特征蒸馏损失
    结合双注意力网络和常规特征蒸馏
    """
    def __init__(self, loss_weight=0.03):
        super().__init__()
        self.loss_weight = loss_weight
        self.mse = nn.MSELoss(reduction='mean')
        self.da_layers = {}  # 存储双注意力层
        self.layer_stats = {}  # 存储每层的统计信息
        self.total_calls = 0  # 记录调用次数
        
        # 打印初始化信息
        print(f"[双注意力蒸馏] 初始化双注意力特征蒸馏损失，权重: {loss_weight}")
    
    def forward(self, s_feats, t_feats):
        """
        计算学生和教师特征之间的蒸馏损失
        
        Parameters:
        -----------
        s_feats: 学生模型特征列表
        t_feats: 教师模型特征列表
        
        Returns:
        --------
        loss: 蒸馏损失
        """
        # 检查特征是否有效
        if not s_feats or not t_feats:
            print(f"[双注意力蒸馏警告] 特征为空")
            return torch.tensor(0.0, requires_grad=True)
            
        if len(s_feats) != len(t_feats):
            print(f"[双注意力蒸馏警告] 特征数量不匹配: 学生={len(s_feats)}, 教师={len(t_feats)}")
            return torch.tensor(0.0, requires_grad=True)
        
        # 初始化损失
        loss = 0.0
        layer_losses = []
        
        # 更新调用计数
        self.total_calls += 1
        
        # 有效层计数
        valid_layers = 0
        
        # 遍历所有特征层
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            try:
                # 跳过不匹配的特征图
                if s.shape != t.shape:
                    if self.total_calls % 100 == 0:
                        print(f"[双注意力蒸馏] 跳过形状不匹配的层 {i}: 学生={s.shape}, 教师={t.shape}")
                    continue
                    
                # 获取特征维度
                B, C, H, W = s.shape
                
                # 创建或获取双注意力层
                if i not in self.da_layers:
                    # 设置注意力通道数
                    c_m = max(C // 8, 8)  # 第一个注意力分支通道数
                    c_n = max(C // 16, 4)  # 第二个注意力分支通道数
                    self.da_layers[i] = DoubleAttentionLayer(C, c_m, c_n).to(s.device)
                    
                    # 首次创建时打印信息
                    print(f"[双注意力蒸馏] 为特征层 {i} 创建双注意力层: 输入通道={C}, c_m={c_m}, c_n={c_n}")
                    
                    # 初始化该层的统计信息
                    self.layer_stats[i] = {
                        "shape": (B, C, H, W),
                        "calls": 0,
                        "avg_loss": 0.0
                    }
                
                # 更新调用次数
                self.layer_stats[i]["calls"] += 1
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
                self.layer_stats[i]["avg_loss"] = (
                    (self.layer_stats[i]["avg_loss"] * (self.layer_stats[i]["calls"] - 1) + layer_loss.item()) 
                    / self.layer_stats[i]["calls"]
                )
            except Exception as e:
                print(f"[双注意力蒸馏错误] 处理层 {i} 时出错: {str(e)}")
                continue
        
        # 检查是否有有效层
        if valid_layers == 0:
            print(f"[双注意力蒸馏警告] 没有有效的特征层可以处理")
            # 返回一个需要梯度的零张量，避免训练中断
            return torch.tensor(0.0, requires_grad=True)
        
        # 每100次调用打印一次统计信息
        if self.total_calls % 100 == 0:
            print(f"\n[双注意力蒸馏] 第 {self.total_calls} 次调用统计:")
            print(f"- 处理特征层数量: {len(self.da_layers)}")
            for i, stats in self.layer_stats.items():
                print(f"- 层 {i}: 形状={stats['shape']}, 调用={stats['calls']}, 平均损失={stats['avg_loss']:.6f}")
            print(f"- 当前批次各层损失: {[f'{l:.6f}' for l in layer_losses]}")
            print(f"- 总损失: {loss.item():.6f} (加权前), {(loss * self.loss_weight).item():.6f} (加权后)")
        
        # 返回加权损失
        return loss * self.loss_weight


class DoubleAttentionDistillation:
    """
    双注意力知识蒸馏包装器
    用于将双注意力蒸馏集成到YOLOv11框架中
    """
    def __init__(self, model_s, model_t, distiller="mgd", device=None):
        # 创建基础的YOLOv8蒸馏损失
        self.base_distiller = YOLOv8DistillationLoss(model_s, model_t, distiller=distiller, device=device)
        
        # 添加双注意力蒸馏损失
        self.da_loss = DAFeatureDistillLoss(loss_weight=0.03)
        
        # 保存模型引用和参数
        self.model_s = model_s
        self.model_t = model_t
        self.distiller = distiller
        self.device = device
        
        # 统计信息
        self.call_count = 0
        self.total_base_loss = 0
        self.total_da_loss = 0
        
        print(f"\n{'='*50}")
        print(f"[双注意力蒸馏] 初始化双注意力知识蒸馏包装器")
        print(f"[双注意力蒸馏] 基础蒸馏类型: {self.base_distiller.distiller}")
        print(f"[双注意力蒸馏] 学生模型: {type(model_s).__name__}")
        print(f"[双注意力蒸馏] 教师模型: {type(model_t).__name__}")
        print(f"{'='*50}\n")
        
    def get_loss(self):
        """
        计算组合的蒸馏损失
        
        Returns:
        --------
        loss: 总蒸馏损失
        """
        # 更新调用计数
        self.call_count += 1
        
        # 获取基础蒸馏损失
        base_loss = self.base_distiller.get_loss()
        
        # 检查特征是否存在
        if hasattr(self.base_distiller, 'student_feats') and hasattr(self.base_distiller, 'teacher_feats'):
            student_feats = self.base_distiller.student_feats
            teacher_feats = self.base_distiller.teacher_feats
            
            if student_feats and teacher_feats and len(student_feats) > 0 and len(teacher_feats) > 0:
                # 获取双注意力蒸馏损失
                da_loss = self.da_loss(student_feats, teacher_feats)
                
                # 更新统计信息
                self.total_base_loss += base_loss.item()
                self.total_da_loss += da_loss.item()
                
                # 每50次打印一次汇总信息
                if self.call_count % 50 == 0:
                    avg_base = self.total_base_loss / self.call_count
                    avg_da = self.total_da_loss / self.call_count
                    avg_total = avg_base + avg_da
                    
                    print(f"\n[双注意力蒸馏汇总] 第 {self.call_count} 次调用:")
                    print(f"- 平均基础损失: {avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)")
                    print(f"- 平均双注意力损失: {avg_da:.6f} ({(avg_da/avg_total*100):.2f}%)")
                    print(f"- 平均总损失: {avg_total:.6f}")
                    print(f"- 当前批次: 基础={base_loss.item():.6f}, 双注意力={da_loss.item():.6f}, 总计={base_loss.item() + da_loss.item():.6f}")
                
                # 返回组合损失
                return base_loss + da_loss
            else:
                if self.call_count % 100 == 0:
                    print(f"\n[双注意力蒸馏警告] 特征为空或长度为0，仅使用基础损失")
                return base_loss
        else:
            if self.call_count % 100 == 0:
                print(f"\n[双注意力蒸馏警告] 未找到特征属性，仅使用基础损失")
            return base_loss


def patch_trainer_with_da():
    """
    修改训练器以使用双注意力蒸馏
    """
    from ultralytics.engine.trainer import BaseTrainer
    from custom_distill_layers import patch_yolov8_distillation
    import os
    
    # 日志文件将在训练开始后动态创建在训练输出目录中
    log_file = None
    
    # 备份原始方法
    original_setup = BaseTrainer._setup_train
    original_do_train = BaseTrainer._do_train
    
    def patched_setup(self, world_size):
        # 在设置训练环境前应用补丁
        if hasattr(self, 'distillation') and self.distillation is not None:
            # 应用基础补丁
            patch_yolov8_distillation()
            
            # 替换蒸馏器为双注意力版本
            if hasattr(self, 'kd_loss') and self.kd_loss is not None:
                print("[双注意力蒸馏] 替换原生蒸馏器为双注意力蒸馏器")
                
                # 创建双注意力蒸馏器
                distiller_type = getattr(self, 'loss_type', 'mgd')  # 获取蒸馏类型，默认为mgd
                print(f"[双注意力蒸馏] 使用蒸馏类型: {distiller_type}")
                
                self.kd_loss = DoubleAttentionDistillation(
                    self.model, self.distillation, 
                    distiller=distiller_type,
                    device=self.device
                )
                
                # 保存到训练器中，方便后续访问
                self.da_distiller = self.kd_loss
                
                # 在训练开始后，日志文件会在save_dir中创建
                # 这个save_dir是在训练开始后由YOLO框架创建的
                print("[双注意力蒸馏] 日志文件将在训练开始后创建在训练输出目录中")
        
        # 调用原始设置方法
        return original_setup(self, world_size)
    
    def patched_do_train(self, world_size=1):
        """在训练过程中记录双注意力蒸馏信息"""
        # 打印明显的开始标记，确保用户知道双注意力机制已启用
        print("\n" + "="*50)
        print(" 双注意力蒸馏机制已启用")
        print("="*50)
        
        # 检查蒸馏配置
        if hasattr(self, 'distillation'):
            print(f"[双注意力蒸馏] 教师模型类型: {type(self.distillation).__name__}")
            if hasattr(self, 'loss_type'):
                print(f"[双注意力蒸馏] 蒸馏类型: {self.loss_type}")
            else:
                print(f"[双注意力蒸馏] 未设置蒸馏类型，将使用默认值 'mgd'")
        
        # 调用原始训练方法
        result = original_do_train(self, world_size)
        
        # 记录双注意力蒸馏信息
        if hasattr(self, 'da_distiller'):
            epoch = self.epoch
            distiller = self.da_distiller
            
            # 计算平均损失
            if distiller.call_count > 0:
                avg_base = distiller.total_base_loss / distiller.call_count
                avg_da = distiller.total_da_loss / distiller.call_count
                avg_total = avg_base + avg_da
                
                # 打印到控制台
                print("\n" + "="*30)
                print(f" [双注意力蒸馏] Epoch {epoch} 统计:")
                print(f" 调用次数: {distiller.call_count}")
                print(f" 平均基础损失: {avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)")
                print(f" 平均双注意力损失: {avg_da:.6f} ({(avg_da/avg_total*100):.2f}%)")
                print(f" 平均总损失: {avg_total:.6f}")
                print("="*30)
                
                # 创建日志文件在当前训练的输出目录中
                if hasattr(self, 'save_dir'):
                    current_log_file = self.save_dir / "double_attention_distill.log"
                    
                    # 写入日志
                    with open(current_log_file, "a") as f:
                        f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Epoch {epoch} 统计:\n")
                        f.write(f"调用次数: {distiller.call_count}\n")
                        f.write(f"平均基础损失: {avg_base:.6f} ({(avg_base/avg_total*100):.2f}%)\n")
                        f.write(f"平均双注意力损失: {avg_da:.6f} ({(avg_da/avg_total*100):.2f}%)\n")
                        f.write(f"平均总损失: {avg_total:.6f}\n")
                        
                        # 记录双注意力层信息
                        if hasattr(distiller.da_loss, 'layer_stats'):
                            f.write("\n双注意力层统计:\n")
                            for i, stats in distiller.da_loss.layer_stats.items():
                                f.write(f"层 {i}: 形状={stats['shape']}, 调用={stats['calls']}, 平均损失={stats['avg_loss']:.6f}\n")
                    
                    # 首次写入时通知用户
                    if epoch == 0:
                        print(f" [双注意力蒸馏] 日志文件已创建: {current_log_file}")
                        print(f" 提示: 此日志文件包含双注意力机制的详细统计信息")
                
                # 重置计数器，为下一个epoch准备
                distiller.call_count = 0
                distiller.total_base_loss = 0
                distiller.total_da_loss = 0
        
        return result
    
    # 替换方法
    BaseTrainer._setup_train = patched_setup
    BaseTrainer._do_train = patched_do_train
    
    print("\n" + "="*50)
    print(" [双注意力蒸馏] 训练器补丁已成功应用")
    print(" [双注意力蒸馏] 已添加每个epoch的统计信息记录")
    print(" [双注意力蒸馏] 已启用特征增强和注意力统计输出")
    print("="*50)
