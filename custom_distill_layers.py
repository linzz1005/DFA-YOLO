"""
自定义知识蒸馏层映射关系
用于解决教师和学生模型架构不匹配的问题
"""

import torch
import torch.nn as nn
from ultralytics.engine.distillation import YOLOv8DistillationLoss
from ultralytics.engine.trainer import BaseTrainer

# 替换蒸馏层配置
def patch_yolov8_distillation():
    """
    修改YOLOv8DistillationLoss的蒸馏层映射关系
    适用于YOLOv11-OBB模型的特定配置
    """
    # 备份原始方法
    original_init = YOLOv8DistillationLoss.__init__
    
    # 重新定义初始化方法
    def patched_init(self, model_s, model_t, distiller='mgd', **kwargs):
        # 替换蒸馏层配置为较少的层，避开12层
        import ultralytics.engine.distillation as dist_module
        original_layers = dist_module._YOLOV8_DISTILL_LAYER
        
        # 尝试非常基础的层映射，只使用通常存在于各种YOLO变体中的几个基本层
        dist_module._YOLOV8_DISTILL_LAYER = ["6", "8"]
        
        try:
            # 调用原始初始化方法
            original_init(self, model_s, model_t, distiller, **kwargs)
        except Exception as e:
            # 如果仍然失败，尝试更少的层
            dist_module._YOLOV8_DISTILL_LAYER = ["6"]
            try:
                original_init(self, model_s, model_t, distiller, **kwargs)
            except Exception as e:
                # 恢复原始配置并重新抛出异常
                dist_module._YOLOV8_DISTILL_LAYER = original_layers
                raise e
    
    # 替换方法
    YOLOv8DistillationLoss.__init__ = patched_init

# 在训练器中应用补丁
def patch_trainer():
    """修改BaseTrainer以使用自定义的蒸馏层配置"""
    original_setup = BaseTrainer._setup_train
    
    def patched_setup(self, world_size):
        # 在设置训练环境前应用补丁
        if hasattr(self, 'distillation') and self.distillation is not None:
            patch_yolov8_distillation()
        
        # 调用原始设置方法
        return original_setup(self, world_size)
    
    # 替换方法
    BaseTrainer._setup_train = patched_setup
