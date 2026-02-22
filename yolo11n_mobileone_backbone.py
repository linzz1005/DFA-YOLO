# MobileOne Backbone适配模块
# 将MobileOne网络适配为YOLO backbone，输出多尺度特征

import torch
import torch.nn as nn
from typing import List, Optional
from mobileone import MobileOneBlock, SEBlock


class MobileOneBackbone(nn.Module):
    """
    MobileOne backbone适配YOLO，输出多尺度特征图
    
    输出特征图对应关系:
    - P3/8: stage2输出 (256通道)
    - P4/16: stage3输出 (512通道) 
    - P5/32: stage4输出 (1024通道)
    """
    
    def __init__(self,
                 num_blocks_per_stage: List[int] = [2, 8, 10, 1],
                 width_multipliers: Optional[List[float]] = [0.75, 1.0, 1.0, 2.0],
                 inference_mode: bool = False,
                 use_se: bool = False,
                 num_conv_branches: int = 1) -> None:
        """
        初始化MobileOne backbone
        
        Args:
            num_blocks_per_stage: 每个stage的block数量
            width_multipliers: 宽度倍数 
            inference_mode: 是否为推理模式
            use_se: 是否使用SE注意力
            num_conv_branches: 卷积分支数量
        """
        super().__init__()
        
        assert len(width_multipliers) == 4
        self.inference_mode = inference_mode
        self.in_planes = min(64, int(64 * width_multipliers[0]))
        self.use_se = use_se
        self.num_conv_branches = num_conv_branches
        
        # Stage 0: 输入处理 (3->64, stride=2) P1/2
        self.stage0 = MobileOneBlock(
            in_channels=3, 
            out_channels=self.in_planes,
            kernel_size=3, 
            stride=2, 
            padding=1,
            inference_mode=self.inference_mode,
            num_conv_branches=self.num_conv_branches
        )
        
        self.cur_layer_idx = 1
        
        # Stage 1: P2/4 (64通道)
        self.stage1 = self._make_stage(
            int(64 * width_multipliers[0]), 
            num_blocks_per_stage[0],
            num_se_blocks=0
        )
        
        # Stage 2: P3/8 (128通道) - YOLO P3特征层
        self.stage2 = self._make_stage(
            int(128 * width_multipliers[1]), 
            num_blocks_per_stage[1],
            num_se_blocks=0
        )
        
        # Stage 3: P4/16 (256通道) - YOLO P4特征层  
        self.stage3 = self._make_stage(
            int(256 * width_multipliers[2]),
            num_blocks_per_stage[2], 
            num_se_blocks=int(num_blocks_per_stage[2] // 2) if use_se else 0
        )
        
        # Stage 4: P5/32 (512通道) - YOLO P5特征层
        self.stage4 = self._make_stage(
            int(512 * width_multipliers[3]), 
            num_blocks_per_stage[3],
            num_se_blocks=num_blocks_per_stage[3] if use_se else 0
        )
    
    def _make_stage(self,
                    planes: int,
                    num_blocks: int,
                    num_se_blocks: int) -> nn.Sequential:
        """构建MobileOne stage"""
        # 获取所有层的stride
        strides = [2] + [1]*(num_blocks-1)
        blocks = []
        
        for ix, stride in enumerate(strides):
            use_se = False
            if num_se_blocks > num_blocks:
                raise ValueError("SE blocks数量不能超过总层数")
            if ix >= (num_blocks - num_se_blocks):
                use_se = True

            # Depthwise conv
            blocks.append(MobileOneBlock(
                in_channels=self.in_planes,
                out_channels=self.in_planes,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=self.in_planes,
                inference_mode=self.inference_mode,
                use_se=use_se,
                num_conv_branches=self.num_conv_branches
            ))
            
            # Pointwise conv
            blocks.append(MobileOneBlock(
                in_channels=self.in_planes,
                out_channels=planes,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=1,
                inference_mode=self.inference_mode,
                use_se=use_se,
                num_conv_branches=self.num_conv_branches
            ))
            
            self.in_planes = planes
            self.cur_layer_idx += 1
            
        return nn.Sequential(*blocks)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播，返回多尺度特征图
        
        Returns:
            List[torch.Tensor]: [P3, P4, P5] 特征图列表
        """
        # P1/2
        x = self.stage0(x)
        
        # P2/4  
        x = self.stage1(x)
        
        # P3/8 - 保存特征图
        p3 = self.stage2(x)
        
        # P4/16 - 保存特征图
        p4 = self.stage3(p3)
        
        # P5/32 - 保存特征图
        p5 = self.stage4(p4)
        
        return [p3, p4, p5]


# 预定义的MobileOne配置参数
MOBILEONE_PARAMS = {
    "s0": {"width_multipliers": [0.75, 1.0, 1.0, 2.0], "num_conv_branches": 4},
    "s1": {"width_multipliers": [1.5, 1.5, 2.0, 2.5], "num_conv_branches": 1},
    "s2": {"width_multipliers": [1.5, 2.0, 2.5, 4.0], "num_conv_branches": 1},
    "s3": {"width_multipliers": [2.0, 2.5, 3.0, 4.0], "num_conv_branches": 1},
    "s4": {"width_multipliers": [3.0, 3.5, 3.5, 4.0], "use_se": True, "num_conv_branches": 1},
}


def mobileone_backbone(variant: str = "s0", 
                      num_blocks_per_stage: List[int] = [2, 8, 10, 1],
                      inference_mode: bool = False) -> MobileOneBackbone:
    """
    获取MobileOne backbone
    
    Args:
        variant: MobileOne变体 (s0, s1, s2, s3, s4)
        num_blocks_per_stage: 每个stage的block数量
        inference_mode: 是否为推理模式
        
    Returns:
        MobileOneBackbone: 适配YOLO的MobileOne backbone
    """
    if variant not in MOBILEONE_PARAMS:
        raise ValueError(f"不支持的变体: {variant}, 支持的变体: {list(MOBILEONE_PARAMS.keys())}")
    
    params = MOBILEONE_PARAMS[variant]
    return MobileOneBackbone(
        num_blocks_per_stage=num_blocks_per_stage,
        inference_mode=inference_mode,
        **params
    )


if __name__ == "__main__":
    # 测试MobileOne backbone
    model = mobileone_backbone("s0")
    print(f"MobileOne backbone创建成功")
    
    # 测试前向传播
    x = torch.randn(1, 3, 640, 640)
    features = model(x)
    
    print(f"输入shape: {x.shape}")
    for i, feat in enumerate(features):
        print(f"P{i+3} 特征图shape: {feat.shape}")
