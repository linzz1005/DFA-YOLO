# MobileOne模块整合到Ultralytics YOLO
# 将MobileOne的核心模块导入到YOLO框架中

import torch
import torch.nn as nn
from typing import List, Optional, Tuple
import torch.nn.functional as F

# 导入MobileOne的核心模块
from mobileone import MobileOneBlock, SEBlock


# 自定义MobileOne风格的卷积模块，适配YOLO的参数格式
class MobileOneConv(nn.Module):
    """MobileOne风格的卷积模块，适配YOLO参数格式"""
    
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True, inference_mode=False):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数  
            k: kernel size
            s: stride
            p: padding
            g: groups
            d: dilation
            act: 是否使用激活函数
            inference_mode: 是否为推理模式
        """
        super().__init__()
        if p is None:
            p = k // 2
            
        self.mobile_block = MobileOneBlock(
            in_channels=c1,
            out_channels=c2,
            kernel_size=k,
            stride=s,
            padding=p,
            dilation=d,
            groups=g,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1
        )
    
    def forward(self, x):
        return self.mobile_block(x)


class MobileOneC3(nn.Module):
    """MobileOne风格的C3模块"""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """
        Args:
            c1: 输入通道数
            c2: 输出通道数
            n: Bottleneck数量
            shortcut: 是否使用shortcut
            g: groups
            e: 扩展因子
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = MobileOneConv(c1, c_, 1, 1)
        self.cv2 = MobileOneConv(c1, c_, 1, 1)
        self.cv3 = MobileOneConv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*(MobileOneBottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class MobileOneBottleneck(nn.Module):
    """MobileOne风格的Bottleneck"""
    
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = MobileOneConv(c1, c_, k[0], 1)
        self.cv2 = MobileOneConv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


# 测试函数
def test_mobileone_modules():
    """测试MobileOne模块"""
    print("测试MobileOne模块...")
    
    # 测试MobileOneConv
    conv = MobileOneConv(3, 64, 3, 2, 1)
    x = torch.randn(1, 3, 640, 640)
    y = conv(x)
    print(f"MobileOneConv输入: {x.shape}, 输出: {y.shape}")
    
    # 测试MobileOneC3
    c3 = MobileOneC3(64, 128, n=2)
    x = torch.randn(1, 64, 320, 320)
    y = c3(x)
    print(f"MobileOneC3输入: {x.shape}, 输出: {y.shape}")
    
    print("所有MobileOne模块测试通过！")


if __name__ == "__main__":
    test_mobileone_modules()



































