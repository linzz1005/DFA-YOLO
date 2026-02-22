import torch
import torch.nn as nn


class FocalModulation(nn.Module):
    def __init__(self, c1, focal_window=3, focal_level=2, focal_factor=2, bias=True, proj_drop=0.,
                 use_postln_in_modulation=False, normalize_modulator=False):
        super().__init__()
        
        # 处理YOLO配置传入的参数
        # 在YOLO的配置中，可能会传入[focal_window]这样的列表参数
        if isinstance(c1, (list, tuple)):
            if len(c1) > 0:
                focal_window = c1[0]  # 将第一个参数作为focal_window
            c1 = None  # 延迟初始化，从输入中获取通道数
        
        # Debug: Print received parameters
        print(f"FocalModulation init: c1={c1}, focal_window={focal_window}, focal_level={focal_level}")

        self.c1 = c1
        self.focal_window = focal_window
        self.focal_level = focal_level
        self.focal_factor = focal_factor
        self.use_postln_in_modulation = use_postln_in_modulation
        self.normalize_modulator = normalize_modulator
        self.bias = bias
        self.proj_drop_rate = proj_drop
        
        # 延迟初始化标志
        self.lazy_init = c1 is None
        
        if not self.lazy_init:
            self._init_layers()

    def _init_layers(self):
        """初始化所有层"""
        dim = self.c1
        
        self.f_linear = nn.Conv2d(dim, 2 * dim + (self.focal_level + 1), kernel_size=1, bias=self.bias)
        self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=self.bias)

        self.act = nn.GELU()
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.proj_drop = nn.Dropout(self.proj_drop_rate)
        self.focal_layers = nn.ModuleList()

        self.kernel_sizes = []
        for k in range(self.focal_level):
            kernel_size = self.focal_factor * k + self.focal_window
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1,
                              groups=dim, padding=kernel_size // 2, bias=False),
                    nn.GELU(),
                )
            )
            self.kernel_sizes.append(kernel_size)
        if self.use_postln_in_modulation:
            self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        """
        Args:
            x: input features with shape of (B, C, H, W)
        """
        # 如果需要延迟初始化，现在进行初始化
        if self.lazy_init:
            self.c1 = x.shape[1]  # 从输入获取通道数
            self._init_layers()
            # 将参数移到正确的设备
            self.to(x.device)
            self.lazy_init = False
            
        C = x.shape[1]

        # pre linear projection
        x = self.f_linear(x).contiguous()
        q, ctx, gates = torch.split(x, (C, C, self.focal_level + 1), 1)

        # context aggreation
        ctx_all = 0.0
        for l in range(self.focal_level):
            ctx = self.focal_layers[l](ctx)
            ctx_all = ctx_all + ctx * gates[:, l:l + 1]
        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level:]

        # normalize context
        if self.normalize_modulator:
            ctx_all = ctx_all / (self.focal_level + 1)

        # focal modulation
        x_out = q * self.h(ctx_all)
        x_out = x_out.contiguous()
        if self.use_postln_in_modulation:
            x_out = self.ln(x_out)

        # post linear porjection
        x_out = self.proj(x_out)
        x_out = self.proj_drop(x_out)
        return x_out
