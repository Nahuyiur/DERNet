# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class LKP(nn.Module):
   
    def __init__(self, dim, large_kernel=7, groups=8):
        super().__init__()
        self.dim = dim
        self.groups = groups
        
        self.large_dw = DWConv(dim, dim, large_kernel, 1)
        
        self.attention_gen = nn.Conv2d(dim, groups, 1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.large_dw(x)  
        
        attention = self.sigmoid(self.attention_gen(x))  # [B, groups, H, W]
        
        return attention


class SKA(nn.Module):

    def __init__(self, dim, small_kernel=3, groups=8):
        super().__init__()
        self.dim = dim
        self.small_kernel = small_kernel
        self.groups = groups
        
        self.dw_conv = nn.Conv2d(dim, dim, small_kernel, 1, 
                                padding=small_kernel//2, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        
    def forward(self, x, attention_weights):

        x = self.dw_conv(x)
        x = self.bn(x)
        
        b, c, h, w = x.size()
        channels_per_group = c // self.groups
        
        if attention_weights.shape[2:] != (h, w):
            attention_weights = F.interpolate(attention_weights, size=(h, w), mode='bilinear', align_corners=False)
        
        for g in range(self.groups):
            start_ch = g * channels_per_group
            end_ch = (g + 1) * channels_per_group
            x[:, start_ch:end_ch] = x[:, start_ch:end_ch] * attention_weights[:, g:g+1]
        
        return x


class LSConv(nn.Module):
   
    def __init__(self, dim, large_kernel=7, small_kernel=3, groups=8):
        super().__init__()
        self.dim = dim
        
        self.lkp = LKP(dim, large_kernel, groups)
        
        self.ska = SKA(dim, small_kernel, groups)
        
       
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        attention_weights = self.lkp(x)
        
        x = self.ska(x, attention_weights)
        
        x = self.bn(x)
        
        return x


class LSConv_SPPF(nn.Module):
    
    def __init__(self, c1, c2, large_kernel=7, small_kernel=3, groups=8, *args, **kwargs):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        if c1 != c2:
            self.proj = nn.Conv2d(c1, c2, 1, 1, bias=False)
            self.proj_bn = nn.BatchNorm2d(c2)
        else:
            self.proj = nn.Identity()
            self.proj_bn = nn.Identity()
        
        self.lsconv = LSConv(c2, large_kernel, small_kernel, groups)
        
    def forward(self, x):
        if isinstance(self.proj, nn.Identity):
            x = self.proj(x)
        else:
            x = self.proj_bn(self.proj(x))
        
        x = self.lsconv(x)
        
        return x


class C2LSConv(nn.Module):
    """C2f with LSConv module."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, large_kernel=7, small_kernel=3, groups=8):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(LSConv(self.c, self.c, large_kernel, small_kernel, groups) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class Bottleneck_LSConv(nn.Module):
    """Standard bottleneck with LSConv."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, large_kernel=7, small_kernel=3, groups=8):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = LSConv(c_, c2, large_kernel, small_kernel, groups)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
