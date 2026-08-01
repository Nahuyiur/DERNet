# Ultralytics YOLO 🚀, AGPL-3.0 license


import torch
import torch.nn as nn
import torch.nn.functional as F
import math


from ultralytics.nn.modules.conv import Conv, autopad


class LargePoolPerception(nn.Module):
   
    def __init__(self, dim, large_kernel=7):
        super().__init__()
        self.dim = dim

        self.large_pool = nn.MaxPool2d(kernel_size=large_kernel, stride=1, padding=autopad(large_kernel))
        
        
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 64, 1, bias=False),  
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 64, dim, 1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
       
        global_context = self.large_pool(x)
        
       
        att_weights = self.channel_att(global_context)
        global_context = global_context * att_weights
        
        return global_context


class SmallPoolAggregation(nn.Module):

    def __init__(self, dim, small_kernel=3):
        super().__init__()
        self.dim = dim
        
        self.small_pool = nn.MaxPool2d(kernel_size=small_kernel, stride=1, padding=autopad(small_kernel))
        
        self.spatial_att = nn.Sequential(
            nn.Conv2d(dim, 1, 1, bias=False),  
            nn.Sigmoid()
        )
        
    def forward(self, x):
       
        local_features = self.small_pool(x)
        
        att_weights = self.spatial_att(local_features)
        local_features = local_features * att_weights
        
        return local_features


class LSPool(nn.Module):
    
    def __init__(self, dim, large_kernel=7, small_kernel=3):
        super().__init__()
        self.dim = dim
        
        self.lpp = LargePoolPerception(dim, large_kernel)
        
        self.spa = SmallPoolAggregation(dim, small_kernel)
        
        self.fusion = nn.Conv2d(dim * 2, dim, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        global_context = self.lpp(x)
        
        local_features = self.spa(x)
        
        if global_context.shape[2:] != local_features.shape[2:]:
            target_size = global_context.shape[2:]
            local_features = F.interpolate(local_features, size=target_size, mode='bilinear', align_corners=False)
        
        fused_features = torch.cat([global_context, local_features], dim=1)
        fused_features = self.fusion(fused_features)
        fused_features = self.bn(fused_features)
        
        return fused_features


class LSPool_SPPF(nn.Module):
   
    def __init__(self, c1, c2, k=5, *args, **kwargs):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        
        self.large_pool = nn.MaxPool2d(kernel_size=7, stride=1, padding=3)
        self.small_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_, c_ // 16, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_ // 16, c_, 1, bias=False),
            nn.Sigmoid()
        )
        
        self.spatial_att = nn.Sequential(
            nn.Conv2d(c_, 1, 1, bias=False),
            nn.Sigmoid()
        )
        
        self.fusion_conv = nn.Conv2d(c_ * 4, c_, 1, 1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(c_)
        self.fusion_act = nn.ReLU(inplace=True)
        
    def forward(self, x):
        
        y = [self.cv1(x)]
        
        large_branch = self.large_pool(y[-1])
        channel_att_weights = self.channel_att(large_branch)
        large_branch = large_branch * channel_att_weights
        spatial_att_weights = self.spatial_att(large_branch)
        large_branch = large_branch * spatial_att_weights
        y.append(large_branch)
        
        small_branch = self.small_pool(y[-1])
        channel_att_weights = self.channel_att(small_branch)
        small_branch = small_branch * channel_att_weights
        spatial_att_weights = self.spatial_att(small_branch)
        small_branch = small_branch * spatial_att_weights
        y.append(small_branch)
        
        large_branch2 = self.large_pool(y[-1])
        channel_att_weights = self.channel_att(large_branch2)
        large_branch2 = large_branch2 * channel_att_weights
        spatial_att_weights = self.spatial_att(large_branch2)
        large_branch2 = large_branch2 * spatial_att_weights
        y.append(large_branch2)
        
        return self.cv2(torch.cat(y, 1))



class C2LSPool(nn.Module):
    """C2f with LSPool module."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, large_kernel=7, small_kernel=3):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(LSPool(self.c, large_kernel, small_kernel) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class Bottleneck_LSPool(nn.Module):
    """Standard bottleneck with LSPool."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, large_kernel=7, small_kernel=3):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = LSPool(c_, large_kernel, small_kernel)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
