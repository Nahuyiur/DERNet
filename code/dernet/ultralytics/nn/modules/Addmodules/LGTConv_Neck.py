# Ultralytics YOLO 🚀, AGPL-3.0 license


import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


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
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class LogGaborFilterNeck(nn.Module):
  
    def __init__(self, in_channels, kernel_size=5, num_orientations=2, num_scales=1):
        super(LogGaborFilterNeck, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.num_orientations = num_orientations  
        self.num_scales = num_scales  
        
        self.total_filters = num_orientations * num_scales
        self.grouped_conv = nn.Conv2d(
            in_channels, 
            in_channels * self.total_filters, 
            kernel_size, 
            padding=autopad(kernel_size), 
            groups=in_channels,
            bias=False
        )
        
        self._init_loggabor_filters()
        
    def _init_loggabor_filters(self):
        with torch.no_grad():
            filters = []
            for s in range(self.num_scales):
                for k in range(self.num_orientations):
                    orientation = k * math.pi / self.num_orientations
                    scale = 0.5 + s * 0.3  
                    
                    lg_filter = self._create_loggabor_kernel(
                        self.kernel_size, orientation, scale
                    )
                    filters.append(lg_filter)
            
            filter_tensor = torch.stack(filters, dim=0)  # [total_filters, 1, 1, kernel_size, kernel_size]
            filter_tensor = filter_tensor.squeeze(2)  # [total_filters, 1, kernel_size, kernel_size]
            repeated_filters = filter_tensor.repeat(self.in_channels, 1, 1, 1)
            self.grouped_conv.weight.data = repeated_filters
    
    def _create_loggabor_kernel(self, kernel_size, orientation, scale):
        center = kernel_size // 2
        x, y = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size), indexing='ij')
        x = x.float() - center
        y = y.float() - center
        
        cos_orient = math.cos(orientation)
        sin_orient = math.sin(orientation)
        x_rot = x * cos_orient + y * sin_orient
        y_rot = -x * sin_orient + y * cos_orient
        
        r = torch.sqrt(x_rot**2 + y_rot**2)
        theta = torch.atan2(y_rot, x_rot)
        
        r = torch.clamp(r, min=1e-6)
        
        scale_tensor = torch.tensor(scale, dtype=torch.float32)
        log_gabor = torch.exp(-(torch.log(r / scale_tensor)**2) / (2 * torch.log(torch.tensor(2.0))**2))
        log_gabor = log_gabor * torch.cos(theta)
        
        return log_gabor.unsqueeze(0).unsqueeze(0)
    
    def forward(self, x):
        out = self.grouped_conv(x)
        
        B, C_total, H, W = out.shape
        C = self.in_channels
        out = out.view(B, C, self.total_filters, H, W)
        
        return out


class NeckChannelAttention(nn.Module):
   
    def __init__(self, channels, reduction=4):
        super(NeckChannelAttention, self).__init__()
        self.channels = channels
        self.reduction = reduction
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Squeeze
        y = self.global_pool(x).view(B, C)
        
        # Excitation
        y = self.fc(y).view(B, C, 1, 1)
        
        # Scale
        out = x * y
        return out


class NeckSpatialAttention(nn.Module):
  
    def __init__(self, channels):
        super(NeckSpatialAttention, self).__init__()
        self.spatial_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.reduce_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        out = self.sigmoid(self.reduce_conv(self.spatial_conv(x)))
        return out


class LGTConvNeck(nn.Module):
    
    def __init__(self, c1, c2, p_channels=None, kernel_size=5, num_orientations=2, num_scales=1, reduction=4):
        super(LGTConvNeck, self).__init__()
        self.c1 = c1  
        self.c2 = c2  
        self.p_channels = p_channels or c1  
        self.num_orientations = num_orientations
        self.num_scales = num_scales
        
        self._init_high_freq_branch(c1, kernel_size, reduction)
        
        self._init_low_freq_branch(c1)
        
        self._init_pi_branch(self.p_channels)
        
        self._init_final_fusion(c1, self.p_channels, c2)
        
        self.alpha = nn.Parameter(torch.tensor(0.5))  
        self.beta = nn.Parameter(torch.tensor(0.5))   
        self.gamma = nn.Parameter(torch.tensor(0.1))  
    
    def _init_high_freq_branch(self, c1, kernel_size, reduction):
       
        self.loggabor_filter = LogGaborFilterNeck(c1, kernel_size, self.num_orientations, self.num_scales)
        
        self.high_ch_attention = NeckChannelAttention(c1, reduction)
        
        self.orientation_weights = nn.Parameter(torch.ones(self.num_orientations))
        self.scale_weights = nn.Parameter(torch.ones(self.num_scales))
        
        self.high_conv = Conv(c1, c1, 3, 1, g=c1)  # DWConv
        
    def _init_low_freq_branch(self, c1):
        self.low_conv = Conv(c1, c1, 5, 1, g=c1)  # 5x5 DWConv
        
    def _init_pi_branch(self, p_channels):
        self.pi_conv = Conv(p_channels, p_channels, 3, 1)
        
    def _init_final_fusion(self, c1, p_channels, c2):
        if c1 != p_channels:
            self.channel_align = Conv(p_channels, c1, 1, 1)
        else:
            self.channel_align = nn.Identity()
            
        self.final_conv = Conv(c1 * 2, c2, 1, 1)  
        
    def forward(self, ci, pi_plus_1=None):
        
        f_high = self._high_freq_branch(ci)
        
        f_low = self._low_freq_branch(ci)
        
        f_ci = self.alpha * f_high + (1 - self.alpha) * f_low
        
        if pi_plus_1 is not None:
            f_pi = self._pi_branch(pi_plus_1)
            
            f_pi_aligned = self.channel_align(f_pi)
            
            if f_pi_aligned.shape[2:] != f_ci.shape[2:]:
                f_pi_aligned = F.interpolate(f_pi_aligned, size=f_ci.shape[2:], mode='nearest')
            
            f_concat = torch.cat([f_ci, f_pi_aligned], dim=1)
        else:
            f_concat = torch.cat([f_ci, f_ci], dim=1)
        
        f_out = self.final_conv(f_concat)
        
        if ci.shape[1] == f_out.shape[1] and ci.shape[2:] == f_out.shape[2:]:
            f_out = ci + self.gamma * f_out
        
        return f_out
    
    def _high_freq_branch(self, x):
        
        subbands = self.loggabor_filter(x)  # [B, C, K*S, H, W]
        
        B, C, total_filters, H, W = subbands.shape
        subbands_reshaped = subbands.view(B, C, self.num_scales, self.num_orientations, H, W)
        
        orientation_weights = F.softmax(self.orientation_weights, dim=0)
        scale_weights = F.softmax(self.scale_weights, dim=0)
        
        f_high = torch.zeros_like(subbands_reshaped[:, :, 0, 0, :, :])
        for s in range(self.num_scales):
            for k in range(self.num_orientations):
                f_high += scale_weights[s] * orientation_weights[k] * subbands_reshaped[:, :, s, k, :, :]
        
        f_high = self.high_ch_attention(f_high)
        
        f_high = self.high_conv(f_high)
        
        return f_high
    
    def _low_freq_branch(self, x):
        f_low = self.low_conv(x)
        
        return f_low
    
    def _pi_branch(self, x):
        f_pi = self.pi_conv(x)
        
        return f_pi


class NeckFusionModule(nn.Module):
   
    def __init__(self, ci_channels, pi_channels, out_channels, 
                 kernel_size=5, num_orientations=2, num_scales=1):
        super(NeckFusionModule, self).__init__()
        
        self.lgt_neck = LGTConvNeck(
            ci_channels, out_channels, pi_channels,
            kernel_size, num_orientations, num_scales
        )
        
    def forward(self, ci, pi_plus_1=None):
        
        return self.lgt_neck(ci, pi_plus_1)


class C2f_LGTNeck(nn.Module):
   
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, 
                 pi_channels=None, kernel_size=5):
        super(C2f_LGTNeck, self).__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        
        self.m = nn.ModuleList([
            LGTConvNeck(self.c, self.c, pi_channels, kernel_size) 
            for _ in range(n)
        ])
        
    def forward(self, x, pi_plus_1=None):
        
        y = list(self.cv1(x).chunk(2, 1))
        
        for i, module in enumerate(self.m):
            if i == 0 and pi_plus_1 is not None:
                y.append(module(y[-1], pi_plus_1))
            else:
                y.append(module(y[-1]))
                
        return self.cv2(torch.cat(y, 1))


if __name__ == "__main__":
    
    print("Testing LGT-Conv Neck module...")
    
    
    batch_size, height, width = 2, 32, 32
    ci_channels, pi_channels = 256, 512
    
    ci = torch.rand(batch_size, ci_channels, height, width)
    pi_plus_1 = torch.rand(batch_size, pi_channels, height, width)
    
    print(f"Ci shape: {ci.shape}")
    print(f"Pi+1 shape: {pi_plus_1.shape}")
    
    lgt_neck = LGTConvNeck(ci_channels, 256, pi_channels)
    out = lgt_neck(ci, pi_plus_1)
    print(f"LGTConvNeck output shape: {out.shape}")
    
    fusion_module = NeckFusionModule(ci_channels, pi_channels, 256)
    out2 = fusion_module(ci, pi_plus_1)
    print(f"NeckFusionModule output shape: {out2.shape}")
    
    c2f_neck = C2f_LGTNeck(ci_channels, 256, n=2, pi_channels=pi_channels)
    out3 = c2f_neck(ci, pi_plus_1)
    print(f"C2f_LGTNeck output shape: {out3.shape}")
    
    print("LGT-Conv Neck module test completed!")
