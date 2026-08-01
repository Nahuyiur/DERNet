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


class LogGaborFilter(nn.Module):
   
    def __init__(self, in_channels, out_channels, kernel_size=5, num_orientations=2, num_scales=1):
        super(LogGaborFilter, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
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
        
        return log_gabor.unsqueeze(0).unsqueeze(0)  # [1, 1, kernel_size, kernel_size]
    
    def forward(self, x):
       
        out = self.grouped_conv(x)
        
        B, C_total, H, W = out.shape
        C = self.out_channels
        out = out.view(B, C, self.total_filters, H, W)
        
        return out


class SEAttention(nn.Module):
   
    def __init__(self, channels, reduction=4):
        super(SEAttention, self).__init__()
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


class LightSpatialAttention(nn.Module):
   
    def __init__(self, channels):
        super(LightSpatialAttention, self).__init__()
        self.spatial_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.reduce_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        out = self.sigmoid(self.reduce_conv(self.spatial_conv(x)))
        return out


class GhostConv(nn.Module):
   
    def __init__(self, c1, c2, k=3, s=1):
        super(GhostConv, self).__init__()
        c_ = c2 // 2
        self.cv1 = nn.Conv2d(c1, c_, k, s, autopad(k), bias=False)
        self.cv2 = nn.Conv2d(c_, c2, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
    
    def forward(self, x):
        y = self.act(self.bn1(self.cv1(x)))
        out = self.act(self.bn2(self.cv2(y)))
        return out


class RepConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        super(RepConv, self).__init__()
        self.cv1 = nn.Conv2d(c1, c2, k, s, autopad(k), bias=False)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
    
    def forward(self, x):
        out = self.act(self.bn(self.cv1(x) + self.cv2(x)))
        return out


class LGTConv(nn.Module):
  
    def __init__(self, c1, c2, kernel_size=5, num_orientations=2, num_scales=1, reduction=4):
        super(LGTConv, self).__init__()
        self.c1 = c1
        self.c2 = c2
        self.num_orientations = num_orientations
        self.num_scales = num_scales
        
        self._init_high_freq_branch(c1, c2, kernel_size, reduction)
        
        self._init_low_freq_branch(c1, c2)
        
        self._init_fusion(c1, c2)
        
        self.beta1 = nn.Parameter(torch.tensor(0.5))
        self.beta2 = nn.Parameter(torch.tensor(0.5))
        self.theta = nn.Parameter(torch.tensor(0.1))  
    
    def _init_high_freq_branch(self, c1, c2, kernel_size, reduction):
        
        self.loggabor_filter = LogGaborFilter(c1, c1, kernel_size, self.num_orientations, self.num_scales)
        
        self.global_se_attention = SEAttention(c1, reduction)
        
        self.orientation_weights = nn.Parameter(torch.ones(self.num_orientations))
        self.scale_weights = nn.Parameter(torch.ones(self.num_scales))
        
        self.fast_dwconv = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)  # DWConv
        self.fast_bn = nn.BatchNorm2d(c1)
        self.fast_act = nn.SiLU()
        
        self.high_fusion = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)  # DWConv
        self.high_fusion_bn = nn.BatchNorm2d(c1)
        self.high_fusion_act = nn.SiLU()
    
    def _init_low_freq_branch(self, c1, c2):
       
        self.low_conv = nn.Conv2d(c1, c1, 5, 1, 2, groups=c1, bias=False)  
        self.low_bn = nn.BatchNorm2d(c1)
        self.low_act = nn.SiLU()
    
    def _init_fusion(self, c1, c2):
       
        self.final_pwconv = nn.Conv2d(c1 * 2, c2, 1, 1, groups=4, bias=False)
        self.final_bn = nn.BatchNorm2d(c2)
        self.final_act = nn.SiLU()
    
    def forward(self, x):
       
        f_high = self._high_freq_branch(x)
            
        f_low = self._low_freq_branch(x)
        
        f_out = self._final_fusion(f_high, f_low)
        
        output = x + self.theta * f_out
        
        return output
    
    def _high_freq_branch(self, x):
       
        subbands = self.loggabor_filter(x)  # [B, C, K*S, H, W]
        
        f_high_att = self._complex_branch_a1(subbands)
        
        f_high_fast = self._simple_branch_a2(x)
        
        f_high_merge = self.beta1 * f_high_att + self.beta2 * f_high_fast
        
        f_high_out = self.high_fusion_act(self.high_fusion_bn(self.high_fusion(f_high_merge)))
        
        return f_high_out
    
    def _complex_branch_a1(self, subbands):
        
        B, C, total_filters, H, W = subbands.shape
        
        subbands_reshaped = subbands.view(B, C, self.num_scales, self.num_orientations, H, W)
        
        orientation_weights = F.softmax(self.orientation_weights, dim=0)
        scale_weights = F.softmax(self.scale_weights, dim=0)
        
        f_high_att = torch.zeros_like(subbands_reshaped[:, :, 0, 0, :, :])
        for s in range(self.num_scales):
            for k in range(self.num_orientations):
                f_high_att += scale_weights[s] * orientation_weights[k] * subbands_reshaped[:, :, s, k, :, :]
        
        f_high_att = self.global_se_attention(f_high_att)
        
        return f_high_att
    
    def _simple_branch_a2(self, x):
        
        f_high_fast = self.fast_act(self.fast_bn(self.fast_dwconv(x)))
        
        return f_high_fast
    
    def _low_freq_branch(self, x):
        
        f_low_proc = self.low_act(self.low_bn(self.low_conv(x)))
        
        return f_low_proc
    
    def _final_fusion(self, f_high, f_low):
        
        concat_features = torch.cat([f_low, f_high], dim=1)
        
        pw_out = self.final_pwconv(concat_features)
        
        final_out = self.final_act(self.final_bn(pw_out))
        
        return final_out


class Bottleneck_LGTConv(nn.Module):
   
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super(Bottleneck_LGTConv, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        
        self.cv1 = nn.Conv2d(c1, c_, k[0], 1, autopad(k[0]), bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act1 = nn.SiLU()
        
        if c_ == c2 and c_ == c1:
            self.cv2 = LGTConv(c_, c2)
        else:
            self.cv2 = nn.Conv2d(c_, c2, k[1], 1, autopad(k[1]), groups=g, bias=False)
            self.bn2 = nn.BatchNorm2d(c2)
            self.act2 = nn.SiLU()
        
        self.add = shortcut and c1 == c2
    
    def forward(self, x):
        
        if hasattr(self.cv2, 'forward') and isinstance(self.cv2, LGTConv):
            
            return x + self.cv2(self.act1(self.bn1(self.cv1(x)))) if self.add else self.cv2(self.act1(self.bn1(self.cv1(x))))
        else:
            
            return x + self.act2(self.bn2(self.cv2(self.act1(self.bn1(self.cv1(x)))))) if self.add else self.act2(self.bn2(self.cv2(self.act1(self.bn1(self.cv1(x))))))


class C2f_LGTConv(nn.Module):
  
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super(C2f_LGTConv, self).__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.act1 = nn.SiLU()
        
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()
        
        self.m = nn.ModuleList(Bottleneck_LGTConv(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
    
    def forward(self, x):
        
        y = list(self.act1(self.bn1(self.cv1(x))).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.act2(self.bn2(self.cv2(torch.cat(y, 1))))


class C3k2_LGTConv(C2f_LGTConv):
   
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super(C3k2_LGTConv, self).__init__(c1, c2, n, shortcut, g, e)
        pass


if __name__ == "__main__":
   
    print("Testing LGT-Conv module (LIGHT version)...")
    
   
    image_size = (1, 64, 32, 32)  
    image = torch.rand(*image_size)
    print(f"Input image shape: {image.shape}")
    
    lgtconv = LGTConv(64, 64)
    out = lgtconv(image)
    print(f"LGTConv (LIGHT) output shape: {out.shape}")
    
    c3k2_lgtconv = C3k2_LGTConv(64, 64)
    out2 = c3k2_lgtconv(image)
    print(f"C3k2_LGTConv (LIGHT) output shape: {out2.shape}")
    
    print("LGT-Conv module (LIGHT version) test completed!")
