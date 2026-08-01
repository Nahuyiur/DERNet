# Ultralytics YOLO 🚀, AGPL-3.0 license


import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()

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


class LogGaborFilterLite(nn.Module):
   
    def __init__(self, in_channels, kernel_size=5, num_orientations=2, num_scales=1):
        super(LogGaborFilterLite, self).__init__()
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
            
            filter_tensor = torch.stack(filters, dim=0)
            filter_tensor = filter_tensor.squeeze(2)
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


class LGTConvNeckLite(nn.Module):
    
    def __init__(
        self,
        c1,
        c2=None,
        kernel_size=5,
        num_orientations=2,
        num_scales=1,
        active_orientations=0,
        active_scales=0,
        active_pairs=0,
    ):
        super(LGTConvNeckLite, self).__init__()
        
        if c2 is None:
            c2 = c1
            
        self.c1 = c1
        self.c2 = c2
        self.num_orientations = num_orientations
        self.num_scales = num_scales

        # Top-K ablation switches (0 means "use all")
        self.active_orientations = int(active_orientations) if active_orientations is not None else 0
        self.active_scales = int(active_scales) if active_scales is not None else 0
        self.active_pairs = int(active_pairs) if active_pairs is not None else 0

        if self.active_orientations < 0 or self.active_scales < 0 or self.active_pairs < 0:
            raise ValueError("active_orientations/active_scales/active_pairs must be >= 0")
        if self.active_orientations and self.active_orientations > self.num_orientations:
            raise ValueError("active_orientations must be <= num_orientations")
        if self.active_scales and self.active_scales > self.num_scales:
            raise ValueError("active_scales must be <= num_scales")
        if self.active_pairs and self.active_pairs > (self.num_orientations * self.num_scales):
            raise ValueError("active_pairs must be <= num_orientations*num_scales")
        
        self.loggabor_filter = LogGaborFilterLite(
            c1, kernel_size, num_orientations, num_scales
        )
        
        self.orientation_weights = nn.Parameter(torch.ones(num_orientations))
        self.scale_weights = nn.Parameter(torch.ones(num_scales))

        self.scale_factor = nn.Parameter(torch.ones(1) * 0.5)
        
        self.high_conv = Conv(c1, c2, 3, 1, g=c1 if c1 == c2 else 1)
        
        if c1 != c2:
            self.shortcut = Conv(c1, c2, 1, 1)
            print(f"use normal conv for shortcut")
            print(f"c1: {c1}, c2: {c2}, kernel_size: {kernel_size}")
        else:
            self.shortcut = nn.Identity()
            print(f"use identity for shortcut")

    @staticmethod
    def _topk_renorm(probs: torch.Tensor, k: int) -> torch.Tensor:
        """Hard top-k masking on a probability vector, then renormalize."""
        if k is None or k <= 0 or k >= probs.numel():
            return probs
        topk_idx = torch.topk(probs, k=k, dim=0, largest=True, sorted=False).indices
        mask = torch.zeros_like(probs)
        mask.scatter_(0, topk_idx, 1.0)
        probs = probs * mask
        return probs / (probs.sum() + 1e-12)

    def _band_weights(self) -> torch.Tensor:
        """Return per-(scale,orientation) weights tensor of shape [S, K]."""
        # Backward-compat for older pickled checkpoints that may not have
        # active_orientations/active_scales/active_pairs attributes.
        active_orientations = int(getattr(self, "active_orientations", 0) or 0)
        active_scales = int(getattr(self, "active_scales", 0) or 0)
        active_pairs = int(getattr(self, "active_pairs", 0) or 0)

        ow = F.softmax(self.orientation_weights, dim=0)
        sw = F.softmax(self.scale_weights, dim=0)

        # Optional Top-K along each axis
        if active_orientations:
            ow = self._topk_renorm(ow, active_orientations)
        if active_scales:
            sw = self._topk_renorm(sw, active_scales)

        w = sw[:, None] * ow[None, :]

        # Optional Top-K over combined (scale, orientation) pairs
        if active_pairs:
            flat = w.reshape(-1)
            topk_idx = torch.topk(flat, k=active_pairs, dim=0, largest=True, sorted=False).indices
            mask = torch.zeros_like(flat)
            mask.scatter_(0, topk_idx, 1.0)
            flat = flat * mask
            flat = flat / (flat.sum() + 1e-12)
            w = flat.view(self.num_scales, self.num_orientations)
        else:
            w = w / (w.sum() + 1e-12)

        return w
    
    def forward(self, x):
        
        identity = self.shortcut(x)
        
        subbands = self.loggabor_filter(x)  # [B, C, K*S, H, W]
        
        B, C, total_filters, H, W = subbands.shape
        subbands_reshaped = subbands.view(B, C, self.num_scales, self.num_orientations, H, W)
        
        w = self._band_weights()  # [S, K]
        f_high = (subbands_reshaped * w[None, None, :, :, None, None]).sum(dim=(2, 3))
        
        f_high = f_high * torch.sigmoid(self.scale_factor)
        
        f_high = self.high_conv(f_high)
        
        out = identity + f_high
        
        return out


class LGTConvNeckLiteV2(nn.Module):
   
    def __init__(self, c1, c2=None, kernel_size=5, num_orientations=2, num_scales=1):
        super(LGTConvNeckLiteV2, self).__init__()
        
        if c2 is None:
            c2 = c1
            
        self.c1 = c1
        self.c2 = c2
        self.num_orientations = num_orientations
        self.num_scales = num_scales
        
        self.loggabor_filter = LogGaborFilterLite(
            c1, kernel_size, num_orientations, num_scales
        )
        
        self.high_conv = Conv(c1, c2, 3, 1, g=c1 if c1 == c2 else 1)
        
        if c1 != c2:
            self.shortcut = Conv(c1, c2, 1, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
       
        identity = self.shortcut(x)
        
        subbands = self.loggabor_filter(x)  # [B, C, K*S, H, W]
        
        f_high = subbands.mean(dim=2)  # [B, C, H, W]
        
        f_high = self.high_conv(f_high)
        
        out = identity + f_high
        
        return out


class LGTConvNeckUltraLite(nn.Module):
      
    def __init__(self, c1, c2=None, kernel_size=5):
        super(LGTConvNeckUltraLite, self).__init__()
        
        if c2 is None:
            c2 = c1
            
        self.loggabor_filter = LogGaborFilterLite(c1, kernel_size, num_orientations=1, num_scales=1)
        
        self.conv = Conv(c1, c2, 3, 1, g=c1 if c1 == c2 else 1)
        
        if c1 != c2:
            self.shortcut = Conv(c1, c2, 1, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        subbands = self.loggabor_filter(x)  # [B, C, 1, H, W]
        f_high = subbands.squeeze(2)  # [B, C, H, W]
        
        f_high = self.conv(f_high)
        
        return identity + f_high


__all__ = [
    'LGTConvNeckLite',      
    'LGTConvNeckLiteV2',    
    'LGTConvNeckUltraLite', 
    'LogGaborFilterLite',   
]

