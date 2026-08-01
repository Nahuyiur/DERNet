# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pywt

from ultralytics.nn.modules.conv import Conv


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class LightLogGaborFilter(nn.Module):
    
    def __init__(self, in_channels, kernel_size=5, out_channels=None, reduce_ratio=0.125):
        super(LightLogGaborFilter, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.kernel_size = kernel_size
        self.reduce_channels = max(int(in_channels * reduce_ratio), 8)
        
        self.pre_reduce = nn.Sequential(
            nn.Conv2d(in_channels, self.reduce_channels, 1, bias=False),
            nn.BatchNorm2d(self.reduce_channels),
            nn.SiLU(),
        )
        
        self.ll_conv = nn.Conv2d(self.reduce_channels, self.reduce_channels, 3, padding=1, 
                                 groups=self.reduce_channels, bias=False)
        self.lh_conv = nn.Conv2d(self.reduce_channels, self.reduce_channels, 3, padding=1, 
                                 groups=self.reduce_channels, bias=False)
        self.hl_conv = nn.Conv2d(self.reduce_channels, self.reduce_channels, 3, padding=1, 
                                 groups=self.reduce_channels, bias=False)
        self.hh_conv = nn.Conv2d(self.reduce_channels, self.reduce_channels, 3, padding=1, 
                                 groups=self.reduce_channels, bias=False)
        
        self.pwconv = nn.Conv2d(self.reduce_channels, self.out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(self.out_channels)
        self.act = nn.SiLU()
        
        self._init_loggabor_weights()
    
    def _init_loggabor_weights(self):
        with torch.no_grad():
            ll_kernel = self._create_smooth_kernel(3)
            for i in range(self.reduce_channels):
                self.ll_conv.weight.data[i, 0] = ll_kernel
            
            lh_kernel = self._create_directional_kernel(3, orientation=0)
            for i in range(self.reduce_channels):
                self.lh_conv.weight.data[i, 0] = lh_kernel
            
            hl_kernel = self._create_directional_kernel(3, orientation=math.pi/2)
            for i in range(self.reduce_channels):
                self.hl_conv.weight.data[i, 0] = hl_kernel
            
            hh_kernel = self._create_directional_kernel(3, orientation=math.pi/4)
            for i in range(self.reduce_channels):
                self.hh_conv.weight.data[i, 0] = hh_kernel
    
    def _create_smooth_kernel(self, kernel_size):
        center = kernel_size // 2
        x, y = torch.meshgrid(torch.arange(kernel_size, dtype=torch.float32), 
                             torch.arange(kernel_size, dtype=torch.float32), 
                             indexing='ij')
        x = x - center
        y = y - center
        r = torch.sqrt(x**2 + y**2 + 1e-6)
        kernel = torch.exp(-r**2 / 2.0)
        return kernel / (kernel.sum() + 1e-6)
    
    def _create_directional_kernel(self, kernel_size, orientation):
        center = kernel_size // 2
        x, y = torch.meshgrid(torch.arange(kernel_size, dtype=torch.float32), 
                             torch.arange(kernel_size, dtype=torch.float32), 
                             indexing='ij')
        x = x - center
        y = y - center
        
        cos_orient = math.cos(orientation)
        sin_orient = math.sin(orientation)
        x_rot = x * cos_orient + y * sin_orient
        y_rot = -x * sin_orient + y * cos_orient
        
        r = torch.sqrt(x_rot**2 + y_rot**2 + 1e-6)
        kernel = torch.exp(-r**2 / 2.0) * torch.cos(x_rot)
        return kernel / (kernel.abs().sum() + 1e-6)
    
    def forward(self, x):
        x_reduced = self.pre_reduce(x)
        A1 = self.act(self.bn(self.pwconv(self.ll_conv(x_reduced))))  # LL
        A2 = self.act(self.bn(self.pwconv(self.lh_conv(x_reduced))))  # LH
        A3 = self.act(self.bn(self.pwconv(self.hl_conv(x_reduced))))  # HL
        A4 = self.act(self.bn(self.pwconv(self.hh_conv(x_reduced))))  # HH
        return [A1, A2, A3, A4]


class LightWTConv(nn.Module):


    BAND_IDX = {"LL": 0, "LH": 1, "HL": 2, "HH": 3}

    def __init__(self, in_channels, kernel_size=3, bands=("LL", "HH")):
        super().__init__()
        self.in_channels = in_channels
        self.bands = bands
        self.band_indices = [self.BAND_IDX[b] for b in bands]

        w = pywt.Wavelet("haar")
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32)
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32)

        dec_filters = torch.stack(
            [
                dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),  # LL
                dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),  # LH
                dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),  # HL
                dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1),  # HH
            ],
            dim=0,
        )

        rec_lo = torch.tensor(w.rec_lo[::-1], dtype=torch.float32).flip(dims=[0])
        rec_hi = torch.tensor(w.rec_hi[::-1], dtype=torch.float32).flip(dims=[0])
        rec_filters = torch.stack(
            [
                rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1),
            ],
            dim=0,
        )

        self.register_buffer(
            "dec_filters",
            dec_filters.unsqueeze(0).repeat(in_channels, 1, 1, 1).reshape(in_channels * 4, 1, 2, 2),
        )
        self.register_buffer(
            "rec_filters",
            rec_filters.unsqueeze(0).repeat(in_channels, 1, 1, 1).reshape(in_channels * 4, 1, 2, 2),
        )

        self.dwconv = nn.Conv2d(
            in_channels, in_channels, kernel_size, padding=autopad(kernel_size), groups=in_channels, bias=False
        )
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.dw_act = nn.SiLU()

        self.band_scale = nn.Parameter(torch.ones(len(bands)))

    def _wavelet_transform(self, x):
        B, C, H, W = x.shape
        if H % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1))
        if W % 2 == 1:
            x = F.pad(x, (0, 1, 0, 0))

        x_wt = F.conv2d(x, self.dec_filters, stride=2, groups=C, padding=0)
        _, _, H_half, W_half = x_wt.shape
        x_wt = x_wt.view(B, C, 4, H_half, W_half)
        return x_wt, (H, W)

    def _inverse_single_band(self, band, band_idx, original_hw):
        _, C, _, _ = band.shape
        filters = self.rec_filters[band_idx * C : (band_idx + 1) * C]
        rec = F.conv_transpose2d(band, filters, stride=2, groups=C, padding=0)
        return rec[:, :, : original_hw[0], : original_hw[1]]

    def forward(self, x):
        x_wt, original_hw = self._wavelet_transform(x)
        outputs = []
        for idx, band_idx in enumerate(self.band_indices):
            band = x_wt[:, :, band_idx]
            band = self.dwconv(band)
            if idx == 0:
                band = self.dw_bn(band)
            band = self.dw_act(band) * self.band_scale[idx]
            band_rec = self._inverse_single_band(band, band_idx, original_hw)
            outputs.append(band_rec)
        return outputs


class DWTC_Block_Lite(nn.Module):
   
    def __init__(
        self,
        c1,
        c2,
        k=1,
        s=1,
        p=None,
        g=1,
        d=1,
        act=True,
        loggabor_indices=(0, 1, 2, 3),
        wt_bands=(),
    ):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.s = s
        self.loggabor_indices = loggabor_indices
        self.wt_bands = wt_bands

        base_channel = min(c1, c2)
        c_lg = max(base_channel // 8, 8)
        c_mid = max(base_channel // 8, 8)

        self.loggabor = LightLogGaborFilter(c1, kernel_size=5, out_channels=c_lg)
        self.lg_scale = nn.Parameter(torch.ones(len(loggabor_indices)))

        self.use_wt = len(wt_bands) > 0
        if self.use_wt:
            self.wtconv = LightWTConv(c1, kernel_size=3, bands=wt_bands)
            self.wt_reduce = nn.Conv2d(c1, c_mid, 1, bias=False)
            self.wt_bn = nn.BatchNorm2d(c_mid)
            self.wt_act = nn.SiLU()
            self.wt_scale = nn.Parameter(torch.ones(len(wt_bands)))
        else:
            self.wtconv = None

        fusion_in_channels = len(loggabor_indices) * c_lg + (len(wt_bands) * c_mid if self.use_wt else 0)
        max_groups = min(8, fusion_in_channels, c2)
        fusion_groups = max_groups
        while fusion_groups > 1 and (
            fusion_in_channels % fusion_groups != 0 or c2 % fusion_groups != 0
        ):
            fusion_groups -= 1
        if fusion_in_channels % fusion_groups != 0 or c2 % fusion_groups != 0:
            fusion_groups = 1

        self.fusion_conv = nn.Conv2d(
            fusion_in_channels, c2, 1, stride=s, groups=fusion_groups, bias=False
        )
        self.fusion_bn = nn.BatchNorm2d(c2)
        self.fusion_act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

        self.use_residual = (c1 == c2 and s == 1)

    def forward(self, x):
        lg_components = self.loggabor(x)
        selected_lg = []
        for idx, comp_idx in enumerate(self.loggabor_indices):
            comp = lg_components[comp_idx]
            comp = comp * self.lg_scale[idx]
            selected_lg.append(comp)

        features = selected_lg
        if self.use_wt and self.wtconv is not None:
            wt_components = self.wtconv(x)
            for idx, comp in enumerate(wt_components):
                comp = self.wt_act(self.wt_bn(self.wt_reduce(comp)))
                comp = comp * self.wt_scale[idx]
                features.append(comp)

        Y = torch.cat(features, dim=1)
        Y = self.fusion_act(self.fusion_bn(self.fusion_conv(Y)))

        if self.use_residual:
            Y = x + Y

        return Y

    def forward_fuse(self, x):
        return self.forward(x)


class Bottleneck_DWTC_Lite(nn.Module):
    

    def __init__(self, c1, c2, shortcut=True, g=1, k=(1, 3), e=0.4, dw_alpha=0.5):
        super().__init__()
        k1 = k[0] if isinstance(k, (list, tuple)) else k
        k2 = k[1] if isinstance(k, (list, tuple)) else k
        self.c = max(int(c2 * e), 8)

        self.cv1 = Conv(c1, self.c, k1, 1)
        self.cv2 = Conv(self.c, self.c, k2, 1, g=g)
        self.cv3 = Conv(self.c, c2, 1, 1)

        self.dw = DWTC_Block_Lite(self.c, self.c, k=k2, s=1)
        self.alpha = nn.Parameter(torch.tensor(dw_alpha, dtype=torch.float32))

        self.add = shortcut and c1 == c2

    def forward(self, x):
        z = self.cv1(x)
        conv_out = self.cv2(z)
        dw_out = self.dw(z)
        fused = conv_out + self.alpha * dw_out
        y = self.cv3(fused)
        return x + y if self.add else y
class C3k_DWTC(nn.Module):
   

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
      
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        self.c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, self.c_, 1, 1)
        self.cv2 = Conv(c1, self.c_, 1, 1)
        self.cv3 = Conv(2 * self.c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck_DWTC_Lite(self.c_, self.c_, shortcut, g, k=(k, k)) for _ in range(n)))

    def forward(self, x):
        y1 = self.m(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat((y1, y2), 1))


class C3k_DWTC_Lite(nn.Module):
    

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        self.c_ = int(c2 * e)
        self.cv1 = Conv(c1, self.c_, 1, 1)
        self.cv2 = Conv(c1, self.c_, 1, 1)
        self.cv3 = Conv(2 * self.c_, c2, 1)
        self.m = nn.Sequential(
            *(Bottleneck_DWTC_Lite(self.c_, self.c_, shortcut, g, k=(k, k)) for _ in range(n))
        )

    def forward(self, x):
        y1 = self.m(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat((y1, y2), 1))


class C3k2_DWTC(nn.Module):
   
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
       
        super(C3k2_DWTC, self).__init__()
       
        from ultralytics.nn.modules.conv import Conv
        
       
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        
       
        if c3k:
            self.m = nn.ModuleList(
                C3k_DWTC(self.c, self.c, 2, shortcut, g, e=1.0) for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                Bottleneck_DWTC_Lite(self.c, self.c, shortcut, g, k=(3, 3))
                for _ in range(n)
            )
    
    def forward(self, x):
       
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    
    def forward_split(self, x):
        
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3k2_DWTC_Lite(nn.Module):
    

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        if c3k:
            self.m = nn.ModuleList(
                C3k_DWTC_Lite(self.c, self.c, 2, shortcut, g, e=1.0) for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                Bottleneck_DWTC_Lite(self.c, self.c, shortcut, g, k=(3, 3))
                for _ in range(n)
            )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


if __name__ == "__main__":
   
    print("testing DWTC-Block...")
    
    
    B, C1, H, W = 1, 64, 32, 32
    x = torch.randn(B, C1, H, W)
    print(f"input shape: {x.shape}")
    
    
    dwtc = DWTC_Block_Lite(c1=64, c2=64, k=1, s=1)
    out = dwtc(x)
    print(f"DWTC-Block output shape: {out.shape}")
    
    
    total_params = sum(p.numel() for p in dwtc.parameters())
    print(f"total params: {total_params:,}")
    
    
    try:
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../../'))
        from ultralytics.nn.modules.conv import Conv
        conv = Conv(64, 64, k=1, s=1)
        conv_params = sum(p.numel() for p in conv.parameters())
        print(f"origin Conv params: {conv_params:,}")
        print(f"param ratio: {total_params / conv_params:.2f}x")
    except ImportError:
        print("can't import origin Conv")
    
    print("DWTC-Block testing over！")

