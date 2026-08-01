"""
HS-FPN adapted for Ultralytics YOLO (from the HS-FPN paper, integrated with this codebase).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_dct as DCT
from einops import rearrange

__all__ = ['HS_FPN']

class Conv(nn.Module):
    """Standard conv + BN + optional SiLU."""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p or k//2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class DctSpatialInteraction(nn.Module):
    """Spatial path: DCT-domain high-frequency emphasis."""
    def __init__(self, in_channels, ratio=0.5, isdct=True):
        super().__init__()
        self.ratio = ratio
        self.isdct = isdct

        if not self.isdct:
            self.spatial1x1 = Conv(in_channels, 1, 1)

    def _compute_weight(self, h, w, ratio):
        """Build a low-pass suppression mask in DCT domain."""
        weight = torch.ones(h, w)
        center_h, center_w = h // 2, w // 2
        mask_h = int(h * ratio)
        mask_w = int(w * ratio)

        start_h = max(0, center_h - mask_h // 2)
        end_h = min(h, center_h + mask_h // 2)
        start_w = max(0, center_w - mask_w // 2)
        end_w = min(w, center_w + mask_w // 2)

        weight[start_h:end_h, start_w:end_w] = 0
        return weight

    def forward(self, x):
        _, _, h0, w0 = x.size()

        if not self.isdct:
            return x * torch.sigmoid(self.spatial1x1(x))

        idct = DCT.dct_2d(x, norm='ortho')
        weight = self._compute_weight(h0, w0, self.ratio).to(x.device)
        weight = weight.view(1, 1, h0, w0).expand_as(idct)

        dct = idct * weight
        dct_ = DCT.idct_2d(dct, norm='ortho')

        spatial_mask = torch.sigmoid(dct_)
        return x * spatial_mask

class DctChannelInteraction(nn.Module):
    """Channel path: DCT along flattened H*W."""
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.ratio = ratio
        self.channel_conv = Conv(in_channels, in_channels, 1)

    def _compute_weight(self, c, ratio):
        """Channel-axis suppression mask."""
        weight = torch.ones(c)
        center = c // 2
        mask_size = int(c * ratio)
        start = max(0, center - mask_size // 2)
        end = min(c, center + mask_size // 2)
        weight[start:end] = 0
        return weight

    def forward(self, x):
        b, c, h, w = x.size()

        x_flat = x.view(b, c, -1)
        idct = DCT.dct_2d(x_flat, norm='ortho')

        weight = self._compute_weight(c, self.ratio).to(x.device)
        weight = weight.view(1, c, 1).expand_as(idct)

        dct = idct * weight
        dct_ = DCT.idct_2d(dct, norm='ortho')

        channel_mask = torch.sigmoid(dct_.view(b, c, h, w))
        return x * channel_mask

class HFP(nn.Module):
    """High-frequency perception: spatial + channel DCT branches."""
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.spatial_interaction = DctSpatialInteraction(in_channels, ratio, isdct=True)
        self.channel_interaction = DctChannelInteraction(in_channels, ratio)

    def forward(self, x):
        spatial_out = self.spatial_interaction(x)
        channel_out = self.channel_interaction(x)
        return spatial_out + channel_out

class SDP(nn.Module):
    """Light conv stack for spatial dependency."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = Conv(in_channels, out_channels, 1)
        self.conv2 = Conv(out_channels, out_channels, 3)
        self.conv3 = Conv(out_channels, out_channels, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x

class HS_FPN(nn.Module):
    """HS-FPN neck: lateral links, top-down merge, HFP + SDP per level."""
    def __init__(self, in_channels, out_channels=256, num_outs=5):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_outs = num_outs

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        self.hfp_modules = nn.ModuleList()
        self.sdp_modules = nn.ModuleList()

        for i in range(len(in_channels)):
            lateral_conv = Conv(in_channels[i], out_channels, 1)
            fpn_conv = Conv(out_channels, out_channels, 3)
            hfp = HFP(out_channels)
            sdp = SDP(out_channels, out_channels)

            self.lateral_convs.append(lateral_conv)
            self.fpn_convs.append(fpn_conv)
            self.hfp_modules.append(hfp)
            self.sdp_modules.append(sdp)

        extra_levels = num_outs - len(in_channels)
        if extra_levels > 0:
            for i in range(extra_levels):
                extra_conv = Conv(out_channels, out_channels, 3, 2)
                self.fpn_convs.append(extra_conv)
                self.hfp_modules.append(HFP(out_channels))
                self.sdp_modules.append(SDP(out_channels, out_channels))

    def forward(self, inputs):
        """Multi-scale FPN forward."""
        assert len(inputs) == len(self.in_channels)

        laterals = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            laterals.append(lateral_conv(inputs[i]))

        for i in range(len(laterals) - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='nearest'
            )

        outs = []
        for i, fpn_conv in enumerate(self.fpn_convs):
            if i < len(laterals):
                out = fpn_conv(laterals[i])
            else:
                if i == len(laterals):
                    out = fpn_conv(laterals[-1])
                else:
                    out = fpn_conv(outs[-1])

            out = self.hfp_modules[i](out)
            out = self.sdp_modules[i](out)
            outs.append(out)

        return tuple(outs)
