# Ultralytics YOLO 🚀, AGPL-3.0 license

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import DFL
from ultralytics.nn.modules.conv import Conv, DWConv, autopad
from ultralytics.utils.tal import dist2bbox, make_anchors

from .LGTConv_Neck_Lite import LogGaborFilterLite


class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        return x * self.scale


class ConvGN(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True, gn_groups=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        ng = min(gn_groups, c2)
        while ng > 1 and (c2 % ng) != 0:
            ng -= 1
        self.gn = nn.GroupNorm(num_groups=ng, num_channels=c2)
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class Detect_FAMSharedPlus(nn.Module):
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(
        self,
        nc=80,
        hidc=256,
        ch=(),
        freq_k=5,
        num_orientations=4,
        num_scales=1,
        reduction=4,
    ):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        self.hidc = hidc
        self.freq_k = freq_k
        self.num_orientations = num_orientations
        self.num_scales = num_scales

        self.proj = nn.ModuleList(Conv(c, hidc, 1, 1) for c in ch)

        self.loggabor = LogGaborFilterLite(
            hidc, kernel_size=freq_k, num_orientations=num_orientations, num_scales=num_scales
        )
        self.orientation_weights = nn.Parameter(torch.ones(num_orientations))
        self.scale_weights = nn.Parameter(torch.ones(num_scales))
        self.scale_factor = nn.Parameter(torch.ones(1) * 0.5)

        r = max(1, hidc // reduction)
        self.film_mlp = nn.Sequential(
            nn.Conv2d(hidc * 2, r, 1, 1, 0, bias=True),
            nn.SiLU(),
            nn.Conv2d(r, hidc * 2, 1, 1, 0, bias=True),
        )
        self.film_alpha = nn.Parameter(torch.tensor(0.0))

        self.shared_conv = nn.Sequential(
            ConvGN(hidc, hidc, 3, 1),
            ConvGN(hidc, hidc, 1, 1),
        )

        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cv3 = nn.Conv2d(hidc, self.nc, 1)
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)

        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def _freq_stat(self, x):
        subbands = self.loggabor(x)  # [B, C, K*S, H, W]
        B, C, _, H, W = subbands.shape
        subbands = subbands.view(B, C, self.num_scales, self.num_orientations, H, W).abs()

        ow = F.softmax(self.orientation_weights, dim=0)
        sw = F.softmax(self.scale_weights, dim=0)
        w = (sw[:, None] * ow[None, :]).view(1, 1, self.num_scales, self.num_orientations, 1, 1)
        hf = (subbands * w).sum(dim=(2, 3))
        hf = hf * torch.sigmoid(self.scale_factor)

        xf = x.mean(dim=(2, 3), keepdim=True)
        hf = hf.mean(dim=(2, 3), keepdim=True)
        return torch.cat((xf, hf), 1)

    def forward(self, x):
        for i in range(self.nl):
            xi = self.proj[i](x[i])

            stat = self._freq_stat(xi)
            gamma, beta = self.film_mlp(stat).chunk(2, 1)
            gamma = torch.sigmoid(gamma)
            xi = xi * (1.0 + self.film_alpha * gamma) + self.film_alpha * beta

            fi = self.shared_conv(xi)

            box = self.scale[i](self.cv2(fi))
            cls = self.cv3(fi)
            x[i] = torch.cat((box, cls), 1)

        if self.training:
            return x

        shape = x[0].shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (t.transpose(0, 1) for t in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        if self.export and getattr(self, "format", None) in ("saved_model", "pb", "tflite", "edgetpu", "tfjs"):
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        dbox = self.decode_bboxes(box)

        if self.export and getattr(self, "format", None) in ("tflite", "edgetpu"):
            img_h = shape[2]
            img_w = shape[3]
            img_size = torch.tensor([img_w, img_h, img_w, img_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * img_size)
            dbox = dist2bbox(
                self.dfl(box) * norm,
                self.anchors.unsqueeze(0) * norm[:, :2],
                xywh=True,
                dim=1,
            )

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        self.cv2.bias.data[:] = 1.0
        self.cv3.bias.data[: self.nc] = math.log(5 / self.nc / (640 / 16) ** 2)

    def decode_bboxes(self, bboxes):
        return dist2bbox(self.dfl(bboxes), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides


__all__ = ["Detect_FAMSharedPlus"]
