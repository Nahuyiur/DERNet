# Ultralytics YOLO 🚀, AGPL-3.0 license

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import DFL
from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.utils.tal import dist2bbox, make_anchors

from .LGTConv_Neck_Lite import LogGaborFilterLite


class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        return x * self.scale


def _make_divisible(v: int, divisor: int = 8) -> int:
    if divisor == 0:
        return int(v)
    return max(divisor, int(v) // divisor * divisor)


class Detect_FreqRegP2Lite(nn.Module):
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
        freq_ratio=0.375,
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

        self.shared_base = nn.Sequential(
            Conv(hidc, hidc, 3, 1),
            Conv(hidc, hidc, 1, 1),
        )

        self.c_freq = _make_divisible(int(hidc * float(freq_ratio)), 8)
        self.c_freq = min(self.c_freq, hidc)

        self.loggabor = LogGaborFilterLite(
            self.c_freq, kernel_size=freq_k, num_orientations=num_orientations, num_scales=num_scales
        )
        self.orientation_weights = nn.Parameter(torch.ones(num_orientations))
        self.scale_weights = nn.Parameter(torch.ones(num_scales))
        self.scale_factor = nn.Parameter(torch.ones(1) * 0.5)

        self.hf_refine = nn.Sequential(
            DWConv(self.c_freq, self.c_freq, 3, 1),
            Conv(self.c_freq, self.c_freq, 1, 1),
        )
        self.alpha_p2 = nn.Parameter(torch.tensor(0.5))

        self.p3_highpass = nn.Sequential(
            DWConv(hidc, hidc, 3, 1),
            Conv(hidc, hidc, 1, 1),
        )
        self.alpha_p3 = nn.Parameter(torch.tensor(0.25))

        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cv3 = nn.Conv2d(hidc, self.nc, 1)
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)

        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def _agg_hf(self, x):
        subbands = self.loggabor(x)  # [B, C, K*S, H, W]
        B, C, _, H, W = subbands.shape
        subbands = subbands.view(B, C, self.num_scales, self.num_orientations, H, W).abs()

        ow = F.softmax(self.orientation_weights, dim=0)
        sw = F.softmax(self.scale_weights, dim=0)
        w = (sw[:, None] * ow[None, :]).view(1, 1, self.num_scales, self.num_orientations, 1, 1)
        hf = (subbands * w).sum(dim=(2, 3))
        hf = hf * torch.sigmoid(self.scale_factor)
        return hf

    def forward(self, x):
        for i in range(self.nl):
            xi = self.proj[i](x[i])
            fi = self.shared_base(xi)

            if i == 0 and self.c_freq > 0:
                fa = fi[:, : self.c_freq]
                fb = fi[:, self.c_freq :]

                hf = self._agg_hf(fa)
                hf = self.hf_refine(hf)

                fa = fa + self.alpha_p2 * hf
                reg_f = torch.cat((fa, fb), 1)
            else:
                hp = self.p3_highpass(fi)
                reg_f = fi + self.alpha_p3 * hp

            box = self.scale[i](self.cv2(reg_f))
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


__all__ = ["Detect_FreqRegP2Lite"]
