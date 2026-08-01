"""YOLO11 P2-focused backbone with Depthwise Separable Convolutions.

This is a drop-in replacement for YOLO11P2Backbone that swaps the downsample Conv
layers to Depthwise Separable Convolutions (DSConv) to reduce params/FLOPs.

Outputs default to [P3, P4, P5] (stride 8/16/32) to match RT-DETR encoders.
"""

from __future__ import annotations

from typing import List, Mapping, Sequence

import torch
import torch.nn as nn

from ..modules.conv import Conv, DSConv
from ..modules.block_min import SPPF, C2PSA
from ..modules.wdc_block import C3k2_WDC
from ..modules.faster_block import C3k2_Faster


def _make_divisible(x: int, divisor: int = 8) -> int:
    return int((x + divisor / 2) // divisor * divisor)


def _scale_depth(n: int, depth_mult: float) -> int:
    if depth_mult <= 0:
        raise ValueError(f"depth_mult must be > 0, got {depth_mult}")
    return max(1, int(round(n * depth_mult)))


def _scale_channels(c: int, width_mult: float, max_channels: int | None, divisor: int = 8) -> int:
    if width_mult <= 0:
        raise ValueError(f"width_mult must be > 0, got {width_mult}")
    v = int(c * width_mult)
    if max_channels is not None:
        v = min(v, int(max_channels))
    return _make_divisible(v, divisor)


class YOLO11P2DWBackbone(nn.Module):
    """A standalone backbone module that returns multi-scale feature maps using DSConv."""

    def __init__(
        self,
        in_chans: int = 3,
        width_mult: float = 1.0,
        depth_mult: float = 1.0,
        max_channels: int | None = None,
        stage_depths: Mapping[str, int] | None = None,
        return_stages: Sequence[str] = ("p3", "p4", "p5"),
    ):
        super().__init__()

        valid = {"p2", "p3", "p4", "p5"}
        for s in return_stages:
            if s not in valid:
                raise ValueError(f"return_stages contains invalid stage: {s}")

        self.return_stages = tuple(return_stages)

        stage_depths = dict(stage_depths or {})

        c1 = _scale_channels(48, width_mult, max_channels)
        c2 = _scale_channels(96, width_mult, max_channels)
        c3 = _scale_channels(192, width_mult, max_channels)
        c4 = _scale_channels(320, width_mult, max_channels)
        c5 = _scale_channels(512, width_mult, max_channels)

        n_p2 = int(stage_depths.get("p2", _scale_depth(2, depth_mult)))
        n_p3 = int(stage_depths.get("p3", _scale_depth(2, depth_mult)))
        n_p4 = int(stage_depths.get("p4", _scale_depth(2, depth_mult)))
        n_p5 = int(stage_depths.get("p5", _scale_depth(2, depth_mult)))
        n_psa = int(stage_depths.get("psa", _scale_depth(2, depth_mult)))

        # Stem / stages
        self.stem1 = Conv(in_chans, c1, 3, 2)  # keep standard conv for first layer
        self.stem2 = DSConv(c1, c2, 3, 2)

        # Make WDC internal CDC depthwise by setting groups to hidden channels (c_)
        # hidden channels = int(c_out * e), with e=0.25 -> int(c3*0.25) and int(c4*0.25)
        p2_hidden = int(c3 * 0.25)
        self.p2_block = C3k2_WDC(c2, c3, n=n_p2, c3k=False, e=0.25, shortcut=False, g=p2_hidden)

        self.down_p3 = DSConv(c3, c3, 3, 2)
        p3_hidden = int(c4 * 0.25)
        self.p3_block = C3k2_WDC(c3, c4, n=n_p3, c3k=False, e=0.25, shortcut=False, g=p3_hidden)

        self.down_p4 = DSConv(c4, c4, 3, 2)
        self.p4_block = C3k2_Faster(c4, c4, n=n_p4, c3k=True, e=0.25, shortcut=True)

        self.down_p5 = DSConv(c4, c5, 3, 2)
        self.p5_block = C3k2_Faster(c5, c5, n=n_p5, c3k=True, e=0.25, shortcut=True)

        self.sppf = SPPF(c5, c5, k=5)
        self.c2psa = C2PSA(c5, c5, n=n_psa)

        self.out_strides = {"p2": 4, "p3": 8, "p4": 16, "p5": 32}
        self.out_channels = {"p2": c3, "p3": c4, "p4": c4, "p5": c5}

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem1(x)
        x = self.stem2(x)

        p2 = self.p2_block(x)

        x = self.down_p3(p2)
        p3 = self.p3_block(x)

        x = self.down_p4(p3)
        p4 = self.p4_block(x)

        x = self.down_p5(p4)
        p5 = self.p5_block(x)
        p5 = self.sppf(p5)
        p5 = self.c2psa(p5)

        feats = {"p2": p2, "p3": p3, "p4": p4, "p5": p5}
        return [feats[s] for s in self.return_stages]
