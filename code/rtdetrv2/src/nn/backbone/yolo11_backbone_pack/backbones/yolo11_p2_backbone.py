"""YOLO11 P2-focused backbone (from YAML configs).

This backbone is used by RT-DETRv2 via the workspace-registered wrapper.

Backbone definition (stride progression):
- stem: Conv s=2 -> P1/2
- Conv s=2 -> P2/4
- C3k2_WDC
- Conv s=2 -> P3/8
- C3k2_WDC
- Conv s=2 -> P4/16
- C3k2_Faster
- Conv s=2 -> P5/32
- C3k2_Faster
- SPPF
- C2PSA

Default outputs are [P3, P4, P5] (stride 8/16/32).
"""

from __future__ import annotations

from typing import List, Mapping, Sequence

import torch
import torch.nn as nn

from ..modules.conv import Conv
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


class YOLO11P2Backbone(nn.Module):
    """A standalone backbone module that returns multi-scale feature maps."""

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

        # Base channels taken from YAML backbone args.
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
        self.stem1 = Conv(in_chans, c1, 3, 2)  # P1/2
        self.stem2 = Conv(c1, c2, 3, 2)  # P2/4

        self.p2_block = C3k2_WDC(c2, c3, n=n_p2, c3k=False, e=0.25, shortcut=False)

        self.down_p3 = Conv(c3, c3, 3, 2)  # P3/8
        self.p3_block = C3k2_WDC(c3, c4, n=n_p3, c3k=False, e=0.25, shortcut=False)

        self.down_p4 = Conv(c4, c4, 3, 2)  # P4/16
        self.p4_block = C3k2_Faster(c4, c4, n=n_p4, c3k=True, e=0.25, shortcut=True)

        self.down_p5 = Conv(c4, c5, 3, 2)  # P5/32
        self.p5_block = C3k2_Faster(c5, c5, n=n_p5, c3k=True, e=0.25, shortcut=True)

        self.sppf = SPPF(c5, c5, k=5)
        self.c2psa = C2PSA(c5, c5, n=n_psa)

        # Expose metadata commonly used by DETR-style encoders
        self.out_strides = {
            "p2": 4,
            "p3": 8,
            "p4": 16,
            "p5": 32,
        }
        self.out_channels = {
            "p2": c3,
            "p3": c4,
            "p4": c4,
            "p5": c5,
        }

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
