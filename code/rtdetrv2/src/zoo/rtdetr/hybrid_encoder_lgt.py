"""HybridEncoder wrappers for LGT experiments.

We support two insertion points:
- Pre-backbone-level (on raw backbone feature maps) before HybridEncoder.input_proj
- Post-projection (inside HybridEncoder.input_proj), i.e. after 1x1+BN projects to hidden_dim

The post-projection variant is typically more stable when targeting small-object improvements,
because it reduces distribution shift for later CCFF/FPN/PAN blocks.
"""

from __future__ import annotations

from typing import List, Sequence

from collections import OrderedDict

import torch
import torch.nn as nn

from ...core import register
from .hybrid_encoder import HybridEncoder
from .LGTConv_NeckLite_WTConv import LGTConvNeckLite_WT


@register()
class HybridEncoderWithLGT(nn.Module):
    """Apply LGTConvNeckLite_WT to selected feature levels before HybridEncoder.

    Notes:
    - In the common baseline setting where backbone returns 3 levels (stride 8/16/32),
      feats[0],feats[1],feats[2] correspond to S3,S4,S5.
    - Set lgt_indices=[0,1] to pre-process S3 and S4.
    """

    __share__ = ['eval_spatial_size']

    def __init__(
        self,
        in_channels: Sequence[int] = (512, 1024, 2048),
        feat_strides: Sequence[int] = (8, 16, 32),
        hidden_dim: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        enc_act: str = 'gelu',
        use_encoder_idx: Sequence[int] = (2,),
        num_encoder_layers: int = 1,
        pe_temperature: int = 10000,
        expansion: float = 1.0,
        depth_mult: float = 1.0,
        act: str = 'silu',
        eval_spatial_size=None,
        version: str = 'v2',
        # LGT pre-process
        enable_lgt: bool = True,
        lgt_indices: Sequence[int] = (0, 1),
        lgt_kernel_size: int = 5,
        lgt_num_orientations: int = 2,
        lgt_num_scales: int = 1,
        lgt_trainable_loggabor: bool = False,
        lgt_residual_alpha_init: float = 0.0,
    ):
        super().__init__()

        self.enable_lgt = bool(enable_lgt)
        self.lgt_indices = list(lgt_indices)

        # Requirement: features that go through AIFI (Transformer encoder) should NOT be pre-processed by LGT.
        overlap = set(self.lgt_indices).intersection(set(use_encoder_idx))
        if overlap:
            raise ValueError(
                f'lgt_indices {sorted(overlap)} overlap with use_encoder_idx {list(use_encoder_idx)}; '
                'AIFI levels must not be processed by LGT.'
            )

        self.lgt = nn.ModuleDict()
        if self.enable_lgt:
            for idx in self.lgt_indices:
                if idx < 0 or idx >= len(in_channels):
                    raise ValueError(f'lgt_indices contains invalid index {idx} for in_channels size={len(in_channels)}')
                c = int(in_channels[idx])
                self.lgt[str(idx)] = LGTConvNeckLite_WT(
                    c1=c,
                    c2=c,
                    kernel_size=lgt_kernel_size,
                    num_orientations=lgt_num_orientations,
                    num_scales=lgt_num_scales,
                    trainable_loggabor=lgt_trainable_loggabor,
                    residual_alpha_init=lgt_residual_alpha_init,
                )

        self.encoder = HybridEncoder(
            in_channels=list(in_channels),
            feat_strides=list(feat_strides),
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=list(use_encoder_idx),
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            eval_spatial_size=eval_spatial_size,
            version=version,
        )

        # keep the same outward interface expected by downstream decoder
        self.out_channels = self.encoder.out_channels
        self.out_strides = self.encoder.out_strides

    def forward(self, feats: List[torch.Tensor]):
        if not self.enable_lgt:
            return self.encoder(feats)

        feats_out = list(feats)
        for k, module in self.lgt.items():
            idx = int(k)
            feats_out[idx] = module(feats_out[idx])

        return self.encoder(feats_out)


@register()
class HybridEncoderWithLGTInProj(nn.Module):
    """Insert LGT modules inside HybridEncoder.input_proj (post-projection).

    This applies LGT to the projected feature maps (typically hidden_dim=256) and therefore
    tends to be less disruptive for the downstream CNN fusion blocks.

    Notes:
    - feats[0],feats[1],feats[2] correspond to S3,S4,S5 when using 3-level backbone outputs.
    - AIFI levels (use_encoder_idx) must not overlap with lgt_indices.
    """

    __share__ = ['eval_spatial_size']

    def __init__(
        self,
        in_channels: Sequence[int] = (512, 1024, 2048),
        feat_strides: Sequence[int] = (8, 16, 32),
        hidden_dim: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        enc_act: str = 'gelu',
        use_encoder_idx: Sequence[int] = (2,),
        num_encoder_layers: int = 1,
        pe_temperature: int = 10000,
        expansion: float = 1.0,
        depth_mult: float = 1.0,
        act: str = 'silu',
        eval_spatial_size=None,
        version: str = 'v2',
        # LGT post-proj
        enable_lgt: bool = True,
        lgt_indices: Sequence[int] = (0, 1),
        lgt_kernel_size: int = 5,
        lgt_num_orientations: int = 2,
        lgt_num_scales: int = 1,
        lgt_trainable_loggabor: bool = False,
        lgt_residual_alpha_init: float = 0.0,
    ):
        super().__init__()

        self.enable_lgt = bool(enable_lgt)
        self.lgt_indices = list(lgt_indices)

        overlap = set(self.lgt_indices).intersection(set(use_encoder_idx))
        if overlap:
            raise ValueError(
                f'lgt_indices {sorted(overlap)} overlap with use_encoder_idx {list(use_encoder_idx)}; '
                'AIFI levels must not be processed by LGT.'
            )

        self.encoder = HybridEncoder(
            in_channels=list(in_channels),
            feat_strides=list(feat_strides),
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=list(use_encoder_idx),
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            eval_spatial_size=eval_spatial_size,
            version=version,
        )

        # Wrap selected input_proj modules: proj -> lgt
        if self.enable_lgt:
            for idx in self.lgt_indices:
                if idx < 0 or idx >= len(in_channels):
                    raise ValueError(f'lgt_indices contains invalid index {idx} for in_channels size={len(in_channels)}')

                lgt = LGTConvNeckLite_WT(
                    c1=int(hidden_dim),
                    c2=int(hidden_dim),
                    kernel_size=lgt_kernel_size,
                    num_orientations=lgt_num_orientations,
                    num_scales=lgt_num_scales,
                    trainable_loggabor=lgt_trainable_loggabor,
                    residual_alpha_init=lgt_residual_alpha_init,
                )

                original_proj = self.encoder.input_proj[idx]
                self.encoder.input_proj[idx] = nn.Sequential(
                    OrderedDict([
                        ('proj', original_proj),
                        ('lgt', lgt),
                    ])
                )

        self.out_channels = self.encoder.out_channels
        self.out_strides = self.encoder.out_strides

    def forward(self, feats: List[torch.Tensor]):
        return self.encoder(feats)
