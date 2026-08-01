from __future__ import absolute_import, division, print_function

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from ppdet.core.workspace import register, serializable

__all__ = ["DWTP2GateLite"]


class _HaarDWT(nn.Layer):
    """Minimal Haar DWT to extract high-frequency components (LH/HL/HH)."""

    def __init__(self):
        super().__init__()
        lh = paddle.to_tensor([[1.0, 1.0], [-1.0, -1.0]], dtype="float32") / 2.0
        hl = paddle.to_tensor([[1.0, -1.0], [1.0, -1.0]], dtype="float32") / 2.0
        hh = paddle.to_tensor([[1.0, -1.0], [-1.0, 1.0]], dtype="float32") / 2.0
        self.register_buffer("k_lh", lh.reshape([1, 1, 2, 2]))
        self.register_buffer("k_hl", hl.reshape([1, 1, 2, 2]))
        self.register_buffer("k_hh", hh.reshape([1, 1, 2, 2]))

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        b, c, h, w = x.shape
        if (h % 2) != 0 or (w % 2) != 0:
            x = F.pad(x, [0, w % 2, 0, h % 2], mode="reflect")
            b, c, h, w = x.shape
        k_lh = self.k_lh.tile([c, 1, 1, 1])
        k_hl = self.k_hl.tile([c, 1, 1, 1])
        k_hh = self.k_hh.tile([c, 1, 1, 1])
        lh = F.conv2d(x, k_lh, stride=2, groups=c)
        hl = F.conv2d(x, k_hl, stride=2, groups=c)
        hh = F.conv2d(x, k_hh, stride=2, groups=c)
        return paddle.concat([lh, hl, hh], axis=1)


@register
@serializable
class DWTP2GateLite(nn.Layer):
    """Lite Haar-DWT gate module for enhancing P2 regression features."""

    def __init__(self, in_channels, gate_channels=None, gate_ratio=0.5):
        super().__init__()
        self.in_channels = int(in_channels)
        self.gate_ratio = float(gate_ratio)
        self.enhanced_channels = max(1, int(self.in_channels * self.gate_ratio))
        self.gate_channels = int(gate_channels) if gate_channels is not None else self.enhanced_channels

        self.dwt = _HaarDWT()

        # 轻量化 fuse 层：使用分组卷积和中间压缩，进一步轻量化
        # 更激进的压缩：将中间通道数从 gate_channels//2 减少到 gate_channels//4
        fuse_mid = max(4, self.gate_channels // 4)  # 进一步减少中间通道数
        # 计算合适的 groups，确保能被 in_channels 整除
        in_ch = 3 * self.in_channels
        max_groups = min(16, in_ch // 4)  # 增加最大groups数，进一步减少参数量
        # 找到最大的能整除 in_ch 的 groups（不超过 max_groups）
        groups = 1
        for g in range(max_groups, 0, -1):
            if in_ch % g == 0:
                groups = g
                break
        # 计算第二层的分组数（如果 gate_channels 足够大，也可以使用分组卷积）
        groups2 = 1
        if fuse_mid >= 8:
            max_groups2 = min(8, fuse_mid // 4)
            for g in range(max_groups2, 0, -1):
                if fuse_mid % g == 0:
                    groups2 = g
                    break
        # 计算第三层的分组数（如果 enhanced_channels 足够大，也可以使用分组卷积）
        groups3 = 1
        if self.enhanced_channels >= 4:
            max_groups3 = min(4, self.enhanced_channels // 2)
            for g in range(max_groups3, 0, -1):
                if self.gate_channels % g == 0 and self.enhanced_channels % g == 0:
                    groups3 = g
                    break
        self.fuse = nn.Sequential(
            # 第一层：使用更大的分组数进行压缩
            nn.Conv2D(
                in_ch, 
                fuse_mid, 
                1, 
                groups=groups,  # 确保能被 in_channels 整除
                bias_attr=False),
            nn.BatchNorm2D(fuse_mid),
            # 移除第一个ReLU，直接进行下一层，减少计算
            # 第二层：扩展到 gate_channels（如果可能，也使用分组卷积）
            nn.Conv2D(
                fuse_mid, 
                self.gate_channels, 
                1, 
                groups=groups2 if groups2 > 1 else 1,
                bias_attr=False),
            nn.BatchNorm2D(self.gate_channels),
            # 移除第二个ReLU，直接进行下一层，减少计算
            # 第三层：最终输出到 enhanced_channels（如果可能，也使用分组卷积）
            nn.Conv2D(
                self.gate_channels, 
                self.enhanced_channels, 
                1,
                groups=groups3 if groups3 > 1 else 1,
                bias_attr=False),
            nn.Sigmoid(),
        )

    def forward(self, reg_feat: paddle.Tensor) -> paddle.Tensor:
        b, c, h, w = reg_feat.shape
        high = self.dwt(reg_feat)  # [B, 3C, H/2, W/2]
        gate = self.fuse(high)     # [B, enhanced_channels, H/2, W/2]
        gate = F.interpolate(gate, size=(h, w), mode="bilinear", align_corners=False)

        # apply gate only on first enhanced_channels in a residual way
        head = reg_feat[:, : self.enhanced_channels] * (1.0 + gate)
        tail = reg_feat[:, self.enhanced_channels :]
        return paddle.concat([head, tail], axis=1)


