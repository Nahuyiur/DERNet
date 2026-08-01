# copyright (c) 2021 PaddlePaddle Authors. All Rights Reserve.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle import ParamAttr
from paddle.nn import Conv2D
from paddle.regularizer import L2Decay
from paddle.nn.initializer import KaimingNormal

from ppdet.core.workspace import register, serializable
from numbers import Integral
from ..shape_spec import ShapeSpec

__all__ = ['LCNet']

NET_CONFIG = {
    "blocks2":
    #k, in_c, out_c, s, use_se
    [[3, 16, 32, 1, False], ],
    "blocks3": [
        [3, 32, 64, 2, False],
        [3, 64, 64, 1, False],
    ],
    "blocks4": [
        [3, 64, 128, 2, False],
        [3, 128, 128, 1, False],
    ],
    "blocks5": [
        [3, 128, 256, 2, False],
        [5, 256, 256, 1, False],
        [5, 256, 256, 1, False],
        [5, 256, 256, 1, False],
        [5, 256, 256, 1, False],
        [5, 256, 256, 1, False],
    ],
    "blocks6": [[5, 256, 512, 2, True], [5, 512, 512, 1, True]]
}


def make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNLayer(nn.Layer):
    def __init__(self,
                 num_channels,
                 filter_size,
                 num_filters,
                 stride,
                 num_groups=1,
                 act='hard_swish'):
        super().__init__()

        self.conv = Conv2D(
            in_channels=num_channels,
            out_channels=num_filters,
            kernel_size=filter_size,
            stride=stride,
            padding=(filter_size - 1) // 2,
            groups=num_groups,
            weight_attr=ParamAttr(initializer=KaimingNormal()),
            bias_attr=False)

        self.bn = nn.BatchNorm2D(
            num_filters,
            weight_attr=ParamAttr(regularizer=L2Decay(0.0)),
            bias_attr=ParamAttr(regularizer=L2Decay(0.0)))
        if act == 'hard_swish':
            self.act = nn.Hardswish()
        elif act == 'relu6':
            self.act = nn.ReLU6()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class DepthwiseSeparable(nn.Layer):
    def __init__(self,
                 num_channels,
                 num_filters,
                 stride,
                 dw_size=3,
                 use_se=False,
                 act='hard_swish'):
        super().__init__()
        self.use_se = use_se
        self.dw_conv = ConvBNLayer(
            num_channels=num_channels,
            num_filters=num_channels,
            filter_size=dw_size,
            stride=stride,
            num_groups=num_channels,
            act=act)
        if use_se:
            self.se = SEModule(num_channels)
        self.pw_conv = ConvBNLayer(
            num_channels=num_channels,
            filter_size=1,
            num_filters=num_filters,
            stride=1,
            act=act)

    def forward(self, x):
        x = self.dw_conv(x)
        if self.use_se:
            x = self.se(x)
        x = self.pw_conv(x)
        return x


class WDCBlockLite(nn.Layer):
    """
    Lite Wavelet Difference Convolution Block.

    设计目标：在不改变分辨率和通道数的前提下，为低层特征（P2/P3）引入
    - 简单的 Haar-like 小波分解 (LL/LH/HL/HH)
    - LL 上的轻量卷积
    - 高频 (LH/HL/HH) 生成的门控，修正 LL
    - 逆变换重构 + 残差
    """

    def __init__(self, channels, act='hard_swish'):
        super().__init__()
        self.channels = channels
        # 低频分支卷积：使用深度可分离卷积轻量化
        self.ll_conv = DepthwiseSeparable(
            num_channels=channels,
            num_filters=channels,
            stride=1,
            dw_size=3,
            use_se=False,
            act=act)
        # 高频融合生成门控：使用分组卷积减少参数量
        # 将 3*channels 输入压缩到 channels//4，再扩展到 channels
        gate_mid = max(8, channels // 4)  # 至少8个通道，避免过小
        # 计算合适的 groups，确保能被 in_channels 整除
        in_ch = channels * 3
        max_groups = min(8, in_ch // 8)
        # 找到最大的能整除 in_ch 的 groups（不超过 max_groups）
        groups = 1
        for g in range(max_groups, 0, -1):
            if in_ch % g == 0:
                groups = g
                break
        # 计算第二层的分组数（如果 gate_mid 足够大，也可以使用分组卷积）
        groups2 = 1
        if gate_mid >= 8:
            max_groups2 = min(8, gate_mid // 4)
            for g in range(max_groups2, 0, -1):
                if gate_mid % g == 0:
                    groups2 = g
                    break
        self.hf_gate = nn.Sequential(
            Conv2D(
                in_channels=in_ch,
                out_channels=gate_mid,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=groups,  # 确保能被 in_channels 整除
                bias_attr=False),
            nn.BatchNorm2D(
                gate_mid,
                weight_attr=ParamAttr(regularizer=L2Decay(0.0)),
                bias_attr=ParamAttr(regularizer=L2Decay(0.0))),
            nn.ReLU(),
            # 第二层：也使用分组卷积进一步减少参数量
            Conv2D(
                in_channels=gate_mid,
                out_channels=channels,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=groups2 if groups2 > 1 else 1,  # 如果可能，使用分组卷积
                bias_attr=False),
            nn.BatchNorm2D(
                channels,
                weight_attr=ParamAttr(regularizer=L2Decay(0.0)),
                bias_attr=ParamAttr(regularizer=L2Decay(0.0))),
            nn.Sigmoid(),
        )

    def _haar_dwt(self, x):
        """简化版 Haar DWT，使用 2x2 子采样实现 LL/LH/HL/HH。"""
        b, c, h, w = x.shape
        # 裁剪到偶数尺寸，避免边界不齐
        h_even = h if (h % 2 == 0) else h - 1
        w_even = w if (w % 2 == 0) else w - 1
        x = x[:, :, :h_even, :w_even]

        x0 = x[:, :, 0::2, 0::2]  # 左上
        x1 = x[:, :, 0::2, 1::2]  # 右上
        x2 = x[:, :, 1::2, 0::2]  # 左下
        x3 = x[:, :, 1::2, 1::2]  # 右下

        ll = (x0 + x1 + x2 + x3) * 0.5
        lh = (x0 - x1 + x2 - x3) * 0.5
        hl = (x0 + x1 - x2 - x3) * 0.5
        hh = (x0 - x1 - x2 + x3) * 0.5
        return ll, lh, hl, hh, h_even, w_even

    def _haar_idwt(self, ll, lh, hl, hh, target_h, target_w):
        """对应的 Haar 逆变换，重构到目标尺寸。"""
        y0 = (ll + lh + hl + hh) * 0.5
        y1 = (ll - lh + hl - hh) * 0.5
        y2 = (ll + lh - hl - hh) * 0.5
        y3 = (ll - lh - hl + hh) * 0.5

        b, c, h, w = ll.shape
        out_h = target_h
        out_w = target_w
        out = paddle.zeros([b, c, out_h, out_w], dtype=ll.dtype)

        # 标准 2x 上采样重构
        h2 = min(out_h, h * 2)
        w2 = min(out_w, w * 2)
        out[:, :, 0:h2:2, 0:w2:2] = y0[:, :, : (h2 // 2), : (w2 // 2)]
        out[:, :, 0:h2:2, 1:w2:2] = y1[:, :, : (h2 // 2), : (w2 // 2)]
        out[:, :, 1:h2:2, 0:w2:2] = y2[:, :, : (h2 // 2), : (w2 // 2)]
        out[:, :, 1:h2:2, 1:w2:2] = y3[:, :, : (h2 // 2), : (w2 // 2)]

        if h2 != out_h or w2 != out_w:
            out = F.interpolate(
                out, size=[out_h, out_w], mode='bilinear', align_corners=False)
        return out

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        if c != self.channels:
            return identity  # 安全兜底：只在通道数匹配时启用

        ll, lh, hl, hh, h_even, w_even = self._haar_dwt(x)

        # 低频卷积
        ll_feat = self.ll_conv(ll)

        # 高频门控
        hf = paddle.concat([lh, hl, hh], axis=1)
        gate = self.hf_gate(hf)
        ll_refined = ll_feat * (1.0 + gate)

        # 使用原始高频做重构
        out = self._haar_idwt(ll_refined, lh, hl, hh, h_even, w_even)

        # 插值到原始尺寸（如果有裁剪）
        if out.shape[2] != h or out.shape[3] != w:
            out = F.interpolate(
                out, size=[h, w], mode='bilinear', align_corners=False)

        return identity + out

class AdaptiveAvgPool2D(nn.AdaptiveAvgPool2D):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if paddle.device.get_device().startswith("npu"):
            self.device = "npu"
        else:
            self.device = None

        if isinstance(self._output_size, int) and self._output_size == 1:
            self._gap = True
        elif isinstance(self._output_size, tuple) and self._output_size[
                0] == 1 and self._output_size[1] == 1:
            self._gap = True
        else:
            self._gap = False

    def forward(self, x):
        if self.device == "npu" and self._gap:
            # Global Average Pooling
            N, C, _, _ = x.shape
            x_mean = paddle.mean(x, axis=[2, 3])
            x_mean = paddle.reshape(x_mean, [N, C, 1, 1])
            return x_mean
        else:
            return super(AdaptiveAvgPool2D, self).forward(x)

class SEModule(nn.Layer):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = AdaptiveAvgPool2D(1)
        self.conv1 = Conv2D(
            in_channels=channel,
            out_channels=channel // reduction,
            kernel_size=1,
            stride=1,
            padding=0)
        self.relu = nn.ReLU()
        self.conv2 = Conv2D(
            in_channels=channel // reduction,
            out_channels=channel,
            kernel_size=1,
            stride=1,
            padding=0)
        self.hardsigmoid = nn.Hardsigmoid()

    def forward(self, x):
        identity = x
        x = self.avg_pool(x)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.hardsigmoid(x)
        x = paddle.multiply(x=identity, y=x)
        return x


@register
@serializable
class LCNet(nn.Layer):
    def __init__(self, scale=1.0, feature_maps=[3, 4, 5], act='hard_swish'):
        super().__init__()
        self.scale = scale
        self.feature_maps = feature_maps

        out_channels = []

        # 使用深度可分离卷积替代普通3x3卷积，减少参数量
        self.conv1 = DepthwiseSeparable(
            num_channels=3,
            num_filters=make_divisible(16 * scale),
            stride=2,
            dw_size=3,
            use_se=False,
            act=act)

        self.blocks2 = nn.Sequential(* [
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * scale),
                num_filters=make_divisible(out_c * scale),
                dw_size=k,
                stride=s,
                use_se=se,
                act=act)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks2"])
        ])

        self.blocks3 = nn.Sequential(* [
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * scale),
                num_filters=make_divisible(out_c * scale),
                dw_size=k,
                stride=s,
                use_se=se,
                act=act)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks3"])
        ])

        out_channels.append(
            make_divisible(NET_CONFIG["blocks3"][-1][2] * scale))

        self.blocks4 = nn.Sequential(* [
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * scale),
                num_filters=make_divisible(out_c * scale),
                dw_size=k,
                stride=s,
                use_se=se,
                act=act)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks4"])
        ])

        out_channels.append(
            make_divisible(NET_CONFIG["blocks4"][-1][2] * scale))

        self.blocks5 = nn.Sequential(* [
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * scale),
                num_filters=make_divisible(out_c * scale),
                dw_size=k,
                stride=s,
                use_se=se,
                act=act)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks5"])
        ])

        out_channels.append(
            make_divisible(NET_CONFIG["blocks5"][-1][2] * scale))

        self.blocks6 = nn.Sequential(* [
            DepthwiseSeparable(
                num_channels=make_divisible(in_c * scale),
                num_filters=make_divisible(out_c * scale),
                dw_size=k,
                stride=s,
                use_se=se,
                act=act)
            for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG["blocks6"])
        ])

        out_channels.append(
            make_divisible(NET_CONFIG["blocks6"][-1][2] * scale))
        self._out_channels = [
            ch for idx, ch in enumerate(out_channels) if idx + 2 in feature_maps
        ]

        # 仅在 P2/P3 对应的 stage 上启用 WDCBlockLite
        # P2: blocks3 输出，P3: blocks4 输出
        self.wdc_p2 = WDCBlockLite(
            channels=make_divisible(NET_CONFIG["blocks3"][-1][2] * scale),
            act=act)
        self.wdc_p3 = WDCBlockLite(
            channels=make_divisible(NET_CONFIG["blocks4"][-1][2] * scale),
            act=act)

    def forward(self, inputs):
        x = inputs['image']
        outs = []

        x = self.conv1(x)
        x = self.blocks2(x)
        x = self.blocks3(x)
        # P2（1/8）增强
        x = self.wdc_p2(x)
        outs.append(x)
        x = self.blocks4(x)
        # P3（1/16）增强
        x = self.wdc_p3(x)
        outs.append(x)
        x = self.blocks5(x)
        outs.append(x)
        x = self.blocks6(x)
        outs.append(x)
        outs = [o for i, o in enumerate(outs) if i + 2 in self.feature_maps]
        return outs

    @property
    def out_shape(self):
        return [ShapeSpec(channels=c) for c in self._out_channels]
