# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle import ParamAttr
from paddle.regularizer import L2Decay
from ppdet.core.workspace import register, serializable

from ..shape_spec import ShapeSpec
from ..backbones.lcnet import DepthwiseSeparable
from .csp_pan import ConvBNLayer, Channel_T, DPModule

__all__ = ['LCPAN']


class LGTConvLite(nn.Layer):
    """
    轻量版 LGTConv，用于对 FPN 各层做一次高频增强 + 残差。

    为了保持改动最小，这里不实现完整的 Log-Gabor 解析形式，而是：
    - 使用 depthwise 5x5 卷积近似方向/尺度敏感滤波
    - 使用简单缩放因子控制增强强度
    - 保持输入输出通道与分辨率不变
    """

    def __init__(self, channels, act='hard_swish'):
        super().__init__()
        self.channels = channels
        # 轻量化：使用1x1点卷积替代3x3深度可分离卷积，减少参数量和FLOPs
        from .csp_pan import ConvBNLayer
        self.dw_conv = ConvBNLayer(
            in_channel=channels,
            out_channel=channels,
            kernel_size=1,
            stride=1,
            act=act)
        # 可学习缩放因子，初始较小，避免一开始扰动过大
        self.scale = self.create_parameter(
            shape=[1],
            default_initializer=nn.initializer.Constant(0.3))

    def forward(self, x):
        hf = self.dw_conv(x)
        return x + self.scale * hf


class LGTConvLiteWT(LGTConvLite):
    """
    仅用于 P2 的 WTConv 增强版本：
    - 在 LGTConvLite 的基础上，增加一次 Haar-like DWT 高频门控
    - 只对局部高频成分做额外增强
    """

    def __init__(self, channels, act='hard_swish'):
        super().__init__(channels, act=act)
        # 使用分组卷积和中间压缩减少参数量
        gate_mid = max(8, channels // 4)  # 至少8个通道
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
        self.gate_conv = nn.Sequential(
            nn.Conv2D(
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
            nn.Conv2D(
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
            nn.Sigmoid()
        )

    def _haar_dwt(self, x):
        b, c, h, w = x.shape
        h_even = h if (h % 2 == 0) else h - 1
        w_even = w if (w % 2 == 0) else w - 1
        x = x[:, :, :h_even, :w_even]

        x0 = x[:, :, 0::2, 0::2]
        x1 = x[:, :, 0::2, 1::2]
        x2 = x[:, :, 1::2, 0::2]
        x3 = x[:, :, 1::2, 1::2]

        ll = (x0 + x1 + x2 + x3) * 0.5
        lh = (x0 - x1 + x2 - x3) * 0.5
        hl = (x0 + x1 - x2 - x3) * 0.5
        hh = (x0 - x1 - x2 + x3) * 0.5
        return ll, lh, hl, hh, h_even, w_even

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        if c != self.channels:
            return super(LGTConvLiteWT, self).forward(x)

        # 先做一次基础 LGTConv 增强
        base = super(LGTConvLiteWT, self).forward(x)

        # DWT 高频门控，仅在 P2 上激活此模块
        ll, lh, hl, hh, h_even, w_even = self._haar_dwt(x)
        hf = paddle.concat([lh, hl, hh], axis=1)
        gate = self.gate_conv(hf)  # gate_conv 现在是 Sequential，包含所有层
        # gate 当前是 [B, C, H/2, W/2]，需要上采样到与 base_cropped 一致
        gate = F.interpolate(
            gate, size=[h_even, w_even], mode='bilinear', align_corners=False)

        # 对基础增强结果做细粒度高频调制
        base_cropped = base[:, :, :h_even, :w_even]
        base_cropped = base_cropped * (1.0 + gate)
        base_cropped = F.interpolate(
            base_cropped, size=[h, w], mode='bilinear', align_corners=False)

        return identity + (base_cropped - identity)


@register
@serializable
class LCPAN(nn.Layer):
    """Path Aggregation Network with LCNet module.
    Args:
        in_channels (List[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale)
        kernel_size (int): The conv2d kernel size of this Module.
        num_features (int): Number of output features of CSPPAN module.
        num_csp_blocks (int): Number of bottlenecks in CSPLayer. Default: 1
        use_depthwise (bool): Whether to depthwise separable convolution in
            blocks. Default: True
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=5,
                 num_features=3,
                 use_depthwise=True,
                 act='hard_swish',
                 spatial_scales=[0.125, 0.0625, 0.03125]):
        super(LCPAN, self).__init__()
        self.conv_t = Channel_T(in_channels, out_channels, act=act)
        in_channels = [out_channels] * len(spatial_scales)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_scales = spatial_scales
        self.num_features = num_features
        conv_func = DPModule if use_depthwise else ConvBNLayer

        NET_CONFIG = {
            #k, in_c, out_c, stride, use_se
            "block1": [
                [kernel_size, out_channels * 2, out_channels * 2, 1, False],
                [kernel_size, out_channels * 2, out_channels, 1, False],
            ],
            "block2": [
                [kernel_size, out_channels * 2, out_channels * 2, 1, False],
                [kernel_size, out_channels * 2, out_channels, 1, False],
            ]
        }

        if self.num_features == 4:
            self.first_top_conv = conv_func(
                in_channels[0], in_channels[0], kernel_size, stride=2, act=act)
            self.second_top_conv = conv_func(
                in_channels[0], in_channels[0], kernel_size, stride=2, act=act)
            self.spatial_scales.append(self.spatial_scales[-1] / 2)

        # build top-down blocks
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.top_down_blocks = nn.LayerList()
        for idx in range(len(in_channels) - 1, 0, -1):
            self.top_down_blocks.append(
                nn.Sequential(* [
                    DepthwiseSeparable(
                        num_channels=in_c,
                        num_filters=out_c,
                        dw_size=k,
                        stride=s,
                        use_se=se)
                    for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG[
                        "block1"])
                ]))

        # build bottom-up blocks
        self.downsamples = nn.LayerList()
        self.bottom_up_blocks = nn.LayerList()
        for idx in range(len(in_channels) - 1):
            self.downsamples.append(
                conv_func(
                    in_channels[idx],
                    in_channels[idx],
                    kernel_size=kernel_size,
                    stride=2,
                    act=act))
            self.bottom_up_blocks.append(
                nn.Sequential(* [
                    DepthwiseSeparable(
                        num_channels=in_c,
                        num_filters=out_c,
                        dw_size=k,
                        stride=s,
                        use_se=se)
                    for i, (k, in_c, out_c, s, se) in enumerate(NET_CONFIG[
                        "block2"])
                ]))

        # LGT 增强模块：P2 使用带 WTConv 的版本，其它层使用纯 LGTConv
        self.lgt_blocks = nn.LayerList()
        num_outs = num_features
        for i in range(num_outs):
            # 仅前两个尺度做增强：P2 使用 WT 版本，P3 使用纯 LGT；更高尺度保持原样，进一步减 FLOPs
            if i == 0:
                self.lgt_blocks.append(LGTConvLiteWT(out_channels, act=act))
            elif i == 1:
                self.lgt_blocks.append(LGTConvLite(out_channels, act=act))
            else:
                self.lgt_blocks.append(nn.Identity())

    def forward(self, inputs):
        """
        Args:
            inputs (tuple[Tensor]): input features.
        Returns:
            tuple[Tensor]: CSPPAN features.
        """
        assert len(inputs) == len(self.in_channels)
        inputs = self.conv_t(inputs)

        # top-down path
        inner_outs = [inputs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = inputs[idx - 1]

            upsample_feat = self.upsample(feat_heigh)

            inner_out = self.top_down_blocks[len(self.in_channels) - 1 - idx](
                paddle.concat([upsample_feat, feat_low], 1))
            inner_outs.insert(0, inner_out)

        # bottom-up path
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsamples[idx](feat_low)
            out = self.bottom_up_blocks[idx](paddle.concat(
                [downsample_feat, feat_height], 1))
            outs.append(out)

        top_features = None
        if self.num_features == 4:
            top_features = self.first_top_conv(inputs[-1])
            top_features = top_features + self.second_top_conv(outs[-1])
            outs.append(top_features)

        # 对所有输出做一次轻量 LGT 增强（其中 P2 额外带 WTConv）
        enhanced_outs = []
        for i, feat in enumerate(outs):
            if i < len(self.lgt_blocks):
                enhanced_outs.append(self.lgt_blocks[i](feat))
            else:
                enhanced_outs.append(feat)

        return tuple(enhanced_outs)

    @property
    def out_shape(self):
        return [
            ShapeSpec(
                channels=self.out_channels, stride=1. / s)
            for s in self.spatial_scales
        ]

    @classmethod
    def from_config(cls, cfg, input_shape):
        return {'in_channels': [i.channels for i in input_shape], }
