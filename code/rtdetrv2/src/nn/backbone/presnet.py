"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""
import torch
import torch.nn as nn 
import torch.nn.functional as F 

from collections import OrderedDict

from .common import get_activation, FrozenBatchNorm2d

from ...core import register


__all__ = ['PResNet', 'PResNet_WDC_NDS']


# ------------------------------
# PResNet: Paddle 风格 ResNet 实现
# ------------------------------
# 这个文件实现的是 RT-DETRv2 默认支持的一个 ResNet 系列骨干网络：PResNet。
#
# 设计要点（结合本项目用法）：
# 1) depth 控制网络深度：18/34 使用 BasicBlock；50/101 使用 BottleNeck。
# 2) variant 控制一些结构细节（尤其是 'c'/'d' 常见于“ResNet-D / vd”风格）：
#    - stem 可能从 7x7 卷积改成 3 个 3x3 卷积；
#    - 下采样时 shortcut 分支可能使用 AvgPool + 1x1 conv（而不是 stride=2 的 1x1 conv）。
# 3) return_idx 控制输出哪些 stage 的特征图（多尺度特征），供后续 HybridEncoder / Decoder 使用。
#
# 重要：这里的 stride 语义与 detection 常用约定一致：
# - out_strides = [4, 8, 16, 32] 分别对应 stage2~stage5 的输出下采样倍率。
# - 在 forward 中：stem(conv1) 后还会接一个 maxpool，使得进入 stage2 前 stride 已经是 4。


ResNet_cfg = {
    18: [2, 2, 2, 2],
    34: [3, 4, 6, 3],
    50: [3, 4, 6, 3],
    101: [3, 4, 23, 3],
    # 152: [3, 8, 36, 3],
}


donwload_url = {
    18: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth',
    34: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet34_vd_pretrained_from_paddle.pth',
    50: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth',
    101: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet101_vd_ssld_pretrained_from_paddle.pth',
}


class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        # 标准 Conv + BN + Activation
        # padding 默认采用 same-like: (k-1)//2
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size-1)//2 if padding is None else padding, 
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = get_activation(act) 

    def forward(self, x):
        # x: (N, ch_in, H, W)
        # conv -> bn -> act 输出: (N, ch_out, H', W')
        # 其中 H'/W' 由 stride 与 padding 决定。
        return self.act(self.norm(self.conv(x)))


class BasicBlock(nn.Module):
    """ResNet-18/34 使用的 BasicBlock。

    结构：3x3 -> 3x3 + shortcut。
    - 当 shortcut=False 时，表示需要在分支上做通道/分辨率对齐。
    - variant='d' 且 stride=2 时，采用 AvgPool2d + 1x1 conv 的 shortcut（ResNet-D 风格）。
    """
    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()

        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                # ResNet-D 风格下采样：先平均池化再 1x1 卷积（避免在 1x1 上直接 stride=2）。
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                # 常规 shortcut：1x1 卷积对齐通道/分辨率
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act) 


    def forward(self, x):
        # x: (N, ch_in, H, W)
        # branch2a: 3x3 stride=stride -> (N, ch_out, H/stride, W/stride)
        # branch2b: 3x3 stride=1       -> (N, ch_out, H/stride, W/stride)
        out = self.branch2a(x)
        out = self.branch2b(out)
        if self.shortcut:
            # shortcut=True 表示恒等映射（输入输出形状一致）
            short = x
        else:
            # shortcut=False 表示需要对齐分辨率/通道：
            # - 常规：1x1 conv stride=stride
            # - variant='d' & stride=2：AvgPool2d(2,2)+1x1 conv
            short = self.short(x)
        
        out = out + short
        out = self.act(out)

        return out


class BottleNeck(nn.Module):
    """ResNet-50/101 使用的 BottleNeck。

    结构：1x1 -> 3x3 -> 1x1 + shortcut。
    - expansion=4：最终输出通道是 ch_out*4。
    - variant 控制 stride 放在 1x1 还是 3x3 上（a vs b/c/d 的差异）。
    - variant='d' 且 stride=2 时 shortcut 同样走 AvgPool + 1x1。
    """
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()

        if variant == 'a':
            # 一些实现会把 stride 放在第一个 1x1 上
            stride1, stride2 = stride, 1
        else:
            # 更常见：把 stride 放在中间的 3x3 上
            stride1, stride2 = 1, stride

        width = ch_out 

        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                # ResNet-D 风格下采样 shortcut
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        # x: (N, ch_in, H, W)
        # branch2a: 1x1 -> (N, width, H/stride1, W/stride1)
        # branch2b: 3x3 -> (N, width, H/(stride1*stride2), W/(stride1*stride2))
        # branch2c: 1x1 -> (N, ch_out*expansion, H/(stride1*stride2), W/(stride1*stride2))
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class Blocks(nn.Module):
    """一个 stage（例如 stage3/stage4/stage5）由若干个 block 组成。

    下采样策略：
    - 每个 stage 的第 1 个 block（i==0）决定是否下采样；
    - stage_num==2（即 stage2）不下采样；stage_num!=2 时第一个 block stride=2。
      这对应经典 ResNet：stage2 保持 stride=4，stage3/4/5 分别到 8/16/32。
    """
    def __init__(self, block, ch_in, ch_out, count, stage_num, act='relu', variant='b'):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in, 
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1, 
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    act=act)
            )

            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        # x: (N, C_in, H, W)
        # 本 stage 的第一个 block 可能 stride=2（除 stage2 外），因此可能把空间分辨率减半。
        # 之后的 block stride=1，只改变特征表达不改变空间尺寸。
        out = x
        for block in self.blocks:
            out = block(out)
        return out


@register()
class PResNet(nn.Module):
    """PResNet backbone。

    参数说明（与 configs 中字段一一对应）：
    - depth: 网络深度（18/34/50/101）。
    - variant: 结构变体。'c'/'d' 通常表示 vd/ResNet-D 风格（stem 由多个 3x3 组成，且下采样 shortcut 更平滑）。
    - num_stages: stage 数量（默认 4，对应 stage2~stage5）。
    - return_idx: 返回哪些 stage 的输出特征（索引基于 stage2~stage5，对应 0~3）。
      例如 return_idx=[1,2,3] 表示返回 stride=[8,16,32] 的三层特征。
    - freeze_at: 冻结从 stem 开始的前 N 个 stage（-1 表示不冻结）。
    - freeze_norm: 是否把 BN 替换为 FrozenBN（冻结均值方差与 affine 参数）。
    - pretrained: False/True/URL/本地路径。为 True 或包含 http 时从 URL 下载；为路径时 torch.load。
    """
    def __init__(
        self, 
        depth, 
        variant='d', 
        num_stages=4, 
        return_idx=[0, 1, 2, 3], 
        act='relu',
        freeze_at=-1, 
        freeze_norm=True, 
        pretrained=False):
        super().__init__()

        # 每个 stage 的 block 数量（例如 r18=[2,2,2,2]）
        block_nums = ResNet_cfg[depth]
        ch_in = 64
        if variant in ['c', 'd']:
            # vd/ResNet-D 风格 stem：3 个 3x3（第一个 stride=2），替代传统 7x7。
            conv_def = [
                [3, ch_in // 2, 3, 2, "conv1_1"],
                [ch_in // 2, ch_in // 2, 3, 1, "conv1_2"],
                [ch_in // 2, ch_in, 3, 1, "conv1_3"],
            ]
        else:
            # 传统 ResNet stem：7x7 stride=2
            conv_def = [[3, ch_in, 7, 2, "conv1_1"]]

        self.conv1 = nn.Sequential(OrderedDict([
            (name, ConvNormLayer(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def
        ]))

        # 4 个 stage 的基础通道数（未乘 expansion）
        ch_out_list = [64, 128, 256, 512]
        # ResNet-18/34 用 BasicBlock；>=50 用 BottleNeck
        block = BottleNeck if depth >= 50 else BasicBlock

        # 这里的 out_channels/out_strides 是“按 stage2~stage5”定义的：
        # - 对 BasicBlock: expansion=1，所以通道即 [64,128,256,512]
        # - 对 BottleNeck: expansion=4，所以通道变为 [256,512,1024,2048]
        _out_channels = [block.expansion * v for v in ch_out_list]
        # 与经典 ResNet 对齐：stage2 stride=4, stage3/4/5 分别为 8/16/32
        _out_strides = [4, 8, 16, 32]

        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            stage_num = i + 2
            self.res_layers.append(
                Blocks(block, ch_in, ch_out_list[i], block_nums[i], stage_num, act=act, variant=variant)
            )
            ch_in = _out_channels[i]

        # return_idx 基于 stage2~stage5 的索引（0..3），决定 forward 返回哪些多尺度特征。
        self.return_idx = return_idx
        self.out_channels = [_out_channels[_i] for _i in return_idx]
        self.out_strides = [_out_strides[_i] for _i in return_idx]

        if freeze_at >= 0:
            # 冻结 stem
            self._freeze_parameters(self.conv1)
            # 冻结前 freeze_at 个 stage（注意：这里 freeze_at 与 num_stages 取 min）
            for i in range(min(freeze_at, num_stages)):
                self._freeze_parameters(self.res_layers[i])

        if freeze_norm:
            # 把 BN 替换为 FrozenBN（常用于小 batch 或希望稳定训练）
            self._freeze_norm(self)

        if pretrained:
            # 允许：True/URL/本地路径。
            # - True 或包含 'http'：从预设 URL 下载
            # - 其他字符串：当作本地权重路径
            if isinstance(pretrained, bool) or 'http' in pretrained:
                state = torch.hub.load_state_dict_from_url(donwload_url[depth], map_location='cpu')
            else:
                state = torch.load(pretrained, map_location='cpu')
            self.load_state_dict(state)
            print(f'Load PResNet{depth} state_dict')

    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)
                if _child is not child:
                    setattr(m, name, _child)
        return m

    def forward(self, x):
        # -----------------
        # 输入张量形状约定：x 为 (N, 3, H, W)
        # 以本项目默认检测输入 640x640 为例：x = (N, 3, 640, 640)
        # -----------------

        # stem (conv1)
        # - variant in ['c','d'] 时：3 个 3x3 卷积，第一层 stride=2
        # 典型形状（以 640 为例）：
        #   (N, 3, 640, 640) -> (N, 64, 320, 320)
        # - 否则（传统 7x7 stride=2）：同样输出空间大约减半
        conv1 = self.conv1(x)

        # maxpool
        # 进入 stage2 前的 maxpool(kernel=3, stride=2)，使得整体 stride 变为 4
        # 以 640 为例： (N, 64, 320, 320) -> (N, 64, 160, 160)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)

        # -----------------
        # stage2~stage5
        # 共有 num_stages=4 个 stage，对应 idx=0..3
        # 经典 ResNet 下采样倍率（相对输入）：
        # - idx=0(stage2): stride=4
        # - idx=1(stage3): stride=8
        # - idx=2(stage4): stride=16
        # - idx=3(stage5): stride=32
        #
        # 以 640 为例，空间尺寸依次约为：
        # - stage2: 160x160
        # - stage3:  80x80
        # - stage4:  40x40
        # - stage5:  20x20
        # -----------------
        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                # 收集多尺度输出（例如 return_idx=[1,2,3] 对应 stride=[8,16,32]）
                # 以 depth=18 且 return_idx=[1,2,3] 为例（你的 VisDrone 配置就是这样）：
                # - idx=1(stage3): (N, 128,  80,  80)
                # - idx=2(stage4): (N, 256,  40,  40)
                # - idx=3(stage5): (N, 512,  20,  20)
                # 上述空间尺寸基于输入 640x640；若输入为 HxW，则大致为 H/8,H/16,H/32。
                outs.append(x)
        return outs


# -----------------------------------------------------------------------------
# Experimental: WDC ops for NDS variant
# -----------------------------------------------------------------------------
# 说明：仅用于 PResNet_WDC_NDS（只替换 stride=1 的 BasicBlock）。


class RepCDC(nn.Module):
    """Re-parameterized Central Difference Convolution (CDC).

    训练时：使用中心差分卷积增强边缘感知。
    推理时：可切换为普通卷积权重（switch_to_deploy），减少额外开销。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        self.theta = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, 1, 1)
        )

        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.theta, 0.0)

        self.is_deploy = False
        self.register_parameter('reparam_weight', None)

    def _cdc_weight(self):
        kernel = self.weight
        center_idx = self.kernel_size // 2
        kernel = kernel.clone()
        kernel[:, :, center_idx, center_idx] -= self.theta.squeeze(-1).squeeze(-1)
        return kernel

    def forward(self, x):
        if self.is_deploy and self.reparam_weight is not None:
            weight = self.reparam_weight
        else:
            weight = self._cdc_weight()
        return F.conv2d(
            x,
            weight,
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def switch_to_deploy(self):
        if self.is_deploy:
            return
        kernel_final = self._cdc_weight().detach()
        self.reparam_weight = nn.Parameter(kernel_final)
        del self.weight
        del self.theta
        self.is_deploy = True


class _WDCOp(nn.Module):
    """WDC（Wavelet Difference Convolution）核心算子：

    x -> 1x1投影(cv1) -> Haar DWT(降一半) -> LL分支(RepCDC) + 高频门控
      -> Haar IDWT(恢复到cv1后的分辨率) -> 1x1投影(cv2) -> residual add + act

    该模块本身支持 stride（通过 cv1 的 stride 实现 stage 边界下采样）。
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        stride: int = 1,
        shortcut: bool = True,
        act: str = 'silu',
        variant: str = 'd',
        e: float = 0.5,
    ):
        super().__init__()
        c_hidden = max(1, int(c2 * e))
        self.stride = stride
        self.shortcut = shortcut
        self.variant = variant

        # 1x1 投影：用 stride 控制 block 的下采样（保持与 ResNet stage 逻辑一致）
        self.cv1 = ConvNormLayer(c1, c_hidden, 1, stride, act=act)

        # 低频 LL 分支：CDC + BN + Act
        self.cdc_ll = nn.Sequential(
            RepCDC(c_hidden, c_hidden, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c_hidden),
            get_activation(act),
        )

        # 高频门控：把 LH/HL/HH 拼接后做 1x1 -> sigmoid 生成 gate
        self.hf_gate = nn.Sequential(
            nn.Conv2d(c_hidden * 3, c_hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.Sigmoid(),
        )

        # 1x1 输出投影：不加激活，激活放在 residual add 之后
        self.cv2 = ConvNormLayer(c_hidden, c2, 1, 1, act=None)
        self.act = get_activation(act)

        # shortcut 对齐：当 shortcut=False（通常是 stage 的第一个 block）时，
        # 需要做通道/分辨率对齐。
        if shortcut:
            self.downsample = None
        else:
            if variant == 'd' and stride == 2:
                self.downsample = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(c1, c2, 1, 1, act=None)),
                ]))
            else:
                self.downsample = ConvNormLayer(c1, c2, 1, stride, act=None)

    @staticmethod
    def _haar_dwt(x):
        """Haar DWT：把输入分解为 LL/LH/HL/HH 四个分量。

        为了避免奇数尺寸切片不对齐，这里会裁剪到偶数尺寸后再分解。
        返回：ll, lh, hl, hh, h_even, w_even
        """
        b, c, h, w = x.shape
        h_even = h if h % 2 == 0 else h - 1
        w_even = w if w % 2 == 0 else w - 1
        x = x[:, :, :h_even, :w_even]

        x0 = x[:, :, 0::2, 0::2]
        x1 = x[:, :, 0::2, 1::2]
        x2 = x[:, :, 1::2, 0::2]
        x3 = x[:, :, 1::2, 1::2]

        # Haar 基：
        ll = (x0 + x1 + x2 + x3) / 2.0
        lh = (x0 - x1 + x2 - x3) / 2.0
        hl = (x0 + x1 - x2 - x3) / 2.0
        hh = (x0 - x1 - x2 + x3) / 2.0
        return ll, lh, hl, hh, h_even, w_even

    @staticmethod
    def _haar_idwt(ll, lh, hl, hh, target_h=None, target_w=None):
        """Haar IDWT：把 LL/LH/HL/HH 重构回空间域。"""
        y0 = (ll + lh + hl + hh) / 2.0
        y1 = (ll - lh + hl - hh) / 2.0
        y2 = (ll + lh - hl - hh) / 2.0
        y3 = (ll - lh - hl + hh) / 2.0

        b, c, h, w = ll.shape
        out_h = target_h if target_h is not None else h * 2
        out_w = target_w if target_w is not None else w * 2
        out = ll.new_zeros((b, c, out_h, out_w))

        if out_h == h * 2 and out_w == w * 2:
            out[:, :, 0::2, 0::2] = y0
            out[:, :, 0::2, 1::2] = y1
            out[:, :, 1::2, 0::2] = y2
            out[:, :, 1::2, 1::2] = y3
            return out

        temp = ll.new_zeros((b, c, h * 2, w * 2))
        temp[:, :, 0::2, 0::2] = y0
        temp[:, :, 0::2, 1::2] = y1
        temp[:, :, 1::2, 0::2] = y2
        temp[:, :, 1::2, 1::2] = y3
        return F.interpolate(temp, size=(out_h, out_w), mode='bilinear', align_corners=False)

    def forward(self, x):
        identity = x if self.shortcut else self.downsample(x)

        # 1) 投影（可能下采样）：(B,c1,H,W) -> (B,c_hidden,H/stride,W/stride)
        x_in = self.cv1(x)

        # 2) 频域分解：-> 四个子带 (B,c_hidden,H/2,W/2)
        ll, lh, hl, hh, h_even, w_even = self._haar_dwt(x_in)

        # 3) 低频增强：CDC
        feat_ll = self.cdc_ll(ll)

        # 4) 高频门控：Sigmoid gate
        gate = self.hf_gate(torch.cat([lh, hl, hh], dim=1))

        # 5) 频率交互：用 gate 修正低频
        ll_refined = feat_ll * (1.0 + gate)

        # 6) 逆变换重构：回到 x_in 的空间尺寸（裁剪偶数边界后再恢复）
        out = self._haar_idwt(ll_refined, lh, hl, hh, target_h=h_even, target_w=w_even)
        if out.shape[2:] != x_in.shape[2:]:
            out = F.interpolate(out, size=x_in.shape[2:], mode='bilinear', align_corners=False)

        # 7) 输出投影 + residual
        out = self.cv2(out)
        out = out + identity
        out = self.act(out)
        return out


class _WDCResidualUnit(nn.Module):
    """WDC 的“残差分支”本体（不做 shortcut add，也不做最终激活）。

    目的：支持把多个 WDC 的频域操作堆叠在 residual 分支内部，
    只在末尾做一次 residual add + act（更接近 ResNet 的一个 block 语义）。
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        stride: int = 1,
        act: str = 'silu',
        e: float = 0.5,
    ):
        super().__init__()
        c_hidden = max(1, int(c2 * e))

        self.cv1 = ConvNormLayer(c1, c_hidden, 1, stride, act=act)
        self.cdc_ll = nn.Sequential(
            RepCDC(c_hidden, c_hidden, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c_hidden),
            get_activation(act),
        )
        self.hf_gate = nn.Sequential(
            nn.Conv2d(c_hidden * 3, c_hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.Sigmoid(),
        )
        self.cv2 = ConvNormLayer(c_hidden, c2, 1, 1, act=None)

    def forward(self, x):
        x_in = self.cv1(x)
        ll, lh, hl, hh, h_even, w_even = _WDCOp._haar_dwt(x_in)

        feat_ll = self.cdc_ll(ll)
        gate = self.hf_gate(torch.cat([lh, hl, hh], dim=1))
        ll_refined = feat_ll * (1.0 + gate)

        out = _WDCOp._haar_idwt(ll_refined, lh, hl, hh, target_h=h_even, target_w=w_even)
        if out.shape[2:] != x_in.shape[2:]:
            out = F.interpolate(out, size=x_in.shape[2:], mode='bilinear', align_corners=False)

        out = self.cv2(out)
        return out


class _WDCFreqUnit(nn.Module):
    """WDC 的“频域单元”（仅在 hidden 通道空间工作）。

    输入/输出：x 为 (B, C_hidden, H, W)

    目的：用于 shared-proj 堆叠模式：
    - 只在堆叠开始做一次 cv1: C -> C_hidden
    - 中间重复 N 次频域增强（本单元）
    - 末尾做一次 cv2: C_hidden -> C
    """

    def __init__(self, c_hidden: int, act: str = 'silu'):
        super().__init__()
        self.cdc_ll = nn.Sequential(
            RepCDC(c_hidden, c_hidden, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c_hidden),
            get_activation(act),
        )
        self.hf_gate = nn.Sequential(
            nn.Conv2d(c_hidden * 3, c_hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.Sigmoid(),
        )

    def forward(self, x):
        ll, lh, hl, hh, h_even, w_even = _WDCOp._haar_dwt(x)
        feat_ll = self.cdc_ll(ll)
        gate = self.hf_gate(torch.cat([lh, hl, hh], dim=1))
        ll_refined = feat_ll * (1.0 + gate)

        out = _WDCOp._haar_idwt(ll_refined, lh, hl, hh, target_h=h_even, target_w=w_even)
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
        return out


class _WDCSharedProjOp(nn.Module):
    """shared-proj 堆叠：只做一次通道减半/恢复，中间堆叠 N 次频域单元。

    结构：
      x -> cv1(C->C_hidden) -> [FreqUnit]xN -> cv2(C_hidden->C) -> add(identity) -> act

    对比当前 residual stack：
    - residual stack 的每个 unit 都包含 cv1/cv2，因此 n=2 会出现 4 个 1x1
    - shared-proj 的 n=2 只有 2 个 1x1（开头/结尾）
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        stride: int = 1,
        shortcut: bool = True,
        act: str = 'silu',
        variant: str = 'd',
        e: float = 0.5,
        n: int = 2,
    ):
        super().__init__()
        if n < 1:
            raise ValueError('_WDCSharedProjOp requires n >= 1')

        c_hidden = max(1, int(c2 * e))
        self.shortcut = bool(shortcut)
        self.variant = variant
        self.act = get_activation(act)

        self.cv1 = ConvNormLayer(c1, c_hidden, 1, stride, act=act)
        self.freq_units = nn.ModuleList([_WDCFreqUnit(c_hidden=c_hidden, act=act) for _ in range(n)])
        self.cv2 = ConvNormLayer(c_hidden, c2, 1, 1, act=None)

        if self.shortcut:
            self.downsample = None
        else:
            if variant == 'd' and stride == 2:
                self.downsample = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(c1, c2, 1, 1, act=None)),
                ]))
            else:
                self.downsample = ConvNormLayer(c1, c2, 1, stride, act=None)

    @property
    def cdc_ll(self):
        # 兼容初始化逻辑：把“第一个”频域单元暴露为 cdc_ll/hf_gate
        return self.freq_units[0].cdc_ll

    @property
    def hf_gate(self):
        return self.freq_units[0].hf_gate

    def forward(self, x):
        identity = x if self.shortcut else self.downsample(x)
        out = self.cv1(x)
        for unit in self.freq_units:
            out = unit(out)
        out = self.cv2(out)
        out = out + identity
        out = self.act(out)
        return out


class _WDCStackedResidualOp(nn.Module):
    """把多个 WDCResidualUnit 堆叠在 residual 分支内部。

    与直接串联多个 `_WDCOp` 的区别：
    - 这里只做一次 shortcut/downsample
    - 只做一次 residual add + 最终激活
    - 多个 WDC 单元仅作为“残差分支变换”叠加
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        stride: int = 1,
        shortcut: bool = True,
        act: str = 'silu',
        variant: str = 'd',
        e: float = 0.5,
        n: int = 2,
    ):
        super().__init__()
        if n < 1:
            raise ValueError('_WDCStackedResidualOp requires n >= 1')

        self.shortcut = bool(shortcut)
        self.variant = variant
        self.act = get_activation(act)

        # shortcut 对齐（逻辑与 _WDCOp 保持一致）
        if self.shortcut:
            self.downsample = None
        else:
            if variant == 'd' and stride == 2:
                self.downsample = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(c1, c2, 1, 1, act=None)),
                ]))
            else:
                self.downsample = ConvNormLayer(c1, c2, 1, stride, act=None)

        units = [
            _WDCResidualUnit(
                c1=c1,
                c2=c2,
                stride=stride,
                act=act,
                e=e,
            )
        ]
        for _ in range(n - 1):
            units.append(
                _WDCResidualUnit(
                    c1=c2,
                    c2=c2,
                    stride=1,
                    act=act,
                    e=e,
                )
            )
        self.residual_units = nn.ModuleList(units)

    def forward(self, x):
        identity = x if self.shortcut else self.downsample(x)
        out = x
        for unit in self.residual_units:
            out = unit(out)
        out = out + identity
        out = self.act(out)
        return out


class WDCBasicBlock_NoDownsample(nn.Module):
    """仅用于 stride=1 的 WDC BasicBlock。

    你的需求是“替换掉所有不下采样的 BasicBlock”，因此这个 block 明确不支持 stride=2。
    - 用于：stage2 的两个 block、stage3/4/5 的第二个 block。
    - 不用于：stage3/4/5 的第一个 block（那一个负责 stride=2 下采样）。
    """

    expansion = 1

    def __init__(
        self,
        ch_in,
        ch_out,
        stride,
        shortcut,
        act='silu',
        variant='d',
        e: float = 0.5,
        n: int = 1,
        stack_mode: str = 'op',
    ):
        super().__init__()
        if stride != 1:
            raise ValueError('WDCBasicBlock_NoDownsample only supports stride=1')
        if n < 1:
            raise ValueError('WDCBasicBlock_NoDownsample requires n >= 1')

        # n=1: 一个 WDCOp（默认）
        # n=2+: 有两种堆叠方式：
        # - stack_mode='op'：串联多个完整 `_WDCOp`（每个 op 都会 shortcut add + act）
        # - stack_mode='residual'：只在 residual 分支内部堆叠，末尾只做一次 shortcut add + act
        # - stack_mode='shared'：只做一次 cv1/cv2，中间堆叠 N 次频域单元（减少 1x1 次数）
        if n == 1:
            self.block = _WDCOp(
                c1=ch_in,
                c2=ch_out,
                stride=1,
                shortcut=shortcut,
                act=act,
                variant=variant,
                e=e,
            )
        else:
            mode = str(stack_mode).lower()
            if mode in ['op', 'whole', 'wdcop']:
                ops = [
                    _WDCOp(
                        c1=ch_in,
                        c2=ch_out,
                        stride=1,
                        shortcut=shortcut,
                        act=act,
                        variant=variant,
                        e=e,
                    )
                ]
                for _ in range(n - 1):
                    ops.append(
                        _WDCOp(
                            c1=ch_out,
                            c2=ch_out,
                            stride=1,
                            shortcut=True,
                            act=act,
                            variant=variant,
                            e=e,
                        )
                    )
                self.block = nn.Sequential(*ops)
            elif mode in ['residual', 'branch', 'res']:
                self.block = _WDCStackedResidualOp(
                    c1=ch_in,
                    c2=ch_out,
                    stride=1,
                    shortcut=shortcut,
                    act=act,
                    variant=variant,
                    e=e,
                    n=n,
                )
            elif mode in ['shared', 'sharedproj', 'proj', 'hidden']:
                self.block = _WDCSharedProjOp(
                    c1=ch_in,
                    c2=ch_out,
                    stride=1,
                    shortcut=shortcut,
                    act=act,
                    variant=variant,
                    e=e,
                    n=n,
                )
            else:
                raise ValueError(f'Unsupported stack_mode={stack_mode}. Use "op", "residual", or "shared".')

    def forward(self, x):
        return self.block(x)


class BlocksMixed(nn.Module):
    """一个 stage 的 block 混合版本。

    - stride=2 的块（通常是 stage3/4/5 的第一个 block）用 downsample_block_cls
    - stride=1 的块（不下采样）用 normal_block_cls
    这样可以“只替换不下采样的 BasicBlock”。
    """

    def __init__(
        self,
        downsample_block_cls,
        normal_block_cls,
        ch_in,
        ch_out,
        count,
        stage_num,
        act='silu',
        variant='d',
        wdc_e: float = 0.5,
        wdc_n: int = 1,
        wdc_stack_mode: str = 'op',
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            stride = 2 if i == 0 and stage_num != 2 else 1
            shortcut = False if i == 0 else True

            block_cls = downsample_block_cls if stride == 2 else normal_block_cls
            kwargs = dict(
                stride=stride,
                shortcut=shortcut,
                variant=variant,
                act=act,
            )
            if stride == 1 and block_cls is WDCBasicBlock_NoDownsample:
                kwargs['e'] = wdc_e
                kwargs['n'] = wdc_n
                kwargs['stack_mode'] = wdc_stack_mode

            self.blocks.append(block_cls(ch_in, ch_out, **kwargs))

            if i == 0:
                ch_in = ch_out * getattr(block_cls, 'expansion', 1)

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out


@register()
class PResNet_WDC_NDS(nn.Module):
    """PResNet_WDC_NDS：仅替换“不下采样”(stride=1)的 BasicBlock 为 WDC。

    替换范围（以 r18 每个 stage=2 个 block 为例）：
    - stage2：两个 block 都是 stride=1 => 都替换为 WDC（NoDownsample）
    - stage3/4/5：第一个 block stride=2（负责下采样）=> 保留原生 BasicBlock
                 第二个 block stride=1              => 替换为 WDC（NoDownsample）

    这样做的动机：
    - 保留原生下采样路径的稳定性（尤其是 stride=2 的对齐与信息流）
    - 把 WDC 的频域增强集中用在“同尺度精炼”的 block 上
    """

    def __init__(
        self,
        depth,
        variant='d',
        num_stages=4,
        return_idx=[0, 1, 2, 3],
        act='silu',
        wdc_e: float = 0.5,
        wdc_n: int = 1,
        wdc_stack_mode: str = 'op',
        wdc_gate_init_bias: float = -4.0,
        wdc_stages=None,
        freeze_at=-1,
        freeze_norm=True,
        pretrained=False,
    ):
        super().__init__()

        if depth not in ResNet_cfg:
            raise ValueError(f'Unsupported depth={depth}. Supported: {list(ResNet_cfg.keys())}')
        if depth >= 50:
            raise NotImplementedError('PResNet_WDC_NDS currently supports depth 18/34 only.')

        block_nums = ResNet_cfg[depth]

        # stem：与 PResNet 保持一致
        ch_in = 64
        if variant in ['c', 'd']:
            conv_def = [
                [3, ch_in // 2, 3, 2, "conv1_1"],
                [ch_in // 2, ch_in // 2, 3, 1, "conv1_2"],
                [ch_in // 2, ch_in, 3, 1, "conv1_3"],
            ]
        else:
            conv_def = [[3, ch_in, 7, 2, "conv1_1"]]

        self.conv1 = nn.Sequential(OrderedDict([
            (name, ConvNormLayer(cin, cout, k, s, act=act)) for cin, cout, k, s, name in conv_def
        ]))

        ch_out_list = [64, 128, 256, 512]
        # stride=2 的下采样块：保留原生 BasicBlock
        downsample_block = BasicBlock

        # wdc_stages: 允许只在某些 stage 启用 WDC（更贴近“P2/P3-focused”的思路）。
        # - None: 默认行为，stage2~stage5 的 stride=1 块都替换为 WDC
        # - list/tuple/set of int: 以 stage 编号表示（2,3,4,5），仅这些 stage 的 stride=1 块用 WDC
        if wdc_stages is None:
            wdc_stage_set = {2, 3, 4, 5}
        else:
            wdc_stage_set = set(wdc_stages)

        self.wdc_gate_init_bias = float(wdc_gate_init_bias)
        self.wdc_n = int(wdc_n)
        self.wdc_stack_mode = str(wdc_stack_mode)

        _out_channels = [v for v in ch_out_list]
        _out_strides = [4, 8, 16, 32]

        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            stage_num = i + 2
            # stride=1 的块：如果该 stage 在 wdc_stage_set 中则用 WDC，否则保留 BasicBlock
            normal_block = WDCBasicBlock_NoDownsample if stage_num in wdc_stage_set else BasicBlock
            self.res_layers.append(
                BlocksMixed(
                    downsample_block,
                    normal_block,
                    ch_in,
                    ch_out_list[i],
                    block_nums[i],
                    stage_num,
                    act=act,
                    variant=variant,
                    wdc_e=wdc_e,
                    wdc_n=self.wdc_n,
                    wdc_stack_mode=self.wdc_stack_mode,
                )
            )
            ch_in = _out_channels[i]

        self.return_idx = return_idx
        self.out_channels = [_out_channels[_i] for _i in return_idx]
        self.out_strides = [_out_strides[_i] for _i in return_idx]

        if freeze_at >= 0:
            self._freeze_parameters(self.conv1)
            for i in range(min(freeze_at, num_stages)):
                self._freeze_parameters(self.res_layers[i])

        if freeze_norm:
            self._freeze_norm(self)

        if pretrained:
            # 由于 stage 内混合了 WDC block，直接 self.load_state_dict(state) 会因 shape mismatch 报错。
            # 但本版本仍然可以复用“原生结构部分”的全部预训练权重：
            # - stem(conv1)
            # - 所有保留为 BasicBlock 的 stride=2 下采样块（stage3/4/5 的第一个 block）
            # 因此这里采用“同名且 shape 一致则加载”的策略，尽可能用满原有权重。
            if isinstance(pretrained, bool) or 'http' in str(pretrained):
                state = torch.hub.load_state_dict_from_url(donwload_url[depth], map_location='cpu')
            else:
                state = torch.load(pretrained, map_location='cpu')
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            self._load_matching_from_state_dict(state)
            self._init_wdc_blocks_from_presnet_state(state)

    def _load_matching_from_state_dict(self, state_dict):
        """从外部 state_dict 中加载所有“key 相同且 tensor shape 一致”的权重。

        目的：最大化复用原版 PResNet 的预训练权重，同时规避 WDC 模块导致的 shape mismatch。
        """
        if not isinstance(state_dict, dict):
            return

        own_state = self.state_dict()
        loadable = {}
        matched = 0
        mismatched = 0

        for k, v in state_dict.items():
            if k not in own_state:
                continue
            if not hasattr(v, 'shape'):
                continue
            if own_state[k].shape != v.shape:
                mismatched += 1
                continue
            loadable[k] = v
            matched += 1

        missing, unexpected = self.load_state_dict(loadable, strict=False)
        print(
            'Load PResNet_WDC_NDS pretrained (key+shape match): '
            f'matched={matched}, mismatched={mismatched}, missing={len(missing)}, unexpected={len(unexpected)}'
        )

    def _init_wdc_blocks_from_presnet_state(self, state_dict):
        """用原版 PResNet(BasicBlock) 的权重“合理初始化”被替换成 WDC 的 stride=1 block。

        说明：
        - WDC 的结构与 BasicBlock 不同，无法严格 1:1 复用全部参数。
        - 这里采用工程上较稳的部分映射：
          1) WDC.cv1(1x1) 用 branch2a(3x3) 的中心点权重做初始化（截取前 c_hidden 个输出通道）
          2) WDC.cdc_ll(RepCDC 的 3x3 weight) 用 branch2b(3x3) 的前 c_hidden 通道子矩阵初始化
          3) WDC 的相关 BN 用对应分支 BN 的前 c_hidden 通道拷贝
          4) gate 分支初始化为“接近无效门控”（sigmoid 输出接近 0），避免一开始放大特征
          5) WDC.cv2(1x1) 初始化为近似 identity（对角线置 1）

        目标：尽量用上原有权重，同时避免不稳定的强行映射。
        """
        if not isinstance(state_dict, dict):
            return

        def _get(prefix: str, suffix: str):
            return state_dict.get(prefix + suffix, None)

        def _copy_bn(dst_bn: nn.BatchNorm2d, src_prefix: str, c: int):
            w = _get(src_prefix, 'norm.weight')
            b = _get(src_prefix, 'norm.bias')
            rm = _get(src_prefix, 'norm.running_mean')
            rv = _get(src_prefix, 'norm.running_var')
            if w is None or b is None or rm is None or rv is None:
                return False
            with torch.no_grad():
                dst_bn.weight[:c].copy_(w[:c])
                dst_bn.bias[:c].copy_(b[:c])
                dst_bn.running_mean[:c].copy_(rm[:c])
                dst_bn.running_var[:c].copy_(rv[:c])
            return True

        def _as_wdc_ops(m: nn.Module):
            # 返回“可初始化”的 WDC 单元列表：
            # - 传统 stack_mode='op'：_WDCOp 列表
            # - stack_mode='residual'：_WDCStackedResidualOp.residual_units 列表
            # - stack_mode='shared'：返回 [shared_op] + 其余 freq_units（用于 zero-init）
            if isinstance(m, _WDCOp):
                return [m]
            if isinstance(m, _WDCStackedResidualOp):
                return list(m.residual_units)
            if isinstance(m, _WDCSharedProjOp):
                extras = list(m.freq_units)[1:] if hasattr(m, 'freq_units') else []
                return [m] + extras
            if isinstance(m, nn.Sequential):
                units = []
                for x in m:
                    units.extend(_as_wdc_ops(x))
                return units
            return []

        def _zero_init_wdc_op(wdc: nn.Module):
            # 让 residual 分支初始尽量“输出 0”，避免堆叠时额外单元直接破坏预训练分布。
            # 兼容：_WDCOp 和 _WDCResidualUnit（两者都有 cv1/cdc_ll/hf_gate/cv2）。
            with torch.no_grad():
                # cv1
                if hasattr(wdc, 'cv1') and hasattr(wdc.cv1, 'conv') and hasattr(wdc.cv1.conv, 'weight'):
                    wdc.cv1.conv.weight.zero_()
                if hasattr(wdc, 'cv1') and hasattr(wdc.cv1, 'norm') and isinstance(wdc.cv1.norm, nn.BatchNorm2d):
                    wdc.cv1.norm.weight.fill_(1.0)
                    wdc.cv1.norm.bias.zero_()

                # cdc
                if hasattr(wdc, 'cdc_ll') and isinstance(wdc.cdc_ll[0], RepCDC):
                    wdc.cdc_ll[0].weight.zero_()
                    if hasattr(wdc.cdc_ll[0], 'theta'):
                        wdc.cdc_ll[0].theta.zero_()
                if hasattr(wdc, 'cdc_ll') and isinstance(wdc.cdc_ll[1], nn.BatchNorm2d):
                    wdc.cdc_ll[1].weight.fill_(1.0)
                    wdc.cdc_ll[1].bias.zero_()

                # gate
                if hasattr(wdc, 'hf_gate') and isinstance(wdc.hf_gate[0], nn.Conv2d):
                    wdc.hf_gate[0].weight.zero_()
                if hasattr(wdc, 'hf_gate') and isinstance(wdc.hf_gate[1], nn.BatchNorm2d):
                    wdc.hf_gate[1].weight.fill_(1.0)
                    wdc.hf_gate[1].bias.fill_(self.wdc_gate_init_bias)

                # cv2
                if hasattr(wdc, 'cv2') and hasattr(wdc.cv2, 'conv') and hasattr(wdc.cv2.conv, 'weight'):
                    wdc.cv2.conv.weight.zero_()
                if hasattr(wdc, 'cv2') and hasattr(wdc.cv2, 'norm') and isinstance(wdc.cv2.norm, nn.BatchNorm2d):
                    wdc.cv2.norm.weight.fill_(1.0)
                    wdc.cv2.norm.bias.zero_()

        inited_blocks = 0
        for stage_i, stage in enumerate(self.res_layers):
            # stage: BlocksMixed, stage.blocks: ModuleList
            for block_j, block in enumerate(stage.blocks):
                if not isinstance(block, WDCBasicBlock_NoDownsample):
                    continue

                wdc_ops = _as_wdc_ops(block.block)
                if not wdc_ops:
                    continue

                # 对应原版 BasicBlock 的权重前缀（如果这一个位置在原版里也是 BasicBlock）
                src_prefix = f'res_layers.{stage_i}.blocks.{block_j}.'
                w_a = _get(src_prefix, 'branch2a.conv.weight')  # (c2, c1, 3, 3)
                w_b = _get(src_prefix, 'branch2b.conv.weight')  # (c2, c2, 3, 3)
                if w_a is None or w_b is None:
                    continue

                # 第一个 WDC 单元：尝试用 BasicBlock 的权重做“合理映射初始化”
                wdc = wdc_ops[0]
                c_hidden = wdc.cv1.conv.weight.shape[0]
                c1 = wdc.cv1.conv.weight.shape[1]
                c2 = wdc.cv2.conv.weight.shape[0]

                with torch.no_grad():
                    # 1) cv1: 用 branch2a 的中心点权重初始化 (3x3 -> 1x1)
                    # w_a: (c2, c1, 3, 3) -> center: (c2, c1, 1, 1)
                    center = w_a[:, :, 1:2, 1:2]
                    oc = min(c_hidden, center.shape[0])
                    ic = min(c1, center.shape[1])
                    wdc.cv1.conv.weight.zero_()
                    wdc.cv1.conv.weight[:oc, :ic].copy_(center[:oc, :ic])

                    # 2) cv1 BN 尝试用 branch2a BN 的前 c_hidden 通道
                    _copy_bn(wdc.cv1.norm, src_prefix + 'branch2a.', min(c_hidden, wdc.cv1.norm.num_features))

                    # 3) RepCDC weight: 用 branch2b 的子矩阵初始化
                    # w_b: (c2, c2, 3, 3) -> 取前 c_hidden
                    ch = min(c_hidden, w_b.shape[0], w_b.shape[1])
                    wdc.cdc_ll[0].weight.zero_()
                    wdc.cdc_ll[0].weight[:ch, :ch].copy_(w_b[:ch, :ch])
                    # theta 置 0（保持为 vanilla conv 的初始化起点）
                    if hasattr(wdc.cdc_ll[0], 'theta'):
                        wdc.cdc_ll[0].theta.zero_()

                    # 4) cdc BN 尝试用 branch2b BN 的前 c_hidden 通道
                    if isinstance(wdc.cdc_ll[1], nn.BatchNorm2d):
                        _copy_bn(wdc.cdc_ll[1], src_prefix + 'branch2b.', min(c_hidden, wdc.cdc_ll[1].num_features))

                    # 5) gate：初始化为接近 0（sigmoid 输出接近 0）
                    # conv 权重置 0，BN bias 置负值，使 sigmoid(bias)≈0
                    if isinstance(wdc.hf_gate[0], nn.Conv2d):
                        wdc.hf_gate[0].weight.zero_()
                    if isinstance(wdc.hf_gate[1], nn.BatchNorm2d):
                        wdc.hf_gate[1].weight.fill_(1.0)
                        wdc.hf_gate[1].bias.fill_(self.wdc_gate_init_bias)

                    # 6) cv2：近似 identity（对角线置 1）
                    wdc.cv2.conv.weight.zero_()
                    diag = min(c2, c_hidden, wdc.cv2.conv.weight.shape[1])
                    for d in range(diag):
                        wdc.cv2.conv.weight[d, d, 0, 0] = 1.0
                    # cv2 BN 用默认即可；也可保持为 1/0
                    if hasattr(wdc.cv2, 'norm') and isinstance(wdc.cv2.norm, nn.BatchNorm2d):
                        wdc.cv2.norm.weight.fill_(1.0)
                        wdc.cv2.norm.bias.zero_()

                    # 若该 block 里堆叠了多个 WDC 单元，后续单元默认做“弱初始化”（残差分支输出≈0）
                    for extra in wdc_ops[1:]:
                        _zero_init_wdc_op(extra)

                inited_blocks += 1

        if inited_blocks > 0:
            print(f'Init WDC stride=1 blocks from PResNet state_dict: inited_blocks={inited_blocks}')

    def _load_stem_from_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            return
        stem_state = {k: v for k, v in state_dict.items() if k.startswith('conv1.')}
        if not stem_state:
            return
        missing, unexpected = self.conv1.load_state_dict(stem_state, strict=False)
        print(f'Load PResNet_WDC_NDS stem state_dict (missing={len(missing)}, unexpected={len(unexpected)})')

    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)
                if _child is not child:
                    setattr(m, name, _child)
        return m

    def forward(self, x):
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)

        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs


