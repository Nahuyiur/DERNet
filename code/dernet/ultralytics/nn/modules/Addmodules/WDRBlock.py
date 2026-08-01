import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.block import C2f

__all__ = ("WDR_Block", "C3k2_WDR")


def auto_pad_stride(x: torch.Tensor, stride: int = 2):
    """Pad feature map spatially to make it divisible by stride."""
    _, _, h, w = x.shape
    pad_h = (stride - h % stride) % stride
    pad_w = (stride - w % stride) % stride
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x, h, w


class HaarSplitter(nn.Module):
    """Split feature maps into four Haar wavelet sub-bands without learnable parameters."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        bases = torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],  # LL
                [[1.0, 1.0], [-1.0, -1.0]],  # LH
                [[1.0, -1.0], [1.0, -1.0]],  # HL
                [[1.0, -1.0], [-1.0, 1.0]],  # HH
            ],
            dtype=torch.float32,
        )
        bases = (bases / 2.0).unsqueeze(1)  # (4, 1, 2, 2)
        weight = bases.repeat(channels, 1, 1, 1)  # (4C, 1, 2, 2)
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x: torch.Tensor):
        if x.shape[1] != self.channels:
            raise ValueError(f"HaarSplitter expects {self.channels} channels but got {x.shape[1]}.")
        out = F.conv2d(x, self.weight, stride=2, groups=self.channels)
        return out.chunk(4, dim=1)


def _build_diff_kernel(kernel_size: int, mode: str) -> torch.Tensor:
    """Create fixed directional derivative kernels."""
    if kernel_size % 2 == 0:
        raise ValueError("Directional kernels require odd kernel sizes.")
    mid = kernel_size // 2
    kernel = torch.zeros(kernel_size, kernel_size, dtype=torch.float32)
    if mode == "horizontal":
        kernel[mid, mid - 1 : mid + 2] = torch.tensor([-1.0, 0.0, 1.0])
    elif mode == "vertical":
        kernel[mid - 1 : mid + 2, mid] = torch.tensor([-1.0, 0.0, 1.0])
    elif mode == "central":
        kernel[mid, mid] = 4.0
        kernel[mid - 1, mid] = kernel[mid + 1, mid] = -1.0
        kernel[mid, mid - 1] = kernel[mid, mid + 1] = -1.0
    else:
        raise ValueError(f"Unsupported diff mode: {mode}")
    kernel /= kernel.abs().sum()
    return kernel


class DirectionalDifferenceBranch(nn.Module):
    """Depthwise difference operator with learnable per-channel scaling."""

    def __init__(self, channels: int, kernel_size: int, mode: str, init_scale: float = 0.1) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        kernel = _build_diff_kernel(kernel_size, mode)
        self.register_buffer("base_kernel", kernel.unsqueeze(0).unsqueeze(0), persistent=False)
        self.scale = nn.Parameter(torch.ones(channels, 1, 1, 1) * init_scale)

    def forward(self, x: torch.Tensor):
        weight = (self.base_kernel * self.scale).reshape(self.channels, 1, self.kernel_size, self.kernel_size)
        return F.conv2d(x, weight, padding=self.kernel_size // 2, groups=self.channels)

    def get_weight(self) -> torch.Tensor:
        """Return the effective kernel so it can be merged into depthwise conv weights."""
        weight = (self.base_kernel * self.scale).reshape(self.channels, 1, self.kernel_size, self.kernel_size)
        return weight


def fuse_conv_bn_weight(conv_w: torch.Tensor, bn: nn.BatchNorm2d):
    """Fuse conv weight with BatchNorm stats."""
    if bn is None:
        return conv_w, torch.zeros(conv_w.size(0), device=conv_w.device)
    std = torch.sqrt(bn.running_var + bn.eps)
    w = conv_w * (bn.weight / std).reshape(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * bn.weight / std
    return w, b


class RepDifferenceConv(nn.Module):
    """Depthwise-separable conv augmented with directional difference priors and re-parameterization."""

    def __init__(self, channels: int, k: int = 3, diff_modes=None) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = k
        self.diff_modes = diff_modes or []
        self.dw = nn.Conv2d(channels, channels, k, padding=k // 2, groups=channels, bias=False)
        self.dw_bn = nn.BatchNorm2d(channels)
        self.diff_branches = nn.ModuleList(
            DirectionalDifferenceBranch(channels, k, mode) for mode in self.diff_modes
        )
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.pw_bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.deploy = False

    def forward(self, x: torch.Tensor):
        if self.deploy:
            x = self.act(self.dw(x))
            return self.act(self.pw(x))

        dw_out = self.dw(x)
        if self.diff_branches:
            for branch in self.diff_branches:
                dw_out = dw_out + branch(x)
        dw_out = self.act(self.dw_bn(dw_out))
        pw_out = self.act(self.pw_bn(self.pw(dw_out)))
        return pw_out

    def _prepare_dw_weight(self) -> torch.Tensor:
        weight = self.dw.weight.data.clone()
        for branch in self.diff_branches:
            weight += branch.get_weight()
        return weight

    def switch_to_deploy(self):
        """Convert multi-branch training graph into a single-path conv for inference."""
        if self.deploy:
            return
        device = self.dw.weight.device
        agg_weight = self._prepare_dw_weight()
        dw_weight, dw_bias = fuse_conv_bn_weight(agg_weight, self.dw_bn)
        pw_weight, pw_bias = fuse_conv_bn_weight(self.pw.weight.data.clone(), self.pw_bn)

        fused_dw = nn.Conv2d(
            self.channels,
            self.channels,
            self.kernel_size,
            padding=self.kernel_size // 2,
            groups=self.channels,
            bias=True,
        ).to(device)
        fused_dw.weight.data.copy_(dw_weight)
        fused_dw.bias.data.copy_(dw_bias)

        fused_pw = nn.Conv2d(self.channels, self.channels, 1, bias=True).to(device)
        fused_pw.weight.data.copy_(pw_weight)
        fused_pw.bias.data.copy_(pw_bias)

        self.dw = fused_dw
        self.dw_bn = None
        self.diff_branches = nn.ModuleList()
        self.pw = fused_pw
        self.pw_bn = None
        self.deploy = True


class WDR_Block(nn.Module):
    """Wavelet Difference Re-parameterization block that replaces C3k2 with frequency-aware processing."""

    def __init__(self, c1: int, c2: int, e: float = 0.5, k_ll: int = 5, k_hf: int = 3) -> None:
        super().__init__()
        self.c_mid = max(1, int(round(c2 * e)))
        self.proj = Conv(c1, self.c_mid, k=1, s=1)
        self.splitter = HaarSplitter(self.c_mid)
        self.ll_branch = RepDifferenceConv(self.c_mid, k=k_ll, diff_modes=["central"])
        self.lh_branch = RepDifferenceConv(self.c_mid, k=k_hf, diff_modes=["horizontal"])
        self.hl_branch = RepDifferenceConv(self.c_mid, k=k_hf, diff_modes=["vertical"])
        self.hh_branch = RepDifferenceConv(self.c_mid, k=k_hf, diff_modes=["central"])
        self.merge = nn.Sequential(
            nn.Conv2d(self.c_mid * 4, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )
        self.shortcut = nn.Identity() if c1 == c2 else Conv(c1, c2, k=1, s=1, act=False)

    def forward(self, x: torch.Tensor):
        x_res = self.shortcut(x)
        x_proj = self.proj(x)
        x_pad, h, w = auto_pad_stride(x_proj, stride=2)
        ll, lh, hl, hh = self.splitter(x_pad)

        out_ll = self.ll_branch(ll)
        out_lh = self.lh_branch(lh)
        out_hl = self.hl_branch(hl)
        out_hh = self.hh_branch(hh)

        freq_cat = torch.cat((out_ll, out_lh, out_hl, out_hh), dim=1)
        fused = self.merge(freq_cat)
        fused = F.interpolate(fused, scale_factor=2, mode="bilinear", align_corners=False)
        fused = fused[..., :h, :w]
        return fused + x_res


class C3k2_WDR(C2f):
    """C2f scaffold that swaps the inner bottleneck with the proposed WDR block."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k_ll=5, k_hf=3):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            WDR_Block(self.c, self.c, e=e, k_ll=k_ll, k_hf=k_hf) for _ in range(n)
        )

