import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.block import C2f


__all__ = ("DCT_Splitter", "DCT_Bottleneck", "C3k2_DCT")


def auto_pad_stride(x: torch.Tensor, stride: int = 2):
    """Pad H and W to be divisible by stride, returning padded tensor and original sizes."""
    _, _, h, w = x.shape
    pad_h = (stride - h % stride) % stride
    pad_w = (stride - w % stride) % stride
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x, h, w


class DCT_Splitter(nn.Module):
    """Split feature maps into four fixed 2x2 DCT components without learnable parameters."""

    def __init__(self, channels: int) -> None:
        """Precompute and store frozen DCT kernels for each input channel."""
        super().__init__()
        self.channels = channels
        bases = torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],  # DC
                [[1.0, -1.0], [1.0, -1.0]],  # vertical edge
                [[1.0, 1.0], [-1.0, -1.0]],  # horizontal edge
                [[1.0, -1.0], [-1.0, 1.0]],  # diagonal edge
            ],
            dtype=torch.float32,
        )
        bases = (bases / 2.0).unsqueeze(1)  # (4, 1, 2, 2)
        weight = bases.repeat(channels, 1, 1, 1)  # (4C, 1, 2, 2) for depthwise grouping
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x: torch.Tensor):
        """Return the DC and three AC feature groups at half spatial resolution."""
        if x.shape[1] != self.channels:
            raise ValueError(f"DCT_Splitter expects {self.channels} channels but got {x.shape[1]}.")
        out = F.conv2d(x, self.weight, stride=2, groups=self.channels)
        return out.chunk(4, dim=1)


class DCT_Bottleneck(nn.Module):
    """Bottleneck block that uses fixed 2x2 DCT bases to gate low-frequency features with high-frequency cues."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Build low/high frequency branches and a learnable pixel reconstruction stage."""
        super().__init__()
        self.add = shortcut and c1 == c2
        self.splitter = DCT_Splitter(c1)
        out_channels = 4 * c2  # prepare for pixel shuffle (scale factor 2)
        self.low_freq = Conv(c1, out_channels, k=3, s=1)
        self.high_freq = nn.Sequential(
            DWConv(3 * c1, 3 * c1, k=3, s=1, act=True),
            Conv(3 * c1, out_channels, k=1, s=1, act=False),
            nn.Sigmoid(),
        )
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor):
        """Apply DCT frequency split, gate the low-frequency path, and reconstruct spatial resolution."""
        x_pad, h, w = auto_pad_stride(x, stride=2)
        dc, ac1, ac2, ac3 = self.splitter(x_pad)
        y_dc = self.low_freq(dc)
        ac_feat = torch.cat((ac1, ac2, ac3), dim=1)
        mask = self.high_freq(ac_feat)
        y = y_dc * (1 + mask)
        out = self.pixel_shuffle(y)
        out = out[..., :h, :w]  # remove pad if applied
        return out + x if self.add else out


class C3k2_DCT(C2f):
    """C3k2 variant that swaps the default Bottleneck with the DCT_Bottleneck for frequency-guided processing."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Stack n DCT_Bottlenecks within the C2f scaffolding."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(DCT_Bottleneck(self.c, self.c, shortcut, g) for _ in range(n))


