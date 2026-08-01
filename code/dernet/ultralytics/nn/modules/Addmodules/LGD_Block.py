# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
LGD-Block: Learnable Gradient Disentangled Block
Learnable gradient-disentangling block used as a C3k2 / Bottleneck replacement.

Ideas:
1. Learnable difference convolution instead of a fixed wavelet, adapting to data.
2. Four parallel branches: Base, horizontal-gradient, vertical-gradient, and detail.
3. Context-aware gating to suppress noise while keeping small-object edges.
4. DEA-Net style physical bias + data-driven learning.

Traits:
- Learnable kernels vs fixed operators; less brittle to noise mismatch.
- Gating can down-weight spurious gradient responses.
- Decoupled horizontal / vertical cues; light depthwise design.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        if isinstance(k, int):
            p = k // 2
        elif isinstance(k, (list, tuple)):
            p = tuple(x // 2 for x in k)
        else:
            p = k // 2
    return p


class DifferenceConv2d(nn.Module):
    """
    Learnable difference convolution (DEA-Net style).
    type: 'cdc' (central diff), 'hdc' / 'vdc' (same CDC kernel update in this impl).
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, type='cdc', groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.type = type
        self.padding = autopad(kernel_size)
        self.groups = groups

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        self.theta = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, 1, 1)
        )

        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.theta, 0.0)

    def forward(self, x):
        """Build difference kernel and convolve."""
        kernel = self.weight.clone()
        c = self.kernel_size // 2

        if self.type == 'cdc':
            kernel[:, :, c, c] = kernel[:, :, c, c] - self.theta.squeeze(-1).squeeze(-1)
        elif self.type == 'hdc':
            kernel[:, :, c, c] = kernel[:, :, c, c] - self.theta.squeeze(-1).squeeze(-1)
        elif self.type == 'vdc':
            kernel[:, :, c, c] = kernel[:, :, c, c] - self.theta.squeeze(-1).squeeze(-1)
        else:
            kernel[:, :, c, c] = kernel[:, :, c, c] - self.theta.squeeze(-1).squeeze(-1)

        return F.conv2d(x, kernel, None, 1, self.padding, groups=self.groups)


class LGD_Block(nn.Module):
    """Learnable Gradient Disentangled Block replacing a Bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        """
        Args:
            c1: input channels
            c2: output channels
            shortcut: use residual add when c1 == c2
            g: groups (reserved)
            e: expansion ratio
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.add = shortcut and c1 == c2

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 1, 1)

        self.branch_base = nn.Sequential(
            nn.Conv2d(c_, c_, 3, padding=autopad(3), groups=c_, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU()
        )

        self.branch_horz = nn.Sequential(
            nn.Conv2d(c_, c_, (1, 3), padding=autopad((1, 3)), groups=c_, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU()
        )

        self.branch_vert = nn.Sequential(
            nn.Conv2d(c_, c_, (3, 1), padding=autopad((3, 1)), groups=c_, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU()
        )

        self.branch_detail = nn.Sequential(
            DifferenceConv2d(c_, c_, kernel_size=3, type='cdc', groups=c_),
            nn.BatchNorm2d(c_),
            nn.SiLU()
        )

        self.gate_fusion = nn.Sequential(
            nn.Conv2d(c_ * 4, c_, 1, 1, bias=False),
            nn.BatchNorm2d(c_),
            nn.Sigmoid()
        )

        self.refine = nn.Sequential(
            nn.Conv2d(c_, c_, 1, 1, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU()
        )

    def forward(self, x):
        x_in = self.cv1(x)

        f_base = self.branch_base(x_in)
        f_horz = self.branch_horz(x_in)
        f_vert = self.branch_vert(x_in)
        f_det = self.branch_detail(x_in)

        all_feats = torch.cat([f_base, f_horz, f_vert, f_det], dim=1)

        gate = self.gate_fusion(all_feats)

        gradients = f_horz + f_vert + f_det
        out = f_base + (gate * gradients)

        out = self.refine(out)

        out = self.cv2(out)

        return x + out if self.add else out


class C3k2_LGD(nn.Module):
    """C3k2-style stack using LGD_Block as the inner block."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """
        Args:
            c1: input channels
            c2: output channels
            n: number of LGD blocks
            c3k: compatibility flag; both branches use LGD_Block here
            e: expansion
            g: groups
            shortcut: residual inside each LGD_Block
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        if c3k:
            self.m = nn.ModuleList(
                LGD_Block(self.c, self.c, shortcut, g, e=1.0) for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                LGD_Block(self.c, self.c, shortcut, g, e=1.0) for _ in range(n)
            )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


if __name__ == "__main__":
    print("Testing LGD-Block...")

    B, C1, H, W = 2, 64, 64, 64
    x = torch.randn(B, C1, H, W)
    print(f"Input shape: {x.shape}")

    print("\nDifferenceConv2d...")
    diff_conv = DifferenceConv2d(64, 64, kernel_size=3, type='cdc', groups=64)
    out_diff = diff_conv(x)
    print(f"DifferenceConv2d out: {out_diff.shape}")

    print("\nLGD_Block...")
    lgd = LGD_Block(c1=64, c2=64, shortcut=True)
    out_lgd = lgd(x)
    print(f"LGD_Block out: {out_lgd.shape}")

    print("\nC3k2_LGD...")
    c3k2_lgd = C3k2_LGD(c1=64, c2=128, n=2, shortcut=True)
    out_c3k2 = c3k2_lgd(x)
    print(f"C3k2_LGD out: {out_c3k2.shape}")

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nParameters:")
    print(f"DifferenceConv2d: {count_parameters(diff_conv):,}")
    print(f"LGD_Block: {count_parameters(lgd):,}")
    print(f"C3k2_LGD: {count_parameters(c3k2_lgd):,}")

    print("\nDone.")
