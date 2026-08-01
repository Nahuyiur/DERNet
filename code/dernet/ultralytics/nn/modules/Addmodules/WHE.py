import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv


__all__ = ("C2_WHE",)


def _split_quadrants(x: torch.Tensor):
    return (
        x[..., 0::2, 0::2],
        x[..., 0::2, 1::2],
        x[..., 1::2, 0::2],
        x[..., 1::2, 1::2],
    )


class HaarDWT(nn.Module):
    """Lightweight Haar wavelet transform with automatic padding for odd-sized feature maps."""

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        x0, x1, x2, x3 = _split_quadrants(x)
        ll = (x0 + x1 + x2 + x3) * 0.5
        lh = (x0 - x1 + x2 - x3) * 0.5
        hl = (x0 + x1 - x2 - x3) * 0.5
        hh = (x0 - x1 - x2 + x3) * 0.5
        hf = torch.cat((lh, hl, hh), dim=1)
        return ll, hf, (h, w)

    def inverse(self, ll: torch.Tensor, hf: torch.Tensor, orig_hw):
        lh, hl, hh = torch.chunk(hf, 3, dim=1)
        x0 = (ll + lh + hl + hh) * 0.5
        x1 = (ll - lh + hl - hh) * 0.5
        x2 = (ll + lh - hl - hh) * 0.5
        x3 = (ll - lh - hl + hh) * 0.5

        b, c, h, w = ll.shape
        out = torch.zeros(b, c, h * 2, w * 2, device=ll.device, dtype=ll.dtype)
        out[..., 0::2, 0::2] = x0
        out[..., 0::2, 1::2] = x1
        out[..., 1::2, 0::2] = x2
        out[..., 1::2, 1::2] = x3
        oh, ow = orig_hw
        return out[..., :oh, :ow]


class WHEBlock(nn.Module):
    """Wavelet High-frequency Enhancement block that injects refined HF cues back to the low-frequency context."""

    def __init__(self, c, k=5):
        super().__init__()
        self.dwt = HaarDWT()
        self.lf_conv = Conv(c, c, k=1, s=1, act=False)
        self.hf_enhancer = nn.Sequential(
            nn.Conv2d(3 * c, 3 * c, k, padding=k // 2, groups=3 * c, bias=False),
            nn.BatchNorm2d(3 * c),
            nn.SiLU(inplace=True),
            nn.Conv2d(3 * c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor):
        ll, hf_raw, hw = self.dwt(x)
        ll_feat = self.lf_conv(ll)
        hf_feat = self.hf_enhancer(hf_raw)
        ll_enhanced = ll_feat + self.alpha * hf_feat
        return self.dwt.inverse(ll_enhanced, hf_raw, hw)


class C2_WHE(nn.Module):
    """C2-style block that replaces PSABlock with frequency-domain high-frequency enhancement."""

    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        assert c1 == c2, "C2_WHE currently expects c1 == c2."
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, k=1, s=1)
        self.cv2 = Conv(2 * self.c, c1, k=1, s=1, act=False)
        self.m = nn.Sequential(*(WHEBlock(self.c) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), dim=1)) + x

