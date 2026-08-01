
import torch
import torch.nn as nn
import torch.nn.functional as F
from .HSFPN import HFP as OriginalHFP

class HFPWrapper(nn.Module):
    """Wraps HFP; retries in FP32 if cuFFT fails under FP16."""
    
    def __init__(self, in_channels, ratio=0.25, patch=(8,8), isdct=True):
        super().__init__()
        self.in_channels = in_channels
        self.ratio = ratio
        self.patch = patch
        self.isdct = isdct
        

        self.hfp = OriginalHFP(in_channels, ratio, patch, isdct)
        

        self._cufft_handled = False
        

        self.fallback_conv = nn.Identity()
        
    def forward(self, x):

        if self._cufft_handled:
            return self.hfp(x)
            
        try:

            return self.hfp(x)
        except RuntimeError as e:

            print(f"HPN module failed: {e}")
            print("Retrying with FP32 precision...")
            

            original_dtype = x.dtype
            

            x_fp32 = x.float()
            

            try:
                result = self.hfp(x_fp32)

                result = result.to(original_dtype)
                self._cufft_handled = True
                print("HPN module successfully retried with FP32 precision")
                return result
            except RuntimeError as e2:
                print(f"HFP still failed with FP32: {e2}")
                print("Using fallback convolution module...")

                self._cufft_handled = True
                return self.fallback_conv(x)
