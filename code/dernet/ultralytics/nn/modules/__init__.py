# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Ultralytics modules.

Example:
    Visualize a module with Netron.
    ```python
    from ultralytics.nn.modules import *
    import torch
    import os

    x = torch.ones(1, 128, 40, 40)
    m = Conv(128, 128)
    f = f"{m._get_name()}.onnx"
    torch.onnx.export(m, x, f)
    os.system(f"onnxslim {f} {f} && open {f}")  # pip install onnxslim
    ```
"""

from .block import (
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    CIB,
    DFL,
    ELAN1,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    AConv,
    # ADown,
    Attention,
    BNContrastiveHead,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3k,
    C3x,
    # CBFuse,
    # CBLinear,
    ContrastiveHead,
    GhostBottleneck,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Proto,
    RepC3,
    # RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    SCDown,
    A2C2f,
)
from .conv import (
    CBAM,
    ChannelAttention,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DSConv,
    DWConvTranspose2d,
    Focus,
    GhostConv,
    LightConv,
    RepConv,
    SpatialAttention,
)
from .head import OBB, Classify, Detect, Pose, RTDETRDecoder, Segment, WorldDetect, v10Detect
from .transformer import (
    AIFI,
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    LayerNorm2d,
    MLPBlock,
    MSDeformAttn,
    TransformerBlock,
    TransformerEncoderLayer,
    TransformerLayer,
)
from .hs_fpn_yolo import HS_FPN

# Import LGT-Conv Neck modules
from .Addmodules.LGTConv_Neck import (
    LGTConvNeck,
    NeckFusionModule,
    C2f_LGTNeck,
    LogGaborFilterNeck,
    NeckChannelAttention,
    NeckSpatialAttention,
)
# Import LGT-Conv Neck Lite modules
from .Addmodules.LGTConv_Neck_Lite import (
    LGTConvNeckLite,
    LGTConvNeckLiteV2,
    LGTConvNeckUltraLite,
    LogGaborFilterLite,
)
from .Addmodules.LGTConv_NeckLite_WTConv import (
    LGTConvNeckLite_WT,
)
from .Addmodules.DWTC_Block import (
    DWTC_Block_Lite,
    Bottleneck_DWTC_Lite,
    C3k2_DWTC,
    C3k2_DWTC_Lite,
)
from .Addmodules.DCT_FGS import DCT_Splitter, DCT_Bottleneck, C3k2_DCT
from .Addmodules.WHE import C2_WHE
from .Addmodules.WDC_Block import RepCDC, WDC_Block, C3k2_WDC
from .Addmodules.LGD_Block import DifferenceConv2d, LGD_Block, C3k2_LGD
from .Addmodules.Detect_FreqLite import Detect_FreqLite
from .Addmodules.Detect_FAMShared import Detect_FAMShared
from .Addmodules.Detect_FAMSharedPlus import Detect_FAMSharedPlus
from .Addmodules.Detect_FreqRegPlus import Detect_FreqRegPlus
from .Addmodules.Detect_FreqRegP2Lite import Detect_FreqRegP2Lite
from .Addmodules.Detect_LSDECD_DWTP2Gate import Detect_LSDECD_DWTP2Gate
from .Addmodules.Detect_LSDECD_DWTP2GateLite import Detect_LSDECD_DWTP2GateLite

__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "RepConv",
    "DWConv",
    "DSConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "TransformerLayer",
    "TransformerBlock",
    "MLPBlock",
    "LayerNorm2d",
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C3k2",
    "C3k2_DCT",
    "C3k",
    "SCDown",
    "C2fPSA",
    "C2PSA",
    "C2fAttn",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "Detect",
    "Segment",
    "Pose",
    "Classify",
    "TransformerEncoderLayer",
    "RepC3",
    "RTDETRDecoder",
    "AIFI",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "MSDeformAttn",
    "MLP",
    "ResNetLayer",
    "OBB",
    "WorldDetect",
    "v10Detect",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    # "RepNCSPELAN4",
    # "ADown",
    "SPPELAN",
    # "CBFuse",
    # "CBLinear",
    "AConv",
    "ELAN1",
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "DCT_Bottleneck",
    "Attention",
    "PSA",
    "A2C2f",
    "HS_FPN",
    # LGT-Conv Neck modules
    "LGTConvNeck",
    "NeckFusionModule", 
    "C2f_LGTNeck",
    "LogGaborFilterNeck",
    "NeckChannelAttention",
    "NeckSpatialAttention",
    # LGT-Conv Neck Lite modules
    "LGTConvNeckLite",
    "LGTConvNeckLiteV2",
    "LGTConvNeckUltraLite",
    "LogGaborFilterLite",
    # LGT-Conv Neck Lite with WTConv
    "LGTConvNeckLite_WT",
    # DWTC-Block
    "DWTC_Block_Lite",
    "Bottleneck_DWTC_Lite",
    "C3k2_DWTC",
    "C3k2_DWTC_Lite",
    "C2_WHE",
    # WDC-Block modules
    "RepCDC",
    "WDC_Block",
    "C3k2_WDC",
    # FreqLite detection head
    "Detect_FreqLite",
    "Detect_FAMShared",
    "Detect_FAMSharedPlus",
    "Detect_FreqRegPlus",
    "Detect_FreqRegP2Lite",
    "Detect_LSDECD_DWTP2Gate",
    "Detect_LSDECD_DWTP2GateLite",
    # LGD-Block modules
    "DifferenceConv2d",
    "LGD_Block",
    "C3k2_LGD",
)
