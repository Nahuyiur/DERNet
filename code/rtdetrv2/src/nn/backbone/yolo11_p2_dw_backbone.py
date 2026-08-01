"""YOLO11 DW backbone wrapper for RT-DETRv2.

This module provides a workspace-registered backbone name that can be referenced
from YAML configs (e.g. `RTDETR.backbone: YOLO11P2DWBackbone`).
"""

from __future__ import annotations

from ...core import register
from .yolo11_backbone_pack.backbones.yolo11_p2_dw_backbone import YOLO11P2DWBackbone as _YOLO11P2DWBackbone


@register()
class YOLO11P2DWBackbone(_YOLO11P2DWBackbone):
    """Workspace-registered YOLO11 P2-focused backbone with Depthwise convolutions."""
