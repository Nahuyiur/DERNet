"""YOLO11 backbone wrapper for RT-DETRv2.

This module provides a workspace-registered backbone name that can be referenced
from YAML configs (e.g. `RTDETR.backbone: YOLO11P2Backbone`).

The actual implementation lives in `nn.backbone.yolo11_backbone_pack`.
"""

from __future__ import annotations

from ...core import register
from .yolo11_backbone_pack.backbones.yolo11_p2_backbone import YOLO11P2Backbone as _YOLO11P2Backbone


@register()
class YOLO11P2Backbone(_YOLO11P2Backbone):
    """Workspace-registered YOLO11 P2-focused backbone."""
