#!/usr/bin/env python3
"""Verify all config-to-EMA mappings in this release on CPU."""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def install_model_only_coco_stub() -> None:
    """Allow model-only verification when faster-coco-eval is unavailable.

    The release itself still requires the real dependency for dataset loading
    and evaluation. None of these placeholders are instantiated here.
    """
    if importlib.util.find_spec("faster_coco_eval") is not None:
        return

    root = types.ModuleType("faster_coco_eval")
    root.__path__ = []
    root.COCO = type("UnavailableCOCO", (), {})
    core = types.ModuleType("faster_coco_eval.core")
    core.__path__ = []
    mask = types.ModuleType("faster_coco_eval.core.mask")
    utils = types.ModuleType("faster_coco_eval.utils")
    utils.__path__ = []
    pytorch = types.ModuleType("faster_coco_eval.utils.pytorch")
    pytorch.FasterCocoDetection = type("FasterCocoDetection", (), {})
    pytorch.FasterCocoEvaluator = type("FasterCocoEvaluator", (), {})
    root.core = core
    core.mask = mask
    root.utils = utils
    utils.pytorch = pytorch
    sys.modules.update(
        {
            "faster_coco_eval": root,
            "faster_coco_eval.core": core,
            "faster_coco_eval.core.mask": mask,
            "faster_coco_eval.utils": utils,
            "faster_coco_eval.utils.pytorch": pytorch,
        }
    )


install_model_only_coco_stub()

from src.core import YAMLConfig  # noqa: E402


def main() -> None:
    index = json.loads((ROOT / "MODEL_INDEX.json").read_text())
    for entry in index["models"]:
        config_path = ROOT / entry["config"]
        checkpoint_path = ROOT / entry["checkpoint_ema"]
        if not config_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(entry["id"])

        cfg = YAMLConfig(str(config_path))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["ema"]["module"]
        cfg.model.load_state_dict(state, strict=True)
        print(
            f"OK {entry['id']}: epoch={checkpoint.get('last_epoch')} "
            f"tensors={len(state)}"
        )
        del cfg, checkpoint, state
        gc.collect()


if __name__ == "__main__":
    main()
