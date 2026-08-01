#!/usr/bin/env python3
"""Print the provenance metadata stored in a packaged checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ema = checkpoint.get("ema", {})
    model = checkpoint.get("model", {})
    print(f"path: {args.checkpoint}")
    print(f"date: {checkpoint.get('date')}")
    print(f"last_epoch: {checkpoint.get('last_epoch')}")
    print(f"keys: {list(checkpoint)}")
    print(f"model_tensors: {len(model) if isinstance(model, dict) else 0}")
    print(f"ema_tensors: {len(ema.get('module', {})) if isinstance(ema, dict) else 0}")
    if "source_checkpoint_sha256" in checkpoint:
        print(f"source_checkpoint_sha256: {checkpoint['source_checkpoint_sha256']}")


if __name__ == "__main__":
    main()
