#!/usr/bin/env python3
"""Export a compact EMA-only RT-DETRv2 checkpoint.

The output retains the ``ema`` structure expected by this repository's
evaluation and deployment code, while omitting optimizer and scheduler state.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ema = checkpoint.get("ema")
    if not isinstance(ema, dict) or not isinstance(ema.get("module"), dict):
        raise RuntimeError(f"No EMA module state found in {args.checkpoint}")

    payload = {
        "date": checkpoint.get("date"),
        "last_epoch": checkpoint.get("last_epoch"),
        "source_checkpoint_sha256": sha256_file(args.checkpoint),
        "ema": ema,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)


if __name__ == "__main__":
    main()
