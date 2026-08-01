"""Count trainable parameters for a config without running forward.

This avoids GPU OOM that can happen with `tools/run_profile.py`.

Usage:
  python tools/count_params.py -c configs/rtdetrv2/xxx.yml
  python tools/count_params.py -c ... --device cpu

Optional:
  -u KEY=VALUE ...   # same style as other tools

It prints total trainable params and a per-top-module breakdown.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig, yaml_utils  # noqa: E402


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-d", "--device", type=str, default="cpu")
    parser.add_argument("-u", "--update", nargs="+", help="Update yaml config from command line.")
    args = parser.parse_args()

    update_dict = yaml_utils.parse_cli(args.update) if args.update else {}
    update_dict.update({k: v for k, v in args.__dict__.items() if k not in ["update"] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)
    model = cfg.model.to(args.device)

    total = _count_params(model)
    print(f"Total trainable parameters: {total}")

    # Simple breakdown by first-level module name
    breakdown = defaultdict(int)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        top = name.split(".", 1)[0]
        breakdown[top] += param.numel()

    for k in sorted(breakdown.keys()):
        print(f"  {k}: {breakdown[k]}")


if __name__ == "__main__":
    main()
