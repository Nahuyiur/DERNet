"""Module-wise Params + FLOPs profiler for RT-DETRv2 (PyTorch).

This script is intended for *engineering diagnostics* (which parts dominate compute/params),
not for producing a paper-grade FLOPs number.

It estimates FLOPs via forward hooks on common modules (Conv/Linear/MHA/Norm). This covers
most compute for RT-DETRv2 variants, including YOLO-style backbones and the Transformer
encoder/decoder blocks. Some custom ops implemented via functional calls may not be fully
counted.

Usage:
  python tools/profile_modules.py -c configs/rtdetrv2/xxx.yml -d cuda:0 --amp --deploy
  python tools/profile_modules.py -c configs/rtdetrv2/xxx.yml -d cpu --image-size 640 640

For your target config:
  python tools/profile_modules.py \
    -c configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_6x_visdrone2019.yml \
    -d cuda:0 --amp --deploy

Notes:
- FLOPs here count multiply-add as 2 operations.
- By default it prints: total params, total estimated FLOPs, top modules by FLOPs, and
  a breakdown aggregated by top-level prefixes (e.g. backbone/encoder/decoder).
"""

from __future__ import annotations

import os
import signal
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

# Keep the same import pattern as other tools scripts
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig, yaml_utils  # noqa: E402


def _numel(x: torch.Tensor) -> int:
    return int(x.numel())


def _as_tensor(obj: Any) -> Optional[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = _as_tensor(v)
            if t is not None:
                return t
    if isinstance(obj, dict):
        for v in obj.values():
            t = _as_tensor(v)
            if t is not None:
                return t
    return None


def _format_count(n: float) -> str:
    # human friendly: params in M, FLOPs in G
    absn = float(abs(n))
    if absn >= 1e12:
        return f"{n/1e12:.3f}T"
    if absn >= 1e9:
        return f"{n/1e9:.3f}G"
    if absn >= 1e6:
        return f"{n/1e6:.3f}M"
    if absn >= 1e3:
        return f"{n/1e3:.3f}K"
    return f"{n:.0f}"


def _count_params(module: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


@dataclass
class _LeafStat:
    params: int = 0
    trainable_params: int = 0
    flops: float = 0.0


class ModuleProfiler:
    """Collect per-module params and estimated FLOPs."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.name_by_module_id: Dict[int, str] = {id(m): n for n, m in model.named_modules()}
        self.stats: Dict[str, _LeafStat] = {}
        self._hooks: List[Any] = []

    def close(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()

    def _add_stat(self, module: nn.Module, flops: float) -> None:
        name = self.name_by_module_id.get(id(module), None)
        if name is None:
            # should not happen
            return
        if name not in self.stats:
            self.stats[name] = _LeafStat(
                params=_count_params(module, trainable_only=False),
                trainable_params=_count_params(module, trainable_only=True),
                flops=0.0,
            )
        self.stats[name].flops += float(flops)

    @staticmethod
    def _conv2d_flops(module: nn.Conv2d, x: torch.Tensor, y: torch.Tensor) -> float:
        # FLOPs: B * Hout * Wout * Cout * (Cin/groups * Kh * Kw * 2)
        b = int(y.shape[0])
        cout = int(y.shape[1])
        hout = int(y.shape[2])
        wout = int(y.shape[3])
        cin = int(module.in_channels)
        kh, kw = module.kernel_size
        groups = int(module.groups)
        mac_per_out = (cin // groups) * int(kh) * int(kw)
        return float(b * hout * wout * cout * mac_per_out * 2)

    @staticmethod
    def _linear_flops(module: nn.Linear, x: torch.Tensor, y: torch.Tensor) -> float:
        # Works for x: (..., in_features), y: (..., out_features)
        in_f = int(module.in_features)
        out_f = int(module.out_features)
        if x.numel() == 0:
            return 0.0
        n_vec = int(x.numel() // in_f)
        return float(n_vec * in_f * out_f * 2)

    @staticmethod
    def _bn_flops(x: torch.Tensor) -> float:
        # Roughly: (x - mean) / sqrt(var + eps) * weight + bias
        # Count as ~2 FLOPs per element (very approximate).
        return float(_numel(x) * 2)

    @staticmethod
    def _ln_flops(x: torch.Tensor) -> float:
        # Very approximate.
        return float(_numel(x) * 2)

    @staticmethod
    def _mha_flops(module: nn.MultiheadAttention, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> float:
        # Approx for attention: projections + QK^T + AV + out_proj
        # Assume query/key/value are (B, L, E) when batch_first=True.
        if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
            return 0.0

        b, lq, e = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
        lk = int(key.shape[1])
        h = int(module.num_heads)
        if h <= 0:
            return 0.0
        head_dim = e // h

        # Projections (q,k,v): (B*L*E*E*2) each; output proj once.
        proj = float(3 * b * lq * e * e * 2)
        # If key/value length differs, approximate k/v proj with lk
        proj = float(b * lq * e * e * 2) + float(b * lk * e * e * 2) + float(b * lk * e * e * 2)
        out_proj = float(b * lq * e * e * 2)

        # Attention matmuls: QK^T and Attn*V
        # Q: (B,h,Lq,hd), K: (B,h,Lk,hd) => scores (B,h,Lq,Lk)
        qk = float(b * h * lq * lk * head_dim * 2)
        av = float(b * h * lq * lk * head_dim * 2)

        return proj + out_proj + qk + av

    def install_hooks(self) -> None:
        # Only attach hooks to supported module types (avoid double counting).
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                self._hooks.append(module.register_forward_hook(self._hook_conv2d))
            elif isinstance(module, nn.Linear):
                self._hooks.append(module.register_forward_hook(self._hook_linear))
            elif isinstance(module, nn.MultiheadAttention):
                self._hooks.append(module.register_forward_hook(self._hook_mha))
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                self._hooks.append(module.register_forward_hook(self._hook_bn))
            elif isinstance(module, nn.LayerNorm):
                self._hooks.append(module.register_forward_hook(self._hook_ln))

    def _hook_conv2d(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        x = _as_tensor(inputs[0] if inputs else None)
        y = _as_tensor(output)
        if x is None or y is None:
            return
        try:
            flops = self._conv2d_flops(module, x, y)  # type: ignore[arg-type]
        except Exception:
            return
        self._add_stat(module, flops)

    def _hook_linear(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        x = _as_tensor(inputs[0] if inputs else None)
        y = _as_tensor(output)
        if x is None or y is None:
            return
        try:
            flops = self._linear_flops(module, x, y)  # type: ignore[arg-type]
        except Exception:
            return
        self._add_stat(module, flops)

    def _hook_bn(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        x = _as_tensor(inputs[0] if inputs else None)
        if x is None:
            return
        self._add_stat(module, self._bn_flops(x))

    def _hook_ln(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        x = _as_tensor(inputs[0] if inputs else None)
        if x is None:
            return
        self._add_stat(module, self._ln_flops(x))

    def _hook_mha(self, module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        # MultiheadAttention forward signature:
        # forward(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, ...)
        if len(inputs) < 3:
            return
        q = _as_tensor(inputs[0])
        k = _as_tensor(inputs[1])
        v = _as_tensor(inputs[2])
        if q is None or k is None or v is None:
            return
        try:
            flops = self._mha_flops(module, q, k, v)  # type: ignore[arg-type]
        except Exception:
            return
        self._add_stat(module, flops)


def _aggregate_by_prefix(stats: Dict[str, _LeafStat], depth: int = 1) -> Dict[str, _LeafStat]:
    out: Dict[str, _LeafStat] = {}
    for name, s in stats.items():
        if name == "":
            key = "<root>"
        else:
            parts = name.split(".")
            key = ".".join(parts[: max(int(depth), 1)])
        if key not in out:
            out[key] = _LeafStat()
        out[key].params += int(s.params)
        out[key].trainable_params += int(s.trainable_params)
        out[key].flops += float(s.flops)
    return out


def _print_table(title: str, rows: List[Tuple[str, _LeafStat]], topk: int = 30) -> None:
    print(f"\n=== {title} (top {int(topk)}) ===")
    print(f"{'module':60s}  {'params':>12s}  {'trainable':>12s}  {'FLOPs':>12s}")
    for name, st in rows[: int(topk)]:
        print(f"{name:60.60s}  {_format_count(st.params):>12s}  {_format_count(st.trainable_params):>12s}  {_format_count(st.flops):>12s}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Module-wise params + FLOPs profiler (RT-DETRv2 PyTorch)")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("-r", "--resume", type=str, default=None, help="Checkpoint path to load weights")
    parser.add_argument("-d", "--device", type=str, default="cuda:0", help="Device, e.g. cuda:0 or cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, nargs=2, default=[640, 640], metavar=("H", "W"))
    parser.add_argument("--amp", action="store_true", help="Enable autocast fp16 (CUDA only)")
    parser.add_argument("--channels-last", action="store_true", help="Use channels_last memory format")
    parser.add_argument("--deploy", action="store_true", help="Call model.deploy() to fuse deployable blocks")
    parser.add_argument(
        "--group-depth",
        type=int,
        default=1,
        help="Prefix depth for aggregation (1=backbone/encoder/decoder; 2=more fine-grained)",
    )
    parser.add_argument("--topk", type=int, default=60, help="Show top-k modules by FLOPs")
    parser.add_argument("-u", "--update", nargs="+", help="Update yaml config from command line")

    args = parser.parse_args()

    update_dict = yaml_utils.parse_cli(args.update) if args.update else {}
    update_dict.update({k: v for k, v in args.__dict__.items() if k not in ["update"] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)
    model = cfg.model

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if isinstance(checkpoint, dict) and "ema" in checkpoint:
            state = checkpoint["ema"]["module"]
        elif isinstance(checkpoint, dict) and "model" in checkpoint:
            state = checkpoint["model"]
        else:
            state = checkpoint
        model.load_state_dict(state, strict=False)

    if args.deploy and hasattr(model, "deploy"):
        model = model.deploy()

    model = model.to(args.device)
    model.eval()

    # Build dummy input
    b = int(args.batch_size)
    h, w = int(args.image_size[0]), int(args.image_size[1])

    use_amp = bool(args.amp) and str(args.device).startswith("cuda")
    dtype = torch.float16 if use_amp else torch.float32

    images = torch.randn(b, 3, h, w, device=args.device, dtype=dtype)

    if bool(args.channels_last):
        images = images.contiguous(memory_format=torch.channels_last)
        model = model.to(memory_format=torch.channels_last)

    profiler = ModuleProfiler(model)
    profiler.install_hooks()

    try:
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _ = model(images)
    finally:
        profiler.close()

    # Summaries
    total_params = _count_params(model, trainable_only=False)
    total_trainable = _count_params(model, trainable_only=True)
    total_flops = sum(v.flops for v in profiler.stats.values())

    print("=== Model Summary ===")
    print(f"config: {args.config}")
    if args.resume:
        print(f"resume: {args.resume}")
    print(f"device: {args.device} | amp: {use_amp} | channels_last: {bool(args.channels_last)} | deploy: {bool(args.deploy)}")
    print(f"input:  batch={b}, image={h}x{w}")
    print(f"total params:     {_format_count(total_params)} ({total_params})")
    print(f"trainable params: {_format_count(total_trainable)} ({total_trainable})")
    print(f"estimated FLOPs:  {_format_count(total_flops)} ({int(total_flops)})")

    # Leaf stats sorted by FLOPs
    leaf_rows = sorted(profiler.stats.items(), key=lambda kv: kv[1].flops, reverse=True)
    _print_table("Leaf Modules by FLOPs (estimated)", leaf_rows, topk=args.topk)

    # Aggregation by prefix depth
    grouped = _aggregate_by_prefix(profiler.stats, depth=int(args.group_depth))
    group_rows = sorted(grouped.items(), key=lambda kv: kv[1].flops, reverse=True)
    _print_table(f"Aggregated by Prefix Depth={int(args.group_depth)}", group_rows, topk=max(20, int(args.topk)))


if __name__ == "__main__":
    # When users pipe output (e.g. `| head`), Python may raise BrokenPipeError on print.
    # Make it behave like common UNIX tools: exit silently.
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except Exception:
        pass
    try:
        main()
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.exit(0)
