"""Pure forward FPS benchmark for RT-DETRv2 (PyTorch).

Measures *only* `model(images)` (no postprocessor / NMS / dataloader).

Usage examples:
  python tools/bench_fps.py -c configs/rtdetrv2/rtdetrv2_r18vd_6x_visdrone2019.yml -d cuda:0 --amp --deploy
  python tools/bench_fps.py -c configs/rtdetrv2/rtdetrv2_yolo11p2_w1_mid_tail_light_dw_lgt_s3_postproj_lite_6x_visdrone2019.yml -d cuda:0 --amp --deploy

Notes:
- Uses `torch.cuda.synchronize()` around the timed region.
- Warmup iterations are excluded from measurement.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Optional, Tuple

import torch

# Keep the same import pattern as other tools scripts
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig, yaml_utils  # noqa: E402


def _make_input(batch_size: int, image_size: Tuple[int, int], device: str, dtype: torch.dtype) -> torch.Tensor:
    h, w = int(image_size[0]), int(image_size[1])
    x = torch.randn(batch_size, 3, h, w, device=device, dtype=dtype)
    return x


def bench_forward_fps(
    model: torch.nn.Module,
    device: str,
    batch_size: int = 1,
    image_size: Tuple[int, int] = (640, 640),
    warmup: int = 50,
    iters: int = 200,
    amp: bool = False,
    channels_last: bool = False,
) -> dict:
    model.eval()

    # Input dtype: when amp enabled, keep input fp16 for less casting overhead.
    input_dtype = torch.float16 if amp else torch.float32
    images = _make_input(batch_size, image_size, device, input_dtype)

    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
        model = model.to(memory_format=torch.channels_last)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    # Warmup
    with torch.inference_mode():
        for _ in range(int(warmup)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(amp) and device.startswith("cuda")):
                _ = model(images)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    # Timed region
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(int(iters)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=bool(amp) and device.startswith("cuda")):
                _ = model(images)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    total = time.perf_counter() - start
    avg = total / max(int(iters), 1)

    fps = float(batch_size) / avg if avg > 0 else 0.0

    return {
        "batch_size": int(batch_size),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "warmup": int(warmup),
        "iters": int(iters),
        "amp": bool(amp),
        "channels_last": bool(channels_last),
        "avg_ms": avg * 1000.0,
        "fps": fps,
        "total_s": total,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="RT-DETRv2 pure forward FPS benchmark (PyTorch)")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("-r", "--resume", type=str, default=None, help="Checkpoint path to load weights")
    parser.add_argument("-d", "--device", type=str, default="cuda:0", help="Device, e.g. cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, nargs=2, default=[640, 640], metavar=("H", "W"))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--amp", action="store_true", help="Enable torch autocast fp16")
    parser.add_argument("--channels-last", action="store_true", help="Use channels_last memory format")
    parser.add_argument("--deploy", action="store_true", help="Call cfg.model.deploy() to fuse deployable blocks")
    parser.add_argument("-u", "--update", nargs="+", help="Update yaml config from command line.")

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

    # Optional: enable cudnn benchmark for fixed-shape input
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    stats = bench_forward_fps(
        model=model,
        device=args.device,
        batch_size=args.batch_size,
        image_size=(args.image_size[0], args.image_size[1]),
        warmup=args.warmup,
        iters=args.iters,
        amp=args.amp,
        channels_last=args.channels_last,
    )

    print("=== Pure Forward FPS ===")
    print(f"config: {args.config}")
    if args.resume:
        print(f"resume: {args.resume}")
    print(f"device: {args.device}")
    print(f"batch_size: {stats['batch_size']}")
    print(f"image_size: {stats['image_size'][0]}x{stats['image_size'][1]}")
    print(f"amp: {stats['amp']} | channels_last: {stats['channels_last']} | deploy: {bool(args.deploy)}")
    print(f"warmup: {stats['warmup']} | iters: {stats['iters']}")
    print(f"avg_latency: {stats['avg_ms']:.3f} ms")
    print(f"fps: {stats['fps']:.2f}")


if __name__ == "__main__":
    main()
