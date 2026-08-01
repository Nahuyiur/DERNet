#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Benchmark *forward-only* FPS (no post-processing / NMS).

This script is intended for the "B) 只 forward" speed measurement.
It feeds a synthetic tensor directly into the model's network forward path.

What is included:
- Backbone + neck + head forward.

What is excluded:
- Dataset pipeline / dataloader.
- Decode / NMS / post-processing.

It tries, in order:
1) model._forward(batch_inputs, batch_data_samples=None)
2) model.forward(..., mode='tensor') variants

Example:
  python tools/analysis_tools/benchmark_forward_only.py \
	configs/rtmdet-r2/dota/t-3x.py \
	--checkpoint work_dirs/.../best_xxx.pth \
	--device cuda:0 --batch-size 1 --shape 1024 1024 --dtype fp16
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Sequence, Tuple

import torch
from mmengine.config import Config, DictAction
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.utils import import_modules_from_strings

from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules


def _try_register_mmdet() -> None:
	"""Register mmdet modules if available."""
	try:
		from mmdet.utils import register_all_modules as register_all_modules_mmdet

		# Keep consistent with tools/test.py
		register_all_modules_mmdet(init_default_scope=False)
	except Exception:
		# Some environments may not have mmdet importable at this moment.
		pass


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
	return getattr(model, 'module', model)


def _revert_sync_batchnorm(module: torch.nn.Module) -> torch.nn.Module:
	"""Best-effort: replace torch.nn.SyncBatchNorm with BatchNorm2d.

	This avoids requiring distributed process groups for single-GPU benchmark.
	"""
	module = _unwrap_model(module)

	def _convert(m: torch.nn.Module) -> torch.nn.Module:
		for name, child in list(m.named_children()):
			new_child = child
			if isinstance(child, torch.nn.SyncBatchNorm):
				bn = torch.nn.BatchNorm2d(
					num_features=child.num_features,
					eps=child.eps,
					momentum=child.momentum,
					affine=child.affine,
					track_running_stats=child.track_running_stats,
				)
				if child.affine:
					with torch.no_grad():
						bn.weight.copy_(child.weight)
						bn.bias.copy_(child.bias)
				if child.track_running_stats:
					bn.running_mean = child.running_mean
					bn.running_var = child.running_var
					bn.num_batches_tracked = child.num_batches_tracked
				new_child = bn
			else:
				new_child = _convert(child)

			if new_child is not child:
				setattr(m, name, new_child)
		return m

	return _convert(module)


def _parse_shape(shape: Sequence[int]) -> Tuple[int, int]:
	if len(shape) == 1:
		return int(shape[0]), int(shape[0])
	if len(shape) == 2:
		return int(shape[0]), int(shape[1])
	raise ValueError(f'Invalid --shape: {shape}. Use H W (or single value).')


def _forward_once(model: torch.nn.Module, batch_inputs: torch.Tensor) -> Any:
	model = _unwrap_model(model)

	# 1) Prefer internal forward without post-processing
	if hasattr(model, '_forward'):
		try:
			return model._forward(batch_inputs, None)
		except TypeError:
			return model._forward(batch_inputs)

	# 2) Try mmengine/mmdet unified forward with mode='tensor'
	try:
		return model.forward(batch_inputs, None, mode='tensor')
	except TypeError:
		pass

	try:
		return model.forward(batch_inputs, mode='tensor')
	except TypeError:
		pass

	try:
		return model(batch_inputs, None, mode='tensor')
	except TypeError:
		pass

	return model(batch_inputs)


def _measure_cuda(
	model: torch.nn.Module,
	batch_inputs: torch.Tensor,
	warmup: int,
	iters: int,
	log_interval: int,
) -> None:
	for _ in range(warmup):
		_forward_once(model, batch_inputs)
	torch.cuda.synchronize()

	lat_ms_total = 0.0
	start_event = torch.cuda.Event(enable_timing=True)
	end_event = torch.cuda.Event(enable_timing=True)

	for i in range(iters):
		start_event.record()
		_forward_once(model, batch_inputs)
		end_event.record()
		torch.cuda.synchronize()

		elapsed_ms = start_event.elapsed_time(end_event)
		lat_ms_total += elapsed_ms

		if log_interval > 0 and (i + 1) % log_interval == 0:
			avg_ms = lat_ms_total / (i + 1)
			batch_fps = 1000.0 / avg_ms
			img_fps = batch_fps * float(batch_inputs.shape[0])
			print(
				f'Iter [{i + 1}/{iters}]  avg_latency: {avg_ms:.3f} ms  '
				f'batch/s: {batch_fps:.2f}  img/s: {img_fps:.2f}')

	avg_ms = lat_ms_total / iters
	batch_fps = 1000.0 / avg_ms
	img_fps = batch_fps * float(batch_inputs.shape[0])
	print(
		f'Overall  avg_latency: {avg_ms:.3f} ms  '
		f'batch/s: {batch_fps:.2f}  img/s: {img_fps:.2f}  (batch={batch_inputs.shape[0]})')


def _measure_cpu(
	model: torch.nn.Module,
	batch_inputs: torch.Tensor,
	warmup: int,
	iters: int,
	log_interval: int,
) -> None:
	for _ in range(warmup):
		_forward_once(model, batch_inputs)

	t0 = time.perf_counter()
	for i in range(iters):
		_forward_once(model, batch_inputs)
		if log_interval > 0 and (i + 1) % log_interval == 0:
			elapsed = time.perf_counter() - t0
			avg_s = elapsed / (i + 1)
			batch_fps = 1.0 / avg_s
			img_fps = batch_fps * float(batch_inputs.shape[0])
			print(
				f'Iter [{i + 1}/{iters}]  avg_latency: {avg_s * 1000.0:.3f} ms  '
				f'batch/s: {batch_fps:.2f}  img/s: {img_fps:.2f}')

	elapsed = time.perf_counter() - t0
	avg_s = elapsed / iters
	batch_fps = 1.0 / avg_s
	img_fps = batch_fps * float(batch_inputs.shape[0])
	print(
		f'Overall  avg_latency: {avg_s * 1000.0:.3f} ms  '
		f'batch/s: {batch_fps:.2f}  img/s: {img_fps:.2f}  (batch={batch_inputs.shape[0]})')


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description='Benchmark forward-only FPS (exclude decode/NMS/post-processing)')
	parser.add_argument('config', help='config file path')
	parser.add_argument('--checkpoint', type=str, default=None, help='checkpoint file path')
	parser.add_argument('--device', type=str, default='cuda:0', help='device, e.g. cuda:0 or cpu')
	parser.add_argument('--batch-size', type=int, default=1, help='batch size')
	parser.add_argument('--shape', type=int, nargs='+', default=[1024, 1024], help='input H W')
	parser.add_argument(
		'--dtype',
		type=str,
		default='fp16',
		choices=['fp32', 'fp16', 'bf16'],
		help='input dtype (and autocast dtype on CUDA)')
	parser.add_argument('--warmup', type=int, default=50, help='warmup iterations')
	parser.add_argument('--iters', type=int, default=200, help='timed iterations')
	parser.add_argument('--log-interval', type=int, default=20, help='logging interval')
	parser.add_argument(
		'--size-divisor',
		type=int,
		default=32,
		help='Pad input size to be divisible by this. Use -1 to disable.')
	parser.add_argument(
		'--cfg-options',
		nargs='+',
		action=DictAction,
		help='override some settings in the used config')
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	_try_register_mmdet()

	cfg = Config.fromfile(args.config)
	if args.cfg_options is not None:
		cfg.merge_from_dict(args.cfg_options)

	# Import any custom modules required by the config (hooks/models/etc).
	# NOTE: Config.fromfile does NOT automatically import these.
	custom_imports = cfg.get('custom_imports', None)
	if custom_imports is not None:
		imports = custom_imports.get('imports', None)
		allow_failed = custom_imports.get('allow_failed_imports', False)
		if imports:
			import_modules_from_strings(imports=imports, allow_failed_imports=allow_failed)

	# Register mmrotate modules, then set the default scope from config.
	# This mirrors how the official tools work (Runner will set default_scope later),
	# but this script builds the model directly, so we must do it here.
	register_all_modules(init_default_scope=False)
	init_default_scope(cfg.get('default_scope', 'mmrotate'))

	model = MODELS.build(cfg.model)

	if args.checkpoint is not None:
		if not os.path.exists(args.checkpoint):
			raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
		print(f'Loading checkpoint: {args.checkpoint}')
		load_checkpoint(model, args.checkpoint, map_location='cpu')

	device = torch.device(args.device)

	model = _revert_sync_batchnorm(model)
	model.to(device)
	model.eval()

	h, w = _parse_shape(args.shape)
	if args.size_divisor and args.size_divisor > 0:
		h = int((h + args.size_divisor - 1) // args.size_divisor) * args.size_divisor
		w = int((w + args.size_divisor - 1) // args.size_divisor) * args.size_divisor

	if args.dtype == 'fp16':
		autocast_dtype = torch.float16
		input_dtype = torch.float16
	elif args.dtype == 'bf16':
		autocast_dtype = torch.bfloat16
		input_dtype = torch.bfloat16
	else:
		autocast_dtype = torch.float32
		input_dtype = torch.float32

	# Synthetic input; does not include any preprocessing
	batch_inputs = torch.randn(
		args.batch_size,
		3,
		h,
		w,
		device=device,
		dtype=input_dtype if device.type == 'cuda' else torch.float32,
	)

	use_autocast = device.type == 'cuda' and args.dtype in ('fp16', 'bf16')

	with torch.no_grad():
		if device.type == 'cuda':
			if use_autocast:
				with torch.autocast(device_type='cuda', dtype=autocast_dtype):
					_measure_cuda(model, batch_inputs, args.warmup, args.iters, args.log_interval)
			else:
				_measure_cuda(model, batch_inputs, args.warmup, args.iters, args.log_interval)
		else:
			_measure_cpu(model, batch_inputs, args.warmup, args.iters, args.log_interval)


if __name__ == '__main__':
	main()