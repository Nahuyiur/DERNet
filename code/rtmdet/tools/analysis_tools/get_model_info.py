# Copyright (c) OpenMMLab. All rights reserved.
"""Get detailed model information including parameters, FLOPs, file size, layers, etc."""
import argparse
import os
import sys

import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.runner import load_checkpoint

from mmrotate.registry import MODELS
from mmrotate.utils import register_all_modules

try:
    from mmcv.cnn import get_model_complexity_info
except ImportError:
    raise ImportError('Please upgrade mmcv to >0.6.2')


def count_parameters(model):
    """Count the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_layers(model):
    """Count the number of layers in the model."""
    return len(list(model.modules()))


def get_file_size_mb(file_path):
    """Get file size in MB."""
    if os.path.exists(file_path):
        size_bytes = os.path.getsize(file_path)
        return size_bytes / (1024 * 1024)
    return None


def parse_flops_str(flops_str):
    """Parse FLOPs string to get numeric value in GFLOPs."""
    flops_str = flops_str.strip().upper()
    if 'GFLOP' in flops_str:
        # Extract number before GFLOP
        num_str = flops_str.split('GFLOP')[0].strip()
        try:
            return float(num_str)
        except ValueError:
            return None
    elif 'MFLOP' in flops_str:
        num_str = flops_str.split('MFLOP')[0].strip()
        try:
            return float(num_str) / 1000.0  # Convert to GFLOPs
        except ValueError:
            return None
    return None


def format_number(num):
    """Format number to human-readable string."""
    if num >= 1e9:
        return f"{num / 1e9:.2f} B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f} M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f} K"
    else:
        return str(num)


def parse_args():
    parser = argparse.ArgumentParser(description='Get detailed model information')
    parser.add_argument('config', help='config file path')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='checkpoint file path (optional, for file size calculation)')
    parser.add_argument(
        '--shape',
        type=int,
        nargs='+',
        default=[1024, 1024],
        help='input image size')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    parser.add_argument(
        '--size-divisor',
        type=int,
        default=32,
        help='Pad the input image, the minimum size that is divisible '
        'by size_divisor, -1 means do not pad the image.')
    parser.add_argument(
        '--format',
        type=str,
        default='text',
        choices=['text', 'json'],
        help='output format: text or json')
    parser.add_argument(
        '--mode',
        type=str,
        default='eval',
        choices=['train', 'eval'],
        help='Model mode: train (keep reparam layers) or eval (merge reparam layers). '
             'Use train mode to check training-time params/FLOPs, eval mode for inference-time.')
    args = parser.parse_args()
    return args


def main():
    register_all_modules()
    args = parse_args()

    if len(args.shape) == 1:
        h = w = args.shape[0]
    elif len(args.shape) == 2:
        h, w = args.shape
    else:
        raise ValueError('invalid input shape')
    ori_shape = (3, h, w)
    divisor = args.size_divisor
    if divisor > 0:
        h = int(np.ceil(h / divisor)) * divisor
        w = int(np.ceil(w / divisor)) * divisor

    input_shape = (3, h, w)

    # Load config
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Build model
    model = MODELS.build(cfg.model)
    if torch.cuda.is_available():
        model.cuda()
    
    # Load checkpoint weights if provided
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f'Loading checkpoint: {args.checkpoint}')
        load_checkpoint(model, args.checkpoint, map_location='cpu')
        print('Checkpoint loaded successfully.')
    
    # Set model mode: train mode keeps reparam layers, eval mode merges them
    if args.mode == 'train':
        model.train()
        print('Model mode: TRAIN (reparam layers active, higher params/FLOPs)')
    else:
        model.eval()
        print('Model mode: EVAL (reparam layers merged, lower params/FLOPs)')

    # Get FLOPs and parameters
    flops_str, params_str = get_model_complexity_info(model, input_shape)
    flops_gflops = parse_flops_str(flops_str)
    
    # Parse parameters string to get numeric value
    params_num = None
    params_str_upper = params_str.upper().strip()
    if 'M' in params_str_upper:
        try:
            # Extract number before M
            num_part = params_str_upper.split('M')[0].strip()
            params_num = float(num_part) * 1e6
        except (ValueError, IndexError):
            pass
    elif 'K' in params_str_upper:
        try:
            num_part = params_str_upper.split('K')[0].strip()
            params_num = float(num_part) * 1e3
        except (ValueError, IndexError):
            pass
    elif 'B' in params_str_upper:
        try:
            num_part = params_str_upper.split('B')[0].strip()
            params_num = float(num_part) * 1e9
        except (ValueError, IndexError):
            pass
    
    # If parsing failed, count directly
    if params_num is None:
        params_num = count_parameters(model)
        # Update params_str if we counted directly
        if params_num >= 1e6:
            params_str = f"{params_num / 1e6:.2f}M"
        elif params_num >= 1e3:
            params_str = f"{params_num / 1e3:.2f}K"
        else:
            params_str = str(int(params_num))
    
    # Count layers
    layers = count_layers(model)
    
    # Get file size if checkpoint is provided
    model_file_size_mb = None
    if args.checkpoint and os.path.exists(args.checkpoint):
        model_file_size_mb = get_file_size_mb(args.checkpoint)
    
    # Gradients count (same as parameters for trainable params)
    gradients = params_num

    # Output results
    if args.format == 'json':
        import json
        result = {
            "parameters": int(params_num),
            "parameters_str": params_str,
            "flops_str": flops_str,
            "gradients": int(gradients),
            "layers": layers,
            "input_shape": list(input_shape)
        }
        if flops_gflops is not None:
            result["flops_gflops"] = round(flops_gflops, 2)
        if model_file_size_mb is not None:
            result["model_file_size_mb"] = round(model_file_size_mb, 2)
        print(json.dumps(result, indent=2))
    else:
        # Text format
        split_line = '=' * 50
        print(f'\n{split_line}')
        print('Model Information:')
        print(f'{split_line}')
        print(f'Model mode: {args.mode.upper()}')
        print(f'Input shape: {input_shape}')
        print(f'Parameters: {params_str} ({int(params_num):,})')
        print(f'FLOPs: {flops_str}')
        if flops_gflops is not None:
            print(f'FLOPs (GFLOPs): {flops_gflops:.2f}')
        print(f'Gradients: {int(gradients):,}')
        print(f'Layers: {layers}')
        if model_file_size_mb is not None:
            print(f'Model file size: {model_file_size_mb:.2f} MB')
        if args.mode == 'train':
            print('Note: Train mode shows params/FLOPs with reparam layers (training-time).')
        else:
            print('Note: Eval mode shows params/FLOPs with merged layers (inference-time).')
        print(f'{split_line}\n')


if __name__ == '__main__':
    main()

