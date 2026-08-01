"""
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/engine.py

Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import sys
import math
import os
import json
from typing import Iterable
from contextlib import nullcontext

import torch
import torch.amp 
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    
    print_freq = kwargs.get('print_freq', 10)
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler :Warmup = kwargs.get('lr_warmup_scheduler', None)
    accum_steps: int = int(kwargs.get('accum_steps', 1) or 1)
    if accum_steps < 1:
        raise ValueError(f'accum_steps must be >= 1, got {accum_steps}')

    optimizer.zero_grad(set_to_none=True)

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step)

        is_accumulating = accum_steps > 1 and ((i + 1) % accum_steps != 0)
        ddp_no_sync = getattr(model, 'no_sync', None)
        sync_ctx = ddp_no_sync() if (ddp_no_sync is not None and is_accumulating) else nullcontext()

        if scaler is not None:
            with sync_ctx:
                with torch.autocast(device_type=str(device), cache_enabled=False):
                    outputs = model(samples, targets=targets)

                with torch.autocast(device_type=str(device), enabled=False):
                    loss_dict = criterion(outputs, targets, **metas)

                loss = sum(loss_dict.values())
                loss_to_backprop = loss / accum_steps
                scaler.scale(loss_to_backprop).backward()

            if not is_accumulating:
                if max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                # ema
                if ema is not None:
                    ema.update(model)

                if lr_warmup_scheduler is not None:
                    lr_warmup_scheduler.step()

        else:
            with sync_ctx:
                outputs = model(samples, targets=targets)
                loss_dict = criterion(outputs, targets, **metas)

                loss: torch.Tensor = sum(loss_dict.values())
                loss_to_backprop = loss / accum_steps
                loss_to_backprop.backward()

            if not is_accumulating:
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                # ema
                if ema is not None:
                    ema.update(model)

                if lr_warmup_scheduler is not None:
                    lr_warmup_scheduler.step()
        
        # NOTE: ema/lr_warmup handled on optimizer step when using accumulation.

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process():
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)
                
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()
    iou_types = coco_evaluator.iou_types

    dump_pred_path = os.getenv('RTDETR_DUMP_COCO_PRED', '').strip()
    dump_enabled = bool(dump_pred_path)
    coco_pred_results = []

    metric_logger = MetricLogger(delimiter="  ")
    header = 'Test:'
    
    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)

        # TODO (lyuwenyu), fix dataset converted using `convert_to_coco_api`?
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        
        results = postprocessor(outputs, orig_target_sizes)

        # if 'segm' in postprocessor.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if dump_enabled and dist_utils.is_main_process():
            for image_id, output in res.items():
                if not output:
                    continue
                boxes = output['boxes']
                scores = output['scores']
                labels = output['labels']

                if boxes.numel() == 0:
                    continue

                boxes = boxes.detach().to('cpu')
                scores = scores.detach().to('cpu')
                labels = labels.detach().to('cpu')

                # xyxy -> xywh
                xywh = boxes.clone()
                xywh[:, 2] = xywh[:, 2] - xywh[:, 0]
                xywh[:, 3] = xywh[:, 3] - xywh[:, 1]

                xywh_list = xywh.tolist()
                scores_list = scores.tolist()
                labels_list = labels.tolist()

                coco_pred_results.extend([
                    {
                        'image_id': int(image_id),
                        'category_id': int(labels_list[k]),
                        'bbox': xywh_list[k],
                        'score': float(scores_list[k]),
                    }
                    for k in range(len(scores_list))
                ])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    if dump_enabled and dist_utils.is_main_process():
        os.makedirs(os.path.dirname(dump_pred_path) or '.', exist_ok=True)
        with open(dump_pred_path, 'w', encoding='utf-8') as f:
            json.dump(coco_pred_results, f)
        print(f'[Dumped COCO predictions] {dump_pred_path} (n={len(coco_pred_results)})')

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
            
    return stats, coco_evaluator



