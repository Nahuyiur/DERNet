#!/usr/bin/env python

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def _load_categories(ann_path: Path) -> Dict[int, str]:
    with ann_path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    categories = data.get('categories', [])
    id_to_name: Dict[int, str] = {}
    for cat in categories:
        if 'id' not in cat:
            continue
        cat_id = int(cat['id'])
        cat_name = str(cat.get('name', cat_id))
        id_to_name[cat_id] = cat_name

    return id_to_name


def _pick_index(values: np.ndarray, target: float) -> int:
    idx = np.where(np.isclose(values.astype(np.float64), float(target), rtol=0.0, atol=1e-12))[0]
    if idx.size == 0:
        raise ValueError(f'Cannot find {target} in values (min={values.min()}, max={values.max()}, n={values.size}).')
    return int(idx[0])


def compute_per_class_ap50(eval_dict: dict) -> Tuple[List[int], List[float]]:
    if 'precision' not in eval_dict or 'params' not in eval_dict:
        raise KeyError('eval_dict must contain keys: precision, params')

    params = eval_dict['params']
    precision = np.asarray(eval_dict['precision'])  # [T, R, K, A, M]

    iou_thrs = np.asarray(params.iouThrs)
    t = _pick_index(iou_thrs, 0.50)

    area_labels = list(getattr(params, 'areaRngLbl', []))
    a = area_labels.index('all') if 'all' in area_labels else 0

    max_dets = list(getattr(params, 'maxDets', []))
    m = max_dets.index(100) if 100 in max_dets else (len(max_dets) - 1 if max_dets else -1)

    if m < 0:
        raise ValueError('Invalid maxDets in COCO params; cannot select maxDet setting.')

    cat_ids = list(getattr(params, 'catIds', list(range(precision.shape[2]))))
    if len(cat_ids) != precision.shape[2]:
        # Fallback: assume 0..K-1
        cat_ids = list(range(precision.shape[2]))

    ap50_by_class: List[float] = []
    for k in range(precision.shape[2]):
        p = precision[t, :, k, a, m]
        p = p[p > -1]
        ap50 = float(np.mean(p)) if p.size else float('nan')
        ap50_by_class.append(ap50)

    return [int(x) for x in cat_ids], ap50_by_class


def main() -> None:
    parser = argparse.ArgumentParser(description='Report per-class AP50 from saved COCO eval dict (eval.pth).')
    parser.add_argument('--eval-pth', type=str, required=True, help='Path to eval.pth saved by rtdetrv2_pytorch (coco_eval["bbox"].eval)')
    parser.add_argument('--ann', type=str, required=True, help='COCO annotation json used for evaluation (for class names)')
    parser.add_argument('--out', type=str, default=None, help='Optional output json path to save results')
    args = parser.parse_args()

    eval_pth = Path(args.eval_pth)
    ann_path = Path(args.ann)

    if not eval_pth.is_file():
        raise FileNotFoundError(f'--eval-pth not found: {eval_pth}')
    if not ann_path.is_file():
        raise FileNotFoundError(f'--ann not found: {ann_path}')

    eval_dict = torch.load(eval_pth, map_location='cpu')
    id_to_name = _load_categories(ann_path)

    cat_ids, ap50 = compute_per_class_ap50(eval_dict)

    rows = []
    for cid, v in zip(cat_ids, ap50):
        rows.append({
            'category_id': int(cid),
            'category_name': id_to_name.get(int(cid), str(cid)),
            'ap50': None if (v != v) else float(v),  # NaN-safe
        })

    valid = [r['ap50'] for r in rows if r['ap50'] is not None]
    mean_ap50 = float(np.mean(valid)) if valid else float('nan')

    # Console table
    print('Per-class AP50 (IoU=0.50):')
    print(f"{'id':>3}  {'class':<20}  {'AP50':>8}")
    for r in sorted(rows, key=lambda x: x['category_id']):
        ap = r['ap50']
        ap_str = 'nan' if ap is None else f'{ap:.4f}'
        print(f"{r['category_id']:>3}  {r['category_name']:<20}  {ap_str:>8}")
    print('-' * 36)
    print('Mean AP50:', 'nan' if mean_ap50 != mean_ap50 else f'{mean_ap50:.4f}')

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'eval_pth': str(eval_pth),
            'ann': str(ann_path),
            'metric': 'bbox',
            'iou': 0.50,
            'mean_ap50': None if mean_ap50 != mean_ap50 else float(mean_ap50),
            'per_class': rows,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[Saved] {out_path}')


if __name__ == '__main__':
    main()
