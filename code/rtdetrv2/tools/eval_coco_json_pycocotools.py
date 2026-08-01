#!/usr/bin/env python

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate COCO-format predictions with pycocotools COCOeval (bbox).')
    parser.add_argument('--ann', type=str, required=True, help='COCO instances json (ground truth)')
    parser.add_argument('--pred', type=str, required=True, help='COCO results json (detections)')
    parser.add_argument('--iou-type', type=str, default='bbox', choices=['bbox', 'segm', 'keypoints'])
    args = parser.parse_args()

    ann_path = Path(args.ann)
    pred_path = Path(args.pred)

    if not ann_path.is_file():
        raise FileNotFoundError(f'--ann not found: {ann_path}')
    if not pred_path.is_file():
        raise FileNotFoundError(f'--pred not found: {pred_path}')

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_path))

    with pred_path.open('r', encoding='utf-8') as f:
        preds = json.load(f)

    coco_dt = coco_gt.loadRes(preds) if preds else COCO()

    coco_eval = COCOeval(coco_gt, coco_dt, iouType=args.iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # Print raw stats for scripting
    print('stats:', list(map(float, coco_eval.stats.tolist())))


if __name__ == '__main__':
    main()
