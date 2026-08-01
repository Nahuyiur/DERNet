"""Run TIDE error analysis for COCO-style detection results.

This script uses the vendored TIDE implementation under rtdetrv2_pytorch/tide-master.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple


def _add_local_tide_to_path() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    tide_root = repo_root / "tide-master"
    sys.path.insert(0, str(tide_root))


def _bbox_area(bbox) -> Optional[float]:
    if bbox is None:
        return None
    try:
        return float(bbox[2]) * float(bbox[3])
    except Exception:
        return None


def _filter_tide_data_by_area(data, area_range: Tuple[float, float], *, is_gt: bool):
    """Filter a tidecv.data.Data object by bbox area.

    Notes:
    - Keeps annotations with bbox=None (rare; usually ignore regions) unchanged.
    - This is a practical small-object analysis helper; it is not an exact replica
      of COCOeval's area-range handling.
    """

    area_min, area_max = area_range
    from tidecv.data import Data  # noqa: E402

    out = Data(f"{data.name}_area_{int(area_min)}_{'inf' if area_max == float('inf') else int(area_max)}", max_dets=getattr(data, 'max_dets', 100))

    # Copy metadata
    for cls_id, cls_name in getattr(data, "classes", {}).items():
        out.add_class(cls_id, cls_name)
    for img_id, img_info in getattr(data, "images", {}).items():
        out.add_image(img_id, img_info.get("name"))

    # Copy filtered annotations
    for ann in getattr(data, "annotations", []):
        a = _bbox_area(ann.get("bbox"))
        if a is not None and not (area_min < a <= area_max):
            continue

        if ann.get("ignore", False):
            out.add_ignore_region(ann["image"], ann.get("class"), ann.get("bbox"), ann.get("mask"))
        else:
            if is_gt:
                out.add_ground_truth(ann["image"], ann.get("class"), ann.get("bbox"), ann.get("mask"))
            else:
                score = ann.get("score", 0.0)
                if score is None:
                    score = 0.0
                out.add_detection(ann["image"], ann.get("class"), float(score), ann.get("bbox"), ann.get("mask"))

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gt",
        type=str,
        required=True,
        help="COCO instances json for ground-truth (detection-only COCO without 'segmentation' is OK for BOX mode)",
    )
    parser.add_argument("--pred", type=str, required=True, help="COCO results json for predictions")
    parser.add_argument("--outdir", type=str, required=True, help="output dir for TIDE plots")
    parser.add_argument(
        "--pos-thresh",
        type=float,
        default=0.5,
        help="positive IoU threshold for matching (default: 0.5)",
    )
    parser.add_argument(
        "--bg-thresh",
        type=float,
        default=0.1,
        help="background IoU threshold for background errors (default: 0.1)",
    )
    parser.add_argument(
        "--by-area",
        action="store_true",
        help="also run Small/Medium/Large analysis by bbox area (COCO-style: 32^2 and 96^2)",
    )
    parser.add_argument(
        "--area-side-thresh",
        type=int,
        nargs=2,
        default=[32, 96],
        metavar=("SMALL", "MEDIUM"),
        help="side-length thresholds (pixels) used for area bins; areas are SMALL^2 and MEDIUM^2 (default: 32 96)",
    )
    args = parser.parse_args()

    _add_local_tide_to_path()

    from tidecv import TIDE, datasets  # noqa: E402

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gt = datasets.COCO(path=args.gt)
    preds = datasets.COCOResult(args.pred)

    tide = TIDE(pos_threshold=args.pos_thresh, background_threshold=args.bg_thresh, mode=TIDE.BOX)

    # Default run
    tide.evaluate(gt, preds, mode=TIDE.BOX)

    # Optional size-binned runs
    if args.by_area:
        small_side, medium_side = args.area_side_thresh
        small_max = float(small_side * small_side)
        medium_max = float(medium_side * medium_side)
        bins = [
            ("Small", (0.0, small_max)),
            ("Medium", (small_max, medium_max)),
            ("Large", (medium_max, float("inf"))),
        ]

        for name, area_range in bins:
            gt_bin = _filter_tide_data_by_area(gt, area_range, is_gt=True)
            pred_bin = _filter_tide_data_by_area(preds, area_range, is_gt=False)
            tide.evaluate(gt_bin, pred_bin, mode=TIDE.BOX, name=f"{preds.name}_{name}")

    tide.summarize()
    tide.plot(str(outdir))

    print(f"[run_tide] outputs saved under: {outdir}")


if __name__ == "__main__":
    main()
