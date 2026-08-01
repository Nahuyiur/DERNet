"""Export RT-DETRv2 predictions to a COCO-style results JSON.

Outputs a JSON list of dicts, each like:
  {"image_id": int, "category_id": int, "bbox": [x, y, w, h], "score": float}

This is intended to feed downstream tools like TIDE.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

# Keep consistent with other tools scripts.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig, yaml_utils  # noqa: E402
from src.misc import dist_utils  # noqa: E402
from src.misc.pil_utils import configure_pil_max_image_pixels  # noqa: E402


def _build_label_to_category_map(categories: Optional[List[Dict]]) -> Optional[Dict[int, int]]:
    if not categories:
        return None

    cat_ids = [int(c["id"]) for c in categories if "id" in c]
    if not cat_ids:
        return None

    # If category ids are already contiguous 0..K-1, mapping is identity.
    if set(cat_ids) == set(range(len(cat_ids))):
        return {i: i for i in range(len(cat_ids))}

    # Otherwise map contiguous label index -> sorted category ids.
    cat_ids_sorted = sorted(cat_ids)
    return {i: cat_id for i, cat_id in enumerate(cat_ids_sorted)}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True, help="checkpoint path (e.g., best.pth)")
    parser.add_argument("-o", "--output", type=str, required=True, help="output COCO results json")
    parser.add_argument("--device", type=str, default=None, help='e.g. "cuda" or "cuda:0" or "cpu"')

    parser.add_argument(
        "--max-dets-per-image",
        type=int,
        default=None,
        help="optional cap; if set, keeps top-k by score per image",
    )
    parser.add_argument(
        "--pil-max-image-pixels",
        type=str,
        default=os.getenv("RTDETR_PIL_MAX_IMAGE_PIXELS", None),
        help='PIL.Image.MAX_IMAGE_PIXELS override; set "none" to disable.',
    )
    parser.add_argument("-u", "--update", nargs="+", help="update yaml config")

    args = parser.parse_args()

    configure_pil_max_image_pixels(args.pil_max_image_pixels)

    # Initialize minimal dist context (single process).
    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=None)

    update_dict = yaml_utils.parse_cli(args.update)
    cfg = YAMLConfig(args.config, **update_dict)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = cfg.model.to(device)
    postprocessor = cfg.postprocessor.to(device)
    model.eval()
    postprocessor.eval()

    # Load checkpoint.
    ckpt = torch.load(args.resume, map_location="cpu")
    if isinstance(ckpt, dict) and "ema" in ckpt and isinstance(ckpt["ema"], dict) and "module" in ckpt["ema"]:
        state_dict = ckpt["ema"]["module"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[export_coco_predictions] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")

    val_loader = cfg.val_dataloader

    # Try to infer category id mapping from dataset.
    categories = None
    try:
        categories = val_loader.dataset.categories  # type: ignore[attr-defined]
    except Exception:
        categories = None

    label_to_category = _build_label_to_category_map(categories)

    results: List[Dict] = []

    for samples, targets in val_loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        batch_results = postprocessor(outputs, orig_target_sizes)

        for target, pred in zip(targets, batch_results):
            image_id = int(target["image_id"].item())

            labels = pred["labels"].detach().to("cpu")
            boxes_xyxy = pred["boxes"].detach().to("cpu")
            scores = pred["scores"].detach().to("cpu")

            if args.max_dets_per_image is not None and scores.numel() > args.max_dets_per_image:
                topk = int(args.max_dets_per_image)
                keep = torch.topk(scores, k=topk).indices
                labels = labels[keep]
                boxes_xyxy = boxes_xyxy[keep]
                scores = scores[keep]

            # Convert xyxy -> xywh.
            xywh = torch.zeros_like(boxes_xyxy)
            xywh[:, 0] = boxes_xyxy[:, 0]
            xywh[:, 1] = boxes_xyxy[:, 1]
            xywh[:, 2] = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
            xywh[:, 3] = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]

            for lab, box, sco in zip(labels.tolist(), xywh.tolist(), scores.tolist()):
                lab_int = int(lab)
                cat_id = label_to_category[lab_int] if label_to_category is not None else lab_int

                results.append(
                    {
                        "image_id": image_id,
                        "category_id": int(cat_id),
                        "bbox": [float(x) for x in box],
                        "score": float(sco),
                    }
                )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results), encoding="utf-8")
    print(f"[export_coco_predictions] wrote {len(results)} detections to {out_path}")

    dist_utils.cleanup()


if __name__ == "__main__":
    main()
