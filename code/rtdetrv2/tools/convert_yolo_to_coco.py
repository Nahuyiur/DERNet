"""Convert a YOLO-format detection dataset (txt labels) to COCO instances JSON.

Supported label format per line:
  <class_id> <x_center> <y_center> <width> <height>
where coordinates are normalized to [0, 1] relative to image width/height.

This script is intentionally small and dependency-light to match this repo.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_yolo_data_yaml(path: Path) -> Tuple[Dict[str, str], List[str]]:
    """Best-effort parse of Ultralytics-style data yaml without requiring pyyaml."""
    txt = _read_text(path)
    lines = [ln.rstrip("\n") for ln in txt.splitlines()]

    split_to_rel: Dict[str, str] = {}
    names: Dict[int, str] = {}
    names_list: List[str] = []

    # very small YAML-ish parser
    in_names_block = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("names:"):
            in_names_block = True
            # inline list: names: ['a','b']
            if "[" in line and "]" in line:
                inside = line.split("[", 1)[1].rsplit("]", 1)[0]
                items = [it.strip().strip("'\"") for it in inside.split(",") if it.strip()]
                names_list = items
                in_names_block = False
            continue

        if in_names_block:
            # mapping style: 0: plane
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k.isdigit():
                    names[int(k)] = v
                continue
            # end block when hitting another top-level key
            if line and not raw.startswith(" ") and not raw.startswith("\t"):
                in_names_block = False

        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k in {"train", "val", "test"}:
                split_to_rel[k] = v.split("#", 1)[0].strip()

    if not names_list and names:
        max_k = max(names.keys())
        names_list = [names.get(i, f"cls{i}") for i in range(max_k + 1)]

    return split_to_rel, names_list


def _iter_images(images_dir: Path) -> Iterable[Path]:
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p


def _image_size(image_path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as im:
        w, h = im.size
    return int(w), int(h)


def _parse_label_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    line = line.strip()
    if not line:
        return None
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        xc = float(parts[1])
        yc = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
    except Exception:
        return None
    return cls_id, xc, yc, w, h


def _ensure_names(nc: int, names: Optional[Sequence[str]]) -> List[str]:
    if names and len(names) >= nc:
        return list(names[:nc])
    out = [f"cls{i}" for i in range(nc)]
    if names:
        for i, n in enumerate(names[:nc]):
            out[i] = n
    return out


def convert_split(
    images_dir: Path,
    labels_dir: Path,
    output_json: Path,
    names: Sequence[str],
    require_label: bool = False,
) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)

    categories = [{"id": i, "name": n} for i, n in enumerate(names)]

    images = []
    annotations = []
    ann_id = 1

    for img_id, img_path in enumerate(_iter_images(images_dir)):
        label_path = labels_dir / (img_path.stem + ".txt")
        if require_label and not label_path.exists():
            continue

        width, height = _image_size(img_path)
        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        if not label_path.exists():
            continue

        for raw in _read_text(label_path).splitlines():
            parsed = _parse_label_line(raw)
            if parsed is None:
                continue
            cls_id, xc, yc, bw, bh = parsed
            if cls_id < 0 or cls_id >= len(names):
                continue

            # YOLO normalized center/size -> COCO xywh in pixels
            x = (xc - bw / 2.0) * width
            y = (yc - bh / 2.0) * height
            w = bw * width
            h = bh * height

            # clamp
            x = max(0.0, min(float(x), float(width)))
            y = max(0.0, min(float(y), float(height)))
            w = max(0.0, min(float(w), float(width) - x))
            h = max(0.0, min(float(h), float(height) - y))
            if w <= 0.0 or h <= 0.0:
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [x, y, w, h],
                    "area": float(w * h),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            ann_id += 1

    coco = {"images": images, "annotations": annotations, "categories": categories}
    output_json.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert YOLO txt labels to COCO instances JSON")
    p.add_argument("--images-dir", type=Path, help="Directory of images for a split")
    p.add_argument("--labels-dir", type=Path, help="Directory of YOLO txt labels for a split")
    p.add_argument("--output", type=Path, required=True, help="Output COCO json path")
    p.add_argument(
        "--names",
        type=str,
        default=None,
        help="Comma-separated class names (e.g. 'car,truck,bus'). If omitted, tries --data-yaml or defaults to cls0..",
    )
    p.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Ultralytics-style data yaml containing names/train/val/test (optional).",
    )
    p.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "val", "test"],
        help="If --data-yaml is provided, convert this split using paths in yaml.",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Dataset root used to resolve relative paths in --data-yaml.",
    )
    args = p.parse_args()

    names: List[str] = []

    if args.data_yaml is not None:
        split_to_rel, yaml_names = _load_yolo_data_yaml(args.data_yaml)
        if yaml_names:
            names = yaml_names

        if args.split is None:
            raise SystemExit("--data-yaml requires --split")
        if args.root is None:
            args.root = args.data_yaml.parent

        rel = split_to_rel.get(args.split)
        if not rel:
            raise SystemExit(f"split '{args.split}' not found in {args.data_yaml}")

        # resolve image dir and infer labels dir by replacing 'images' -> 'labels'
        images_dir = (args.root / rel).resolve()
        if not images_dir.exists():
            raise SystemExit(f"images_dir not found: {images_dir}")

        if "images" in images_dir.parts:
            parts = list(images_dir.parts)
            idx = parts.index("images")
            parts[idx] = "labels"
            labels_dir = Path(*parts)
        else:
            labels_dir = (images_dir.parent.parent / "labels" / images_dir.name).resolve()

        args.images_dir = images_dir
        args.labels_dir = labels_dir

    if args.names is not None:
        names = [x.strip() for x in args.names.split(",") if x.strip()]

    if args.images_dir is None or args.labels_dir is None:
        raise SystemExit("Need --images-dir and --labels-dir, or --data-yaml + --split (+ --root)")

    # Infer nc if names not provided: scan label files quickly for max class id
    if not names:
        max_id = -1
        for txt in sorted(args.labels_dir.glob("*.txt"))[:2000]:
            for line in _read_text(txt).splitlines():
                parsed = _parse_label_line(line)
                if parsed is None:
                    continue
                cls_id = parsed[0]
                max_id = max(max_id, cls_id)
        nc = max_id + 1 if max_id >= 0 else 1
        names = _ensure_names(nc, None)

    convert_split(args.images_dir, args.labels_dir, args.output, names)


if __name__ == "__main__":
    main()
