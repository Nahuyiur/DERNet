#!/usr/bin/env python3
"""Convert VisDrone2019 DET txt annotations to COCO instances JSON.

VisDrone DET ground-truth format (per line, comma-separated):
  x, y, w, h, score, category, truncation, occlusion

Notes:
- We drop entries with score == 0 ("ignored" in official scripts).
- We drop entries with category == 0 (ignored regions).
- We clamp boxes to image bounds.
- We map VisDrone category 1..10 -> COCO category_id 0..9 so that the training
  pipeline (which uses labels == category_id when remap_mscoco_category=False)
  remains consistent.

Typical usage:
  python tools/convert_visdrone_to_coco.py \
    --visdrone-root /path/to/dataset/visdrone \
    --split train \
    --output /path/to/dataset/visdrone/annotations_coco/instances_train.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import struct


VISDRONE_CATEGORIES = [
    (0, "pedestrian"),
    (1, "people"),
    (2, "bicycle"),
    (3, "car"),
    (4, "van"),
    (5, "truck"),
    (6, "tricycle"),
    (7, "awning-tricycle"),
    (8, "bus"),
    (9, "motor"),
]


def _get_image_size(path: Path) -> Tuple[int, int]:
    """Return (width, height) for common image formats without external deps."""
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return _get_jpeg_size(path)
    if suffix == ".png":
        return _get_png_size(path)
    if suffix == ".bmp":
        return _get_bmp_size(path)
    raise ValueError(f"Unsupported image extension: {path.suffix}")


def _get_png_size(path: Path) -> Tuple[int, int]:
    # PNG signature (8) + IHDR length(4) + 'IHDR'(4) + width(4) + height(4)
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG file: {path}")
        _ = f.read(4)
        chunk = f.read(4)
        if chunk != b"IHDR":
            raise ValueError(f"PNG missing IHDR: {path}")
        width, height = struct.unpack(">II", f.read(8))
        return int(width), int(height)


def _get_bmp_size(path: Path) -> Tuple[int, int]:
    # BMP header: offset 18: width(4 LE), height(4 LE)
    with path.open("rb") as f:
        header = f.read(26)
        if len(header) < 26 or header[:2] != b"BM":
            raise ValueError(f"Not a BMP file: {path}")
        width = struct.unpack("<I", header[18:22])[0]
        height = struct.unpack("<I", header[22:26])[0]
        return int(width), int(height)


def _get_jpeg_size(path: Path) -> Tuple[int, int]:
    # Parse JPEG markers until Start Of Frame (SOF0/SOF2...) to read size.
    with path.open("rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError(f"Not a JPEG file: {path}")

        while True:
            marker_start = f.read(1)
            if not marker_start:
                break
            if marker_start != b"\xff":
                continue

            marker = f.read(1)
            if not marker:
                break

            # Skip padding FFs
            while marker == b"\xff":
                marker = f.read(1)
                if not marker:
                    break

            if not marker:
                break

            m = marker[0]
            # Standalone markers
            if m in {0xD9, 0xDA}:  # EOI, SOS
                break
            if 0xD0 <= m <= 0xD7:  # RSTn
                continue

            seg_len_bytes = f.read(2)
            if len(seg_len_bytes) != 2:
                break
            seg_len = struct.unpack(">H", seg_len_bytes)[0]
            if seg_len < 2:
                break

            # SOF markers that contain width/height
            if m in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                data = f.read(seg_len - 2)
                if len(data) < 5:
                    break
                height = struct.unpack(">H", data[1:3])[0]
                width = struct.unpack(">H", data[3:5])[0]
                return int(width), int(height)

            # Skip segment data
            f.seek(seg_len - 2, os.SEEK_CUR)

    raise ValueError(f"Unable to parse image size: {path}")


@dataclass(frozen=True)
class VisDroneBox:
    x: float
    y: float
    w: float
    h: float
    score: int
    category: int
    truncation: int
    occlusion: int


def _iter_annotation_files(ann_dir: Path) -> List[Path]:
    files = sorted([p for p in ann_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])
    return files


def _parse_visdrone_line(line: str) -> Optional[VisDroneBox]:
    line = line.strip()
    if not line:
        return None

    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8:
        return None

    try:
        x = float(parts[0])
        y = float(parts[1])
        w = float(parts[2])
        h = float(parts[3])
        score = int(float(parts[4]))
        category = int(float(parts[5]))
        truncation = int(float(parts[6]))
        occlusion = int(float(parts[7]))
    except ValueError:
        return None

    return VisDroneBox(x=x, y=y, w=w, h=h, score=score, category=category, truncation=truncation, occlusion=occlusion)


def _find_image_for_annotation(images_dir: Path, ann_path: Path) -> Optional[Path]:
    stem = ann_path.stem
    candidates = [
        images_dir / f"{stem}.jpg",
        images_dir / f"{stem}.jpeg",
        images_dir / f"{stem}.png",
        images_dir / f"{stem}.bmp",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _clamp_box_xywh(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Optional[Tuple[float, float, float, float]]:
    if w <= 0 or h <= 0:
        return None

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)

    new_w = x2 - x1
    new_h = y2 - y1
    if new_w <= 0 or new_h <= 0:
        return None

    return x1, y1, new_w, new_h


def convert_split(
    visdrone_root: Path,
    split: str,
    output_path: Path,
    limit: Optional[int] = None,
    strict: bool = False,
) -> Dict:
    images_dir = visdrone_root / "images" / split
    ann_dir = visdrone_root / "annotations" / split

    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Missing annotations dir: {ann_dir}")

    ann_files = _iter_annotation_files(ann_dir)
    if limit is not None:
        ann_files = ann_files[: int(limit)]

    images: List[Dict] = []
    annotations: List[Dict] = []

    # COCO ids
    image_id = 1
    ann_id = 1

    missing_images: List[str] = []

    for ann_path in ann_files:
        img_path = _find_image_for_annotation(images_dir, ann_path)
        if img_path is None:
            msg = f"No image found for annotation: {ann_path.name}"
            if strict:
                raise FileNotFoundError(msg)
            missing_images.append(msg)
            continue

        img_w, img_h = _get_image_size(img_path)

        images.append(
            {
                "id": image_id,
                "file_name": img_path.name,
                "width": int(img_w),
                "height": int(img_h),
            }
        )

        try:
            raw_lines = ann_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError as e:
            if strict:
                raise
            missing_images.append(f"Failed to read {ann_path.name}: {e}")
            image_id += 1
            continue

        for line in raw_lines:
            box = _parse_visdrone_line(line)
            if box is None:
                continue

            # Follow common VisDrone conversion practice:
            # - score == 0: ignore
            # - category == 0: ignored regions
            if box.score == 0:
                continue
            if box.category <= 0:
                continue

            # VisDrone categories are 1..10; map to 0..9.
            coco_cat = box.category - 1
            if coco_cat < 0 or coco_cat >= len(VISDRONE_CATEGORIES):
                continue

            clamped = _clamp_box_xywh(box.x, box.y, box.w, box.h, img_w, img_h)
            if clamped is None:
                continue

            x, y, w, h = clamped
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(coco_cat),
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        image_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cid, "name": name} for cid, name in VISDRONE_CATEGORIES],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")

    if missing_images:
        warn_path = output_path.with_suffix(output_path.suffix + ".warnings.txt")
        warn_path.write_text("\n".join(missing_images) + "\n", encoding="utf-8")

    return {
        "split": split,
        "images": len(images),
        "annotations": len(annotations),
        "output": str(output_path),
        "warnings": len(missing_images),
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert VisDrone2019 annotations to COCO instances JSON")
    p.add_argument("--visdrone-root", type=Path, required=True, help="Path to VisDrone dataset root")
    p.add_argument("--split", type=str, required=True, choices=["train", "val", "test"], help="Dataset split")
    p.add_argument("--output", type=Path, required=True, help="Output COCO json path")
    p.add_argument("--limit", type=int, default=None, help="Only convert first N annotation files (debug)")
    p.add_argument("--strict", action="store_true", help="Fail fast if image/annotation issues are found")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    stats = convert_split(
        visdrone_root=args.visdrone_root,
        split=args.split,
        output_path=args.output,
        limit=args.limit,
        strict=bool(args.strict),
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
