"""Convert original VisDrone2019-DET splits to a YOLO detection dataset."""

import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image

SPLITS = {"train": "train", "val": "val", "test-dev": "test"}


def convert_split(source, destination, split):
    image_dir = destination / "images" / split
    label_dir = destination / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    images = sorted((source / "images").glob("*.jpg"))
    if not images:
        raise ValueError(f"No JPG images found in {source / 'images'}")

    for image_path in images:
        annotation = source / "annotations" / f"{image_path.stem}.txt"
        with Image.open(image_path) as image:
            width, height = image.size
        labels = []
        with annotation.open(encoding="utf-8-sig", newline="") as rows:
            for row in csv.reader(rows):
                if not row:
                    continue
                x, y, box_w, box_h, score, category = map(int, row[:6])
                if score == 0 or not 1 <= category <= 10:
                    continue
                left, top = max(x, 0), max(y, 0)
                right, bottom = min(x + box_w, width), min(y + box_h, height)
                if right <= left or bottom <= top:
                    continue
                box = (
                    (left + right) / (2 * width),
                    (top + bottom) / (2 * height),
                    (right - left) / width,
                    (bottom - top) / height,
                )
                labels.append(f"{category - 1} " + " ".join(f"{value:.8f}" for value in box))

        shutil.copy2(image_path, image_dir / image_path.name)
        (label_dir / f"{image_path.stem}.txt").write_text(
            "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
        )
    print(f"{split}: {len(images)} images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Parent directory of extracted VisDrone split folders")
    parser.add_argument("destination", type=Path, help="Output directory for YOLO images and labels")
    args = parser.parse_args()
    for source_split, output_split in SPLITS.items():
        source_dir = args.source / f"VisDrone2019-DET-{source_split}"
        if source_split == "test-dev" and not source_dir.is_dir():
            continue
        convert_split(source_dir, args.destination, output_split)


if __name__ == "__main__":
    main()
