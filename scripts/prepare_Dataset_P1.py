#!/usr/bin/env python3
"""--------Phase 1: Dataset Preparation & preprocessing--------
Select a reproducible image subset from an unpacked dataset."""

import argparse
import csv
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/downloads/bdd100k"),
        help="Root directory of the unpacked Kaggle dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for the selected images and manifest.",
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()

    if not source.is_dir():
        parser.error(f"Source directory does not exist: {source}")
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if is_inside(output, source):
        parser.error("--output must not be inside --source")

    candidates = sorted(
        (
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(source).as_posix(),
    )
    if not candidates:
        parser.error(f"No supported image files found under: {source}")

    rng = random.Random(args.seed)
    selected = rng.sample(candidates, min(args.limit, len(candidates)))
    selected.sort(key=lambda path: path.relative_to(source).as_posix())

    images_dir = output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=("source", "destination"),
        )
        writer.writeheader()

        for source_path in selected:
            relative_path = source_path.relative_to(source)
            destination = images_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            writer.writerow({
                "source": relative_path.as_posix(),
                "destination": (Path("images") / relative_path).as_posix(),
            })

    print(f"Found {len(candidates)} images; selected {len(selected)}.")
    print(f"Images:   {images_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()