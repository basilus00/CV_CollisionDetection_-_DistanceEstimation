#!/usr/bin/env python3
"""Phase 3 depth model 
Pair KITTI selection RGB/depth files and split by source drive."""

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

DRIVE_PATTERN = re.compile(r"^(.*_drive_\d+_sync)_image_\d+_image_0[23]$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to val_selection_cropped.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/kitti_selection_split"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    test_fraction = 1.0 - args.train_fraction - args.val_fraction

    if not (root / "image").is_dir():
        parser.error(f"Missing RGB folder: {root / 'image'}")
    if not (root / "groundtruth_depth").is_dir():
        parser.error(f"Missing depth folder: {root / 'groundtruth_depth'}")
    if args.train_fraction <= 0 or args.val_fraction <= 0 or test_fraction <= 0:
        parser.error("Train, validation, and test fractions must all be positive.")

    pairs_by_drive = defaultdict(list)
    unmatched = []

    for image_path in sorted((root / "image").glob("*")):
        if not image_path.is_file():
            continue

        # KITTI selection filenames share drive/frame/camera identity.
        match = DRIVE_PATTERN.match(image_path.stem)
        if not match:
            parser.error(
                f"Unexpected KITTI filename: {image_path.name}. "
                "Expected a name ending like _image_<frame>_image_02.png."
            )

        depth_name = image_path.name.replace("_image_", "_groundtruth_depth_", 1)
        depth_path = root / "groundtruth_depth" / depth_name
        if not depth_path.is_file():
            unmatched.append((image_path, depth_path))
            continue

        drive = match.group(1)
        pairs_by_drive[drive].append({
            "image": str(image_path),
            "depth": str(depth_path),
            "drive": drive,
        })

    if unmatched:
        preview = "\n".join(
            f"Missing depth for {image}\nExpected: {depth}"
            for image, depth in unmatched[:3]
        )
        parser.error(f"{len(unmatched)} image/depth pairs failed:\n{preview}")

    if len(pairs_by_drive) < 3:
        parser.error(
            f"Need at least 3 distinct drives for a drive-level split; "
            f"found {len(pairs_by_drive)}."
        )

    fractions = {
        "train": args.train_fraction,
        "val": args.val_fraction,
        "test": test_fraction,
    }
    rng = random.Random(args.seed)
    drives = list(pairs_by_drive)
    rng.shuffle(drives)
    drives.sort(key=lambda drive: len(pairs_by_drive[drive]), reverse=True)

    # Seed one distinct drive into each split, then assign remaining drives
    # to the split furthest below its target sample count.
    assignments = {name: [] for name in fractions}
    counts = {name: 0 for name in fractions}
    split_names = list(fractions)

    for name, drive in zip(split_names, drives[:3]):
        assignments[name].append(drive)
        counts[name] += len(pairs_by_drive[drive])

    total = sum(len(items) for items in pairs_by_drive.values())
    targets = {name: total * fractions[name] for name in fractions}

    for drive in drives[3:]:
        name = max(
            split_names,
            key=lambda split: (targets[split] - counts[split]) / targets[split],
        )
        assignments[name].append(drive)
        counts[name] += len(pairs_by_drive[drive])

    output.mkdir(parents=True, exist_ok=True)
    for name, assigned_drives in assignments.items():
        csv_path = output / f"{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("image", "depth", "drive"))
            writer.writeheader()
            for drive in assigned_drives:
                writer.writerows(pairs_by_drive[drive])

        print(
            f"{name}: {counts[name]} frames from {len(assigned_drives)} drive(s) "
            f"-> {csv_path}"
        )

    print(f"Paired total: {total}; split seed: {args.seed}")


if __name__ == "__main__":
    main()