#!/usr/bin/env python3
"""Phase 3 depth model training script.
Train a depth CNN from the KITTI selection split manifests."""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.depth_model_P3 import DepthCNN


class KittiDepthDataset(Dataset):
    def __init__(self, csv_path, height, width, max_depth, depth_scale, augment=False):
        with csv_path.open(newline="", encoding="utf-8") as file:
            self.rows = list(csv.DictReader(file))
        if not self.rows:
            raise ValueError(f"No samples in split manifest: {csv_path}")

        self.height = height
        self.width = width
        self.max_depth = max_depth
        self.depth_scale = depth_scale
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = Path(row["image"])
        depth_path = Path(row["depth"])

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        if raw_depth is None:
            raise RuntimeError(f"Could not read depth map: {depth_path}")
        if raw_depth.ndim != 2:
            raise ValueError(f"Expected single-channel depth map: {depth_path}")

        # KITTI depth-selection uint16 PNG stores depth in meters * 256.
        if np.issubdtype(raw_depth.dtype, np.integer):
            depth = raw_depth.astype(np.float32) / self.depth_scale
        else:
            depth = raw_depth.astype(np.float32)

        image = cv2.resize(
            image, (self.width, self.height), interpolation=cv2.INTER_AREA
        )
        depth = cv2.resize(
            depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST
        )

        valid = np.isfinite(depth) & (depth > 0) & (depth <= self.max_depth)
        depth = np.where(valid, depth, 0).astype(np.float32)

        if self.augment and random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            depth = np.ascontiguousarray(depth[:, ::-1])

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        depth_tensor = torch.from_numpy(depth.copy()).unsqueeze(0)
        mask_tensor = depth_tensor > 0
        return image_tensor, depth_tensor, mask_tensor


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    loss_sum = abs_sum = square_sum = rel_sum = delta_sum = 0.0
    pixel_count = 0

    for images, depths, masks in loader:
        images = images.to(device)
        depths = depths.to(device)
        masks = masks.to(device).bool()

        if not masks.any():
            continue

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            predictions = model(images)
            loss = F.smooth_l1_loss(predictions[masks], depths[masks])
            if training:
                loss.backward()
                optimizer.step()

        pred = predictions[masks].detach()
        target = depths[masks]
        count = target.numel()

        loss_sum += loss.detach().item() * count
        pixel_count += count
        abs_sum += torch.abs(pred - target).sum().item()
        square_sum += ((pred - target) ** 2).sum().item()
        rel_sum += (
            torch.abs(pred - target) / target.clamp_min(1e-6)
        ).sum().item()

        ratio = torch.maximum(
            pred / target.clamp_min(1e-6),
            target / pred.clamp_min(1e-6),
        )
        delta_sum += (ratio < 1.25).sum().item()

    if pixel_count == 0:
        raise RuntimeError("No valid ground-truth depth pixels found.")

    return {
        "loss": loss_sum / pixel_count,
        "mae_m": abs_sum / pixel_count,
        "rmse_m": (square_sum / pixel_count) ** 0.5,
        "abs_rel": rel_sum / pixel_count,
        "delta1": delta_sum / pixel_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/kitti_selection_split"))
    parser.add_argument("--output", type=Path, default=Path("runs/kitti_depth_cnn"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--depth-scale", type=float, default=256.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.height % 16 or args.width % 16:
        parser.error("--height and --width must be divisible by 16")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    csv_paths = {name: args.split_dir / f"{name}.csv" for name in ("train", "val", "test")}
    for name, path in csv_paths.items():
        if not path.is_file():
            parser.error(f"Missing {name} split CSV: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {}
    counts = {}

    for name, path in csv_paths.items():
        dataset = KittiDepthDataset(
            path, args.height, args.width, args.max_depth,
            args.depth_scale, augment=(name == "train"),
        )
        counts[name] = len(dataset)
        loaders[name] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )

    print(f"Device: {device}; frame counts: {counts}")
    model = DepthCNN(max_depth=args.max_depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)

    checkpoint_path = args.output / "depth_cnn_best.pt"
    history_path = args.output / "training_metrics.csv"
    best_val_rmse = float("inf")

    with history_path.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "epoch", "train_loss", "val_loss", "val_mae_m",
            "val_rmse_m", "val_abs_rel", "val_delta1",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, loaders["train"], device, optimizer)
            val = run_epoch(model, loaders["val"], device)

            print(
                f"Epoch {epoch:03d}/{args.epochs} "
                f"train_loss={train['loss']:.4f} "
                f"val_RMSE={val['rmse_m']:.3f}m "
                f"val_MAE={val['mae_m']:.3f}m "
                f"val_AbsRel={val['abs_rel']:.3f} "
                f"val_Delta1={val['delta1']:.3f}"
            )
            writer.writerow({
                "epoch": epoch,
                "train_loss": train["loss"],
                "val_loss": val["loss"],
                "val_mae_m": val["mae_m"],
                "val_rmse_m": val["rmse_m"],
                "val_abs_rel": val["abs_rel"],
                "val_delta1": val["delta1"],
            })
            file.flush()

            if val["rmse_m"] < best_val_rmse:
                best_val_rmse = val["rmse_m"]
                torch.save({
                    "model_state": model.state_dict(),
                    "height": args.height,
                    "width": args.width,
                    "max_depth": args.max_depth,
                }, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test = run_epoch(model, loaders["test"], device)

    test_path = args.output / "test_metrics.csv"
    with test_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(test))
        writer.writeheader()
        writer.writerow(test)

    print("Held-out test metrics:", {key: round(value, 4) for key, value in test.items()})
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")
    print(f"Test metrics: {test_path}")


if __name__ == "__main__":
    main()