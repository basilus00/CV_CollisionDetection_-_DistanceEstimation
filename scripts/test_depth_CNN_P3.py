#!/usr/bin/env python3
"""Phase 3: Depth CNN evaluation and inspection.
Evaluate a trained depth CNN on the test CSV or inspect an image/video."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from src.depth_model_P3 import DepthCNN


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    height = int(checkpoint["height"])
    width = int(checkpoint["width"])
    max_depth = float(checkpoint["max_depth"])

    model = DepthCNN(max_depth=max_depth).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, height, width, max_depth


def predict(frame_bgr, model, device, height, width, max_depth):
    original_h, original_w = frame_bgr.shape[:2]
    resized = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0)
    tensor = (tensor / 255.0).to(device)

    with torch.inference_mode():
        depth = model(tensor)[0, 0].cpu().numpy()

    depth = cv2.resize(
        depth, (original_w, original_h), interpolation=cv2.INTER_LINEAR
    )
    return np.clip(depth, 0, max_depth)


def read_kitti_depth(path: Path, depth_scale: float) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Could not read ground-truth depth: {path}")
    if raw.ndim != 2:
        raise ValueError(f"Expected single-channel depth PNG: {path}")

    # KITTI uint16 depth PNG values are meters * 256.
    if np.issubdtype(raw.dtype, np.integer):
        return raw.astype(np.float32) / depth_scale
    return raw.astype(np.float32)


def depth_color(depth: np.ndarray, max_depth: float) -> np.ndarray:
    normalized = np.clip(depth / max_depth, 0, 1)
    gray = (normalized * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def calculate_metrics(prediction, target, max_depth):
    if target.shape != prediction.shape:
        target = cv2.resize(
            target,
            (prediction.shape[1], prediction.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    valid = (
        np.isfinite(target)
        & (target > 0)
        & (target <= max_depth)
        & np.isfinite(prediction)
    )
    if not valid.any():
        raise ValueError("Ground truth contains no valid depth pixels.")

    pred = np.maximum(prediction[valid], 1e-6)
    gt = target[valid]
    error = pred - gt
    ratio = np.maximum(pred / gt, gt / pred)

    return {
        "valid_pixels": int(gt.size),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "abs_rel": float(np.mean(np.abs(error) / gt)),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def save_image_inspection(image, prediction, output_dir, stem, max_depth, target=None):
    panels = [
        image,
        depth_color(prediction, max_depth),
    ]
    if target is not None:
        panels.append(depth_color(target, max_depth))

    preview = np.hstack(panels)
    output_path = output_dir / f"{stem}_inspection.jpg"
    if not cv2.imwrite(str(output_path), preview):
        raise RuntimeError(f"Could not save inspection image: {output_path}")

    np.save(output_dir / f"{stem}_predicted_depth_m.npy", prediction)
    return output_path


def evaluate_csv(csv_path, output_dir, model, device, height, width,
                 max_depth, depth_scale):
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows or not {"image", "depth"}.issubset(rows[0]):
        raise ValueError("Test CSV must have 'image' and 'depth' columns.")

    # Aggregate pixel errors across the full test split.
    abs_sum = square_sum = rel_sum = delta_sum = 0.0
    valid_count = 0
    preview_saved = False

    for index, row in enumerate(rows):
        image_path = Path(row["image"])
        depth_path = Path(row["depth"])

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read test image: {image_path}")

        prediction = predict(image, model, device, height, width, max_depth)
        target = read_kitti_depth(depth_path, depth_scale)
        if target.shape != prediction.shape:
            target = cv2.resize(
                target,
                (prediction.shape[1], prediction.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        valid = (
            np.isfinite(target)
            & (target > 0)
            & (target <= max_depth)
            & np.isfinite(prediction)
        )
        if not valid.any():
            continue

        pred = np.maximum(prediction[valid], 1e-6)
        gt = target[valid]
        error = pred - gt
        ratio = np.maximum(pred / gt, gt / pred)

        abs_sum += np.abs(error).sum()
        square_sum += np.square(error).sum()
        rel_sum += (np.abs(error) / gt).sum()
        delta_sum += (ratio < 1.25).sum()
        valid_count += gt.size

        if not preview_saved:
            preview = output_dir / "test_sample_inspection.jpg"
            panels = [
                image,
                depth_color(prediction, max_depth),
                depth_color(target, max_depth),
            ]
            if not cv2.imwrite(str(preview), np.hstack(panels)):
                raise RuntimeError(f"Could not save preview: {preview}")
            np.save(output_dir / "test_sample_prediction_m.npy", prediction)
            preview_saved = True

        if (index + 1) % 25 == 0:
            print(f"Evaluated {index + 1}/{len(rows)} test images")

    if valid_count == 0:
        raise RuntimeError("No valid ground-truth depth pixels found.")

    metrics = {
        "images": len(rows),
        "valid_pixels": valid_count,
        "mae_m": abs_sum / valid_count,
        "rmse_m": math.sqrt(square_sum / valid_count),
        "abs_rel": rel_sum / valid_count,
        "delta1": delta_sum / valid_count,
    }

    metrics_path = output_dir / "test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)

    print("Test metrics:", {key: round(value, 4) for key, value in metrics.items()})
    print(f"Metrics CSV: {metrics_path}")
    if preview_saved:
        print(f"Preview: {output_dir / 'test_sample_inspection.jpg'}")


def run_video(video_path, output_dir, model, device, height, width,
              max_depth, max_frames):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    video_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or video_w <= 0 or video_h <= 0:
        capture.release()
        raise RuntimeError("Could not read valid video FPS/dimensions.")

    output_path = output_dir / f"{video_path.stem}_depth_preview.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (video_w * 2, video_h),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    count = 0
    try:
        while max_frames == 0 or count < max_frames:
            ok, frame = capture.read()
            if not ok:
                break

            prediction = predict(frame, model, device, height, width, max_depth)
            color = depth_color(prediction, max_depth)
            writer.write(np.hstack((frame, color)))

            if count == 0:
                cv2.imwrite(
                    str(output_dir / f"{video_path.stem}_first_frame.jpg"),
                    np.hstack((frame, color)),
                )
                np.save(
                    output_dir / f"{video_path.stem}_first_frame_depth_m.npy",
                    prediction,
                )
            count += 1
    finally:
        capture.release()
        writer.release()

    if count == 0:
        raise RuntimeError("No video frames were processed.")

    print(f"Processed frames: {count}")
    print(f"Preview video: {output_path}")
    print("Video has no depth accuracy metrics because no per-frame ground truth was supplied.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--test-csv", type=Path, help="Held-out test manifest.")
    source.add_argument("--input", type=Path, help="Image or video to inspect.")

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/depth_test"))
    parser.add_argument("--depth-scale", type=float, default=256.0)
    parser.add_argument("--ground-truth", type=Path,
                        help="Optional depth map for a single image.")
    parser.add_argument("--max-frames", type=int, default=300,
                        help="Video frame limit; 0 means the full video.")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    if args.max_frames < 0:
        parser.error("--max-frames must be zero or a positive number")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, height, width, max_depth = load_model(checkpoint_path, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; CNN input {width}x{height}; max depth {max_depth}m")

    if args.test_csv:
        csv_path = args.test_csv.expanduser().resolve()
        evaluate_csv(
            csv_path, output_dir, model, device, height, width,
            max_depth, args.depth_scale,
        )
        return

    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input file not found: {input_path}")

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is not None:
        prediction = predict(image, model, device, height, width, max_depth)
        target = None
        if args.ground_truth:
            target = read_kitti_depth(
                args.ground_truth.expanduser().resolve(), args.depth_scale
            )
            metrics = calculate_metrics(prediction, target, max_depth)
            print("Image metrics:", metrics)

        output_path = save_image_inspection(
            image, prediction, output_dir, input_path.stem, max_depth, target
        )
        print(f"Inspection image: {output_path}")
        print(f"Predicted depth array: {output_dir / f'{input_path.stem}_predicted_depth_m.npy'}")
        return

    if args.ground_truth:
        parser.error("--ground-truth is supported only with a single image.")
    run_video(
        input_path, output_dir, model, device, height, width,
        max_depth, args.max_frames,
    )


if __name__ == "__main__":
    main()