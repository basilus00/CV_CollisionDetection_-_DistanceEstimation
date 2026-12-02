#!/usr/bin/env python3
"""Phase 3: Detect and estimate distance with CNN.
Run the object detector and depth CNN together on an image or video."""

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Allow running this file directly from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.depth_model_P3 import DepthCNN

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_depth_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model = DepthCNN(max_depth=float(checkpoint["max_depth"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return (
        model,
        int(checkpoint["height"]),
        int(checkpoint["width"]),
        float(checkpoint["max_depth"]),
    )


def predict_depth(frame_bgr, model, device, input_height, input_width, max_depth):
    """Return a depth map aligned to the original frame, in meters."""
    frame_height, frame_width = frame_bgr.shape[:2]

    resized = cv2.resize(
        frame_bgr,
        (input_width, input_height),
        interpolation=cv2.INTER_AREA,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    image_tensor = (
        torch.from_numpy(rgb.copy())
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .div(255.0)
        .to(device)
    )

    with torch.inference_mode():
        depth = model(image_tensor)[0, 0].cpu().numpy()

    depth = cv2.resize(
        depth,
        (frame_width, frame_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(depth, 0.0, max_depth)


def estimate_box_distance(depth_map_m: np.ndarray, xyxy) -> float | None:
    """Estimate object depth as median depth in the middle of its box."""
    frame_height, frame_width = depth_map_m.shape
    x1, y1, x2, y2 = map(float, xyxy)

    box_width = max(x2 - x1, 1.0)
    box_height = max(y2 - y1, 1.0)

    # Excluding box edges reduces background pixels mixed into the estimate.
    left = max(0, min(frame_width, int(x1 + 0.25 * box_width)))
    right = max(0, min(frame_width, int(x2 - 0.25 * box_width)))
    top = max(0, min(frame_height, int(y1 + 0.25 * box_height)))
    bottom = max(0, min(frame_height, int(y2 - 0.25 * box_height)))

    if right <= left or bottom <= top:
        return None

    values = depth_map_m[top:bottom, left:right]
    valid = values[np.isfinite(values) & (values > 0)]

    if valid.size == 0:
        return None

    return float(np.median(valid))


def colorize_depth(depth_map_m: np.ndarray, max_depth: float) -> np.ndarray:
    normalized = np.clip(depth_map_m / max_depth, 0.0, 1.0)
    gray = (normalized * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def draw_distance_badge(
    annotated: np.ndarray,
    x1: float,
    y1: float,
    distance_m: float | None,
) -> None:
    """Draw a high-contrast distance badge above YOLO's top label."""
    dist_text = f"~{distance_m:.1f} m" if distance_m is not None else "depth N/A"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(
        dist_text, font, font_scale, thickness
    )

    frame_h, frame_w = annotated.shape[:2]
    pad_x = 5
    pad_y = 4
    pill_w = text_w + pad_x * 2
    pill_h = text_h + baseline + pad_y * 2

    x_left = max(0, min(frame_w - pill_w, int(x1)))
    # YOLO's top label badge sits roughly 22 px above y1; stack above that.
    above_bottom = int(y1) - 24
    above_top = above_bottom - pill_h

    if above_top >= 0:
        pill_top, pill_bottom = above_top, above_bottom
    else:
        # Fallback inside upper box area if near top edge of frame.
        pill_top = max(0, int(y1) + 24)
        pill_bottom = min(frame_h, pill_top + pill_h)

    cv2.rectangle(
        annotated,
        (x_left, pill_top),
        (min(frame_w, x_left + pill_w), pill_bottom),
        (15, 15, 15),
        -1,
    )
    cv2.putText(
        annotated,
        dist_text,
        (x_left + pad_x, pill_bottom - baseline - pad_y),
        font,
        font_scale,
        (255, 255, 0),  # Cyan in BGR
        thickness,
        cv2.LINE_AA,
    )


def process_frame(
    frame,
    detector,
    depth_model,
    device,
    input_height,
    input_width,
    max_depth,
    confidence,
    detector_device,
):
    depth_map_m = predict_depth(
        frame,
        depth_model,
        device,
        input_height,
        input_width,
        max_depth,
    )

    result = detector.predict(
        source=frame,
        conf=confidence,
        device=detector_device,
        verbose=False,
    )[0]

    annotated = result.plot()
    detections = []

    if result.boxes is not None:
        boxes = result.boxes
        coordinates = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()

        for xyxy, score, class_id in zip(coordinates, confidences, class_ids):
            distance_m = estimate_box_distance(depth_map_m, xyxy)
            class_name = result.names[int(class_id)]
            x1, y1, x2, y2 = map(float, xyxy)

            detections.append({
                "class_name": class_name,
                "confidence": float(score),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "estimated_depth_m": distance_m,
            })

            draw_distance_badge(annotated, x1, y1, distance_m)

    return annotated, depth_map_m, detections


def write_detection_rows(
    writer,
    video_name,
    frame_index,
    timestamp_s,
    detections,
):
    if not detections:
        writer.writerow({
            "source": video_name,
            "frame": frame_index,
            "timestamp_s": f"{timestamp_s:.3f}",
        })
        return

    for detection_index, detection in enumerate(detections, start=1):
        distance = detection["estimated_depth_m"]
        writer.writerow({
            "source": video_name,
            "frame": frame_index,
            "timestamp_s": f"{timestamp_s:.3f}",
            "detection_index": detection_index,
            "class_name": detection["class_name"],
            "confidence": f"{detection['confidence']:.4f}",
            "x1": f"{detection['x1']:.1f}",
            "y1": f"{detection['y1']:.1f}",
            "x2": f"{detection['x2']:.1f}",
            "y2": f"{detection['y2']:.1f}",
            "estimated_depth_m": (
                f"{distance:.2f}" if distance is not None else ""
            ),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to one image or video.",
    )
    parser.add_argument(
        "--detector-weights",
        default="yolo26n.pt",
        help="Your existing YOLO weights, e.g. yolo26n.pt or a trained .pt file.",
    )
    parser.add_argument(
        "--depth-checkpoint",
        type=Path,
        required=True,
        help="Trained depth_cnn_best.pt checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/detection_with_depth"),
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Video frame limit; use 0 for the entire video.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, or cuda:0.",
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    checkpoint_path = args.depth_checkpoint.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    if not input_path.is_file():
        parser.error(f"Input file not found: {input_path}")
    if not checkpoint_path.is_file():
        parser.error(f"Depth checkpoint not found: {checkpoint_path}")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.max_frames < 0:
        parser.error("--max-frames must be zero or a positive number")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this PyTorch installation.")

    detector_device = (
        str(device.index or 0) if device.type == "cuda" else "cpu"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    print(f"Using device: {device}")
    print(f"Loading detector: {args.detector_weights}")
    detector = YOLO(args.detector_weights)

    print(f"Loading depth CNN: {checkpoint_path}")
    depth_model, input_height, input_width, max_depth = load_depth_model(
        checkpoint_path,
        device,
    )
    print(
        f"Depth CNN input: {input_width}x{input_height}; "
        f"configured max depth: {max_depth:.1f} m"
    )

    csv_path = output_dir / f"{stem}_detections_with_depth.csv"
    csv_fields = [
        "source",
        "frame",
        "timestamp_s",
        "detection_index",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "estimated_depth_m",
    ]

    if input_path.suffix.lower() in IMAGE_EXTENSIONS:
        frame = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Could not read image: {input_path}")

        annotated, depth_map, detections = process_frame(
            frame,
            detector,
            depth_model,
            device,
            input_height,
            input_width,
            max_depth,
            args.confidence,
            detector_device,
        )

        depth_colored = colorize_depth(depth_map, max_depth)
        inspection = np.hstack((annotated, depth_colored))

        annotated_path = output_dir / f"{stem}_annotated.jpg"
        inspection_path = output_dir / f"{stem}_inspection.jpg"
        depth_values_path = output_dir / f"{stem}_depth_meters.npy"

        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError(f"Could not write {annotated_path}")
        if not cv2.imwrite(str(inspection_path), inspection):
            raise RuntimeError(f"Could not write {inspection_path}")
        np.save(depth_values_path, depth_map)

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=csv_fields)
            writer.writeheader()
            write_detection_rows(writer, input_path.name, 0, 0.0, detections)

        print(f"Annotated image: {annotated_path}")
        print(f"Inspection (annotated | depth map): {inspection_path}")
        print(f"Depth array in meters: {depth_values_path}")
        print(f"Detection CSV: {csv_path}")
        return

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not math.isfinite(fps) or fps <= 0 or frame_width <= 0 or frame_height <= 0:
        capture.release()
        raise RuntimeError(f"Could not read valid FPS/dimensions: {input_path}")

    video_path = output_dir / f"{stem}_annotated_with_depth.mp4"
    video_writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not video_writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {video_path}")

    processed = 0
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=csv_fields)
            writer.writeheader()

            while args.max_frames == 0 or processed < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    break

                annotated, depth_map, detections = process_frame(
                    frame,
                    detector,
                    depth_model,
                    device,
                    input_height,
                    input_width,
                    max_depth,
                    args.confidence,
                    detector_device,
                )

                timestamp_s = processed / fps
                video_writer.write(annotated)
                write_detection_rows(
                    writer,
                    input_path.name,
                    processed,
                    timestamp_s,
                    detections,
                )

                if processed == 0:
                    preview_path = output_dir / f"{stem}_first_frame_inspection.jpg"
                    preview = np.hstack((
                        annotated,
                        colorize_depth(depth_map, max_depth),
                    ))
                    if not cv2.imwrite(str(preview_path), preview):
                        raise RuntimeError(f"Could not write {preview_path}")
                    np.save(output_dir / f"{stem}_first_frame_depth_meters.npy", depth_map)

                processed += 1
                if processed % 30 == 0:
                    print(f"Processed {processed} frames...")

    finally:
        capture.release()
        video_writer.release()

    if processed == 0:
        raise RuntimeError(f"No frames were processed from {input_path}")

    print(f"Processed {processed} frames.")
    print(f"Annotated video: {video_path}")
    print(f"First-frame inspection: {output_dir / f'{stem}_first_frame_inspection.jpg'}")
    print(f"Detection/depth CSV: {csv_path}")


if __name__ == "__main__":
    main()