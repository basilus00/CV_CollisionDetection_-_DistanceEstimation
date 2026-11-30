#!/usr/bin/env python3
"""Phase3: depth/distance estimation 
using a pre trained model to run YOLO detection and monocular metric depth on a local video using a Hugging Face model and the Ultralytics YOLOv8 library."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"

# COCO class IDs: person, bicycle, car, motorcycle, bus, truck.
ROAD_USER_CLASS_IDS = [0, 1, 2, 3, 5, 7]
DEPTH_DISPLAY_MAX_M = 80.0


def parse_device(value: str) -> tuple[torch.device, str | None]:
    if value == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        yolo_device = "0" if device.type == "cuda" else "cpu"
        return device, yolo_device

    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available in this PyTorch install.")

    yolo_device = str(device.index or 0) if device.type == "cuda" else str(device)
    return device, yolo_device


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    """Create a visualization using the same 0–80 m scale for every frame."""
    depth_for_display = np.nan_to_num(
        depth_m, nan=DEPTH_DISPLAY_MAX_M, posinf=DEPTH_DISPLAY_MAX_M, neginf=0.0
    )
    normalized = np.clip(depth_for_display / DEPTH_DISPLAY_MAX_M, 0.0, 1.0)
    gray = (normalized * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def estimate_depth(
    frame_bgr: np.ndarray,
    processor: AutoImageProcessor,
    model: AutoModelForDepthEstimation,
    device: torch.device,
) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(frame_rgb), return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        prediction = model(**inputs).predicted_depth

    depth = F.interpolate(
        prediction.unsqueeze(1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    ).squeeze().float().cpu().numpy()

    return depth


def estimate_box_distance(depth_m: np.ndarray, xyxy: list[float]) -> float | None:
    """Use the median depth in the inner part of a detection box."""
    height, width = depth_m.shape
    x1, y1, x2, y2 = xyxy

    box_width = max(x2 - x1, 1.0)
    box_height = max(y2 - y1, 1.0)

    left = max(0, min(width, int(x1 + 0.20 * box_width)))
    right = max(0, min(width, int(x2 - 0.20 * box_width)))
    top = max(0, min(height, int(y1 + 0.20 * box_height)))
    bottom = max(0, min(height, int(y2 - 0.20 * box_height)))

    if right <= left or bottom <= top:
        return None

    values = depth_m[top:bottom, left:right]
    valid = values[np.isfinite(values) & (values > 0)]
    if valid.size == 0:
        return None

    return float(np.median(valid))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Local video file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/depth_video"),
        help="Directory for result files.",
    )
    parser.add_argument("--detector-weights", default="yolo26n.pt")
    parser.add_argument(
        "--depth-model",
        default=DEPTH_MODEL,
        help="Hugging Face metric-depth model ID or local model directory.",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, or cuda:0. CUDA requires a CUDA-enabled PyTorch install.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Frames to process for a quick test; use 0 to process the full video.",
    )
    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    if not video_path.is_file():
        parser.error(f"Video file does not exist: {video_path}")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.imgsz < 1:
        parser.error("--imgsz must be positive")
    if args.max_frames < 0:
        parser.error("--max-frames must be zero or a positive number")

    try:
        device, yolo_device = parse_device(args.device)
    except ValueError as error:
        parser.error(str(error))

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    output_video = output_dir / f"{stem}_depth_annotated.mp4"
    output_csv = output_dir / f"{stem}_detections_depth.csv"
    inspection_image = output_dir / f"{stem}_inspection.jpg"
    inspection_depth = output_dir / f"{stem}_depth_map.jpg"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Could not read valid video FPS/dimensions: {video_path}")

    output_writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not output_writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    print(f"Using device: {device}")
    print(f"Loading detector: {args.detector_weights}")
    detector = YOLO(args.detector_weights)
    print(f"Loading metric-depth CNN: {args.depth_model}")
    processor = AutoImageProcessor.from_pretrained(args.depth_model)
    depth_model = AutoModelForDepthEstimation.from_pretrained(args.depth_model)
    depth_model.to(device).eval()

    fields = [
        "video", "frame", "timestamp_s", "detection_index",
        "class_name", "confidence", "x1", "y1", "x2", "y2",
        "estimated_depth_m",
    ]
    frame_index = 0

    try:
        with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=fields)
            csv_writer.writeheader()

            while args.max_frames == 0 or frame_index < args.max_frames:
                success, frame = capture.read()
                if not success:
                    break

                depth_m = estimate_depth(frame, processor, depth_model, device)
                result = detector.predict(
                    source=frame,
                    conf=args.confidence,
                    imgsz=args.imgsz,
                    classes=ROAD_USER_CLASS_IDS,
                    device=yolo_device,
                    verbose=False,
                )[0]

                annotated = result.plot()
                timestamp_s = frame_index / fps

                if result.boxes is None or len(result.boxes) == 0:
                    csv_writer.writerow({
                        "video": video_path.name,
                        "frame": frame_index,
                        "timestamp_s": f"{timestamp_s:.3f}",
                    })
                else:
                    boxes = result.boxes
                    coordinates = boxes.xyxy.cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    class_ids = boxes.cls.cpu().tolist()

                    for detection_index, (xyxy, confidence, class_id) in enumerate(
                        zip(coordinates, confidences, class_ids),
                        start=1,
                    ):
                        distance_m = estimate_box_distance(depth_m, xyxy)
                        x1, y1, x2, y2 = xyxy
                        class_name = result.names[int(class_id)]

                        if distance_m is not None:
                            dist_text = f"~{distance_m:.1f} m"
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 0.55
                            thickness = 2
                            (text_w, text_h), baseline = cv2.getTextSize(
                                dist_text, font, font_scale, thickness
                            )

                            # Place above YOLO's top label badge; if near top of frame, place inside top of box.
                            badge_height = text_h + baseline + 8
                            x_left = max(0, min(width - text_w - 8, int(x1)))
                            above_y2 = int(y1) - 22
                            above_y1 = above_y2 - badge_height

                            if above_y1 >= 0:
                                box_y1, box_y2 = above_y1, above_y2
                            else:
                                box_y1 = max(0, int(y1) + 22)
                                box_y2 = min(height, box_y1 + badge_height)

                            # Dark background pill + cyan distance text for clear separation
                            cv2.rectangle(
                                annotated,
                                (x_left, box_y1),
                                (min(width, x_left + text_w + 8), box_y2),
                                (20, 20, 20),
                                -1,
                            )
                            cv2.putText(
                                annotated,
                                dist_text,
                                (x_left + 4, box_y2 - baseline - 4),
                                font,
                                font_scale,
                                (255, 255, 0),  # Cyan in BGR
                                thickness,
                                cv2.LINE_AA,
                            )

                        csv_writer.writerow({
                            "video": video_path.name,
                            "frame": frame_index,
                            "timestamp_s": f"{timestamp_s:.3f}",
                            "detection_index": detection_index,
                            "class_name": class_name,
                            "confidence": f"{confidence:.4f}",
                            "x1": f"{x1:.1f}",
                            "y1": f"{y1:.1f}",
                            "x2": f"{x2:.1f}",
                            "y2": f"{y2:.1f}",
                            "estimated_depth_m": (
                                f"{distance_m:.2f}" if distance_m is not None else ""
                            ),
                        })

                output_writer.write(annotated)

                if frame_index == 0:
                    if not cv2.imwrite(str(inspection_image), annotated):
                        raise RuntimeError(f"Could not write {inspection_image}")
                    if not cv2.imwrite(str(inspection_depth), colorize_depth(depth_m)):
                        raise RuntimeError(f"Could not write {inspection_depth}")

                frame_index += 1
                if frame_index % 30 == 0:
                    print(f"Processed {frame_index} frames...")

    finally:
        capture.release()
        output_writer.release()

    if frame_index == 0:
        raise RuntimeError(f"No frames were processed from: {video_path}")

    print(f"Processed {frame_index} frame(s).")
    print(f"Annotated video:   {output_video}")
    print(f"Inspection image:  {inspection_image}")
    print(f"Color depth map:   {inspection_depth}")
    print(f"Detection/depth CSV: {output_csv}")


if __name__ == "__main__":
    main()