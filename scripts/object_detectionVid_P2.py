#!/usr/bin/env python3
"""Phase2 : Object detection
Detect road users in a video and save annotations plus a CSV."""

import argparse
import csv
import math
from pathlib import Path

import cv2
from ultralytics import YOLO

# COCO class IDs: person, bicycle, car, motorcycle, bus, truck.
ROAD_USER_CLASS_IDS = [0, 1, 2, 3, 5, 7]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to a local video file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/video_detection"),
        help="Directory for the annotated video, CSV, and inspection image.",
    )
    parser.add_argument(
        "--weights",
        default="yolo26n.pt",
        help="Ultralytics model weights; downloaded on first use.",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, e.g. 'cpu' or '0' for the first CUDA GPU (auto if omitted).",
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

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    output_video = output_dir / f"{stem}_annotated.mp4"
    output_csv = output_dir / f"{stem}_detections.csv"
    inspection_image = output_dir / f"{stem}_inspection.jpg"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise RuntimeError(
            f"Could not determine a valid frame rate for: {video_path}"
        )

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Could not determine video dimensions: {video_path}")

    model = YOLO(args.weights)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not create output video: {output_video}. "
            "Try a different output location or OpenCV video codec."
        )

    fields = [
        "video", "frame", "timestamp_s", "detection_index",
        "class_name", "confidence", "x1", "y1", "x2", "y2",
    ]
    frame_index = 0

    try:
        with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=fields)
            csv_writer.writeheader()

            while True:
                success, frame = capture.read()
                if not success:
                    break

                result = model.predict(
                    source=frame,
                    conf=args.confidence,
                    imgsz=args.imgsz,
                    classes=ROAD_USER_CLASS_IDS,
                    device=args.device,
                    verbose=False,
                )[0]

                annotated = result.plot()

                # Write the first processed frame as a convenient preview.
                if frame_index == 0:
                    if not cv2.imwrite(str(inspection_image), annotated):
                        raise RuntimeError(
                            f"Could not save inspection image: {inspection_image}"
                        )

                writer.write(annotated)

                boxes = result.boxes
                timestamp = frame_index / fps
                if boxes is None or len(boxes) == 0:
                    csv_writer.writerow({
                        "video": video_path.name,
                        "frame": frame_index,
                        "timestamp_s": f"{timestamp:.3f}",
                    })
                else:
                    coordinates = boxes.xyxy.cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    class_ids = boxes.cls.cpu().tolist()

                    for detection_index, (xyxy, confidence, class_id) in enumerate(
                        zip(coordinates, confidences, class_ids),
                        start=1,
                    ):
                        x1, y1, x2, y2 = xyxy
                        csv_writer.writerow({
                            "video": video_path.name,
                            "frame": frame_index,
                            "timestamp_s": f"{timestamp:.3f}",
                            "detection_index": detection_index,
                            "class_name": result.names[int(class_id)],
                            "confidence": f"{confidence:.4f}",
                            "x1": f"{x1:.1f}",
                            "y1": f"{y1:.1f}",
                            "x2": f"{x2:.1f}",
                            "y2": f"{y2:.1f}",
                        })

                frame_index += 1
    finally:
        capture.release()
        writer.release()

    if frame_index == 0:
        raise RuntimeError(f"No frames were read from: {video_path}")

    print(f"Processed {frame_index} frames.")
    print(f"Annotated video:  {output_video}")
    print(f"Inspection image: {inspection_image}")
    print(f"Detection CSV:    {output_csv}")


if __name__ == "__main__":
    main()