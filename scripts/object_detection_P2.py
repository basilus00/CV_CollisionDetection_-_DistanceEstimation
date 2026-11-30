#!/usr/bin/env python3
"""Phase2: Object detction
Detect road users in images and save annotations plus a CSV."""

import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

# COCO class IDs: person, bicycle, car, motorcycle, bus, truck.
ROAD_USER_CLASS_IDS = [0, 1, 2, 3, 5, 7]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/images"),
        help="Folder of images from the previous preprocessing step.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/object_detection"),
        help="Folder for annotated images, CSV, and inspection image.",
    )
    parser.add_argument(
        "--weights",
        default="yolo26n.pt",
        help="Ultralytics model weights; downloaded automatically on first use.",
    )
    parser.add_argument("--max-images", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, e.g. 'cpu' or '0' for the first CUDA GPU (auto if omitted).",
    )
    args = parser.parse_args()

    input_dir = args.input.resolve()
    output_dir = args.output.resolve()

    if not input_dir.is_dir():
        parser.error(f"Input directory does not exist: {input_dir}")
    if args.max_images < 1:
        parser.error("--max-images must be at least 1")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.imgsz < 1:
        parser.error("--imgsz must be positive")
    if output_dir == input_dir or input_dir in output_dir.parents:
        parser.error("Output directory must not be the input directory or inside it")

    image_paths = sorted(
        (
            path for path in input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(input_dir).as_posix(),
    )[: args.max_images]

    if not image_paths:
        parser.error(f"No supported images found under: {input_dir}")

    model = YOLO(args.weights)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "detections.csv"
    fields = [
        "image", "detection_index", "class_name", "confidence",
        "x1", "y1", "x2", "y2",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for image_index, image_path in enumerate(image_paths):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read image: {image_path}")

            results = model.predict(
                source=image,
                conf=args.confidence,
                imgsz=args.imgsz,
                classes=ROAD_USER_CLASS_IDS,
                device=args.device,
                verbose=False,
            )
            result = results[0]

            relative_path = image_path.relative_to(input_dir)
            annotated_path = annotated_dir / relative_path
            annotated_path.parent.mkdir(parents=True, exist_ok=True)

            annotated_image = result.plot()
            if not cv2.imwrite(str(annotated_path), annotated_image):
                raise RuntimeError(f"Could not write image: {annotated_path}")

            # Keep one easy-to-find preview for visual inspection.
            if image_index == 0:
                inspection_path = output_dir / "inspection.jpg"
                if not cv2.imwrite(str(inspection_path), annotated_image):
                    raise RuntimeError(
                        f"Could not write inspection image: {inspection_path}"
                    )

            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                writer.writerow({"image": relative_path.as_posix()})
                continue

            coordinates = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            class_ids = boxes.cls.cpu().tolist()

            for detection_index, (xyxy, confidence, class_id) in enumerate(
                zip(coordinates, confidences, class_ids),
                start=1,
            ):
                x1, y1, x2, y2 = xyxy
                class_name = result.names[int(class_id)]
                writer.writerow({
                    "image": relative_path.as_posix(),
                    "detection_index": detection_index,
                    "class_name": class_name,
                    "confidence": f"{confidence:.4f}",
                    "x1": f"{x1:.1f}",
                    "y1": f"{y1:.1f}",
                    "x2": f"{x2:.1f}",
                    "y2": f"{y2:.1f}",
                })

    print(f"Processed {len(image_paths)} image(s).")
    print(f"Inspection image: {output_dir / 'inspection.jpg'}")
    print(f"Annotated images: {annotated_dir}")
    print(f"Detection CSV:    {csv_path}")


if __name__ == "__main__":
    main()