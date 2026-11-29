#!/usr/bin/env python3
"""--------Phase 1: Dataset Preparation & preprocessing--------
Enhance selected images only when quality checks show an improvement."""

import argparse
import csv
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

# Initial heuristics for ordinary 8-bit road images; tune using your sample.
DARK_MEAN = 65.0
BRIGHT_MEAN = 190.0
LOW_CONTRAST_STD = 35.0
BLUR_LAPLACIAN_VARIANCE = 100.0

MIN_PSNR_DB = 15.0
MIN_SSIM = 0.70
MIN_SCORE_GAIN = 0.01


def image_metrics(image: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    contrast = float(np.std(gray))
    laplacian_variance = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    exposure_score = 1.0 - min(abs(mean - 127.5) / 127.5, 1.0)
    contrast_score = min(contrast / 64.0, 1.0)
    sharpness_score = min(
        math.log1p(laplacian_variance) / math.log1p(500.0),
        1.0,
    )
    quality_score = (
        0.35 * exposure_score
        + 0.30 * contrast_score
        + 0.35 * sharpness_score
    )

    return {
        "mean_luminance": mean,
        "contrast_std": contrast,
        "laplacian_variance": laplacian_variance,
        "exposure_score": exposure_score,
        "contrast_score": contrast_score,
        "sharpness_score": sharpness_score,
        "quality_score": quality_score,
    }


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    lookup = np.array(
        [round(((value / 255.0) ** gamma) * 255) for value in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, lookup)


def enhance(image: np.ndarray, before: dict[str, float]) -> tuple[np.ndarray, list[str]]:
    result = image.copy()
    issues: list[str] = []

    if before["mean_luminance"] < DARK_MEAN:
        result = apply_gamma(result, 0.70)
        issues.append("dark_gamma")
    elif before["mean_luminance"] > BRIGHT_MEAN:
        result = apply_gamma(result, 1.35)
        issues.append("bright_gamma")

    if before["contrast_std"] < LOW_CONTRAST_STD:
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lightness = clahe.apply(lightness)
        result = cv2.cvtColor(
            cv2.merge((lightness, a_channel, b_channel)),
            cv2.COLOR_LAB2BGR,
        )
        issues.append("low_contrast_clahe")

    if before["laplacian_variance"] < BLUR_LAPLACIAN_VARIANCE:
        blurred = cv2.GaussianBlur(result, (0, 0), sigmaX=1.2)
        result = cv2.addWeighted(result, 1.4, blurred, -0.4, 0)
        issues.append("blur_unsharp_mask")

    return result, issues


def fidelity_metrics(original: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    candidate_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)

    psnr = float(peak_signal_noise_ratio(original, candidate, data_range=255))
    ssim = float(
        structural_similarity(
            original_gray,
            candidate_gray,
            data_range=255,
        )
    )
    return psnr, ssim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/images"),
        help="Image directory created by prepare_dataset.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for the selected images and metrics CSV.",
    )
    args = parser.parse_args()

    input_dir = args.input.resolve()
    output_dir = args.output.resolve()

    if not input_dir.is_dir():
        parser.error(f"Input directory does not exist: {input_dir}")
    if input_dir == output_dir or input_dir in output_dir.parents:
        parser.error("--output must not be the input directory or inside it")

    image_paths = sorted(
        (
            path for path in input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(input_dir).as_posix(),
    )
    if not image_paths:
        parser.error(f"No supported images found under: {input_dir}")

    output_images = output_dir / "images"
    output_images.mkdir(parents=True, exist_ok=True)

    fields = [
        "image", "issues", "decision",
        "mean_before", "mean_after",
        "contrast_before", "contrast_after",
        "laplacian_variance_before", "laplacian_variance_after",
        "quality_score_before", "quality_score_after",
        "psnr_db", "ssim",
    ]
    metrics_path = output_dir / "metrics.csv"

    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=fields)
        writer.writeheader()

        for path in image_paths:
            relative_path = path.relative_to(input_dir)
            destination = output_images / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)

            original = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if original is None:
                raise RuntimeError(f"Could not read image: {path}")

            before = image_metrics(original)
            candidate, issues = enhance(original, before)
            after = image_metrics(candidate)
            psnr, ssim = fidelity_metrics(original, candidate)

            targeted_gain = any((
                "dark_gamma" in issues
                and after["exposure_score"] > before["exposure_score"],
                "bright_gamma" in issues
                and after["exposure_score"] > before["exposure_score"],
                "low_contrast_clahe" in issues
                and after["contrast_score"] > before["contrast_score"],
                "blur_unsharp_mask" in issues
                and after["sharpness_score"] > before["sharpness_score"],
            ))
            accept = (
                bool(issues)
                and after["quality_score"] >= before["quality_score"] + MIN_SCORE_GAIN
                and targeted_gain
                and psnr >= MIN_PSNR_DB
                and ssim >= MIN_SSIM
            )

            if accept:
                if not cv2.imwrite(str(destination), candidate):
                    raise RuntimeError(f"Could not write image: {destination}")
                decision = "enhanced"
            else:
                shutil.copy2(path, destination)
                decision = "original"

            writer.writerow({
                "image": relative_path.as_posix(),
                "issues": ";".join(issues),
                "decision": decision,
                "mean_before": before["mean_luminance"],
                "mean_after": after["mean_luminance"],
                "contrast_before": before["contrast_std"],
                "contrast_after": after["contrast_std"],
                "laplacian_variance_before": before["laplacian_variance"],
                "laplacian_variance_after": after["laplacian_variance"],
                "quality_score_before": before["quality_score"],
                "quality_score_after": after["quality_score"],
                "psnr_db": psnr,
                "ssim": ssim,
            })

    print(f"Processed {len(image_paths)} images.")
    print(f"Selected dataset: {output_images}")
    print(f"Metrics:          {metrics_path}")


if __name__ == "__main__":
    main()