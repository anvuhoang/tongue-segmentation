
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_EXTENSIONS = IMAGE_EXTENSIONS


def find_files(directory: Path, extensions: set[str]) -> dict[str, Path]:
    """Index files recursively by filename stem."""
    files = {}

    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        key = path.stem.lower()

        if key in files:
            raise ValueError(
                f"Duplicate filename stem '{key}' in {directory}:\n"
                f"  {files[key]}\n  {path}"
            )

        files[key] = path

    return files


def load_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_boundary(mask: np.ndarray) -> np.ndarray:
    """Get a one-pixel inner boundary using 3x3 erosion."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)

    eroded = np.ones_like(mask, dtype=bool)

    for dy in range(3):
        for dx in range(3):
            eroded &= padded[
                dy:dy + mask.shape[0],
                dx:dx + mask.shape[1]
            ]

    return mask & ~eroded


def calculate_framing(mask_array: np.ndarray) -> dict:
    """
    Calculate spatial framing metrics from a binary tongue mask.

    Coordinates are normalized to image width/height.
    """
    mask = mask_array > 127
    height, width = mask.shape

    area = int(mask.sum())

    if area == 0:
        raise ValueError("Empty mask encountered.")

    ys, xs = np.where(mask)

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    bbox_width = x_max - x_min + 1
    bbox_height = y_max - y_min + 1

    centroid_x = float(xs.mean())
    centroid_y = float(ys.mean())

    boundary = get_boundary(mask)
    boundary_pixels = int(boundary.sum())

    # Image-frame contact: fraction of the mask boundary
    # that lies directly on the image border.
    frame = np.zeros_like(mask, dtype=bool)
    frame[0, :] = True
    frame[-1, :] = True
    frame[:, 0] = True
    frame[:, -1] = True

    boundary_on_frame = int((boundary & frame).sum())

    # Minimum distance from the mask bounding box to each edge.
    left_distance = x_min
    right_distance = width - 1 - x_max
    top_distance = y_min
    bottom_distance = height - 1 - y_max

    return {
        "image_width": width,
        "image_height": height,

        # Tongue size
        "tongue_area_pixels": area,
        "tongue_area_ratio": area / (height * width),

        # Bounding box
        "bbox_x_min_norm": x_min / width,
        "bbox_y_min_norm": y_min / height,
        "bbox_width_norm": bbox_width / width,
        "bbox_height_norm": bbox_height / height,
        "bbox_aspect_ratio": bbox_width / bbox_height,

        # Position
        "centroid_x_norm": centroid_x / width,
        "centroid_y_norm": centroid_y / height,

        # Distance to image frame
        "left_edge_distance_norm": left_distance / width,
        "right_edge_distance_norm": right_distance / width,
        "top_edge_distance_norm": top_distance / height,
        "bottom_edge_distance_norm": bottom_distance / height,
        "min_edge_distance_norm": min(
            left_distance / width,
            right_distance / width,
            top_distance / height,
            bottom_distance / height,
        ),

        # Boundary contact
        "boundary_pixels": boundary_pixels,
        "boundary_touching_ratio": (
            boundary_on_frame / boundary_pixels
            if boundary_pixels > 0 else 0.0
        ),
        "touches_left": x_min == 0,
        "touches_right": x_max == width - 1,
        "touches_top": y_min == 0,
        "touches_bottom": y_max == height - 1,
        "touches_any_edge": (
            x_min == 0
            or x_max == width - 1
            or y_min == 0
            or y_max == height - 1
        ),
    }


def analyze_dataset(
    name: str,
    image_dir: Path,
    mask_dir: Path,
):
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

    images = find_files(image_dir, IMAGE_EXTENSIONS)
    masks = find_files(mask_dir, MASK_EXTENSIONS)

    image_keys = set(images)
    mask_keys = set(masks)

    missing_masks = sorted(image_keys - mask_keys)
    missing_images = sorted(mask_keys - image_keys)

    if missing_masks or missing_images:
        raise ValueError(
            f"[{name}] Image-mask matching failed.\n"
            f"Images without masks: {missing_masks[:10]}\n"
            f"Masks without images: {missing_images[:10]}\n"
            "This script expects matching filename stems."
        )

    rows = []
    duplicate_rows = []
    seen_hashes = {}

    for key in sorted(image_keys):
        image_path = images[key]
        mask_path = masks[key]

        image = load_grayscale(image_path)
        mask = load_grayscale(mask_path)

        if image.shape != mask.shape:
            raise ValueError(
                f"Image-mask size mismatch for {key}: "
                f"{image.shape} vs {mask.shape}"
            )

        image_hash = sha256_file(image_path)

        # Exclude exact duplicate images from the primary statistics.
        if image_hash in seen_hashes:
            duplicate_rows.append({
                "dataset": name,
                "image": str(image_path),
                "duplicate_of": seen_hashes[image_hash],
            })
            continue

        seen_hashes[image_hash] = str(image_path)

        metrics = calculate_framing(mask)

        rows.append({
            "dataset": name,
            "sample_id": key,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            **metrics,
        })

    return rows, duplicate_rows, {
        "dataset": name,
        "total_matched_pairs": len(image_keys),
        "unique_images_analyzed": len(rows),
        "exact_duplicate_images_excluded": len(duplicate_rows),
        "missing_masks": len(missing_masks),
        "missing_images": len(missing_images),
    }


def build_summary(df: pd.DataFrame) -> dict:
    metrics = [
        "tongue_area_ratio",
        "bbox_width_norm",
        "bbox_height_norm",
        "bbox_aspect_ratio",
        "centroid_x_norm",
        "centroid_y_norm",
        "left_edge_distance_norm",
        "right_edge_distance_norm",
        "top_edge_distance_norm",
        "bottom_edge_distance_norm",
        "min_edge_distance_norm",
        "boundary_touching_ratio",
    ]

    summary = {}

    for dataset, group in df.groupby("dataset"):
        dataset_summary = {
            "n": int(len(group)),
            "metrics": {},
            "edge_contact_rate": {},
        }

        for metric in metrics:
            values = group[metric].dropna()

            dataset_summary["metrics"][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "median": float(values.median()),
                "p5": float(values.quantile(0.05)),
                "p95": float(values.quantile(0.95)),
            }

        for edge in [
            "touches_left",
            "touches_right",
            "touches_top",
            "touches_bottom",
            "touches_any_edge",
        ]:
            dataset_summary["edge_contact_rate"][edge] = float(
                group[edge].mean()
            )

        summary[dataset] = dataset_summary

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Analyze spatial framing of tongue segmentation datasets."
    )

    parser.add_argument(
        "--dataset",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "IMAGE_DIR", "MASK_DIR"),
        help="Dataset name, image directory and mask directory. "
             "Can be specified multiple times.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/metrics/framing"),
    )

    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_duplicates = []
    dataset_info = []

    for name, image_dir, mask_dir in args.dataset:
        print(f"\nAnalyzing {name}...")

        rows, duplicates, info = analyze_dataset(
            name=name,
            image_dir=Path(image_dir),
            mask_dir=Path(mask_dir),
        )

        all_rows.extend(rows)
        all_duplicates.extend(duplicates)
        dataset_info.append(info)

        print(
            f"  Matched pairs: {info['total_matched_pairs']}\n"
            f"  Unique images analyzed: {info['unique_images_analyzed']}\n"
            f"  Exact duplicates excluded: "
            f"{info['exact_duplicate_images_excluded']}"
        )

    if not all_rows:
        raise RuntimeError("No samples were analyzed.")

    df = pd.DataFrame(all_rows)

    csv_path = args.output / "framing_metrics.csv"
    df.to_csv(csv_path, index=False)

    duplicate_path = args.output / "framing_duplicates.csv"
    pd.DataFrame(all_duplicates).to_csv(duplicate_path, index=False)

    result = {
        "dataset_info": dataset_info,
        "summary": build_summary(df),
    }

    json_path = args.output / "framing_summary.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print("\n=== FRAMING ANALYSIS COMPLETE ===")
    print(f"Metrics CSV : {csv_path}")
    print(f"Summary JSON: {json_path}")
    print(f"Duplicates  : {duplicate_path}")

    print("\n=== DATASET SUMMARY ===")

    for name, group in df.groupby("dataset"):
        print(f"\n{name} (n={len(group)})")
        print(
            group[
                [
                    "tongue_area_ratio",
                    "bbox_aspect_ratio",
                    "centroid_x_norm",
                    "centroid_y_norm",
                    "min_edge_distance_norm",
                    "boundary_touching_ratio",
                ]
            ].describe().loc[["mean", "50%", "std"]].round(4)
        )


if __name__ == "__main__":
    main()
