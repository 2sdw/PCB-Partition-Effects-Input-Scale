#!/usr/bin/env python3
"""Audit PKU split integrity and recompute defect-scale statistics.

The script is intentionally dependency-light: Pillow is the only non-standard
dependency. It never modifies the dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ImageRecord:
    split: str
    path: Path
    label_path: Path
    width: int
    height: int
    file_sha256: str
    pixel_sha256: str
    dhash: int


def percentile(values: list[float], q: float) -> float:
    """Return a linearly interpolated percentile for q in [0, 1]."""
    if not values:
        raise ValueError("Cannot compute a percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": min(values),
        "p01": percentile(values, 0.01),
        "p05": percentile(values, 0.05),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_digest(image: Image.Image) -> str:
    normalized = ImageOps.exif_transpose(image).convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{normalized.width}x{normalized.height}|RGB|".encode("ascii"))
    digest.update(normalized.tobytes())
    return digest.hexdigest()


def difference_hash(image: Image.Image, hash_size: int = 8) -> int:
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = list(gray.getdata())
    value = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for column in range(hash_size):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def locate_split_dirs(dataset: Path, split: str) -> tuple[Path | None, Path | None]:
    candidates = [
        (dataset / "images" / split, dataset / "labels" / split),
        (dataset / split / "images", dataset / split / "labels"),
        (dataset / ("valid" if split == "val" else split) / "images",
         dataset / ("valid" if split == "val" else split) / "labels"),
    ]
    for image_dir, label_dir in candidates:
        if image_dir.is_dir() and label_dir.is_dir():
            return image_dir, label_dir
    return None, None


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def corresponding_label(image_path: Path, image_dir: Path, label_dir: Path) -> Path:
    relative = image_path.relative_to(image_dir).with_suffix(".txt")
    return label_dir / relative


def parse_yolo_boxes(
    label_path: Path,
    image_width: int,
    image_height: int,
) -> list[dict[str, float | int]]:
    boxes: list[dict[str, float | int]] = []
    if not label_path.exists():
        return boxes
    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) < 5:
            raise ValueError(f"Malformed YOLO label: {label_path}:{line_number}: {raw_line!r}")
        class_id = int(float(fields[0]))
        width_px = float(fields[3]) * image_width
        height_px = float(fields[4]) * image_height
        if width_px <= 0 or height_px <= 0:
            raise ValueError(f"Non-positive box: {label_path}:{line_number}")
        boxes.append(
            {
                "class_id": class_id,
                "width_px": width_px,
                "height_px": height_px,
                "short_side_px": min(width_px, height_px),
                "long_side_px": max(width_px, height_px),
                "area_px2": width_px * height_px,
                "area_equiv_px": math.sqrt(width_px * height_px),
                "aspect_ratio": max(width_px, height_px) / min(width_px, height_px),
            }
        )
    return boxes


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cross_split_groups(records: list[ImageRecord], attribute: str) -> list[list[ImageRecord]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[str(getattr(record, attribute))].append(record)
    return [
        group for group in grouped.values()
        if len({record.split for record in group}) > 1
    ]


def group_rows(groups: list[list[ImageRecord]], match_type: str) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for group_index, group in enumerate(groups, 1):
        for record in group:
            rows.append(
                {
                    "match_type": match_type,
                    "group_id": group_index,
                    "split": record.split,
                    "image": str(record.path),
                    "width": record.width,
                    "height": record.height,
                }
            )
    return rows


def near_duplicate_candidates(
    records: list[ImageRecord],
    max_distance: int,
    maximum_rows: int,
) -> tuple[list[dict[str, str | int]], bool]:
    """Find cross-split dHash neighbors using 4x16-bit band indexing."""
    by_split = {split: [r for r in records if r.split == split] for split in SPLITS}
    rows: list[dict[str, str | int]] = []
    seen: set[tuple[str, str]] = set()
    truncated = False
    for left_split, right_split in (("train", "val"), ("train", "test"), ("val", "test")):
        index: dict[tuple[int, int], list[ImageRecord]] = defaultdict(list)
        for record in by_split[right_split]:
            for band in range(4):
                index[(band, (record.dhash >> (band * 16)) & 0xFFFF)].append(record)
        for left in by_split[left_split]:
            candidates: dict[Path, ImageRecord] = {}
            for band in range(4):
                key = (band, (left.dhash >> (band * 16)) & 0xFFFF)
                for right in index.get(key, []):
                    candidates[right.path] = right
            for right in candidates.values():
                pair = (str(left.path), str(right.path))
                if pair in seen:
                    continue
                seen.add(pair)
                distance = (left.dhash ^ right.dhash).bit_count()
                if distance <= max_distance:
                    rows.append(
                        {
                            "split_a": left.split,
                            "image_a": str(left.path),
                            "split_b": right.split,
                            "image_b": str(right.path),
                            "dhash_distance": distance,
                            "same_dimensions": int(
                                left.width == right.width and left.height == right.height
                            ),
                        }
                    )
                    if len(rows) >= maximum_rows:
                        truncated = True
                        return rows, truncated
    rows.sort(key=lambda row: (int(row["dhash_distance"]), str(row["image_a"])))
    return rows, truncated


def formula_values(scale: float, stride: float, defect_size: float) -> dict[str, float]:
    return {
        "two_cell_screen": 2.0 * stride * scale / defect_size,
        "four_cell_anchor": 4.0 * stride * scale / defect_size,
        "six_cell_anchor": 6.0 * stride * scale / defect_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit YOLO split integrity and defect-scale definitions without modifying data."
    )
    parser.add_argument("--dataset", type=Path, default=Path("/root/autodl-tmp/pku_pcb_yolo"))
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/pku_integrity_audit"))
    parser.add_argument("--stride", type=float, default=8.0)
    parser.add_argument(
        "--reference-scale",
        type=float,
        default=None,
        help="Reference input scale W_scale. Defaults to median image long side in the training split.",
    )
    parser.add_argument("--dhash-distance", type=int, default=2)
    parser.add_argument("--max-near-pairs", type=int, default=5000)
    parser.add_argument(
        "--group-regex",
        default=None,
        help="Optional regex applied to each filename; capture group 1 is treated as source-image ID.",
    )
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    records: list[ImageRecord] = []
    box_rows: list[dict[str, str | float | int]] = []
    split_inventory: dict[str, dict[str, int | str]] = {}
    missing_labels: list[dict[str, str]] = []
    malformed: list[str] = []

    for split in SPLITS:
        image_dir, label_dir = locate_split_dirs(dataset, split)
        if image_dir is None or label_dir is None:
            split_inventory[split] = {"status": "not_found", "images": 0, "boxes": 0}
            continue
        paths = image_files(image_dir)
        split_box_count = 0
        for image_path in paths:
            label_path = corresponding_label(image_path, image_dir, label_dir)
            if not label_path.exists():
                missing_labels.append({"split": split, "image": str(image_path)})
            try:
                with Image.open(image_path) as opened:
                    image = ImageOps.exif_transpose(opened)
                    width, height = image.size
                    record = ImageRecord(
                        split=split,
                        path=image_path,
                        label_path=label_path,
                        width=width,
                        height=height,
                        file_sha256=digest_file(image_path),
                        pixel_sha256=pixel_digest(image),
                        dhash=difference_hash(image),
                    )
                records.append(record)
                boxes = parse_yolo_boxes(label_path, width, height)
                for box_index, box in enumerate(boxes):
                    box_rows.append(
                        {
                            "split": split,
                            "image": str(image_path),
                            "box_index": box_index,
                            **box,
                        }
                    )
                split_box_count += len(boxes)
            except Exception as exc:  # continue auditing the remaining files
                malformed.append(f"{image_path}: {type(exc).__name__}: {exc}")
        split_inventory[split] = {
            "status": "found",
            "image_dir": str(image_dir),
            "label_dir": str(label_dir),
            "images": len(paths),
            "boxes": split_box_count,
        }

    if not records:
        raise SystemExit(f"No images found below {dataset}")

    train_records = [record for record in records if record.split == "train"]
    if not train_records:
        raise SystemExit("Training split not found; cannot compute training-only calibration statistics")

    reference_scale = args.reference_scale or statistics.median(
        max(record.width, record.height) for record in train_records
    )
    metrics = ("short_side_px", "area_equiv_px", "long_side_px", "area_px2", "aspect_ratio")
    scale_summary: dict[str, dict[str, dict[str, float | int]]] = {}
    for split in SPLITS:
        scale_summary[split] = {}
        split_rows = [row for row in box_rows if row["split"] == split]
        for metric in metrics:
            scale_summary[split][metric] = summarize([float(row[metric]) for row in split_rows])

    train_short = [float(row["short_side_px"]) for row in box_rows if row["split"] == "train"]
    train_equiv = [float(row["area_equiv_px"]) for row in box_rows if row["split"] == "train"]
    calibration = {
        "reference_scale_px": reference_scale,
        "stride": args.stride,
        "worst_case_short_side_min": {
            "defect_size_px": min(train_short),
            **formula_values(reference_scale, args.stride, min(train_short)),
        },
        "robust_short_side_p01": {
            "defect_size_px": percentile(train_short, 0.01),
            **formula_values(reference_scale, args.stride, percentile(train_short, 0.01)),
        },
        "robust_short_side_p05": {
            "defect_size_px": percentile(train_short, 0.05),
            **formula_values(reference_scale, args.stride, percentile(train_short, 0.05)),
        },
        "typical_area_equivalent_median": {
            "defect_size_px": statistics.median(train_equiv),
            **formula_values(reference_scale, args.stride, statistics.median(train_equiv)),
        },
    }

    file_duplicate_groups = cross_split_groups(records, "file_sha256")
    pixel_duplicate_groups = cross_split_groups(records, "pixel_sha256")
    near_rows, near_truncated = near_duplicate_candidates(
        records, args.dhash_distance, args.max_near_pairs
    )

    basename_groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        basename_groups[record.path.name.lower()].append(record)
    basename_leaks = [
        group for group in basename_groups.values()
        if len({record.split for record in group}) > 1
    ]

    source_group_rows: list[dict[str, str]] = []
    source_group_leaks = 0
    if args.group_regex:
        compiled = re.compile(args.group_regex)
        grouped_sources: dict[str, list[ImageRecord]] = defaultdict(list)
        for record in records:
            match = compiled.search(record.path.name)
            if match:
                grouped_sources[match.group(1)].append(record)
        for source_id, group in grouped_sources.items():
            splits = sorted({record.split for record in group})
            if len(splits) > 1:
                source_group_leaks += 1
                for record in group:
                    source_group_rows.append(
                        {
                            "source_id": source_id,
                            "splits": ";".join(splits),
                            "split": record.split,
                            "image": str(record.path),
                        }
                    )

    duplicate_rows = (
        group_rows(file_duplicate_groups, "identical_file_bytes")
        + group_rows(pixel_duplicate_groups, "identical_decoded_pixels")
        + group_rows(basename_leaks, "same_basename")
    )
    write_csv(
        out / "cross_split_exact_matches.csv",
        duplicate_rows,
        ["match_type", "group_id", "split", "image", "width", "height"],
    )
    write_csv(
        out / "cross_split_near_duplicate_candidates.csv",
        near_rows,
        ["split_a", "image_a", "split_b", "image_b", "dhash_distance", "same_dimensions"],
    )
    write_csv(
        out / "box_measurements.csv",
        box_rows,
        [
            "split", "image", "box_index", "class_id", "width_px", "height_px",
            "short_side_px", "long_side_px", "area_px2", "area_equiv_px", "aspect_ratio",
        ],
    )
    write_csv(out / "missing_labels.csv", missing_labels, ["split", "image"])
    if args.group_regex:
        write_csv(
            out / "cross_split_source_groups.csv",
            source_group_rows,
            ["source_id", "splits", "split", "image"],
        )

    report = {
        "dataset": str(dataset),
        "split_inventory": split_inventory,
        "missing_label_count": len(missing_labels),
        "malformed_file_count": len(malformed),
        "malformed_files": malformed[:100],
        "scale_summary": scale_summary,
        "training_only_calibration": calibration,
        "integrity_audit": {
            "cross_split_identical_file_groups": len(file_duplicate_groups),
            "cross_split_identical_pixel_groups": len(pixel_duplicate_groups),
            "cross_split_same_basename_groups": len(basename_leaks),
            "cross_split_near_duplicate_candidate_pairs": len(near_rows),
            "near_duplicate_output_truncated": near_truncated,
            "dhash_max_distance": args.dhash_distance,
            "source_group_regex": args.group_regex,
            "cross_split_source_group_count": source_group_leaks,
            "warning": (
                "A clean hash audit does not prove source-level independence. If 10,668 crops were "
                "derived from fewer original PCB images, original-image or PCB identifiers are still "
                "required for a definitive grouped-split audit."
            ),
        },
    }
    (out / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "PKU DATASET INTEGRITY AND SCALE AUDIT",
        "=" * 72,
        f"Dataset: {dataset}",
        f"Reference scale: {reference_scale:.3f} px; stride: {args.stride:g}",
        "",
        "Split inventory:",
    ]
    for split in SPLITS:
        item = split_inventory[split]
        lines.append(f"  {split:>5}: images={item.get('images', 0)}, boxes={item.get('boxes', 0)}, status={item['status']}")
    lines.extend(
        [
            "",
            "Training-only defect scales:",
            f"  short side min : {min(train_short):.4f} px",
            f"  short side p01 : {percentile(train_short, 0.01):.4f} px",
            f"  short side p05 : {percentile(train_short, 0.05):.4f} px",
            f"  short side med : {statistics.median(train_short):.4f} px",
            f"  sqrt(area) med : {statistics.median(train_equiv):.4f} px",
            "",
            "Two-cell lower screens:",
            f"  literal short-side minimum : {calibration['worst_case_short_side_min']['two_cell_screen']:.2f} px",
            f"  short-side 1st percentile  : {calibration['robust_short_side_p01']['two_cell_screen']:.2f} px",
            f"  short-side 5th percentile  : {calibration['robust_short_side_p05']['two_cell_screen']:.2f} px",
            "",
            "Typical sqrt(area)-anchored 4--6 bracket:",
            f"  [{calibration['typical_area_equivalent_median']['four_cell_anchor']:.2f}, "
            f"{calibration['typical_area_equivalent_median']['six_cell_anchor']:.2f}] px",
            "",
            "Cross-split audit:",
            f"  identical file groups      : {len(file_duplicate_groups)}",
            f"  identical decoded-pixel groups: {len(pixel_duplicate_groups)}",
            f"  same-basename groups       : {len(basename_leaks)}",
            f"  dHash candidate pairs (distance <= {args.dhash_distance}): {len(near_rows)}",
            f"  source-ID groups crossing splits: {source_group_leaks if args.group_regex else 'not checked (no --group-regex)'}",
            "",
            "IMPORTANT: a clean hash audit is not proof of source-level independence.",
            "A definitive audit requires the original PCB/image/template identifier for every crop.",
            f"Detailed artifacts: {out}",
        ]
    )
    text_report = "\n".join(lines) + "\n"
    (out / "audit_summary.txt").write_text(text_report, encoding="utf-8")
    print(text_report)


if __name__ == "__main__":
    main()
