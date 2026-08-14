#!/usr/bin/env python3
"""Inspect whether filename-derived PKU source families cross dataset splits."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
AUGMENT_PREFIXES = (
    re.compile(r"^rotation_(?:90|180|270)_", re.IGNORECASE),
    re.compile(r"^l_", re.IGNORECASE),
)


def locate_images(dataset: Path, split: str) -> Path | None:
    candidates = (
        dataset / "images" / split,
        dataset / split / "images",
        dataset / ("valid" if split == "val" else split) / "images",
    )
    return next((path for path in candidates if path.is_dir()), None)


def normalize_name(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_600"):
        stem = stem[:-4]
    changed = True
    while changed:
        changed = False
        for pattern in AUGMENT_PREFIXES:
            updated = pattern.sub("", stem)
            if updated != stem:
                stem = updated
                changed = True
    return stem


def candidate_keys(path: Path) -> dict[str, str]:
    normalized = normalize_name(path)
    tokens = normalized.split("_")
    keys = {"normalized_full_name": normalized}
    if len(tokens) >= 2:
        keys["first_two_tokens"] = "_".join(tokens[:2])
    if len(tokens) >= 3:
        keys["first_three_tokens"] = "_".join(tokens[:3])
    if len(tokens) >= 5 and tokens[-1].isdigit():
        keys["drop_final_instance_token"] = "_".join(tokens[:-1])
    if len(tokens) >= 6 and tokens[-1].isdigit() and tokens[-2].isdigit():
        keys["drop_final_two_numeric_tokens"] = "_".join(tokens[:-2])
    return keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("/root/autodl-tmp/pku_pcb_yolo"))
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/pku_source_group_audit"))
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, str]] = []
    for split in SPLITS:
        image_dir = locate_images(dataset, split)
        if image_dir is None:
            continue
        for path in sorted(image_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            row = {"split": split, "image": str(path), "filename": path.name}
            row.update(candidate_keys(path))
            records.append(row)

    key_types = sorted({key for row in records for key in row if key not in {"split", "image", "filename"}})
    detail_rows: list[dict[str, str | int]] = []
    summary: dict[str, dict[str, int | float]] = {}

    for key_type in key_types:
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in records:
            if row.get(key_type):
                grouped[row[key_type]].append(row)
        cross = {
            key: rows for key, rows in grouped.items()
            if len({row["split"] for row in rows}) > 1
        }
        affected = {row["image"] for rows in cross.values() for row in rows}
        split_counts = Counter(row["split"] for rows in cross.values() for row in rows)
        summary[key_type] = {
            "total_groups": len(grouped),
            "cross_split_groups": len(cross),
            "cross_split_fraction": len(cross) / len(grouped) if grouped else 0.0,
            "affected_images": len(affected),
            "affected_train_images": split_counts["train"],
            "affected_val_images": split_counts["val"],
            "affected_test_images": split_counts["test"],
        }
        for group_id, (key, rows) in enumerate(sorted(cross.items()), 1):
            splits = sorted({row["split"] for row in rows})
            for row in rows:
                detail_rows.append(
                    {
                        "key_type": key_type,
                        "group_id": group_id,
                        "source_key": key,
                        "splits": ";".join(splits),
                        "group_size": len(rows),
                        "split": row["split"],
                        "filename": row["filename"],
                        "image": row["image"],
                    }
                )

    with (out / "cross_split_source_groups.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["key_type", "group_id", "source_key", "splits", "group_size", "split", "filename", "image"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    (out / "source_group_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "PKU FILENAME-DERIVED SOURCE-GROUP AUDIT",
        "=" * 72,
        f"Dataset: {dataset}",
        f"Images: {len(records)}",
        "",
        "These are candidate grouping rules, not confirmed PCB identifiers.",
        "The correct rule must be matched to the dataset-generation documentation.",
        "",
    ]
    for key_type in key_types:
        item = summary[key_type]
        lines.extend(
            [
                f"[{key_type}]",
                f"  groups: {item['total_groups']}",
                f"  groups crossing splits: {item['cross_split_groups']} "
                f"({100 * float(item['cross_split_fraction']):.2f}%)",
                f"  affected images train/val/test: "
                f"{item['affected_train_images']}/{item['affected_val_images']}/{item['affected_test_images']}",
                "",
            ]
        )
    lines.append(f"Details: {out / 'cross_split_source_groups.csv'}")
    report = "\n".join(lines) + "\n"
    (out / "source_group_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
