#!/usr/bin/env python3
"""Build a board-independent split for the 10,668-image PKU derivative.

The official dataset paper states that the original images originate from ten
standard template boards. In the audited derivative, normalized filenames begin
with light_01 through light_10; this prefix is treated as the board identifier.

All crops and augmentations from one board are assigned to one split. Exact
pixel duplicates are quarantined, and validation/test contain canonical images
only unless --keep-augmented-eval is explicitly requested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SOURCE_SPLITS = ("train", "val", "test")
AUGMENT_PATTERNS = (
    re.compile(r"^rotation_(?:90|180|270)_", re.IGNORECASE),
    re.compile(r"^l_", re.IGNORECASE),
)


@dataclass
class Record:
    source_split: str
    image: Path
    label: Path
    board_group: str
    source_image_group: str
    class_id: int
    canonical: bool
    pixel_hash: str = ""
    excluded_reason: str = ""
    target_split: str = ""


def locate_dirs(dataset: Path, split: str) -> tuple[Path | None, Path | None]:
    candidates = (
        (dataset / "images" / split, dataset / "labels" / split),
        (dataset / split / "images", dataset / split / "labels"),
        (
            dataset / ("valid" if split == "val" else split) / "images",
            dataset / ("valid" if split == "val" else split) / "labels",
        ),
    )
    return next(
        ((images, labels) for images, labels in candidates if images.is_dir() and labels.is_dir()),
        (None, None),
    )


def normalized_stem(path: Path) -> tuple[str, bool]:
    stem = path.stem
    if stem.endswith("_600"):
        stem = stem[:-4]
    canonical = True
    changed = True
    while changed:
        changed = False
        for pattern in AUGMENT_PATTERNS:
            updated = pattern.sub("", stem)
            if updated != stem:
                canonical = False
                stem = updated
                changed = True
    return stem, canonical


def infer_groups(path: Path) -> tuple[str, str, bool]:
    stem, canonical = normalized_stem(path)
    tokens = stem.split("_")
    if len(tokens) < 6 or tokens[0].lower() != "light" or not tokens[1].isdigit():
        raise ValueError(f"Cannot infer board ID from filename: {path.name}")
    if not tokens[-1].isdigit():
        raise ValueError(f"Cannot infer source-image family from filename: {path.name}")
    board = f"light_{int(tokens[1]):02d}"
    source_image = "_".join(tokens[:-1])
    return board, source_image, canonical


def read_class_id(label: Path) -> int:
    lines = [line.strip() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty label file: {label}")
    classes = {int(float(line.split()[0])) for line in lines}
    if len(classes) != 1:
        raise ValueError(f"Expected one class per patch, found {classes}: {label}")
    return next(iter(classes))


def decoded_pixel_hash(path: Path) -> str:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        digest = hashlib.sha256()
        digest.update(f"{image.width}x{image.height}|RGB|".encode("ascii"))
        digest.update(image.tobytes())
    return digest.hexdigest()


def label_signature(label: Path) -> tuple[tuple[str, ...], ...]:
    rows = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        fields = line.strip().split()
        if fields:
            rows.append(tuple(fields[:5]))
    return tuple(sorted(rows))


def allocation_score(
    records: list[Record],
    assignment: dict[str, str],
    ratios: dict[str, float],
) -> float:
    # Canonical records define the evaluation distribution; augmented records
    # remain available only for boards assigned to training.
    canonical = [record for record in records if record.canonical]
    total_by_class = Counter(record.class_id for record in canonical)
    total = len(canonical)
    counts = Counter((assignment[record.board_group], record.class_id) for record in canonical)
    split_totals = Counter(assignment[record.board_group] for record in canonical)

    score = 0.0
    for split, ratio in ratios.items():
        score += ((split_totals[split] / total) - ratio) ** 2
        for class_id, class_total in total_by_class.items():
            score += ((counts[(split, class_id)] / class_total) - ratio) ** 2
    return score


def allocate_boards(
    records: list[Record],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[dict[str, str], float]:
    boards = sorted({record.board_group for record in records})
    n = len(boards)
    n_train = max(1, round(n * train_ratio))
    n_val = max(1, round(n * val_ratio))
    n_test = n - n_train - n_val
    if n_test < 1:
        raise ValueError("Board ratios leave no independent test board")

    ratios = {
        "train": n_train / n,
        "val": n_val / n,
        "test": n_test / n,
    }
    best: tuple[float, str, dict[str, str]] | None = None
    for val_tuple in itertools.combinations(boards, n_val):
        remaining = [board for board in boards if board not in val_tuple]
        for test_tuple in itertools.combinations(remaining, n_test):
            val_set = set(val_tuple)
            test_set = set(test_tuple)
            assignment = {
                board: "val" if board in val_set else "test" if board in test_set else "train"
                for board in boards
            }
            score = allocation_score(records, assignment, ratios)
            tie_key = hashlib.sha256(
                f"{seed}|{','.join(val_tuple)}|{','.join(test_tuple)}".encode("utf-8")
            ).hexdigest()
            candidate = (score, tie_key, assignment)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
    if best is None:
        raise RuntimeError("No board assignment was generated")
    return best[2], best[0]


def link_or_copy(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(source, target)
            return
        except OSError:
            shutil.copy2(source, target)
            return
    if mode == "symlink":
        target.symlink_to(source.resolve())
        return
    shutil.copy2(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("/root/autodl-tmp/pku_pcb_yolo"))
    parser.add_argument("--target", type=Path, default=Path("/root/autodl-tmp/pku_pcb_yolo_board_grouped"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    parser.add_argument("--keep-augmented-eval", action="store_true")
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise SystemExit("Ratios must be positive and train_ratio + val_ratio < 1")

    source = args.source.resolve()
    target = args.target.resolve()
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"Target already exists and is not empty: {target}")
    target.mkdir(parents=True, exist_ok=True)

    records: list[Record] = []
    for split in SOURCE_SPLITS:
        image_dir, label_dir = locate_dirs(source, split)
        if image_dir is None or label_dir is None:
            raise SystemExit(f"Could not locate {split} images/labels below {source}")
        for image in sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            label = label_dir / image.relative_to(image_dir).with_suffix(".txt")
            if not label.exists():
                raise SystemExit(f"Missing label for {image}: expected {label}")
            board, source_image, canonical = infer_groups(image)
            records.append(
                Record(
                    source_split=split,
                    image=image,
                    label=label,
                    board_group=board,
                    source_image_group=source_image,
                    class_id=read_class_id(label),
                    canonical=canonical,
                )
            )

    boards = sorted({record.board_group for record in records})
    if boards != [f"light_{index:02d}" for index in range(1, 11)]:
        raise SystemExit(f"Expected light_01 through light_10, found: {boards}")

    print(f"Hashing {len(records)} decoded images for exact-duplicate quarantine...")
    by_hash: dict[str, list[Record]] = defaultdict(list)
    for index, record in enumerate(records, 1):
        record.pixel_hash = decoded_pixel_hash(record.image)
        by_hash[record.pixel_hash].append(record)
        if index % 1000 == 0:
            print(f"  hashed {index}/{len(records)}")

    duplicate_groups = {digest: rows for digest, rows in by_hash.items() if len(rows) > 1}
    conflicting_duplicate_groups = 0
    for rows in duplicate_groups.values():
        signatures = {label_signature(record.label) for record in rows}
        if len(signatures) > 1:
            conflicting_duplicate_groups += 1
            reason = "pixel_duplicate_with_different_labels"
        else:
            reason = "pixel_duplicate"
        for record in rows:
            record.excluded_reason = reason

    usable = [record for record in records if not record.excluded_reason]
    assignment, balance_score = allocate_boards(usable, args.train_ratio, args.val_ratio, args.seed)

    included = 0
    for record in records:
        if record.excluded_reason:
            continue
        record.target_split = assignment[record.board_group]
        if record.target_split != "train" and not args.keep_augmented_eval and not record.canonical:
            record.excluded_reason = "noncanonical_eval_augmentation"
            continue
        image_target = target / "images" / record.target_split / record.image.name
        label_target = target / "labels" / record.target_split / record.label.name
        if image_target.exists() or label_target.exists():
            raise SystemExit(f"Filename collision in target split: {record.image.name}")
        link_or_copy(record.image, image_target, args.mode)
        link_or_copy(record.label, label_target, args.mode)
        included += 1

    manifest_fields = [
        "source_split", "target_split", "board_group", "source_image_group",
        "class_id", "canonical", "pixel_hash", "excluded_reason",
        "source_image", "source_label",
    ]
    with (target / "group_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "source_split": record.source_split,
                    "target_split": record.target_split,
                    "board_group": record.board_group,
                    "source_image_group": record.source_image_group,
                    "class_id": record.class_id,
                    "canonical": int(record.canonical),
                    "pixel_hash": record.pixel_hash,
                    "excluded_reason": record.excluded_reason,
                    "source_image": str(record.image),
                    "source_label": str(record.label),
                }
            )

    image_counts = Counter(
        record.target_split for record in records if record.target_split and not record.excluded_reason
    )
    class_image_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in records:
        if record.target_split and not record.excluded_reason:
            class_image_counts[str(record.class_id)][record.target_split] += 1

    split_boards: dict[str, list[str]] = defaultdict(list)
    for board, split in assignment.items():
        split_boards[split].append(board)
    for values in split_boards.values():
        values.sort()

    summary = {
        "source_dataset": str(source),
        "target_dataset": str(target),
        "split_seed": args.seed,
        "board_assignment": dict(split_boards),
        "balance_score": balance_score,
        "source_records": len(records),
        "included_images": included,
        "target_image_counts": dict(image_counts),
        "class_image_counts": class_image_counts,
        "exact_pixel_duplicate_groups": len(duplicate_groups),
        "conflicting_exact_duplicate_groups": conflicting_duplicate_groups,
        "excluded_reason_counts": dict(Counter(r.excluded_reason for r in records if r.excluded_reason)),
        "evaluation_policy": "all variants" if args.keep_augmented_eval else "canonical crops only",
        "file_materialization": args.mode,
    }
    (target / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    yaml_text = "\n".join(
        [
            f"path: {target}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "nc: 6",
            "names: ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']",
            "",
        ]
    )
    (target / "data.yaml").write_text(yaml_text, encoding="utf-8")

    lines = [
        "PKU BOARD-INDEPENDENT SPLIT",
        "=" * 72,
        f"Source records: {len(records)}",
        f"Boards train: {', '.join(split_boards['train'])}",
        f"Boards val  : {', '.join(split_boards['val'])}",
        f"Boards test : {', '.join(split_boards['test'])}",
        f"Target images train/val/test: {image_counts['train']}/{image_counts['val']}/{image_counts['test']}",
        f"Exact duplicate groups quarantined: {len(duplicate_groups)}",
        f"Conflicting duplicate groups: {conflicting_duplicate_groups}",
        f"Evaluation policy: {summary['evaluation_policy']}",
        f"Dataset YAML: {target / 'data.yaml'}",
        f"Manifest: {target / 'group_manifest.csv'}",
    ]
    report = "\n".join(lines) + "\n"
    (target / "split_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
