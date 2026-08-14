#!/usr/bin/env python3
"""Build a deterministic image-random control matched to the retained board-grouped PKU subset."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path

NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
COUNTS = {"train": 6360, "val": 535, "test": 528}
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
BOARD_RE = re.compile(r"(light_\d{2})(?:_|$)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True,
                   help="Existing canonical board-grouped dataset.")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260728)
    return p.parse_args()


def link_or_copy(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def main():
    args = parse_args()
    if args.target.exists():
        raise SystemExit(f"Refusing to overwrite existing target: {args.target}")

    records = []
    for old_split in COUNTS:
        image_dir = args.source / "images" / old_split
        label_dir = args.source / "labels" / old_split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise SystemExit(f"Missing source split directories: {old_split}")
        for image in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in EXTS):
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise SystemExit(f"Missing label: {label}")
            class_ids = sorted({int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()})
            if not class_ids:
                raise SystemExit(f"Empty label: {label}")
            board = BOARD_RE.search(image.name)
            records.append({
                "source_split": old_split,
                "image": image,
                "label": label,
                "board_id": board.group(1) if board else "unparsed",
                "class_ids": ";".join(map(str, class_ids)),
            })

    if len(records) != sum(COUNTS.values()):
        raise SystemExit(f"Expected {sum(COUNTS.values())} retained records, found {len(records)}")
    names = [r["image"].name for r in records]
    if len(set(names)) != len(names):
        raise SystemExit("Image filenames are not unique; refusing a collision-prone materialization.")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    cursor = 0
    for split, n in COUNTS.items():
        for record in records[cursor:cursor + n]:
            record["target_split"] = split
        cursor += n

    args.target.mkdir(parents=True)
    for split in COUNTS:
        (args.target / "images" / split).mkdir(parents=True)
        (args.target / "labels" / split).mkdir(parents=True)

    manifest = []
    for r in records:
        split = r["target_split"]
        dst_image = args.target / "images" / split / r["image"].name
        dst_label = args.target / "labels" / split / r["label"].name
        mode = link_or_copy(r["image"], dst_image)
        link_or_copy(r["label"], dst_label)
        manifest.append({
            "target_split": split, "source_split": r["source_split"],
            "filename": r["image"].name, "board_id": r["board_id"],
            "class_ids": r["class_ids"], "materialization": mode,
        })

    with (args.target / "image_random_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)

    summary = {"design": "deterministic image-level random control matched to the canonical board-grouped subset",
               "seed": args.seed, "total_images": len(records), "target_counts": COUNTS,
               "splits": {}}
    for split in COUNTS:
        subset = [r for r in manifest if r["target_split"] == split]
        boards = Counter(r["board_id"] for r in subset)
        classes = Counter(int(c) for r in subset for c in r["class_ids"].split(";"))
        summary["splits"][split] = {"images": len(subset), "source_board_groups": dict(sorted(boards.items())),
                                    "class_image_counts": {NAMES[k]: v for k, v in sorted(classes.items())}}
    (args.target / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.target / "split_summary.txt").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.target / "data.yaml").write_text(
        f"path: {args.target}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n" +
        "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES)), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Created: {args.target}")


if __name__ == "__main__":
    main()