#!/usr/bin/env python3
"""Audit Ultralytics run arguments used by one or more result CSV files.

Example:
python audit_training_manifest.py --results /root/autodl-tmp/yolo26_fixed_seed_results.csv /root/autodl-tmp/cross_arch_fixed_seed_results_final_24.csv --out /root/autodl-tmp/pku_run_manifest

The script reads each checkpoint run directory args.yaml, writes a
machine-readable manifest and a Markdown protocol comparison. It does not
modify checkpoints or result CSV files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

FIELDS = [
    "model", "data", "imgsz", "epochs", "patience", "batch", "optimizer",
    "lr0", "lrf", "warmup_epochs", "mosaic", "mixup", "seed",
    "deterministic", "pretrained", "amp", "workers", "device", "fraction",
]


def parse_args_yaml(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.lstrip().startswith("#") or ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            values[key] = value
    return values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(paths: List[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for source in paths:
        with source.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") and row["status"] != "trained":
                    continue
                row["_results_csv"] = str(source)
                rows.append(row)
    dedup = {}
    for row in rows:
        key = (row.get("model", ""), row.get("imgsz", ""), row.get("seed", ""))
        dedup[key] = row
    return [dedup[key] for key in sorted(dedup)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", required=True, help="Result CSV files.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument(
        "--hash-checkpoints",
        action="store_true",
        help="Also compute SHA-256 for each best.pt (slower but recommended).",
    )
    args = parser.parse_args()

    sources = [Path(value).expanduser().resolve() for value in args.results]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise SystemExit("Missing result CSV(s):\n  " + "\n  ".join(missing))

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(sources)
    if not rows:
        raise SystemExit("No trained rows were found.")

    manifest: List[Dict[str, str]] = []
    for row in rows:
        checkpoint = Path(row.get("checkpoint", "")).expanduser()
        run_dir = checkpoint.parent.parent if checkpoint.name else Path()
        arg_file = run_dir / "args.yaml"
        run_args = parse_args_yaml(arg_file)
        record = {
            "results_csv": row["_results_csv"],
            "result_model": row.get("model", ""),
            "result_imgsz": row.get("imgsz", ""),
            "result_seed": row.get("seed", ""),
            "checkpoint": str(checkpoint),
            "checkpoint_exists": str(checkpoint.is_file()).lower(),
            "checkpoint_sha256": sha256(checkpoint) if args.hash_checkpoints and checkpoint.is_file() else "",
            "run_dir": str(run_dir),
            "args_yaml": str(arg_file),
            "args_yaml_exists": str(arg_file.is_file()).lower(),
        }
        for field in FIELDS:
            record["arg_" + field] = run_args.get(field, "")
        manifest.append(record)

    manifest_path = out / "run_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    groups = defaultdict(list)
    for record in manifest:
        groups[record["result_model"]].append(record)

    ignored = {"arg_imgsz", "arg_seed", "arg_model"}
    report = [
        "# PKU Training-Protocol Manifest",
        "",
        "Result rows analysed: " + str(len(manifest)),
        "Source CSV files: " + ", ".join(str(path) for path in sources),
        "args.yaml captures run configuration but normally does not record the Ultralytics package version; verify that separately from each saved log.",
        "",
        "## Checkpoint availability",
        "",
    ]
    missing_ckpt = [record for record in manifest if record["checkpoint_exists"] != "true"]
    missing_args = [record for record in manifest if record["args_yaml_exists"] != "true"]
    report += [
        "Missing checkpoint files: " + str(len(missing_ckpt)),
        "Missing args.yaml files: " + str(len(missing_args)),
        "",
        "## Per-model protocol comparison",
        "",
    ]

    for model, records in sorted(groups.items()):
        report += ["### " + model, "", "Rows: " + str(len(records)), ""]
        conflicts = []
        for field in ["arg_" + name for name in FIELDS]:
            if field in ignored:
                continue
            values = sorted({record[field] for record in records if record[field] != ""})
            if len(values) > 1:
                conflicts.append((field.replace("arg_", "", 1), values))
        if conflicts:
            report.append("Configuration values requiring review:")
            for field, values in conflicts:
                report.append("- " + field + ": " + ", ".join(values))
        else:
            report.append("No differing non-resolution/non-seed values were found among available args.yaml files.")
        report.append("")

    report += [
        "## Manual checks before retaining manuscript protocol wording",
        "",
        "1. Every Table I/Fig. 1 checkpoint exists and has args.yaml.",
        "2. Within each model, fields above match except imgsz, seed, run name, and save directory.",
        "3. Model initialization is comparable across all seeds.",
        "4. Saved logs establish package versions for each experiment family.",
        "5. Archive this manifest with the submission materials.",
        "",
        "Machine-readable detail: " + manifest_path.name,
    ]
    report_path = out / "protocol_comparison.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("Manifest:", manifest_path)
    print("Report:", report_path)
    print("Rows:", len(manifest))
    print("Missing checkpoints:", len(missing_ckpt))
    print("Missing args.yaml:", len(missing_args))


if __name__ == "__main__":
    main()
