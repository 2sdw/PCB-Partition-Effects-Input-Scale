from __future__ import annotations

"""Evaluate existing PKU YOLO26n weights on the validation split.

No training is performed. The script evaluates the 5 x 5 resolution/seed
matrix, summarizes mean +/- sample standard deviation, and applies the
near-best / lowest-cost resolution-selection rule on validation data.

Example:
  python eval_pku_validation_selection.py --dry-run
  python eval_pku_validation_selection.py --resume
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

DEFAULT_ROOT = Path("/root/autodl-tmp")
DEFAULT_DATA = DEFAULT_ROOT / "pku_pcb_yolo" / "data.yaml"
DEFAULT_OUT = DEFAULT_ROOT / "pku_validation_selection.csv"
DEFAULT_SUMMARY = DEFAULT_ROOT / "pku_validation_selection_summary.csv"
FIELDS = [
    "model", "imgsz", "seed", "checkpoint", "mAP50_val", "mAP50_95_val",
    "precision_val", "recall_val",
]


def log(message: str) -> None:
    print(message, flush=True)


def sample_std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def legacy_candidates(root: Path, resolution: int, seed: int) -> list[Path]:
    """Known locations used by the earlier PKU experiments."""
    runs = root / "runs" / "detect"
    candidates: list[Path] = []

    if seed == 42:
        old_seed42 = {
            640: root / "transformer_v1" / "runs" / "detect" / "baseline"
            / "yolo26n_chip" / "weights" / "best.pt",
            800: root / "transformer_v1" / "runs" / "detect"
            / "exp_e_baseline_800" / "yolo26n_imgsz800" / "weights" / "best.pt",
            960: root / "transformer_v1" / "runs" / "detect" / "res_yolo26n"
            / "yolo26n_960" / "weights" / "best.pt",
        }
        if resolution in old_seed42:
            candidates.append(old_seed42[resolution])

    if resolution in (640, 800, 960) and seed in (123, 456):
        candidates.extend([
            runs / f"multi_seed_{resolution}" / f"yolo26n_{resolution}_s{seed}"
            / "weights" / "best.pt",
            runs / "multi_seed" / f"yolo26n_{resolution}_s{seed}"
            / "weights" / "best.pt",
        ])

    if resolution == 896 and seed in (42, 123, 456):
        candidates.append(
            runs / "multi_res_pku_896" / f"yolo26n_pku_896_s{seed}"
            / "weights" / "best.pt"
        )

    if resolution == 1120 and seed in (42, 123, 456):
        candidates.append(
            runs / "multi_seed_1120" / f"yolo26n_1120_s{seed}"
            / "weights" / "best.pt"
        )

    return candidates


def checkpoint_candidates(root: Path, resolution: int, seed: int) -> list[Path]:
    runs = root / "runs" / "detect"
    candidates = [
        runs / f"fixed_seed_yolo26n_{resolution}"
        / f"yolo26n_{resolution}_s{seed}" / "weights" / "best.pt",
        runs / f"multi_seed_{resolution}"
        / f"yolo26n_{resolution}_s{seed}" / "weights" / "best.pt",
        runs / "multi_seed" / f"yolo26n_{resolution}_s{seed}"
        / "weights" / "best.pt",
        runs / "multi_res_pku_896" / f"yolo26n_pku_{resolution}_s{seed}"
        / "weights" / "best.pt",
    ]
    candidates.extend(legacy_candidates(root, resolution, seed))
    return candidates


def find_checkpoint(root: Path, resolution: int, seed: int) -> Path | None:
    for candidate in checkpoint_candidates(root, resolution, seed):
        if candidate.is_file():
            return candidate

    suffix = f"yolo26n_{resolution}_s{seed}"
    matches = list(root.glob(f"runs/detect/**/{suffix}/weights/best.pt"))
    if len(matches) == 1:
        return matches[0]
    return None


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(data: Path, checkpoint: Path, resolution: int, seed: int,
             device: str, workers: int, project: Path) -> dict[str, object]:
    from ultralytics import YOLO

    log(f"\nEvaluate: resolution={resolution}, seed={seed}")
    log(f"Checkpoint: {checkpoint}")
    model = YOLO(str(checkpoint))
    metrics = model.val(
        data=str(data),
        split="val",
        imgsz=resolution,
        batch=1,
        device=device,
        workers=workers,
        project=str(project),
        name=f"val_selection_{resolution}_s{seed}",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    return {
        "model": "yolo26n",
        "imgsz": resolution,
        "seed": seed,
        "checkpoint": str(checkpoint),
        "mAP50_val": f"{metrics.box.map50:.10f}",
        "mAP50_95_val": f"{metrics.box.map:.10f}",
        "precision_val": f"{metrics.box.mp:.10f}",
        "recall_val": f"{metrics.box.mr:.10f}",
    }


def summarize(rows: list[dict[str, str]], delta: float) -> list[dict[str, object]]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["imgsz"])].append(row)

    summary: list[dict[str, object]] = []
    for resolution in sorted(grouped):
        group = grouped[resolution]
        m50 = [float(r["mAP50_val"]) for r in group]
        m95 = [float(r["mAP50_95_val"]) for r in group]
        precision = [float(r["precision_val"]) for r in group]
        recall = [float(r["recall_val"]) for r in group]
        summary.append({
            "imgsz": resolution,
            "n": len(group),
            "mAP50_mean": f"{mean(m50):.6f}",
            "mAP50_std": f"{sample_std(m50):.6f}",
            "mAP50_95_mean": f"{mean(m95):.6f}",
            "precision_mean": f"{mean(precision):.6f}",
            "recall_mean": f"{mean(recall):.6f}",
            "pixel_cost_rel_640": f"{(resolution / 640.0) ** 2:.4f}",
            "delta": f"{delta:.4f}",
            "near_best": "",
            "economical_choice": "",
        })

    if not summary:
        return summary

    best = max(float(r["mAP50_mean"]) for r in summary)
    eligible = [r for r in summary if float(r["mAP50_mean"]) >= best - delta]
    choice = min(eligible, key=lambda r: float(r["pixel_cost_rel_640"]))

    for row in summary:
        row["near_best"] = "yes" if row in eligible else "no"
        row["economical_choice"] = "yes" if row is choice else "no"

    log("\n" + "=" * 72)
    log("PKU validation-set selection summary")
    log("=" * 72)
    log(f"Best mean validation mAP@50: {best:.4f}")
    log(f"Near-best tolerance delta: {delta:.4f}")
    for row in summary:
        log(
            f"{int(row['imgsz']):>4d} px | n={row['n']} | "
            f"mAP@50={float(row['mAP50_mean']):.4f} +/- "
            f"{float(row['mAP50_std']):.4f} | cost={row['pixel_cost_rel_640']}x | "
            f"near-best={row['near_best']}"
        )
    log(
        f"\nEconomical validation choice: {choice['imgsz']} px "
        f"(lowest pixel cost among candidates within delta of the best mean)."
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate existing PKU YOLO26n weights on the validation split."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="AutoDL root used by legacy checkpoint paths.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--project", type=Path,
                        default=DEFAULT_ROOT / "runs" / "detect" / "validation_selection")
    parser.add_argument("--resolutions", type=int, nargs="+",
                        default=[640, 800, 896, 960, 1120])
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42, 123, 456, 789, 1024])
    parser.add_argument("--delta", type=float, default=0.01)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true",
                        help="Only check all expected checkpoints.")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse existing rows in --out and skip them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    if not 0.0 <= args.delta < 1.0:
        raise ValueError("--delta must be between 0 and 1.")

    jobs = [(resolution, seed) for resolution in args.resolutions for seed in args.seeds]
    checkpoints: dict[tuple[int, int], Path] = {}
    missing: list[tuple[int, int]] = []

    log("=" * 72)
    log("PKU validation-set calibration check (no training)")
    log("=" * 72)
    log(f"Data YAML: {args.data}")
    log(f"Candidate matrix: {len(jobs)} evaluations")
    for resolution, seed in jobs:
        checkpoint = find_checkpoint(args.root, resolution, seed)
        if checkpoint is None:
            missing.append((resolution, seed))
            log(f"MISSING  resolution={resolution}, seed={seed}")
        else:
            checkpoints[(resolution, seed)] = checkpoint
            log(f"FOUND    resolution={resolution}, seed={seed}: {checkpoint}")

    if missing:
        log("\nCannot proceed: the above checkpoints are missing.")
        log("Use this command to locate any missing best.pt files:")
        log("find /root/autodl-tmp -path '*/weights/best.pt' | grep yolo26n")
        sys.exit(2)

    if args.dry_run:
        log("\nDry run passed: all checkpoints were found. No evaluation was run.")
        return

    existing = read_rows(args.out) if args.resume else []
    completed = {(int(r["imgsz"]), int(r["seed"])) for r in existing}
    rows = [r for r in existing if (int(r["imgsz"]), int(r["seed"])) in jobs]

    for resolution, seed in jobs:
        if (resolution, seed) in completed:
            log(f"\nSkip completed: resolution={resolution}, seed={seed}")
            continue
        row = evaluate(
            args.data, checkpoints[(resolution, seed)], resolution, seed,
            args.device, args.workers, args.project,
        )
        rows.append({key: str(value) for key, value in row.items()})
        rows.sort(key=lambda r: (int(r["imgsz"]), int(r["seed"])))
        write_rows(args.out, rows, FIELDS)
        log(f"Saved {len(rows)}/{len(jobs)} rows to: {args.out}")

    summary = summarize(rows, args.delta)
    summary_fields = [
        "imgsz", "n", "mAP50_mean", "mAP50_std", "mAP50_95_mean",
        "precision_mean", "recall_mean", "pixel_cost_rel_640", "delta",
        "near_best", "economical_choice",
    ]
    write_rows(args.summary, summary, summary_fields)
    log(f"\nRaw results: {args.out}")
    log(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
