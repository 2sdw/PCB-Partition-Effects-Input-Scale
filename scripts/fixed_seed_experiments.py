#!/usr/bin/env python3
"""
Fixed-seed resolution experiments for the AOI resolution-threshold paper.

This script is intended for AutoDL. It avoids cherry-picking by making the seed
set explicit before training. Existing checkpoints from earlier runs are reused
when possible, and all evaluated checkpoints are written to one CSV.

Typical usage:

  # 1) Add two extra YOLO26n seeds for the five-resolution main curve.
  python fixed_seed_experiments.py --profile yolo26_extra

  # 2) Add multi-seed YOLOv8n / YOLO11n results for Fig. 2.
  python fixed_seed_experiments.py --profile cross_arch_5seed

  # 3) Inspect what would run without training.
  python fixed_seed_experiments.py --profile all_main_5seed --dry-run
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = Path("/root/autodl-tmp/pku_pcb_yolo")
DEFAULT_RUNS_ROOT = Path("/root/autodl-tmp/runs/detect")

CLASS_NAMES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

MODEL_WEIGHTS = {
    "yolov8n": "yolov8n.pt",
    "yolo11n": "yolo11n.pt",
    "yolo26n": "yolo26n.pt",
}

PROFILE_MATRIX = {
    # Main curve extension: existing seeds 42/123/456 are reused by legacy lookup.
    "yolo26_extra": {
        "models": ["yolo26n"],
        "resolutions": [640, 800, 896, 960, 1120],
        "seeds": [789, 1024],
    },
    # Minimum cross-architecture upgrade if seed 42 already exists.
    "cross_arch_3seed_missing": {
        "models": ["yolov8n", "yolo11n"],
        "resolutions": [640, 800, 960],
        "seeds": [123, 456],
    },
    # Stronger cross-architecture figure: same 5-seed set for v8/v11.
    "cross_arch_5seed": {
        "models": ["yolov8n", "yolo11n"],
        "resolutions": [640, 800, 960],
        "seeds": [42, 123, 456, 789, 1024],
    },
    # Full planned paper matrix. Existing checkpoints are reused.
    "all_main_5seed": {
        "models": ["yolov8n", "yolo11n", "yolo26n"],
        "resolutions": None,
        "seeds": [42, 123, 456, 789, 1024],
    },
}


@dataclass(frozen=True)
class Job:
    model: str
    imgsz: int
    seed: int


class C:
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    CYAN = "\033[36m"
    RESET = "\033[0m"
    BOLD = "\033[1m"


LOG_FILE: Path | None = None


def now() -> str:
    return time.strftime("%H:%M:%S")


def log(message: str, color: str | None = None) -> None:
    global LOG_FILE
    line = f"[{now()}] {message}"
    if color:
        print(f"{color}{line}{C.RESET}", flush=True)
    else:
        print(line, flush=True)
    if LOG_FILE is not None:
        try:
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            LOG_FILE = None


def section(title: str) -> None:
    log("")
    log("=" * 72)
    log(f"  {title}")
    log("=" * 72)


def project_name(prefix: str, model: str, imgsz: int) -> str:
    return f"{prefix}_{model}_{imgsz}"


def run_name(model: str, imgsz: int, seed: int) -> str:
    return f"{model}_{imgsz}_s{seed}"


def new_checkpoint(runs_root: Path, prefix: str, job: Job) -> Path:
    return (
        runs_root
        / project_name(prefix, job.model, job.imgsz)
        / run_name(job.model, job.imgsz, job.seed)
        / "weights"
        / "best.pt"
    )


def legacy_checkpoint_candidates(job: Job) -> list[Path]:
    """Known checkpoints from previous experiments."""
    root = Path("/root/autodl-tmp")
    runs = root / "runs" / "detect"
    candidates: list[Path] = []

    if job.model == "yolov8n" and job.seed == 42 and job.imgsz in [640, 800, 960]:
        candidates.append(
            root
            / "transformer_v1"
            / "runs"
            / "detect"
            / "res_yolov8n"
            / f"yolov8n_{job.imgsz}"
            / "weights"
            / "best.pt"
        )

    if job.model == "yolo11n" and job.seed == 42 and job.imgsz in [640, 800, 960]:
        candidates.append(
            root
            / "transformer_v1"
            / "runs"
            / "detect"
            / "res_yolo11n"
            / f"yolo11n_{job.imgsz}"
            / "weights"
            / "best.pt"
        )

    if job.model == "yolo26n":
        if job.seed == 42:
            seed42 = {
                640: root
                / "transformer_v1"
                / "runs"
                / "detect"
                / "baseline"
                / "yolo26n_chip"
                / "weights"
                / "best.pt",
                800: root
                / "transformer_v1"
                / "runs"
                / "detect"
                / "exp_e_baseline_800"
                / "yolo26n_imgsz800"
                / "weights"
                / "best.pt",
                960: root
                / "transformer_v1"
                / "runs"
                / "detect"
                / "res_yolo26n"
                / "yolo26n_960"
                / "weights"
                / "best.pt",
            }
            if job.imgsz in seed42:
                candidates.append(seed42[job.imgsz])

        if job.imgsz in [640, 800, 960] and job.seed in [123, 456]:
            candidates.append(
                runs
                / f"multi_seed_{job.imgsz}"
                / f"yolo26n_{job.imgsz}_s{job.seed}"
                / "weights"
                / "best.pt"
            )
            candidates.append(
                runs
                / "multi_seed"
                / f"yolo26n_{job.imgsz}_s{job.seed}"
                / "weights"
                / "best.pt"
            )

        if job.imgsz == 896 and job.seed in [42, 123, 456]:
            candidates.append(
                runs
                / "multi_res_pku_896"
                / f"yolo26n_pku_896_s{job.seed}"
                / "weights"
                / "best.pt"
            )

        if job.imgsz == 1120 and job.seed in [42, 123, 456]:
            candidates.append(
                runs
                / "multi_seed_1120"
                / f"yolo26n_1120_s{job.seed}"
                / "weights"
                / "best.pt"
            )

    return candidates


def find_checkpoint(runs_root: Path, prefix: str, job: Job) -> tuple[Path | None, str]:
    candidates = [new_checkpoint(runs_root, prefix, job)]
    candidates.extend(legacy_checkpoint_candidates(job))
    for candidate in candidates:
        if candidate.exists():
            return candidate, "existing"
    return None, "missing"


def get_train_cfg(args: argparse.Namespace, job: Job) -> dict:
    return dict(
        epochs=args.epochs,
        imgsz=job.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        seed=job.seed,
        deterministic=True,
        exist_ok=True,
        verbose=True,
    )


def make_test_yaml(dataset_dir: Path, out_dir: Path) -> Path:
    path = out_dir / "data_pku_test_fixed_seed.yaml"
    text = "\n".join(
        [
            f"path: {dataset_dir}",
            "train: train/images",
            "val: test/images",
            "test: test/images",
            "nc: 6",
            "names: ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")
    return path


def check_environment(args: argparse.Namespace, jobs: list[Job], strict: bool = True) -> None:
    section("Environment check")
    issues = []

    if not args.dataset_dir.exists():
        issues.append(f"Dataset directory not found: {args.dataset_dir}")
    if not (args.dataset_dir / "data.yaml").exists():
        issues.append(f"data.yaml not found: {args.dataset_dir / 'data.yaml'}")
    if not (args.dataset_dir / "test" / "images").exists():
        issues.append(f"test/images not found: {args.dataset_dir / 'test' / 'images'}")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        log(f"CUDA available: {cuda_ok}")
        if cuda_ok:
            log(f"GPU: {torch.cuda.get_device_name(args.device)}")
            vram = torch.cuda.get_device_properties(args.device).total_memory / 1e9
            log(f"VRAM: {vram:.1f} GB")
        else:
            issues.append("CUDA is not available")
    except Exception as exc:
        issues.append(f"Failed to import torch/check CUDA: {exc}")

    try:
        import ultralytics

        log(f"Ultralytics: {ultralytics.__version__}")
    except Exception as exc:
        issues.append(f"Failed to import ultralytics: {exc}")

    log(f"Dataset: {args.dataset_dir}")
    log(f"Runs root: {args.runs_root}")
    log(f"Total planned jobs: {len(jobs)}")

    if issues:
        for issue in issues:
            log(f"[FAIL] {issue}", C.RED)
        if strict:
            raise SystemExit("Environment check failed.")
        log("Dry-run mode: environment issues are reported but not fatal.", C.YELLOW)


def train_one(args: argparse.Namespace, job: Job) -> Path:
    from ultralytics import YOLO

    model_weight = MODEL_WEIGHTS[job.model]
    project = args.runs_root / project_name(args.project_prefix, job.model, job.imgsz)
    name = run_name(job.model, job.imgsz, job.seed)

    section(f"Train {job.model} imgsz={job.imgsz} seed={job.seed}")
    log(f"Project: {project}")
    log(f"Run name: {name}")
    log(f"Base weight: {model_weight}")

    model = YOLO(model_weight)
    t0 = time.time()
    model.train(
        data=str(args.dataset_dir / "data.yaml"),
        project=str(project),
        name=name,
        pretrained=True,
        **get_train_cfg(args, job),
    )
    elapsed = time.time() - t0

    ckpt = project / name / "weights" / "best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Training finished but checkpoint not found: {ckpt}")

    done_file = project / name / "completed.txt"
    done_file.write_text(
        "\n".join(
            [
                f"completed_at={datetime.now().isoformat(timespec='seconds')}",
                f"model={job.model}",
                f"imgsz={job.imgsz}",
                f"seed={job.seed}",
                f"elapsed_min={elapsed / 60:.2f}",
                f"checkpoint={ckpt}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(f"Training time: {elapsed / 60:.1f} min", C.GREEN)
    return ckpt


def evaluate_one(args: argparse.Namespace, job: Job, ckpt: Path, test_yaml: Path) -> dict:
    from ultralytics import YOLO

    log(f"Evaluate {job.model} imgsz={job.imgsz} seed={job.seed}")
    model = YOLO(str(ckpt))
    metrics = model.val(
        data=str(test_yaml),
        imgsz=job.imgsz,
        device=args.device,
        verbose=False,
        split="test",
    )
    return {
        "model": job.model,
        "imgsz": job.imgsz,
        "seed": job.seed,
        "checkpoint": str(ckpt),
        "mAP50_test": float(metrics.box.map50),
        "mAP50_95_test": float(metrics.box.map),
        "precision_test": float(metrics.box.mp),
        "recall_test": float(metrics.box.mr),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "model",
        "imgsz",
        "seed",
        "status",
        "checkpoint",
        "mAP50_test",
        "mAP50_95_test",
        "precision_test",
        "recall_test",
    ]
    rows = sorted(rows, key=lambda r: (r["model"], int(r["imgsz"]), int(r["seed"])))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    section("mAP50 summary")
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        if row.get("mAP50_test") in [None, ""]:
            continue
        key = (str(row["model"]), int(row["imgsz"]))
        grouped.setdefault(key, []).append(float(row["mAP50_test"]))

    for (model, imgsz), values in sorted(grouped.items()):
        if len(values) == 1:
            log(f"{model:<8s} {imgsz:>4d}: {values[0]:.4f}")
        else:
            log(
                f"{model:<8s} {imgsz:>4d}: "
                f"{mean(values):.4f} +/- {stdev(values):.4f} (n={len(values)})"
            )


def expand_profile(args: argparse.Namespace) -> tuple[list[str], list[int], list[int]]:
    if args.profile:
        profile = PROFILE_MATRIX[args.profile]
        models = profile["models"]
        seeds = profile["seeds"]
        if args.profile == "all_main_5seed":
            # YOLO26n uses five resolutions. v8/v11 use the cross-architecture three.
            return models, [], seeds
        resolutions = profile["resolutions"]
    else:
        models = args.models
        resolutions = args.resolutions
        seeds = args.seeds

    if args.models:
        models = args.models
    if args.resolutions:
        resolutions = args.resolutions
    if args.seeds:
        seeds = args.seeds
    return models, resolutions, seeds


def build_jobs(args: argparse.Namespace) -> list[Job]:
    models, resolutions, seeds = expand_profile(args)
    jobs: list[Job] = []

    if args.profile == "all_main_5seed" and not args.resolutions:
        for model in models:
            model_res = [640, 800, 896, 960, 1120] if model == "yolo26n" else [640, 800, 960]
            for imgsz in model_res:
                for seed in seeds:
                    jobs.append(Job(model=model, imgsz=imgsz, seed=seed))
        return jobs

    for model in models:
        for imgsz in resolutions:
            for seed in seeds:
                jobs.append(Job(model=model, imgsz=imgsz, seed=seed))
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-seed AOI resolution experiments.")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_MATRIX.keys()),
        default=None,
        help="Predefined experiment plan.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_WEIGHTS.keys()),
        default=None,
        help="Override model list.",
    )
    parser.add_argument(
        "--resolutions",
        nargs="+",
        type=int,
        default=None,
        help="Override resolution list.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override seed list.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--project-prefix", default="fixed_seed")
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/fixed_seed_results.csv"))
    parser.add_argument("--log", type=Path, default=Path("/root/autodl-tmp/fixed_seed_experiments.log"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--device", default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate existing checkpoints.")
    parser.add_argument("--no-eval", action="store_true", help="Train only, do not run test-set val().")
    parser.add_argument("--force", action="store_true", help="Retrain even if a checkpoint exists.")
    parser.add_argument(
        "--include-existing",
        action="store_true",
        default=True,
        help="Evaluate existing legacy checkpoints in the selected matrix. Enabled by default.",
    )
    parser.add_argument(
        "--skip-existing-eval",
        action="store_true",
        help="Skip existing checkpoints instead of evaluating them.",
    )
    return parser.parse_args()


def main() -> None:
    global LOG_FILE

    args = parse_args()
    if args.dry_run:
        try:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            LOG_FILE = args.log
        except Exception:
            LOG_FILE = None
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        LOG_FILE = args.log

    jobs = build_jobs(args)
    check_environment(args, jobs, strict=not args.dry_run)

    section("Planned jobs")
    train_count = 0
    existing_count = 0
    eval_existing = args.include_existing and not args.skip_existing_eval
    for job in jobs:
        ckpt, status = find_checkpoint(args.runs_root, args.project_prefix, job)
        if ckpt and not args.force:
            existing_count += 1
            action = "eval existing" if eval_existing or args.eval_only else "skip existing"
            log(f"{action}: {job.model} imgsz={job.imgsz} seed={job.seed} -> {ckpt}")
        else:
            train_count += 1
            log(f"train: {job.model} imgsz={job.imgsz} seed={job.seed}")

    log(f"Existing checkpoints: {existing_count}")
    log(f"Training jobs: {train_count}")
    if args.dry_run:
        log("Dry run finished.")
        return

    test_yaml = make_test_yaml(args.dataset_dir, args.out.parent)
    rows: list[dict] = []

    for index, job in enumerate(jobs, start=1):
        section(f"Job {index}/{len(jobs)}: {job.model} {job.imgsz} seed={job.seed}")
        ckpt, status = find_checkpoint(args.runs_root, args.project_prefix, job)

        if args.force or ckpt is None:
            if args.eval_only:
                log("Missing checkpoint in eval-only mode; skipping.", C.YELLOW)
                rows.append(
                    {
                        "model": job.model,
                        "imgsz": job.imgsz,
                        "seed": job.seed,
                        "status": "missing",
                        "checkpoint": "",
                        "mAP50_test": "",
                        "mAP50_95_test": "",
                        "precision_test": "",
                        "recall_test": "",
                    }
                )
                continue
            ckpt = train_one(args, job)
            status = "trained"
        else:
            status = "existing"
            log(f"Using existing checkpoint: {ckpt}", C.YELLOW)

        if args.no_eval:
            rows.append(
                {
                    "model": job.model,
                    "imgsz": job.imgsz,
                    "seed": job.seed,
                    "status": status,
                    "checkpoint": str(ckpt),
                    "mAP50_test": "",
                    "mAP50_95_test": "",
                    "precision_test": "",
                    "recall_test": "",
                }
            )
            write_csv(args.out, rows)
            continue

        if status == "existing" and not (eval_existing or args.eval_only):
            log("Existing checkpoint skipped. Use --include-existing to evaluate it.", C.YELLOW)
            continue

        metrics = evaluate_one(args, job, ckpt, test_yaml)
        metrics["status"] = status
        rows.append(metrics)
        write_csv(args.out, rows)
        log(
            f"mAP50={metrics['mAP50_test']:.4f}, "
            f"mAP50-95={metrics['mAP50_95_test']:.4f}, "
            f"P={metrics['precision_test']:.4f}, R={metrics['recall_test']:.4f}",
            C.GREEN,
        )

    if rows:
        write_csv(args.out, rows)
        print_summary(rows)
    log(f"CSV saved: {args.out}", C.GREEN)
    log(f"Log saved: {args.log}", C.GREEN)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted by user.", C.RED)
        sys.exit(130)
