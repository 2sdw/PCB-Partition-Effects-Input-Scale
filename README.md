# Partition Effects in Multi-Seed Input-Scale Evaluation for YOLO-Based PCB Defect Detection

## JEI major revision

The reproducibility package for the revised manuscript is available in
[release `jei-revision-v1`](https://github.com/2sdw/PCB-Partition-Effects-Input-Scale/releases/tag/jei-revision-v1).
Download `JEI_Reproducibility_20261205.zip` from the release assets.
The files in the repository retain the original submission's reproducibility materials.

This repository contains the derived data, split manifests, run configurations, audit scripts, and bootstrap records supporting the manuscript of the same title, currently under review at the *Journal of Electronic Imaging*.

The central comparison holds the retained crop inventory, allocation counts, detector configuration, candidate inputs, seeds, and training schedule fixed while changing the allocation unit:

- **Source-board-grouped evaluation:** complete dataset-provided board groups are assigned to training, validation, or held-out testing.
- **Matched image-random control:** individual crop records are allocated randomly using the same retained 7,423-record inventory and the same 6,360/535/528 split counts.

## Repository contents

- `dataset_manifests/`: board-grouped and matched image-random manifests, split summaries, dataset configuration files, and the 10,668-to-7,423 retained-record accounting table.
- `board_grouped_pku_export_20260727/`: per-run and aggregated validation results.
- `board_grouped_bootstrap_ultralytics_ci/`: per-seed held-out results and paired image-bootstrap records for 960 minus 640 px under board grouping.
- `pku_image_random_control_bootstrap_ci/`: corresponding records for the matched image-random control.
- `evidence/run_configs_20260729.tar.gz`: archived Ultralytics `args.yaml` and `results.csv` files. Model weights are intentionally excluded; the files are grouped into one archive to keep the browser-upload package compact.
- `evidence/board_grouped_audit_20260728/`: source-board split-integrity report and exception lists, with provenance and scope explained in its README.
- `scripts/`: split construction, integrity audit, training/evaluation, and bootstrap scripts.
- `logs/`: compact status and training-log evidence for the matched control.
- `docs/`: environment and provenance notes.
- `MANIFEST.csv`: file-level inventory with SHA-256 checksums.

## Data scope

The experiments use the augmented, cropped PKU-Market-PCB distribution described by Ding *et al.* The original images and annotations are **not redistributed in this repository**. Obtain the source data from the official PKU resource page and cite the original dataset paper:

- PKU resource page: <https://robotics.pkusz.edu.cn/resources/>
- R. Ding, L. Dai, G. Li, and H. Liu, "TDD-net: A tiny defect detection network for printed circuit boards," *CAAI Transactions on Intelligence Technology*, vol. 4, no. 2, pp. 110-116, 2019. <https://doi.org/10.1049/trit.2019.0019>

The stored dataset paths in archived YAML/CSV files reflect the original compute environment. They are provenance records, not portable paths. Supply local paths through the scripts' command-line arguments when reproducing the workflow.

## Experimental design recorded here

- Retained records: 7,423
- Board-grouped split: 6,360 train / 535 validation / 528 held-out test
- Board assignment: train = `light_01`, `light_04`, `light_05`, `light_09`, `light_10`, `light_11`; validation = `light_06`, `light_08`; test = `light_07`, `light_12`
- Main detector grid: YOLO26n at 416, 640, 800, 896, 960, and 1120 px
- Main seeds: 42, 123, 456, 789, and 1024
- Configuration checks: YOLOv8n and YOLO11n at 640, 960, and 1120 px with seeds 42, 456, and 1024
- Training: maximum 200 epochs, batch size 16, AdamW, early-stopping patience 40
- Software environment: Ultralytics 8.4.66, PyTorch 2.8.0, NVIDIA RTX 5090 (see `docs/environment.txt`)
- Bootstrap: 2,000 paired image-level draws within each fixed test partition

## Minimal workflow

1. Obtain and convert the PKU-Market-PCB crop distribution to YOLO format.
2. Run `scripts/audit_pku_integrity.py` to identify conflicting exact decoded-pixel duplicate groups.
3. Build the source-board-grouped dataset with `scripts/build_pku_board_grouped_split.py`.
4. Build the matched image-random control with `scripts/build_pku_image_random_matched_split.py`.
5. Train the declared detector/input/seed grid with `scripts/fixed_seed_experiments.py`.
6. Reconstruct held-out metrics and paired intervals with the two bootstrap scripts.

Run each script with `--help` before use. Most scripts expose dataset, run-root, output, seed, and device paths as command-line arguments.

The repository supports inspection of the reported split and summary results;
it is not a self-contained reproduction of every inference or bootstrap draw.
It does not include third-party images or annotations, trained weights,
per-image validator records, or the 2,000 individual bootstrap draws. The
two paired-bootstrap CSVs contain the reported aggregate contrasts and
intervals, not the draw-level samples. Independent re-evaluation requires
obtaining the source dataset and either the trained weights from the authors
or retraining the declared experiments.

## Availability and rights

Use the versioned release linked above for the revised manuscript. The original PKU-Market-PCB images and annotations are available from the dataset provider. See `RIGHTS_AND_LICENSE_STATUS.md` for reuse information. The `DATA_AVAILABILITY_DRAFT.md` file records the original submission-stage draft.


