# Reproducibility and Provenance Notes

## Evidence chain

1. `dataset_manifests/pku_pcb_yolo_board_grouped/` records the board assignment, retained-record counts, class counts, and exclusion policy.
2. `dataset_manifests/pku_pcb_yolo_image_random_matched/` records the deterministic image-random control using the same 7,423 retained records and the same split counts.
3. `evidence/run_configs_20260729.tar.gz` preserves the recorded training arguments and epoch-wise result tables (67 `args.yaml` files and 66 `results.csv` files).
4. `board_grouped_pku_export_20260727/` aggregates validation results across detector/input/seed combinations.
5. The two `*_bootstrap_ultralytics_ci/` directories preserve per-seed reconstructed held-out mAP@50 and the paired 960-minus-640 bootstrap contrasts.
6. `dataset_manifests/pku_pcb_yolo_board_grouped/dataset_accounting.csv` records the 10,668-to-7,423 retention flow. `evidence/board_grouped_audit_20260728/` preserves the matching grouped-split integrity summary and exception lists. Its README explains the scope of the audit.

## Main numerical checks

- Board-grouped YOLO26n validation mean at 960 px: 0.58453 (sample SD 0.01522; five seeds).
- Board-grouped held-out mean mAP@50: 0.5843 at 640 px and 0.5913 at 960 px.
- Board-grouped paired 960-minus-640 contrast: +0.00695; 95% paired image-bootstrap interval [-0.01445, +0.02542].
- Matched image-random held-out mean mAP@50: 0.9226 at 640 px and 0.9447 at 960 px.
- Matched image-random paired contrast: +0.02211; 95% paired image-bootstrap interval [+0.01371, +0.03061].

These values are derived from archived records in this repository. The held-out partitions differ by design between the two allocation protocols; the comparison concerns the effect of the allocation unit, not paired evaluation of the same held-out images across protocols.

## Portability notes

Archived `args.yaml`, CSV, JSON, and log files may contain absolute `/root/autodl-tmp/...` paths from the original AutoDL environment. These paths are retained as provenance. They do not identify credentials and should be replaced with local paths when rerunning scripts.

