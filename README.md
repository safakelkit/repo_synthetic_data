# Synthetic Data Generation for Robust Object Detection

This repository studies whether class-balanced synthetic training data improves
YOLO11s mAP50-95 on both INSP-MOT-DET easy and hard while limiting performance
loss on clean INSP-DET. The active comparison is real-only versus cut-paste,
Stable Diffusion + ControlNet, and Qwen + ControlNet.

## Current status

The latest FB2048 source snapshot has 268 placement-ready backgrounds and 168
masked objects. A separate 512-foreground candidate batch is in progress.
Current commands, source review, and composition status are documented in
[FB2048_FINAL_PIPELINE.md](docs/FB2048_FINAL_PIPELINE.md).


- E000, four cut-paste runs, four mixed-degradation SDXL runs, and two
  clean-only SDXL ablations are complete for detector seed 0.
- The historical accepted SDXL dataset contained 2,048 class-balanced
  1024x1024 images with nested manifests and a 25/37.5/25/12.5% degradation
  schedule. Its local generated images were removed on researcher request;
  training and evaluation results remain recorded.
- SDXL-M0512 is the only SDXL quantity that improves both clean and hard over
  E000. Increasing SDXL quantity reduces clean and hard performance; easy peaks
  at SDXL-M1536 but remains below every cut-paste run.
- SDXL improves Aerosol can across all three domains at several quantities, but
  does not resolve the hard-domain collapse for Matches, Pliers, Shaver, and
  Battery. Qwen remains pending.
- The SDXL-FB2048 follow-up has an assistant-reviewed 16-image
  `final_placement_v4` pilot. After source review and authorized cleanup,
  **94 registered backgrounds and 75 quality-screened foreground candidates remain**.
  The pilot keeps its original 16 selected foregrounds and 16 accepted masks;
  59 additional source-quality passes still need selection and segmentation.
  Eight prior background support rejections were corrected. Background quota
  readiness is 86/128 slots (42 missing); foreground count shortage is at
  least 53 before final placement review. Production remains locked.
- Cleanup removed 122 background images, 89 object images, 67 obsolete preview
  artifacts and 132 periodic training checkpoints: 410 files / 10.34 GB.
  Accepted pilot sources/finals, v3 provenance, all cut-paste data, evaluation
  plots and every completed run's `best.pt`/`last.pt` were preserved. Failed
  v1/v2 completion schedules are retired; new schedules must use active inventories.
  Evidence: `docs/reviews/active_source_inventory_20261125.json` and
  `docs/reviews/artifact_cleanup_20261125.json`.
- Earlier qualified backgrounds remain eligible alongside later generator
  revisions under common final-composite QC and revision/lineage reporting (D037).
  The paired 8-scene diagnostic is complete: uncontrolled 4/8 and Canny 1/8
  joint passes. It failed the controlled expansion gate; 4 independent sources
  were registered after review. Existing sources and detector results are unchanged.
- The revised FB2048 workflow gates background generation on reviewed
  foreground masks, checks background schedule diversity, and preserves a clean
  final set before any optional 75% clean / 25% light degradation experiment.
  That degradation policy is experimental and has no training result yet.

| Run | Synthetic | Clean | Easy | Hard |
|---|---:|---:|---:|---:|
| E000 | 0 | 0.6884 | 0.4143 | 0.1110 |
| CP-B0512 | 512 | 0.6781 | 0.4556 | 0.1272 |
| CP-B1024 | 1,024 | 0.6867 | 0.4596 | 0.1312 |
| CP-B1536 | 1,536 | 0.6861 | 0.4551 | 0.1618 |
| CP-B2048 | 2,048 | 0.6753 | 0.4707 | 0.1463 |
| SDXL-M0512 | 512 | 0.6971 | 0.4091 | 0.1218 |
| SDXL-M1024 | 1,024 | 0.6846 | 0.4204 | 0.1182 |
| SDXL-M1536 | 1,536 | 0.6731 | 0.4335 | 0.1000 |
| SDXL-M2048 | 2,048 | 0.6646 | 0.4281 | 0.0909 |
| SDXL-C0512 | 512 | 0.6936 | 0.4326 | 0.1299 |
| SDXL-C2048 | 2,048 | 0.6878 | 0.4331 | 0.1152 |

## Figures and current pilot

- Main completed-experiment comparison: [augmentation matrix](runs/evaluation/comparisons/augmentation_matrix_summary.png).
- Per-run plots: `runs/evaluation/{baseline,cut_paste,sdxl/clean,sdxl/mixed_degradation}/*_results_plots/`.
- Current 16-image pilot: [all images with boxes](data/synthetic/sdxl_fb2048_v2/pilot/final_placement_v4/review_sheets/all_16_with_boxes.jpg).
- Four repaired classes: [detail review](data/synthetic/sdxl_fb2048_v2/pilot/final_placement_v4/review_sheets/repaired_four_details.jpg).
- Figure inventory and reporting boundaries: [results summary](docs/RESULTS_SUMMARY.md).

## Documentation

Start with `docs/PROJECT_CONTEXT.md`. In brief:

- `PROJECT_CONTEXT.md`: stable research scope and current stage;
- `TODO.md`: only active work and major completed milestones;
- `DECISIONS.md`: accepted methodology decisions;
- `METHODOLOGY_TRACEABILITY.md`: exact paper values and code/evidence mapping;
- `EXPERIMENT_LOG.md`: immutable run and pilot history;
- `RESULTS_SUMMARY.md`: verified detector results;
- `PAPER_OUTLINE.md`: manuscript structure.

## Repository layout

```text
configs/                 Dataset, generation, placement, and training configs
data/raw/                INSP datasets (local, ignored)
data/processed/          Object bank and preprocessing outputs (local, ignored)
data/backgrounds/        Cut-paste backgrounds (local, ignored)
data/synthetic/          Generated datasets and pilots (local, ignored)
docs/                    Research records
runs/                    Training/evaluation artifacts (local, ignored)
src/augmentation/        Cut-paste generation
src/generation/          Full-scene GenAI generation
src/placement/           Support-mask preprocessing
src/training/            Detector training
src/validation/          Dataset QC
src/evaluate_yolo.py     Three-domain evaluation
```

## Reproducibility rules

- Pretrained YOLO11s, 60 epochs, image size 640, batch 16, detector seed 0.
- Generator seed and detector seed are separate random processes.
- INSP-DET validation selects `best.pt`; clean/easy/hard test splits are for
  reporting and never tune generation or checkpoint selection.
- Synthetic quantities are nested, exactly class-balanced
  512/1,024/1,536/2,048-image sets.
- Expensive generation and training start only after preflight and are launched
  manually by the researcher on a selected RTX 3090.
- Existing output directories are never silently overwritten.

## Useful commands

Run from the repository root with the project environment active.

```bash
# Validate the existing canonical cut-paste dataset
python src/validation/validate_copypaste_dataset.py

# Training/evaluation preflight examples
python src/training/train.py --preflight-only
python src/training/train_copypaste_baselines.py --experiment 512 --preflight-only

# Evaluate a source-validation-selected checkpoint
python src/evaluate_yolo.py runs/train/<run-name>/weights/best.pt

# Preflight the degradation-only SDXL training matrix
python src/training/train_sdxl_baselines.py --experiment mixed-all --preflight-only --evaluate
```

Exact commands, versions, hashes, and artifact paths belong in the traceability
and experiment records rather than being duplicated here.
