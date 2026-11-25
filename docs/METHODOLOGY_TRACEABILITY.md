# Methodology and Code Traceability

This file maps paper-relevant methodological values to executable
configuration, implementation, and evidence. A value marked **planned** or
**provisional** must not be described as completed.

## Current evidence boundary

- **Implemented and verified:** dataset inventory, class order, SAM3 asset
  audit, source-only object-size analysis, balanced class schedule, manifest
  design, rooted outputs, and explicit training settings.
- **Implemented and evidenced:** cut-paste size sampling, annotation writing,
  duplicate rejection, provenance, degradation scheduling, and automatic QC on
  the 2,048-image `cp_v1_seed42` candidate.
- **Implemented and full-pool reviewed:** SAM3 v2 proposals and geometry-v2
  processed all 1,166 backgrounds. The generator consumes only 527 accepted
  bed/table regions; floor placement is disabled.
- **Generated and accepted with limitations:** QC-v1 automatic checks passed;
  the 256-image review documented systemic realism artifacts, which the
  researcher accepted as limitations of the simple cut-paste baseline before
  observing detector results.
- **Completed under the frozen protocol:** E000 and all four cut-paste quantity
  runs, including three-domain evaluation and combined response plots.
- **SDXL canonical data completed:** 2,048 clean images and pose-derived YOLO
  labels plus a paired 2,048-image mixed-degradation set passed researcher
  review, complete decode/label checks, stratified visibility review, exact
  class/severity balance, and nested-manifest validation.
- **SDXL detector matrix completed:** SDXL-M0512/1024/1536/2048 trained under
  the frozen seed-0 protocol and were evaluated on clean/easy/hard. Combined
  overall and 432-row per-class evidence is grouped under
  `runs/evaluation/comparisons/`.
- **Qwen pending:** model feasibility is retained, but canonical generation and
  detector runs have not started.

## Dataset and evaluation values

| Item | Frozen or verified value | Executable source | Evidence/status |
|---|---|---|---|
| Classes | 16, IDs 0--15 | `configs/data_insp.yaml` | Verified across dataset YAMLs |
| INSP-DET train | 2,215 images, 4,435 boxes | `configs/data_insp.yaml` | Verified locally |
| INSP-DET validation | 276 images, 530 boxes | `configs/data_insp.yaml` | Used for `best.pt` selection |
| INSP-DET test | 278 images, 546 boxes | `configs/data_insp.yaml` | Earlier 228 count corrected |
| INSP-MOT-DET easy test | 352 images, 750 boxes | `configs/data_insp_mot_easy.yaml` | Evaluation only |
| INSP-MOT-DET hard test | 457 images, 1,172 boxes | `configs/data_insp_mot_hard.yaml` | Evaluation only; class 0 absent |
| Official checkpoint | source-validation `best.pt` | `src/training/train.py::train_yolo` | Accepted |
| Evaluation domains | clean, easy, hard test | `src/evaluate_yolo.py::DATASETS` | Implemented |
| Primary metric | mAP50-95 | `src/evaluate_yolo.py::extract_overall_metrics` | Accepted |
| Supporting metrics | mAP50, precision, recall, per-class AP | `src/evaluate_yolo.py` | Implemented |
| Validation thresholds | confidence 0.001, NMS IoU 0.7, max detections 300 | `src/evaluate_yolo.py::evaluate_single_dataset` | Explicitly frozen |

Target easy/hard data do not participate in checkpoint selection, object-size
statistics, generation tuning, or run acceptance.

## Detector training values

The environment is pinned to Ultralytics 8.4.46 in `requirements.txt`. These
values were checked against that installed version before the first run and are explicit in
`configs/train_baseline.yaml`; `src/training/train.py::train_yolo` passes them.

| Group | Values |
|---|---|
| Model/budget | pretrained `yolo11s.pt`; image size 640; 60 epochs; batch 16 |
| Reproducibility | detector seed 0; deterministic true; workers 8 |
| Optimization | AdamW; lr0 0.0005; lrf 0.01; beta1 (`momentum`) 0.9; weight decay 0.0005 |
| Warmup/loss | warmup 3.0 epochs; warmup momentum 0.8; bias LR 0.0; box 7.5; cls 0.5; dfl 1.5 |
| Runtime | AMP true; cache false; rectangular batches false; multi-scale 0.0; patience 100 |
| Execution mode | One GPU per run; global batch 16; no DDP; up to three independent runs may execute concurrently |
| Color | hsv_h 0.015; hsv_s 0.7; hsv_v 0.4; BGR swap 0.0 |
| Geometry | rotation 0.0; translation 0.1; scale 0.5; shear 0.0; perspective 0.0 |
| Flips | vertical 0.0; horizontal 0.5 |
| Mixing | mosaic 1.0, disabled for final 10 epochs; MixUp 0.0; CutMix 0.0; Ultralytics copy-paste 0.0 |

Albumentations is not installed in the main environment; optional
Albumentations blur or grayscale transforms must not be claimed.

Ultralytics `optimizer=auto` would ignore configured `lr0` and
`momentum`. For this 16-class, 60-epoch matrix it resolves to AdamW with
lr0 0.0005, beta1 0.9, and warmup bias LR 0.0. Those effective values are now
explicit, preventing dataset quantity or future library changes from silently
changing the optimizer.

YOLO11s is fixed for the complete experiment matrix; no detector model-size
ablation is planned. This keeps model capacity constant across generator and
synthetic-quantity comparisons.

Concurrent execution changes scheduling only. Each process is isolated to one
physical RTX 3090 and retains the same global batch, seed, optimizer, and run
configuration. Physical/logical GPU assignment and concurrent workload must be
recorded for every paper run.

## Cut-paste values and sources

The versioned source of truth is `configs/generation/copy_paste_v1.yaml`; the
entry point is `src/augmentation/generate_copypaste_dataset.py`. There is no
separate cut-paste pilot: the default command creates the canonical dataset once
the production gate is approved. It also requires a committed, clean Git
worktree so the recorded revision identifies the exact source used.

| Decision/value | Value | Implementation |
|---|---|---|
| Generator seed | 42, separate from detector seed | `generate_dataset` |
| Canonical release | 2,048 images, 128 per class | generation config `production` |
| Nested subsets | 512/1,024/1,536/2,048 = 32/64/96/128 per class | `build_balanced_class_schedule`, `create_subset_manifests` |
| Storage | one image/label copy; four prefix manifests | `create_subset_manifests` |
| Objects per image | one primary object | generation config `allocation` |
| Object assets | all 2,750 researcher-cleaned SAM3 RGBA assets eligible | `collect_object_bank`; audit manifest |
| Asset reuse | deterministic shuffled cycles with derived seed 43; no within-class reuse until its pool is exhausted | `build_balanced_asset_schedule` |
| Size source | all 4,435 INSP-DET train boxes; target data excluded | `src/analysis/analyze_object_sizes.py` |
| Size rule | observed class template within p10--p90 normalized box area | `load_size_templates` |
| Resize rule | background-relative; aspect preserved; each dimension <= 90% | `resize_rgba_to_target_area` |
| Placement family | automatic semantic support masks with human verification | Decision D017; generation config |
| First mask-model candidate | `facebook/sam3`; SAM License; HF commit `3c879f39826c281e95690f02c7821c4de09afae7` | run summary; support-mask config/script |
| Placement pilot sample | 10 deterministic backgrounds from each of bedroom, dining room, and hotel room; seed 42 | completed 2026-08-11; 30 backgrounds |
| Mask inference thresholds | score 0.30; mask 0.50; minimum area ratio 0.001; within-prompt IoU suppression 0.85 | `configs/placement/support_masks_sam3_v2.yaml`; pilot-approved for full proposals |
| Placement geometry | largest-component bed-top/table-top regions; floor disabled; footprint containment for lying objects; bottom contact for upright/asset-preserved objects | `support_geometry_v2.yaml`, full decisions v2, orientation policy v2; full-pool reviewed and generator-integrated |
| Annotation | visible alpha box converted to normalized YOLO xywh | `visible_bbox`, `bbox_to_yolo` |
| Output safety | nonempty output rejected; successful write required; exact composite duplicates rejected | `generate_dataset` |
| Provenance | asset/background paths, class, size template, realized area, placement, bbox, SHA-256, seed, QC status | output `metadata.json` |
| Dataset provenance | code revision/dirty state, package versions, input counts and hashes, source config hash | output `generation_config.json` |
| Manifest provenance | root-level portable `./images/...` paths, image count, and SHA-256 for each nested subset | output `manifest_checksums.json` |
| Training dataset gate | exact expected count, existing image/label pairs, zero duplicate paths, Ultralytics-compatible list resolution | `validate_training_dataset()` in `src/training/train.py` |
| Degradation mixture | 25% clean, 37.5% light, 25% medium, 12.5% heavy in every per-class 32-image block | generation config `degradation` |
| Degradation operations | Gaussian/motion blur, downscale-upscale, brightness/contrast, JPEG, Gaussian noise; severity-specific probabilities/ranges | `apply_degradations`; generation config `degradation.levels` |
| Degradation seed | generator seed + 2 = 44 | `build_degradation_schedule`; generation config `seed_offset` |
| Automatic dataset QC | all 2,048 images; paths/hashes/dimensions/labels/duplicates/area/prefix balance | executed `copy_paste_qc_v1.yaml`, active disposition `copy_paste_qc_v1_1.yaml`; `validate_copypaste_dataset.py` |
| Manual dataset QC | 4 images per class×severity cell = 256; complete review plus pre-results dataset-level researcher disposition | QC-v1.1 and generated `manual_review_sample.csv`/`manual_review_summary.json` |
| Eligible background pool | 527 reviewed backgrounds; 306 bed-top and 221 table-top supports | background eligibility v1; reviewed geometry-v2 manifest |

The three available background categories contain 1,166 images: bedroom 382,
dining room 387, and hotel room 397. The former three-band geometric heuristic
was rejected after qualitative inspection and is not approved for production.
The accepted replacement is a precomputed semantic support-region manifest with
review. The frozen proposal model is `facebook/sam3` at commit
`3c879f39826c281e95690f02c7821c4de09afae7`. The reviewed pilot accepted 45
regions across 28 backgrounds, froze the 16-class orientation policy, and
validated generator-side placement. Full-pool geometry-v2 review retained 306
bed-top and 221 table-top regions across 527 backgrounds. All floor regions are
disabled because 2D support masks cannot resolve foreground occlusion or depth.

Production is restricted to 527 backgrounds accepted by the complete support-
candidate review. The researcher had previously inspected the background pool;
the full contact-sheet pass provided a second visual screen and rejected the
confirmed laptop-containing example. This does not guarantee that tiny or
occluded target instances are absent, so that residual limitation must be
reported and checked again in the generated-dataset QC sample.

### Class-specific source area statistics

Percentages are normalized bounding-box area in INSP-DET train. Sampling uses
observed templates inside each class's p10--p90 interval.

| Class | Train boxes | p10 % | Median % | p90 % |
|---|---:|---:|---:|---:|
| Lighter | 303 | 0.16 | 0.86 | 7.45 |
| Matches | 91 | 0.60 | 2.26 | 6.93 |
| Scissors | 456 | 0.32 | 1.79 | 10.81 |
| Pliers | 166 | 0.53 | 2.13 | 12.83 |
| Knife | 451 | 0.58 | 2.41 | 11.16 |
| Shaver | 206 | 0.37 | 2.16 | 8.49 |
| Hammer | 97 | 1.28 | 4.34 | 34.07 |
| Cigarettes | 297 | 0.50 | 1.92 | 10.34 |
| Saw | 101 | 0.69 | 3.83 | 13.85 |
| Screwdriver | 348 | 0.25 | 1.40 | 11.12 |
| Wrench | 159 | 0.39 | 2.73 | 14.19 |
| Aerosol can | 469 | 0.38 | 2.39 | 9.79 |
| Battery | 379 | 0.05 | 0.41 | 2.52 |
| Alcohol | 397 | 0.55 | 2.61 | 12.68 |
| Mobile phone | 253 | 0.34 | 1.66 | 11.91 |
| Laptop | 262 | 2.56 | 11.68 | 38.28 |

## Object-bank audit evidence

`src/extraction/audit_object_bank.py` produced the local, Git-ignored evidence
under `data/processed/object_bank_sam3`. All 2,750 RGB/mask/RGBA triplets were
readable, dimension-matched, binary-mask consistent with alpha (IoU 1.0), and
free of exact RGBA duplicates. Direct metadata matched 1,564 assets; provenance
for 1,186 was reconstructed and class-verified. A deterministic 160-asset
visual sample produced 146 passes and 14 observations. Per the researcher's
manual cleaning decision, observations do not exclude assets.

## Planned full-scene GenAI values

The active generator is implemented and preflighted. Production remains locked
until the acceptance and annotation/QC gates pass.

| Item | Accepted or pending value | Status |
|---|---|---|
| Class taxonomy | Existing 16 names and IDs 0--15; no changes permitted | Accepted |
| Image content | Both background and target object are newly generated | Accepted |
| Real-image reuse | No real background pixels or RGBA object composite in the generated image | Accepted |
| Scene scope | Eight correctional-facility families: five detention living-space, one controlled property-inspection, and two supervised operational contexts | Accepted and frozen v1.1 |
| Context allocation | Four compatible families/class; property inspection shared by all classes; other scenes shared by 4--8 classes; eight images/assigned family in every 32-image class block | Accepted and frozen v1.1 |
| Canonical quantities | 512/1,024/1,536/2,048; exactly 32/64/96/128 primary targets per class | Accepted |
| Spatial conditioning | Class-specific source initialization plus target-only Canny; upright cylindrical spray-can geometry for Aerosol | Implemented in canonical generation |
| Development acceptance and background/scale pilots | Deterministic all-class reviews preceding canonical generation | Completed; reusable findings incorporated into the canonical pipeline |
| Canonical SDXL generation | 2,048 structured-background, source-initialized, target-only-Canny images with pose-derived labels | Generated, reviewed, QC-passed, and released |
| GenAI run provenance | Per-image class, scene, prompt, source, pose, seed, control strength, output hash, inference time, and release/QC state | Canonical clean and mixed manifests |
| Annotation | Realized pose alpha box written as YOLO geometry; paired degradation preserves it | Implemented and verified on 2,048 pairs |
| Extra target classes | Fully annotate or reject the image | Accepted |
| Target-test boundary | No prompt, scene, model, or QC tuning from easy/hard results | Accepted |

The frozen policy is `configs/generation/genai_scene_policy_v1.yaml`.
Its 64 class-to-scene assignments preserve exact class balance while
prioritizing semantic compatibility: every class appears in four scenes,
property inspection is shared by all classes, and the other scenes are shared
by 4--8 classes. Scene totals are therefore intentionally unequal. The policy
is grounded in the official MAIJA correctional-facility scope and the INSP
detention-room-search dataset description and was accepted before generation.

Exact feasibility models are frozen in
`configs/generation/genai_models_v1.yaml`. SDXL uses
`stabilityai/stable-diffusion-xl-base-1.0` revision
`462165984030d82259a11f4367a4eed129e94a7b` with
`diffusers/controlnet-canny-sdxl-1.0` revision
`eb115a19a10d14909256db740ed109532ab1483c` (OpenRAIL++, FP16, no refiner).
Qwen uses `Qwen/Qwen-Image` revision
`75e0b4be04f60ec59a75f475837eced720f823b6` with
`InstantX/Qwen-Image-ControlNet-Union` revision
`b13036f066d6dee7c20513e263d3d673055e9de8` (Apache-2.0, BF16 ControlNet).
The original Qwen base is retained because the selected ControlNet explicitly
documents that pairing. Qwen's transformer and text encoder are configured for
bitsandbytes NF4 4-bit quantization plus model CPU offload; RTX 3090 runtime and
peak VRAM remain to be measured.

`src/generation/run_full_scene_feasibility.py` is retained only as reusable
model-loading and environment-provenance support for the active generator.

Canonical generation is intentionally more diverse than this integration
case. `genai_generation_policy_v1.yaml` requires a unique deterministic layout
for every sample, eight unique layouts per class-scene-prefix block, at least
four shape/pose variants per class, and variation across camera, target
placement/scale/orientation, lighting, clutter/materials, prompt wording, and
sample seed. Identical controls within a class-scene block are forbidden.

`genai_degradation_v1.yaml` copies the executed cut-paste probabilities and
ranges exactly. Clean scenes are generated and annotated first; the complete
image then receives the class-balanced 25/37.5/25/12.5% clean/light/medium/heavy
schedule. Post-degradation QC must confirm target visibility and label geometry.

The GenAI environment is frozen at Diffusers 0.40.0, Transformers 5.5.4,
Accelerate 1.13.0, huggingface-hub 1.29.0, safetensors 0.8.0, and
bitsandbytes 0.50.2. These versions satisfy the resolved compatibility set and
avoid the earlier hub/safetensors pin conflicts. Every run still records its
resolved environment.

## Generated dataset and experiment evidence

- `cp_v1_seed42` was generated from clean commit `6c14f12` with 2,048 unique
  images, 128 per class, and exact per-class `32/48/32/16`
  clean/light/medium/heavy counts. Automatic QC passed.
- The deterministic 256-image review found generally aligned labels and visibly
  distinct degradation tiers. Lying assets preserve
  their original 2D pose rather than conforming to the support plane; upright
  objects and laptops frequently show implausible scale or contact; perspective
  and contact shadows are absent. These are documented baseline limitations,
  not object-bank exclusions or automatic-integrity failures.
- The candidate used 497 unique backgrounds; 1,532/2,048 placements used
  `bed_top` and 516 used `dining_table_top`. This concentration and the lack of
  support-depth-conditioned scale are reported as methodological limitations.
- Acceptable clean-domain mAP50-95 decrease remains `TBD`.
- Detector seeds beyond the seed-0 initial matrix remain `TBD`.
- Full-scene model pairs, immutable revisions, scene/diversity policy, and
  degradation policy are recorded. The final SDXL implementation uses 32
  reviewed structured background plates, class-specific source initialization,
  target-only Canny geometry, support-aware poses, and pose-derived labels.
  Qwen all-class work remains paused.
- The retained SAM3 asset metadata proves source images, classes, annotation
  indices, and SAM scores, but does not prove the exact model revision or full
  extraction command used for every historical crop. The current extraction
  source defaults (`facebook/sam3`, score 0.30, mask 0.50, minimum mask-area
  ratio 0.01) are code defaults, not yet recoverable run evidence.
- `src/background.py` names `ljnlonoljpiljm/places365-256px` as the background
  source and targets 500 images per configured category, but the historical
  download revision is not recorded. Generated metadata therefore records the
  SHA-256 of each background actually used.
- A paper run must record a committed code revision, environment/hardware,
  manifest checksums, checkpoint path, and evaluation JSON.
- The verified training environment uses Ultralytics 8.4.46 and has no broken
  package requirements. Training preflight enforces this exact version.

The seed-0 cut-paste matrix completed at code revision `f72caff`. Exact input
counts were 2,727/3,239/3,751/4,263 with zero corrupt samples. Relative to E000,
all four quantities improved easy by +0.041279/+0.045278/+0.040799/+0.056419
and hard by +0.016194/+0.020221/+0.050797/+0.035265, while clean changed by
-0.010331/-0.001737/-0.002357/-0.013097. The source evidence is the four
evaluation JSON files and checkpoint hashes in `EXPERIMENT_LOG.md`; the combined
paper-candidate evidence is `runs/evaluation/cut_paste/matrix_summary.csv` and
`.png`. These
are single-detector-seed findings, not variance or significance estimates.

`cp_v1_seed42` is accepted for CP-B0512--CP-B2048 as a simple cut-paste
baseline. No realism-driven regeneration will be performed in this matrix. Any
future improved generator must receive a new version and cannot be selected or
tuned using easy/hard test results from the current matrix.

The four CP runs were launched in fixed ascending order by
`train_copypaste_baselines.py --experiment all --evaluate`. Each run is trained,
evaluated, and plotted before the next begins. The orchestration is fail-fast
and writes an ignored progress record; it never branches or changes parameters
based on observed metrics.

The canonical SDXL clean manifest SHA-256 is
`ee9c4d2cc9cc7595e39bdfe92ba01835429fe566e9afd339f3c725d7392322c4`;
the released mixed manifest SHA-256 is
`90627a66ee9e40c9b636dc98cfe44859cc9580e4195009bae64daaf1af3db0da`.
The mixed set contains 512 clean, 768 light, 512 medium, and 256 heavy images,
with exact 32/48/32/16 counts per class. All 4,096 files decode as 1024x1024
RGB; all 1,536 degraded outputs differ from their clean source; paired labels
and annotation geometry match.

The SDXL matrix ran at revision `bff18a3` on physical GPU 1 exposed as logical
device 0. Input counts were 2,727/3,239/3,751/4,263 with no missing labels or
duplicate paths. Clean/easy/hard mAP50-95 was respectively
0.697123/0.409061/0.121801, 0.684565/0.420388/0.118238,
0.673075/0.433494/0.099994, and 0.664612/0.428149/0.090928 for 512 through
2,048. Exact checkpoint/evaluation hashes and durations are in
`EXPERIMENT_LOG.md`. Evaluation outputs use method folders under
`runs/evaluation/{baseline,cut_paste,sdxl,comparisons}/`.

### Placement literature context

- Ghiasi et al., *Simple Copy-Paste is a Strong Data Augmentation Method for
  Instance Segmentation*, CVPR 2021:
  https://openaccess.thecvf.com/content/CVPR2021/html/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_CVPR_2021_paper.html
- Dvornik et al., *Modeling Visual Context is Key to Augmenting Object
  Detection Datasets*, ECCV 2018: https://arxiv.org/abs/1807.07428

These works motivate copy-paste and context-aware placement. The project's
semantic support-mask preprocessing and human region verification are a
reproducible engineering design, not a literature-mandated standard step.

SAM3 candidate source: https://huggingface.co/facebook/sam3 . The repository
records its dedicated SAM License from
https://huggingface.co/facebook/sam3/blob/main/LICENSE .

## SDXL-FB2048 protocol (16-image v4 pilot finalized; production pending)

D031 defines a foreground/background-separated full-synthetic method.
The fixed target is 2,048 final 1024x1024 images, 128 per class, with nested
32/64/96/128-per-class prefixes. It requires at least 2,560 generated background
candidates, at least 160 isolated-object candidates per ordinary class, and 192
Aerosol candidates. Each accepted final image uses a unique accepted background
and unique accepted foreground instance. Exact hashes plus frozen perceptual
background-layout and foreground-appearance near-duplicate checks are required.
The retained foreground mask is the annotation source before and after localized
harmonization. These are predeclared design values, not completed run evidence.


Pilot and source-pool evidence, updated 2026-11-25:

| Item | Value / boundary |
|---|---|
| Current source pools | 94 registered backgrounds; 75 source-quality accepted foregrounds; original 16 pilot foreground selections preserved |
| 128-image background readiness | 86/128 class-scene slots; 42 shortages; includes exclusion of legacy thin Saw support |
| Review and retention evidence | `docs/reviews/active_source_inventory_20261125.json`, `foreground_source_review_20261125.json`, `artifact_cleanup_20261125.json`; 8 background rejections rescued |
| Segmentation | 16 accepted masks, current source alignment verified |
| Final pilot | 16 images at 1024x1024, one per class; assistant review accepted |
| Repair | 12 finals copied from v3; 4 deterministic color/shadow repairs |
| Reframing | Square crops for Shaver/Hammer; no aspect-ratio stretching |
| Exact repair sizes | Scissors 82x37; Shaver 88x29; Hammer 162x54; Saw 126x21 pixels |
| Source code | `src/generation/repair_fb2048_pilot.py`, revision `f07c22f` |
| Plan | `configs/generation/fb2048_pilot_placement_v4.yaml`, parent hashes frozen |
| Release artifact | `data/synthetic/sdxl_fb2048_v2/pilot/final_placement_v4/release_manifest.json` |
| Release SHA-256 | `52bb3f5f5d3741fed85410aab92735d5160bcc3f5eff44660dc4d5aeb8c13807` |
| Meaning | `pilot_accepted`, assistant screening only; training forbidden; production locked |
| Remaining work | Scalable placement/diversity/QC freeze, production, detector training/evaluation |

The four repairs do not use a learned final-image person screen; screening is
inherited from the reviewed source pools and supplemented by manual final checks.
No detector effectiveness result follows from this pilot. Historical canonical
SDXL images and the retired standalone shape-guided preview images are no longer
local; method/configuration history, checkpoints and numerical evaluations remain.

Cleanup provenance amendment (2026-11-25): 122 background source images and
89 foreground source images were removed after review, with active manifests
filtered and all original generation/review metadata archived. Foreground bank
quality (75) is separate from frozen pilot selection (16) and accepted masks (16).
The 132 removed periodic checkpoints belonged to completed runs; every `best.pt`,
`last.pt`, evaluation artifact and cut-paste output was hash-verified unchanged.
Cut-paste source use was recomputed from all 2,048 metadata rows: 497 unique
backgrounds and 1,744 unique object assets (527 background / 2,750 object eligible
pools). Nested quantities are overlapping prefixes, not disjoint generated sets.

Source-pool reporting amendment (D037, 2026-11-25): accepted earlier backgrounds
remain eligible when later generator revisions are developed. The final dataset
may therefore combine sources from several revisions after common final-composite
QC; it is not required to contain only the last generator's output. Report final
source counts/exclusions by revision, preserve candidate/parent/pair IDs and seed,
prompt and model/code/config provenance, and freeze selection before detector
training and target-test evaluation. Source acceptance is not final-use approval.
Matched off/on development pairs and same-parent derivatives cannot both count
as independent final backgrounds. No detector-effectiveness claim follows from
this source-pool policy or the prepared 16-candidate layout diagnostic.

Layout diagnostic outcome (2026-11-25): all 16 off/on candidates reviewed;
uncontrolled joint passes 4/8, Canny 1/8. The predeclared controlled-expansion gate
failed. Five quality passes yielded four independent registered sources (one per
pair), so active backgrounds increased from 90 to 94 and quota readiness from
82 to 86/128. All 90 prior sources and 75 foregrounds remain unchanged. This is
one-seed-per-scene development evidence, not a detector result or a statistical
ranking. The frozen comparison and source-selection lineage are preserved in
`reviews/background_layout_review_20261125.json` and the completed experiment.
