# Paper Outline

## Current writing boundary

The experimental scope covers real-only, cut-paste, Stable Diffusion + ControlNet, Qwen + ControlNet, and the prospective SDXL-FB2048 follow-up. Report only completed experiments.

The first English IEEE working draft is now in [`../paper/main.tex`](../paper/main.tex)
(2026-11-25). It covers all 11 completed seed-0 runs, with generated tables,
a quantity-response figure candidate, and 14 primary-source references.
Writing boundaries, figure placement proposals, reference-to-claim mapping,
and remaining verification work are in
[`../paper/REVISION_NOTES.md`](../paper/REVISION_NOTES.md).
No target conference or page limit has been fixed. LaTeX compilation has not
been verified because this environment has no TeX/BibTeX toolchain.

## 1. Introduction

- Clean-to-video domain shift and practical motivation.
- Primary objective: improve mAP50-95 on both INSP-MOT-DET easy and hard while preserving acceptable clean-domain performance.
- Need for synthetic images that represent blur, low resolution, lighting variation, compression, occlusion, and background diversity.
- Motivation for comparing traditional and GenAI generation across equal data quantities.
- Contributions must match completed experiments.

## 2. Related Work

- Synthetic data for object detection.
- Copy-paste augmentation.
- Context-aware object placement and semantic support-surface constraints.
- Stable Diffusion, Qwen, and controlled image generation.
- ControlNet and spatial conditioning.
- Domain generalization under image/video degradation.

## 3. Data and Problem Definition

- INSP-DET train/validation/test.
- INSP-MOT-DET easy/hard test splits.
- Sixteen-class label space.
- SAM3 masks, RGB crops, and RGBA crops.
- Observed target-domain characteristics.

## 4. Baseline Detector and Evaluation

- YOLO11s and the frozen training configuration in `METHODOLOGY_TRACEABILITY.md`.
- Real-only experiment E000.
- Source-validation selection of `best.pt`.
- mAP50-95 primary metric and supporting metrics.
- Clean/easy/hard evaluation protocol.

## 5. Synthetic Generation Baselines

### 5.1 Cut-paste

- SAM3 object assets and class-specific source-derived sizing.
- Automatically proposed, human-verified semantic support masks (**accepted;
  SAM3 v2 and geometry-v2 full-pool reviewed; 527 support regions accepted
  across 527 backgrounds, with floor placement excluded**).
- Exact mask-model revision, prompts, thresholds, pilot sampling, license, and
  human-review protocol.
- Footprint/contact-anchor placement rules and their 2D-geometry limitations.
- Fixed and executed degradation-v1 clean/light/medium/heavy mixture,
  operation ranges, and post-composite application.
- Annotation and provenance.

### 5.2 Stable Diffusion + ControlNet

- Executed structured-background, source-initialized target generation with
  target-only Canny conditioning; report its actual construction rather than
  describing it as foreground/background generation from scratch.
- MAIJA-aligned scene families are not limited to the three cut-paste
  background categories. Contexts may be class-relevant but must overlap
  across classes to limit background shortcuts.
- Frozen v1.1: eight correctional-facility scene families and four assigned
  families per class. Class balance is exact; scene frequency is allowed to
  vary to avoid semantically weak class-scene pairs. Report as final
  methodology.
- Preserve the existing 16 class names, IDs, and order without modification.
- SDXL 1.0 and Canny ControlNet immutable revisions, FP16/no-refiner choice,
  shared feasibility control, prompts, inference values, and pilot validation.
- Canonical diversity axes and unique-control requirement; distinguish the
  one-image integration case from production layout sampling.
- Apply the same post-generation degradation-v1 schedule and ranges as the
  cut-paste baseline after clean-scene annotation.
- Annotation and quality control.

### 5.3 Prospective full-synthetic SDXL-FB2048 follow-up

- Keep separate from the executed SDXL baseline unless its generation, QC,
  detector training, and evaluation are completed.
- Generate 2,048 accepted target-free backgrounds and 2,048 accepted isolated
  foregrounds from scratch, with exactly 128 foregrounds per class.
- The 16-image v4 pilot is finalized after assistant screening; production and
  FB2048 detector experiments are pending.
- Describe the actual hybrid pilot: 12 inherited localized-diffusion finals and
  four deterministic color/shadow repairs, with close framing for Shaver/Hammer.
  Derive annotations from retained masks and distinguish this from the original
  all-diffusion design.
- Pilot acceptance is not researcher production approval or detector evidence.
### 5.4 Qwen + ControlNet

- Complete-scene generation under the same class, quantity, and scene-allocation policy as Section 5.2.
- Preserve the same immutable 16-class taxonomy.
- Original Qwen-Image and InstantX Union ControlNet immutable revisions,
  compatibility basis, NF4/offload strategy, prompts, spatial conditioning,
  measured RTX 3090 feasibility, and pilot validation.
- Use the same class/scene/layout/seed and degradation schedules as SDXL while
  generating pixels independently.
- Annotation and quality control.

### 5.5 Class-balanced allocation

- Deterministic balanced ordering across 16 classes; divisible quantities require no remainder allocation.
- Quantities: 512, 1,024, 1,536, and 2,048, giving exactly 32, 64, 96, and 128 images per class.

## 6. Experimental Setup

- One RTX 3090 per detector run, global batch 16, no DDP.
- Up to three independent experiments may run concurrently; record physical
  GPU assignment, environment, timing, and concurrent workload.

- Thirteen configurations per seed.
- Equivalent training and evaluation budgets.
- Seeds, hardware, software, and dataset manifests.
- Synthetic provenance and annotation checks.
- Clean-domain preservation reporting.

## 7. Baseline Results

- Overall multi-domain results: nine core configurations and two clean-SDXL
  ablations are complete. The four Qwen configurations completing the planned
  13-run core matrix remain pending; FB2048 is a separate follow-up.
- Synthetic-quantity response for each generator.
- Equal-quantity generator comparisons.
- Per-class gains and losses.
- Clean-to-target trade-offs.
- Failed or invalid experiments.
- Current cut-paste seed-0 evidence: every quantity improves easy and hard over
  E000 while slightly reducing clean performance; the response is non-monotonic.
- Report CP-B1024 as the best clean-preserving trade-off, CP-B1536 as the
  highest hard result, and CP-B2048 as the highest easy result without treating
  one seed as statistical proof.

## 8. Baseline Analysis

- Which generator benefits easy and hard domains most?
- Does performance saturate or decline with more synthetic data?
- Does synthetic data harm clean-domain performance?
- Qualitative successes and failures.
- Synthetic realism, annotation quality, and placement limitations.

## 9. Limitations and Validity

- Synthetic label noise and realism.
- GenAI placement and conditioning reliability.
- Dataset size and class imbalance.
- Multiple-seed and compute limitations.
- Target test sets must not tune the active baseline methods.

## 10. Conclusion

- State only supported baseline findings.

## Planned tables and figures

- Dataset/domain summary.
- Thirteen-configuration experiment matrix.
- Synthetic generation examples from all three methods.
- Equal-quantity main-results table.
- Quantity-response plots per generator.
- Per-class clean/easy/hard comparison.
- Target gain versus clean-domain change.


Current figure locations are indexed in `RESULTS_SUMMARY.md`. Reuse numerical
plots from `runs/evaluation/`; pilot review sheets are qualitative generation
checks and must not be presented as new detector-performance results.
