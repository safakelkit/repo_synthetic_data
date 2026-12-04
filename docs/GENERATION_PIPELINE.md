# GenAI Generation Pipelines

This file records the executed SDXL baseline and the separately generated
foreground/background follow-up.

## Current FB2048 checkpoint — 2026-12-03

The source-reuse follow-up uses 480 generated backgrounds and 471 masked
foregrounds. The first 2,048-image set completed structural checks and remains
pending visual approval. The repaired v2 CPU renderer uses an inset support
region, footprint-aware shadows and class-specific visibility checks. Its
2,048-pair plan covers every approved source and its render is underway. No
detector has been trained on this follow-up. See the
[FB2048 runbook](FB2048_FINAL_PIPELINE.md) for the current command and review
status.

## Historical checkpoint — 2026-11-25

`data/synthetic/sdxl_fb2048_v2/pilot/final_placement_v4/` records the
assistant-reviewed 16-image pilot, with status `pilot_accepted` and training
prohibited.
After authorized review and cleanup, active registered pools hold 94 background images and
75 source-quality accepted foregrounds. The exact 16 selected foregrounds and
16 masks remain unchanged; 59 additional quality passes await new-batch selection
and segmentation. The 128-image allocation has 86 eligible background slots and
42 shortages, plus a minimum foreground count shortage of 53. The legacy thin
Saw support is preserved but excluded from generic composition readiness.

Eight background support rejections were corrected; 122 rejected background
images and 89 rejected foreground images were deleted. Active manifests and
review IDs match retained files; original metadata and deletion records are
archived. `pruned_records` reserve deleted candidate IDs/seeds. Foreground bank
quality is in `foregrounds/source_quality_review.csv`; the separate `review.csv`
retains the frozen 16-image pilot selection (its other pending rows mean pending
new-batch selection). Neither source-quality acceptance nor a crop proposal is
final-composite approval. No 128-image final composition or detector run exists.
Failed v1/v2 completion commands below are historical and cannot resume after
cleanup. Current evidence: `docs/reviews/active_source_inventory_20261125.json`,
`foreground_source_review_20261125.json` and `artifact_cleanup_20261125.json`.

## Executed SDXL baseline — preserved

- SDXL inpainting and Canny ControlNet revisions are fixed by the canonical
  configuration and recorded in every manifest.
- Thirty-two reviewed structured background plates provide semantically valid,
  diverse correctional-facility interiors with furniture, fixtures, depth, and
  support surfaces.
- Class-specific source initialization and target-only Canny geometry preserve
  identity while allowing the model to integrate the object into the scene.
  Background Canny edges are excluded from target conditioning.
- Pose selection uses support geometry and scene perspective. YOLO boxes are
  written from the realized pose alpha box rather than inferred from prompt text.
- Aerosol uses an upright cylindrical spray-can initialization and explicit
  cap/nozzle language. Its 128 canonical outputs passed visual and box review.
- Generation first writes a clean 2,048-image dataset. Degradation is then
  applied to the complete rendered image, keeping label geometry unchanged.

## Historical canonical release (image files no longer local)

The following release was executed in September. Its image directories were
removed in the researcher-requested reset; these are historical paths, not
currently available training inputs. Checkpoints and evaluation artifacts remain.

- Clean root: `data/synthetic/sdxl_background_diversity_experiment/canonical_clean_2048_v1/`
- Mixed root: `data/synthetic/sdxl_background_diversity_experiment/canonical_mixed_degradation_2048_v1/`
- Images: 2,048; 128/class; 1024x1024 RGB; all decoded successfully.
- Nested subsets: 512/1,024/1,536/2,048 with 32/64/96/128 images per class.
- Mixed schedule: 512 clean, 768 light, 512 medium, 256 heavy; every class has
  exact 32/48/32/16 counts.
- All 1,536 non-clean outputs differ from their sources; all 512 clean members
  remain unchanged. Labels are identical across paired clean/mixed images.
- Researcher visual approval plus stratified independent review and complete
  structural QC released the datasets for training on 2026-09-09.

Source files:

- `configs/generation/sdxl_generation.yaml`
- `src/generation/run_sdxl_depth_background_experiment.py`
- `configs/generation/genai_degradation_v1.yaml`
- `src/augmentation/degrade_sdxl_dataset.py`

Degradation-only detector matrix preflight:

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python src/training/train_sdxl_baselines.py --experiment mixed-all --preflight-only --evaluate
```

Training and three-domain evaluation:

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python src/training/train_sdxl_baselines.py --experiment mixed-all --evaluate
```

Evaluation artifacts are grouped under `runs/evaluation/sdxl/mixed_degradation/`.

## Historical unique-source design — SDXL-FB2048

The original design planned independently generated foregrounds and backgrounds
with unique components per composite. It required generated source pixels.
The current D041 source-reuse method is specified in the
[FB2048 runbook](FB2048_FINAL_PIPELINE.md).

### Fixed construction

1. Generate a surplus pool of target-free indoor backgrounds at 1024x1024.
2. Accept exactly 2,048 backgrounds: one unique background per final image.
3. Generate isolated foreground candidates from scratch with SDXL, accepting
   exactly 128 valid instances for each of the 16 fixed classes.
4. Extract and retain an alpha mask for every foreground. Reject wrong-class,
   malformed, duplicate, truncated, or unsegmentable candidates.
5. Pair foregrounds and backgrounds one-to-one under the frozen context matrix;
   sample pose and scale without using clean/easy/hard test results.
6. Compose from the retained mask and apply localized diffusion harmonization
   for lighting, edge, shadow, and physical-contact consistency. This is the
   original design: the accepted v4 pilot uses deterministic appearance matching
   for four repaired classes; its production use still requires policy freeze.
7. Derive the YOLO box from the final retained visible mask, never from prompt
   text or an expected control rectangle.

### Diversity and quality gates

- Final quantity is 2,048, not 2,024, so every class has exactly 128 targets.
- Pixel hash uniqueness alone is insufficient. Background layout/scene
  similarity and foreground appearance/shape similarity must also pass frozen
  near-duplicate thresholds.
- Minimum candidate surplus is 25% (at least 2,560 backgrounds and 160 object
  candidates per ordinary class); Aerosol retains a 50% surplus because its
  cap/nozzle identity has historically produced more failures.
- Each final image contains one primary project-class target. Any additional
  project-class instance must be annotated or the image rejected.
- Nested 512/1,024/1,536/2,048 prefixes remain exactly class-balanced.
- Production remains blocked until same-size all-class pilots validate object
  identity, background realism, segmentation, compositing, harmonization, and
  annotation integrity.

### Implemented pilot workflow

The pilot configuration is `configs/generation/sdxl_fb2048_v2.yaml`; the runner
is `src/generation/run_sdxl_fb2048_pipeline.py`. The initial schedule generates
64 background and 128 foreground candidates;
targeted extensions brought the historical v2 pilot to 64 backgrounds and
204 foreground candidates in the historical pilot (removed on researcher
request). A revised pilot requires explicit review decisions before SAM3
segmentation and again before the 16-image composition stage. Exact duplicate
files, invalid mask geometry, incorrect class counts, review/manifest drift,
and existing output directories stop the run. Production is locked in config.
The 64-background pilot covers all four scene assignments for every class.

The revised stage order is foreground candidates → source identity review →
SAM3 masks and mask review → background candidates and diversity review →
composition and final review → optional light-degradation experiment. The
`backgrounds` command now refuses to launch until accepted segmented
foreground quotas are complete for all 16 classes. Production background
prompts must also cover at least six support, composition, camera, lighting,
and material variants per class and four recipes per assigned scene. Generated
background images still require perceptual and visual uniqueness review.

An isolated shape-guided SDXL experiment is available in
`src/generation/run_shape_guided_foreground_pilot.py`. It draws non-photographic
object topology for Scissors, Pliers, and 9V Battery, uses a lower Canny scale
of 0.55, and generates two candidates per class in a separately named output
directory. The first eight images across two runs improve single-object
readability but retain visible shape/material errors. They are experimental,
not approved foregrounds for FB2048, and cannot unlock production.

Run each preflight on its assigned GPU. Unlike a structural dry run, this loads
the real model/tokenizers and checks every scheduled prompt against both CLIP
77-token limits before creating output directories:

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py --stage foregrounds --gpu 0 --preflight-only
# After foreground and segmentation review:
CUDA_VISIBLE_DEVICES=0 ../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py --stage backgrounds --gpu 0 --preflight-only
```

Run foreground generation and segmentation review before the background
preflight; the background command uses the same source acceptance gate.

Remove `--preflight-only` only for the current stage. After background and
foreground generation, fill the required manual check columns and edit
`review_status`/`review_reason` in their review CSV files. Accepted backgrounds
also require a normalized safe support rectangle (`support_x1`, `support_y1`,
`support_x2`, `support_y2`). After segmentation, review the RGBA/mask rows in
the same way. Every generated final remains training-forbidden pending final review.

Before segmentation, run the read-only source review audit:

```bash
../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py --stage audit
```

It reports accepted, pending, rejected, and missing counts for each class and
checks that review metadata still matches the immutable candidate manifests.
`ready_for_segmentation` requires the foreground quota;
`ready_for_background_generation` requires accepted masks; `source_pools_ready`
requires both accepted masks and backgrounds. It does not load a model,
change review decisions, or release production.

If an accepted foreground changes after segmentation, repair the selected masks
instead of rerunning the original segmentation command against existing output:

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py --stage segment --gpu 0 --repair-existing
```

Repair preserves accepted masks and their review rows only when source pixels,
SAM3 text prompts, stored file hashes, and automatic geometry remain valid.
New masks remain pending visual review. Each newly generated mask has a
`segmented_foregrounds/review_sheets/<candidate_id>.jpg` preview showing its
source, mask overlay, and cutout on white. The completion message reports the
reused and new mask counts. For the current pilot the selected phone is
`fg_c14_0069`; the old phone mask belongs to `fg_c14_0131`. The expected repair
is 15 reused masks and one new phone mask. Keep the accepted controlled saw
`fg_c08_control_0008`; its tabletop projection is already in the composition
configuration.

Review the new phone preview and full-resolution mask/RGBA before setting its
`mask_correct=yes` and `review_status=accepted` in the mask review CSV. Rerun
`--stage audit`; `segmented_sources_current` and `source_pools_ready` must both
be true before the composition preflight and launch:

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py --stage compose --gpu 0 --placement-plan configs/generation/fb2048_pilot_placement_v3.yaml --preflight-only &&
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py --stage compose --gpu 0 --placement-plan configs/generation/fb2048_pilot_placement_v3.yaml
```

The original composition attempt contains only eight images (classes 0–7),
without a completion manifest or review CSV. Its terminal failure cause has not
been established. Preserve it as incomplete; do not finalize it or use it for
training. Visual review found floating matches/cigarettes, edge-crossing tools,
and an unsupported upright pliers pose.

The replacement pilot uses `configs/generation/fb2048_pilot_placement_v3.yaml`.
It binds each of the 16 placements to the exact accepted background and cutout
hashes, with newly inspected support rectangles, surface-relative size limits,
rotation and foreshortening. Flat silhouettes must fit wholly inside the
surface rectangle; upright/seated objects anchor their base inside it. This is
a pilot-specific placement plan, not a validated production geometry policy.
Scene pixels outside the actual harmonization mask are restored exactly, and
the initial contact shadow is applied only once.

Inspect the same placement code without loading a GPU model:

```bash
../env_sam3/bin/python src/generation/run_sdxl_fb2048_pipeline.py \
  --stage placement-preview \
  --placement-plan configs/generation/fb2048_pilot_placement_v3.yaml
```

The 16 CPU composites and `contact_sheet.jpg` are under
`pilot/final_placement_v3_preview/`. These are pre-diffusion previews, not
accepted final images. The GPU commands above write `pilot/final_placement_v3/`
and refuse to overwrite an existing output. Source masks and the old `final/`
are retained. To finalize the replacement after all final reviews pass, also
supply the identical `--placement-plan` to `--stage finalize`; its hash must
match the generated manifest. Keep a terminal log on the next GPU run to
diagnose any interruption.

Run each GPU command manually on an available physical GPU after committing
the pipeline changes. Review the resulting 16 images for identity, support
contact, scale, perspective, and mask-derived boxes. This pilot does not unlock
production or authorize detector training.

Background and foreground generation use separate stage locks, atomically write
images, and reuse partial images only when their embedded generation fingerprint
matches the exact config, model, seed, prompt, and inference parameters. They can
run concurrently on different GPUs and safely resume with the same command.

The frozen COCO YOLO11s checkpoint screens every generated background,
foreground, and final image for people. A detection is an irreversible automatic
rejection for that candidate; manual `no_human=yes` remains required because a
person detector may miss isolated hands or small figures.

Foreground retries are class-routed from the v2 pilot evidence. Every class now
has a positive-only geometry description and a class-specific negative prompt.
Simple classes remain text-to-image; ambiguous classes use text-to-image with
strict review; Scissors and Cigarettes retain a separate synthetic-Canny route.
Automatic person rejection is retained, while object
count remains a manual hard gate because generic component counts cannot safely
separate true duplicates from articulated parts, packaged contents, or shadows.

The controlled pilot retained usable identity only for Scissors and Cigarettes.
Pliers, Saw, and Battery are reassigned to the strict text-to-image route and
have a named twelve-image fallback plan (`failed_control_text_fallback`). This
focused plan appends new candidates without rerunning accepted backgrounds or
the complete foreground pool.

The initial pool is extended without deleting accepted candidates by
`src/generation/extend_sdxl_fb2048_candidates.py`. Extensions preserve existing
review decisions, append new immutable manifest records, use new deterministic
seeds, and add only the new candidates as `pending`. Background retries use an
explicit lower-third support-surface prompt; foreground retries may use frozen
class-specific corrective wording. The extension preflight loads the real SDXL
tokenizers before producing any image.
Named focused retry plans are single-use; a repeated invocation fails before
loading the generation model. Further attempts need a separately named plan.

Background diversity is not seed-only. Scene-specific recipes cross independent
support, composition, camera, lighting, material, and guidance axes. Foreground
diversity is also not seed-only: class-specific physical variants cross eight
viewpoints and four condition profiles, producing 160 unique prompts per normal
class and 192 for Aerosol.

Composition uses the reviewer-marked safe support rectangle for each accepted
background and class-specific object-size ranges. Fixed scene-wide placement
centers are no longer used. Exact hashes, within-class foreground dHash checks,
background dHash checks, immutable file hashes, and structured manual acceptance
all gate composition. Production output is interleaved by class and writes
balanced 512/1,024/1,536/2,048 subset manifests.

For geometry-sensitive classes, the experimental controlled runner is
`src/generation/generate_sdxl_fb2048_controlled_retries.py`. Its current retry
schedule draws synthetic filled shapes and Canny edges for Scissors, Pliers,
Saw, Aerosol and PP3 Battery, with a short class-specific identity prompt and
class-specific ControlNet scale. No real object pixels or silhouettes enter
these controls. The first 20-image retry improved Scissors, Pliers, Saw and
Battery identity; controlled Aerosol still failed. A separate text-only
deodorant body-spray retry yielded two recognizable Aerosol candidates. These
are candidate observations, not accepted sources. All outputs append to the
immutable pilot manifest as pending review rows. The controlled runner requires
`--allow-experimental` and is not approved for production.

After every final review row is accepted with all required checks, run the
`finalize` stage. It revalidates image hashes, labels, class identity, perceptual
uniqueness, and review completeness before writing `release_manifest.json`.

Only after a 2,048-image clean production release, an optional experiment may
derive a separate 75% clean / 25% light set using
`src/augmentation/derive_fb_light_degradation.py` and
`configs/generation/fb_light25_experimental.yaml`. The clean files stay
untouched. Every 512/1,024/1,536/2,048 prefix has exact class and severity
balance. The derived set remains training-forbidden pending visibility review;
the historical medium/heavy mix is not silently reused.

```bash
../env_sam3/bin/python src/augmentation/derive_fb_light_degradation.py \
  --source-release data/synthetic/sdxl_fb2048_v2/production/final/release_manifest.json \
  --output-root data/synthetic/sdxl_fb2048_v2/production/light25_experiment \
  --preflight-only
```

Remove `--preflight-only` only after the clean production release exists and
the derived experiment is scheduled. Its image/label manifest and operation
parameters are written independently of the clean release.

### Four-class deterministic repair after the placement-v3 pilot (2026-11-24)

The complete v3 pilot passed file/hash, class coverage, exact retained-mask box,
YOLO label, source replay and outside-edit-region pixel checks. Assistant visual
screening accepted 12 images and rejected Scissors, Shaver, Hammer and Saw. This
is an assistant pilot screen, not researcher approval or production release.
Scissors, Hammer and Saw acquired extra contours in the local diffusion region;
Shaver shrank to a 28x6-pixel box at 1024 resolution (about 17.5x3.75 at the
frozen 640-pixel detector input). Correct mask-derived boxes alone therefore do
not establish that diffusion has preserved the realized object geometry.

Historical scissors evidence was recovered from local conversation archives:

- The 2026-09-02 sessions record successful SDXL silhouette-controlled scissors.
  Commit `1ea46d0` independently records plausible blades, pivot, handles and
  table placement, using asset `02_IMG_0050121_obj_02_crop_000047` as a binary
  control. This older baseline used real-derived geometry and must remain
  distinct from the current generated-from-scratch foreground policy. Its old
  image outputs were removed in the documented 2026-11-18 reset.
- The 2026-11-18 session explicitly identifies `fg_c02_control_0002` as a usable
  generated scissors candidate with two handle loops and a shared pivot. That
  accepted source and its segmentation are still available and are reused.
  The present final-image failure is downstream of this source generation.

Relevant primary literature and its actual scope:

1. [Dwibedi et al., Cut, Paste and Learn, ICCV 2017](https://arxiv.org/abs/1708.01642)
   demonstrates mask-based compositing for detection, including the importance
   of handling compositing artifacts. It does not guarantee success here.
2. [Cong et al., DoveNet, CVPR 2020](https://github.com/bcmi/Image-Harmonization-Dataset-iHarmony4)
   frames harmonization as making foreground appearance compatible with the
   background. [Guo et al., Intrinsic Image Harmonization, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Guo_Intrinsic_Image_Harmonization_CVPR_2021_paper.pdf)
   separates illumination and reflectance compatibility. These support treating
   appearance matching separately from object shape. We do not implement or
   claim results from either learned model; the repair uses the existing
   deterministic LAB color adjustment and alpha-derived contact shadow.
3. [Avrahami et al., Blended Diffusion, CVPR 2022](https://arxiv.org/abs/2111.14818)
   uses spatial blending for local edits and background preservation. It does
   not establish topology preservation inside editable regions. In our ring
   mask, frame holes and space beside blades are editable background, which
   explains why preserving foreground pixels alone did not prevent additions.
4. [Dvornik et al., On the Importance of Visual Context for Data Augmentation
   in Scene Understanding](https://arxiv.org/abs/1809.02492) shows that context
   affects the usefulness of pasted objects. It motivates inspecting actual
   support/camera compatibility rather than merely fitting a rectangle.
5. [Kisantal et al., Augmentation for small object detection, 2019](https://arxiv.org/abs/1902.07296)
   documents small-object detection difficulties. It does not prescribe our
   numerical readability floors or justify arbitrarily enlarging objects.

Engineering inference for this pilot: bypass geometry-generating diffusion for
these four repairs. Keep the approved synthetic scissors and hacksaw silhouettes
and their holes unchanged. Use square, recorded crops of the same accepted
Shaver/Hammer plates for closer framing; do not stretch the background aspect
ratio. Relax Hammer foreshortening from 0.40 to 0.85. Recompute support placement,
contact shadow, masks and labels in the new camera framing. Keep the other 12
final images, labels, controls and masks byte-identical to their reviewed parent.
This is a named deterministic repair ablation, not a claim that a generic
production placement policy has been validated. Do not select it using target
split detector outcomes.

`configs/generation/fb2048_pilot_placement_v4.yaml` freezes exact parent manifest,
review and placement-plan hashes, records both square crops, and includes
pilot-specific minimum box dimensions. A failed floor aborts rather than forcing
an unrealistic scale. Checked preview boxes are Scissors 82x37, Shaver 88x29,
Hammer 162x54 and Saw 126x21 at 1024 resolution. These are engineering review
checks, not literature-derived thresholds or detector performance evidence.

```bash
# CPU only: validate inputs, all parent artifacts, geometry and output safety.
../env_sam3/bin/python src/generation/repair_fb2048_pilot.py --preflight-only
# Write the separate repaired pilot after committing the frozen implementation.
../env_sam3/bin/python src/generation/repair_fb2048_pilot.py
```

The command writes `pilot/final_placement_v4/`, copies the 12 accepted decisions
with their original attribution, and leaves all 4 repaired rows pending review.
No GPU/model download is needed. Person screening for repaired composites is
explicitly inherited from the reviewed source pools; it is not a new final-image
YOLO run. Manual no-human and other final checks remain mandatory for the four
repairs. The original v3 finals and reviews are retained. Re-running refuses an
existing final-v4 directory. Normal diffusion `--stage compose` rejects repair
plans so the deterministic policy cannot silently become a diffusion run.
Finalization, after fresh review, uses the identical v4 plan with the existing
`--stage finalize`; production stays locked and training stays forbidden.

### Verified v4 final review and storage status

All four repairs were checked on their actual final outputs, including full
scenes and detail crops. The resulting 16 accepted assistant review rows passed
the existing finalizer; `release_manifest.json` is present. This closes the pilot
screen only, not researcher production approval or detector validation.

On 2026-11-24, unused PNG outputs/controls from the separate experiments
`sdxl_shape_guided_v1` and `sdxl_shape_guided_pliers_v2` were removed on user
request. Their manifests and generation code are retained. Their old output
paths below/in historical logs are not live image evidence. The entire current
`sdxl_fb2048_v2` pipeline, including v3 parent artifacts, remains preserved.

## Isolated background completion — 2026-11-25

`complete_fb2048_backgrounds.py` and
`configs/generation/fb2048_background_completion_v1.yaml` address only the
measured background shortages. They leave the main configuration, original
pilot tree, accepted finals and review CSVs unchanged. New assets live under
`data/synthetic/sdxl_fb2048_v2/background_completion_v1/`.

The plan derives 53 missing slots across 35 class-scene pairs from the recorded
review and the current generic support gate. It schedules 106 candidates,
2/missing slot, only for those pairs. A broad empty foreground table takes
priority in both SDXL text encoders; scene context stays behind it. Materials,
views, lighting and seeds vary. This is a diagnostic prompt change, not evidence
that all new candidates will pass or that the 128-image quota is complete.

`--stage plan` freezes all 729 current protected source/code/config file hashes.
`--stage preflight` validates those hashes, foreground-mask/source alignment,
source hashes, the frozen person-detector hash, deterministic deficit coverage,
unique prompt pairs/seeds and both locally cached CLIP token limits on CPU.
Generation additionally requires a clean Git tree, an available CUDA device and
runtime tokenizer validation. It uses verified PNG provenance for restart and
a recoverable transaction for manifest/review publication. Rerunning preserves
already generated records and manual decisions. A conflicting partial PNG or
source edit stops the run. Do not regenerate the plan after a source edit without
reviewing the new source state.

Start with 12 candidates to inspect whether the empty-table framing fixes the
observed support failures:

```bash
cd /data/skelkit/repo_synthetic_data
../env_sam3/bin/python src/generation/complete_fb2048_backgrounds.py --stage plan && \
../env_sam3/bin/python src/generation/complete_fb2048_backgrounds.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/complete_fb2048_backgrounds.py --stage generate --gpu 0 --limit 12
```

Choose an available physical GPU for `CUDA_VISIBLE_DEVICES`; `--gpu 0` is its
logical index. The first 12 candidates are a framing diagnostic, not a final
selection. Inspect `background_completion_v1/review_sheets/`; record target-free,
no-human, photorealistic and safe support-box checks in that pool's `review.csv`.
Person-detector negatives still require visual screening. If the framing passes,
continue the same schedule without overwriting the first batch:

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/complete_fb2048_backgrounds.py --stage generate --gpu 0 && \
../env_sam3/bin/python src/generation/complete_fb2048_backgrounds.py --stage audit
```

`audit.json` records generated/pending/accepted counts, candidate near-duplicate
pairs against all original backgrounds and remaining class-scene slots. Accepted
exact/perceptual duplicates cannot count toward completion. Manual acceptance
also needs support coordinates; original thin Saw support stays excluded. The
new pool is not merged into the original CSV or passed to the existing 16-image
composer automatically. A later explicit pairing schedule must select distinct
reviewed sources across the pools before any 128-image final release.

After background screening, review the existing 164 foregrounds (8–20 candidates
per class) for 8 distinct valid instances/class, then generate only actual
shortages and segment the new selections. The existing 16 accepted foregrounds
and masks remain intact. This session verified CPU preparation; CUDA generation
was unavailable because the NVIDIA driver could not be accessed.

## Scene-first correction after the v1 diagnostic — 2026-11-25

The executed v1 diagnostic produced 12 candidates: 2 accepted, 10 rejected.
Eight rejections concern insufficient assigned-scene cues (generic classroom-like
layouts); two concern unusable support/occlusion. Accepted utility and inspection
worktables have native-crop verified safe rectangles. The original pilot tree
and every generated v1 image remain unchanged; only v1 manual review rows were
completed. Evidence: `docs/reviews/background_completion_diagnostic_20261125.json`.
The v1 commands above are historical: do not execute its remaining 94 candidates
with the same prompts after the failed scene-fidelity check.

`retry_fb2048_background_scenes.py` and
`configs/generation/fb2048_background_completion_v2.yaml` put scene-defining cues
before worktop requirements in both encoders. A separate output pool preserves
all v1 provenance. It subtracts reviewed v1 accepts from current shortages:
51 slots / 102 candidates, starting with one candidate from each of eight scene
families. Planning requires completed previous-pool reviews and freezes their
files as well as the original sources; do not alter the v1 pool after v2 planning.
Auditing accounts for all accepted pools and rejects duplicate accepted sources.
The v2 launch gate requires committed generation inputs while allowing unrelated
concurrent paper edits; those files are neither staged nor modified by the runner.

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/retry_fb2048_background_scenes.py --stage plan && \
../env_sam3/bin/python src/generation/retry_fb2048_background_scenes.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/retry_fb2048_background_scenes.py --stage generate --gpu 0 --limit 8
```

Inspect `data/synthetic/sdxl_fb2048_v2/background_completion_v2/review_sheets/`
for both correct assigned-scene cues and sufficient unoccluded dry support before
continuing. No v2 image or new foreground has been generated in this session.
Production stays locked. Hard process termination can leave a stage lock; verify
that its process is no longer active before removing such a lock to restart.

## V2 diagnostic outcome — 2026-11-25

The researcher completed the 8-scene v2 diagnostic. Assistant review accepted
0 and rejected 8: six lack a verified usable support in the original framing
(beds only, floor-only locker/inspection areas, a distant shallow desk, basins,
or seating only); the workshop contains visible target-class tools and the
utility image contains uncertain bottle-like objects. Scene cues improved, but
joint scene/support/target-free acceptance failed. Do not continue its remaining
94 jobs unchanged. The v2 command above is historical, not the active next run.

All generated images and original/v1 protected inputs remain preserved. Only v2
pending review rows were completed. Current totals are 212 candidates, 82 accepted,
130 rejected, zero pending; quota readiness remains 77/128 (51 slots missing).
Evidence: `docs/reviews/background_scene_retry_diagnostic_20261125.json` and
v2 `review_sheets/diagnostic_review/`.

A square crop of the distant desk was inspected as a CPU feasibility probe:
source box `[280,380,730,830]`, proposed normalized support
`[0.32,0.38,0.63,0.414]`. Its review-overlay JPEG is an analysis preview only;
it is neither an accepted background nor a training image and does not change
quota counts. Prioritize such measured non-destructive source reframing before
another broad text-only batch; validate framing, retained context, readability
and object scale before accepting derived assets. Foreground generation remains
behind background acceptance and existing-object selection.

## Authorized source and storage cleanup — 2026-11-25

Source review covered all 164 foreground candidates and rechecked all 130 prior
background rejections. Seventy-five foreground sources passed; 89 source images
were deleted. Eight previously rejected backgrounds were recovered with visually
checked native-resolution surface rectangles; 122 remaining rejected background
images were deleted. The final active background count is 90 (88 original + 2
v1 completion). Original accepted pilot sources/reviews and all 16 masks/finals
were retained. Selected pilot source rows were preserved; additional quality
passes are not automatically selected or segmented.

Each affected pool stores its original manifest/review under
`.history/cleanup_20261125/`. Active `records` and CSV rows contain retained sources;
`pruned_records` retain deleted identities, generation parameters and prior review
metadata. Candidate extension reserves those attempts to prevent ID/seed reuse.
Failed completion folders have `retired_after_cleanup.json`; their frozen plans
are historical evidence, not executable continuation plans after source pruning.
The main generation configuration and core pipeline are unchanged.

`src/maintenance/prune_reviewed_artifacts.py` applied an exact SHA-256/size checked
plan. It removed 410 files / 10,343,657,584 bytes, including 67 obsolete unaccepted
or duplicate preview assets and 132 periodic checkpoints from 11 completed runs.
All evaluation evidence, cut-paste outputs, best/last checkpoints, accepted v3/v4
artifacts, masks and saw replay were protected (4,992 files verified unchanged).
The original real datasets and cut-paste object/background banks were not pruned.
Review contact sheets and small provenance records remain as audit evidence.

The cleanup application plan represents the pre-cleanup state and must not be
reapplied. A read-only post-cleanup audit is available:

```bash
cd /data/skelkit/repo_synthetic_data
../env_sam3/bin/python src/maintenance/prune_reviewed_artifacts.py --audit-only
```

Historical source-dependent tests inspect the retained frozen schedule metadata;
active-source integrity and mask alignment were independently revalidated after
pruning. All 41 tests passed after cleanup. Production stays locked.

## Retained-source policy and paired layout diagnostic — 2026-11-25

D037 keeps earlier qualified backgrounds eligible alongside later revisions.
All sources undergo common final-composite acceptance; only the final selected
subset contributes training data. Track generator version and lineage and report
selection/exclusion counts by version. Do not conflate development success with
final release, and do not use target-test performance to choose the generator.
Manuscript wording is stored in `paper/source_pool_policy.tex` and
`paper/SOURCE_POOL_POLICY.md`.

`pilot_fb2048_background_layouts.py` is the next isolated improvement. The two
failed text-only retries alternated between losing scene identity and losing a
usable foreground surface. This diagnostic holds each scene's prompt, seed,
SDXL model/settings and pipeline fixed, while changing only the Canny residual
strength: 0 (uncontrolled) versus 0.65 (controlled). Both arms use the same SDXL
ControlNet pipeline, with control steps 0–70% of denoising. These values are
experimental choices; they are not claimed to solve the problem before review.
Spatial conditioning and the control-strength/step API are described in the
[ControlNet paper](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html)
and [Diffusers documentation](https://huggingface.co/docs/diffusers/api/pipelines/controlnet_sdxl).

The config `fb2048_background_layout_pilot_v1.yaml` schedules 16 candidates:
one off/on pair for each of eight scenes. Four convex procedural tabletop/leg
layouts vary foreground geometry; no photograph or source-bank pixel supplies
the control. Planned inset support rectangles are checked for polygon containment
and substantial depth. Diagram/mask/control files are planning aids, not generated
backgrounds, measured supports, foreground masks or object labels. Observed support
coordinates remain blank until visual inspection of the output.

Existing 90 backgrounds, 75 foregrounds, 16 masks and accepted pilot provenance
are protected by hashes. Output is isolated at
`data/synthetic/sdxl_fb2048_v2/background_layout_pilot_v1/`. The CPU preflight
checks active source/mask alignment, inventory/quotas, procedural geometry, both
CLIP token limits, the frozen person-screen hash and installed runtime control
arguments. Generation requires committed runtime inputs; unrelated paper edits
are permitted. Image fingerprints support resuming, manifest/review publication
is recoverable, and manual decisions are preserved. The audit reports potential
near duplicates against retained sources and within the candidate batch.

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/pilot_fb2048_background_layouts.py --stage plan && \
../env_sam3/bin/python src/generation/pilot_fb2048_background_layouts.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/pilot_fb2048_background_layouts.py --stage generate --gpu 0 --limit 16
```

Use an available physical GPU in `CUDA_VISIBLE_DEVICES`; `--gpu 0` is its logical
index. The local preparation session cannot access the NVIDIA driver and did
not launch GPU generation. Pair sheets appear in the isolated `review_sheets/`.

Review both arms for scene cues, a clear actual dry support with enough object
scale/depth, target-free content, no people and photographic realism. Accepted
rows require ordinary background checks plus `scene_valid`,
`surface_geometry_valid`, observed `fixture_evidence` and actual support coordinates.
The proposed rectangle must not be copied blindly. A matched pair can have two
quality-passing development images, but at most one can enter a later final
release; candidate acceptance never auto-merges into the active source bank.

A larger pilot is qualified only after all 16 reviews are complete, controlled
joint passes are >=6/8 and >=2 above the uncontrolled count, and sleeping,
washroom and workshop scenes pass. Expansion remains limited to passing scenes;
unresolved scenes stay blocked. These 8 development pairs cannot demonstrate
production reliability, statistical significance or detector improvements.

## Completed layout diagnostic and registered source pools — 2026-11-25

The researcher generated all 16 matched candidates. Assistant visual review,
including native support crops and an ambiguous-container crop, accepted 5 and
rejected 11. Joint passes were 4/8 uncontrolled and 1/8 Canny; the latter failed
all predeclared expansion conditions. Do not expand this controlled configuration
or rerun its completed output folder. The difference is descriptive for these
8 scene/seed pairs and does not establish a general ranking of methods.

The storage pair passed in both arms; the controlled source was selected for its
larger verified clear support. Workshop, desk and common-room uncontrolled
sources were the sole passes in their pairs. Exactly 4 independent sources were
registered, 3 uncontrolled + 1 controlled, under D037. Their `source_manifest.json`
and `source_review.csv` reference existing candidate PNGs without copying them.
`source_selection.json` records the unselected valid storage reference and the
selection rationale. Active backgrounds are 94; quota readiness is 86/128,
leaving 42 slots. Foregrounds remain 75 and accepted masks 16. Source acceptance
is not final-placement approval; no detector result changed.

`background_pools` in the active inventory registers each pool's manifest,
review path and extra checks. `src/maintenance/audit_fb2048_sources.py` validates
all registered pools, hashes, IDs, lineage, perceptual duplicates and quotas;
matched-pair members and same-parent derivatives cannot both count as independent
sources. Future layout plans read this registry instead of a fixed pool list.

```bash
cd /data/skelkit/repo_synthetic_data
../env_sam3/bin/python src/maintenance/audit_fb2048_sources.py
```

The layout experiment's `experiment_closed.json` freezes candidate/comparison
artifacts. Its `--stage audit` now checks closed-experiment integrity and reports
launch-time source counts; plan/preflight/generate are blocked for that output.
The original launch inventory is archived as `source_inventory_at_launch.json`.
The prior source-image hashes were verified unchanged after registration;
only the inventory and diagnostic maintenance code changed intentionally.
All 16 trial images remain comparison evidence; 12 do not count in the active
source bank. Full review: `docs/reviews/background_layout_review_20261125.json`.
Next verify object placement on the four selected sources before further scaling.

## Prospective review calibration — D039, 2026-11-25

The user requested more tolerant criteria, referencing accepted cut-paste
imperfections. `fb2048_review_policy_v2.yaml` and `fb2048_review_policy.py` separate
human source assessments from final-composite validity. These helpers classify
recorded assessments; they do not infer image content or automatically admit
conditional sources to the active registry. Existing generators, frozen reviews
and strict composer geometry remain unchanged until object-specific placement
is validated. A composer limitation is no longer itself an image-quality failure.

A background may work for a small lighter/pack but not a laptop. Bed-tops,
shelves and narrow dry worktops are allowed when the chosen object/pose is
plausible. Missing ideal fixtures or slight rendering/shadow/perspective/scale
imperfections are recorded rather than used as automatic rejection grounds.
Final targets must still be recognizable and correctly labeled; all visible
project targets need annotation, humans are excluded and severe geometry failures
remain unacceptable. Ambiguous small vessels are conditional inspection cases,
not confirmed targets and not automatically certified target-free backgrounds.

Three retained diagnostic images were separately reassessed as conditional:
`bg_layout_00_c00_uncontrolled` (lying-object bed-top trial),
`bg_layout_06_c08_uncontrolled` (discussion D: small-object counter trial), and
`bg_layout_07_c03_uncontrolled` (discussion E: inspect small vessels, then verify
an empty counter patch). No new final acceptances or image deletions occurred;
active source counts remain 94/75. Review under v2 does not alter the original
matched-trial 4/8 vs 1/8 counts or make the failed controlled setting successful.
The next step is actual object-specific composition, not another broad generation
batch or a retrospective threshold change. Record policy IDs with future reviews.


## Object-specific review v2: isolated composition trial (2026-11-25)

Run six predefined pairings on three retained conditional backgrounds, two arms
per pairing: paste and mild color/contact-shadow. Bed-top uses phone/matches;
inspection and utility counters use lighter/battery. This uses existing SAM3
RGBA cutouts and backgrounds on CPU. It generates no new source images, applies
no degradation and does not change the accepted v4 pilot or active source bank.

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/pilot_fb2048_relaxed_compositions.py --preflight-only && \
../env_sam3/bin/python src/generation/pilot_fb2048_relaxed_compositions.py
```

Plan: `configs/generation/fb2048_relaxed_composition_pilot_v1.yaml`.
Output: `data/synthetic/sdxl_fb2048_v2/relaxed_composition_pilot_v1/`.
`review_sheets/` contains six source/paste/mild comparison sheets and native
object/contact crops. `review.csv` starts pending; `labels_primary_only/`
contains provisional labels derived from visible object masks. All outputs are
training-forbidden. Utility-room small vessels still require native inspection
and potentially extra labels. Do not interpret source pairing or successful
preflight as final visual acceptance. All scenes require full-scene review under
v2, including recognizable object, contact/scale and complete target annotation.

The runner freezes source/mask/config/core hashes and publishes a complete
isolated directory. Repeating the command verifies completed artifacts; changed
inputs or outputs fail without overwrite. Use a separately frozen version for
any later placement change. The paste arm is an internal diagnostic reference,
not a new evaluation of the historical cut-paste training method. Historical
source rejection counts and the closed Canny trial remain unchanged.


## Historical replay-first prompt diagnostic (D040)

The reference bundle `docs/reviews/background_prompt_references_20261125.json`
contains eight original accepted source recipes, one per scene. Historical git
config/model hashes and source PNG fingerprints match the recorded generation
specification. Pinned SDXL base only, 1024x1024, 30 steps; no ControlNet/refiner.
Historical hardware/library details are incomplete, so inspect reproducibility
rather than assuming the same seed guarantees the same pixels.

First run only the eight reference reproductions:

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/pilot_fb2048_background_prompts.py --stage plan && \
../env_sam3/bin/python src/generation/pilot_fb2048_background_prompts.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/pilot_fb2048_background_prompts.py --stage replay --gpu 0
```

Choose an available physical GPU in CUDA_VISIBLE_DEVICES; logical --gpu stays 0.
Output: `data/synthetic/sdxl_fb2048_v2/background_prompt_ablation_v1/`.
`review_sheets/` compares originals and replays. `audit.json` reports exact pixel
matches and channel errors; these are reproducibility measurements, not source
quality decisions. Runtime environment and scheduler settings are recorded in
`runtime.json` and frozen across stages. Reruns preserve outputs/manual reviews
and recover missing sheets. Do not alter the frozen inputs for the next stage.

After inspecting all eight reproductions, complete `replay_review.csv` with
accepted/reproduction_valid=yes only where reproduction is verified, keeping
source and replay hashes intact. Investigate differences before accepting them.
Then --stage compare --gpu 0 generates the 16 matched-seed variants. That stage
is blocked until all eight reproduction reviews pass, and any person flag blocks
approval. Only the surface sentence in prompt changes for surface; surface_camera
then changes only the short support/view sentence in prompt_2. Negative prompts,
scene sentences, capture/light/material wording, CFG, seeds and model stay fixed.
All arms require v2 visual review; source counting and registration are separate.
Do not expand to new seeds until reviewed prompts are frozen in a separate plan.


### Replays verified; continuation command (2026-11-26)

All eight replays were independently verified pixel-identical to their original
sources and reproduction approvals recorded. Use the continuation adapter for
next-stage execution; a fresh Python process can reorder Diffusers' informational
_use_default_values list. The adapter freezes its own hash receipt and normalizes
only order of the same unique string members; the original runner, plan, stored
runtime, actual inference settings and their strict guards remain unchanged.

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/continue_fb2048_background_prompts.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/continue_fb2048_background_prompts.py --stage compare --gpu 0
```

This generates only the 16 remaining variants. Keep CUDA_VISIBLE_DEVICES=1 for
this frozen experiment, matching the recorded replay runtime. Compare original,
replay, surface and surface_camera in the same output review_sheets directory.
The replay approvals certify reproducibility; they neither certify every inherited
scene's fidelity nor add eight independent backgrounds. Review all new variants
under v2 before selecting prompts for another plan with new seeds.


### Selected recipe stability: two new seeds each (2026-11-26)

Eight historical recipes replayed exactly. Six scene-specific recipes are now
frozen for a 12-image new-seed stability check: original desk/workshop, reviewed
surface_camera for inspection/sleeping/storage and surface for common room.
No prompt, negative, guidance, model, step or size change occurs in this trial.
This tests selected-recipe stability, not superiority over unmatched old seeds.

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/pilot_fb2048_background_stability.py --stage plan && \
../env_sam3/bin/python src/generation/pilot_fb2048_background_stability.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/pilot_fb2048_background_stability.py --stage generate --gpu 0
```

Plan: configs/generation/fb2048_background_prompt_stability_v1.yaml.
Output: data/synthetic/sdxl_fb2048_v2/background_prompt_stability_v1/.
review_sheets contains six two-seed sheets; manifest retains the selected recipe
parent, all text/settings, unused seeds, runtime and hashes. Review all twelve
under v2 before registration. Near-duplicate warnings require review and do not
automatically certify source suitability or independence. Production/training
remain locked. Preserve the parent prompt trial and frozen selection report
throughout this experiment. Repeating completed commands verifies/resumes safely.


### Stability trial complete: registered sources and historical audits (2026-11-27)

Reviewed all 12 new seeds: nine source passes and three conditional. Registered
nine independent new-seed sources using source_manifest.json/source_review.csv;
active bank is now 103 backgrounds / 75 foregrounds. Support rectangles were
observed on native images; some are shallow or bed-top and require suitable
object/pose/scale or square reframing. Final mask/label/readability review remains
mandatory. Legacy generic quota remains 86/128 with 42 gaps; it must not be used
to reinterpret v2 source acceptance as production readiness.

Both prompt trials are closed. Their exact launch inventory is archived; live
source inventory is allowed to advance. Preserve original images/reviews/plans.
For historical integrity checks use these read-only commands instead of rerunning
the completed generator against a changed registry:

```bash
../env_sam3/bin/python src/maintenance/audit_closed_fb2048_trial.py \
  --root data/synthetic/sdxl_fb2048_v2/background_prompt_ablation_v1
../env_sam3/bin/python src/maintenance/audit_closed_fb2048_trial.py \
  --root data/synthetic/sdxl_fb2048_v2/background_prompt_stability_v1
../env_sam3/bin/python src/maintenance/audit_fb2048_sources.py
```

No further production or expansion job is implied by these audits. Further
sampling needs a new isolated seed schedule. Desk/sleep/common were 2/2 in this
small run; other scene candidates still need refinement/conditional trials.


### Staged 96-background source expansion (current, 2026-11-27)

Keep the reviewed desk/sleep/common recipes verbatim; generate 32 new seeds each.
The first command stops at 8 per scene (24). GPU runtime remains the verified
physical GPU 1 mapped to logical 0; source registration stays manual.

```bash
cd /data/skelkit/repo_synthetic_data && \
../env_sam3/bin/python src/generation/expand_fb2048_background_sources.py --stage plan && \
../env_sam3/bin/python src/generation/expand_fb2048_background_sources.py --stage preflight && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/expand_fb2048_background_sources.py --stage checkpoint --gpu 0
```

Output: data/synthetic/sdxl_fb2048_v2/background_source_expansion_v1/.
Review sheets contain eight candidates each. checkpoint_review.csv must contain
24 accepted/conditional/rejected decisions bound to image hashes. Continuation
requires checkpoint_decision.json with approved=true, approved_scenes (explicit
subset), plan_sha256, review_sha256 and image_hashes matching the checkpoint.
The --stage continue command then processes only remaining jobs in approved
scenes; it cannot bypass review. Keep the registry and frozen parent unchanged
until completion/closure. No source can be automatically admitted to training.

After first 24 review prioritize the additional foreground-mask queue and the
small missing-scene test before the remaining 72. Plans are recorded in
additional_foreground_mask_plan_20261127.json (59 candidates, 16 masks protected)
and fb2048_missing_scenes_prompt_draft_v1.yaml (8 draft jobs); their isolated GPU
runners are still pending. Another available GPU may allow separate jobs to
overlap, but do not concurrently mutate the frozen pilot selections or registry.


### First 24 reviewed; mask and missing-scene queue ready (2026-11-30)

Checkpoint decisions: 16 provisional source passes, 7 conditional, 1 sketch
rejection. Desk/sleep are approved for 48 remaining candidates; common-room 24
remain deferred. Source bank stays 103/75 and all 16 pilot masks remain frozen.
The separate mask and missing-scene plans/preflights are already prepared.
Run this sequential GPU queue inside your tmux session:

```bash
cd /data/skelkit/repo_synthetic_data && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/segment_fb2048_additional_foregrounds.py --stage segment --gpu 0 && \
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/pilot_fb2048_missing_scenes.py --stage generate --gpu 0
```

For a clean first setup, both scripts support --stage plan followed by --stage
preflight. The additional-mask config is fb2048_additional_masks_v1.yaml; the
missing-scene config is fb2048_missing_scenes_prompt_v1.yaml (the older draft is
historical). Mask source sets are uneven by class, so do not use the old balanced
16-pilot segment command or modify its selections. New output is isolated:

- additional_foreground_masks_v1/items/<candidate_id>/review.jpg: source, boundary
  and cutout comparison. Item also holds mask.png, rgba.png and record.json.
- background_missing_scenes_prompt_v1/review_sheets/: baseline/revised positive
  pairs at two seeds per scene. Negatives/CFG/model/steps/runtime fixed.

All new masks need visual review; area/border scores do not certify correct
identity or intact thin parts. Discarded connected-component fraction is recorded.
An empty mask is saved as a warning, never auto-accepted. Completed items/reviews
are preserved on rerun; interrupted metadata publication recovers from sidecars.
Pinned model/cache/source hashes are verified before work. No source registry or
accepted pilot mask is modified. Source growth and detector release remain separate.
