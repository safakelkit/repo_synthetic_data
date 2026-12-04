# FB2048 final source-reuse pipeline

Updated 2026-12-03. The active source snapshot contains **480 placement-ready
backgrounds and 471 masked foregrounds** across eight scene families and 16
object classes. Both pools come from separate GenAI generation stages.

## Active source snapshot

The frozen source plan, reviewed catalog and decisions are under
`data/synthetic/sdxl_fb2048_v2/final_reuse_v3_ready480/`.

| Batch | Generated | Accepted and imported | Rejected |
|---|---:|---:|---:|
| Foreground expansion | 512 | 303 | 209 |
| Background expansion | 256 | 212 | 44 |

The foreground batch generated 294 candidates with SDXL Base and 218 with
SDXL + ControlNet. It segmented candidates with SAM3 and generated cropped
battery-mask alternatives. The imported objects use the accepted primary
cutouts. The background expansion assigned batch-specific review IDs after
historical IDs collided. The generated images and receipts were retained during
that recovery. Approved surfaces were marked and tested for at least one valid
placement. The source catalogs, images, masks, and review artifacts are local
and ignored by Git.

## First full-coverage render and repair evidence

- The first full render is under
  `data/synthetic/sdxl_fb2048_v2/final_reuse_v3_ready480/full_source_coverage/`.
  Its 2,048 unique pairs use all 480 backgrounds and 471 foregrounds. Every
  output passed structural checks. Visual review of the first 128 stratified
  outputs yielded 53 suitable, 60 uncertain and 15 requiring repair. An
  additional 32 risk-selected outputs yielded 22 uncertain and 10 requiring
  repair. The first render remains `pending_final_review`.
- The isolated `composition_repair_pilot_v1/` test improved 21 out of 25 cases.
  One was borderline and three required further repair. The four follow-ups in
  `composition_repair_surface_validation_v2/` passed checks on observed surface
  boundaries, contact and readability.

## Repaired v2 rendering

Repaired v2 uses inset support regions, class-specific projected thickness
checks, an estimated local contrast check and footprint-based contact shadows.
The plan adjusts selected support annotations and covers all 951 approved
sources in 2,048 distinct pairs. Each class has 128 images and each compatible
class/scene pair has 32. The 128/512/1024/1536/2048 prefixes remain balanced.

Use the CPU runner from the repository root. The `plan` stage is needed on a
fresh workspace to freeze placements. The researcher started `render` from the
verified plan for the current run.

```bash
cd /data/skelkit/repo_synthetic_data
../env_sam3/bin/python -u src/generation/run_fb2048_full_repair_v2.py --stage plan
../env_sam3/bin/python -u src/generation/run_fb2048_full_repair_v2.py --stage render --limit 2048
```

For a 128-image preview, use `--limit 128` on the same frozen plan. Repeat the
render command to resume. Outputs are isolated under
`data/synthetic/sdxl_fb2048_v2/final_reuse_v3_repaired_v2/clean/`. Each committed
item contains the image, mask, YOLO label and receipt. The runner also writes
the final manifest, YOLO export, nested image lists and review sheets.

Review the first 128 images across all class/scene pairs, plus flagged and
ambiguous items at native size. Check physical contact, support edges, object
readability, and extra unannotated targets. The v2 runner implements planning
and rendering. Its output remains pending visual approval. Detector training
requires separate authorization.

## Full v3 rendering from source assets

```bash
cd /data/skelkit/repo_synthetic_data
../env_sam3/bin/python -u src/generation/run_fb2048_full_v3.py --stage render
```

The runner renders all 2,048 images, masks and YOLO labels using the 480
approved backgrounds and 471 approved cutouts. It uses 25 visually verified
placements and replans the 60 unresolved cases using marked support surfaces.
Run with `--stage check` to verify the plan and render those cases in memory.

Full-v3 outputs are written to
`data/synthetic/sdxl_fb2048_v2/final_reuse_v3_full_generation/clean/`. Repeat
the render command to resume the same plan. The manifest, YOLO export, nested
image lists and review sheets are generated after the 2,048 items are complete.
The output is marked `pending_final_review`.

### Cut-paste degradation and YOLO training for full v3

The user's acceptance of all 2,048 clean composites is recorded in
`clean_acceptance.json` beside the clean run. Run the separate degradation job
from the repository root to produce `mixed_cp_recipe/`.

```bash
cd /data/skelkit/repo_synthetic_data
../env_sam3/bin/python -u src/generation/derive_fb2048_full_v3_mixed.py
```

The outputs contain 512 clean, 768 light, 512 medium and 256 heavy images.
Inspect `mixed_cp_recipe/review_sheets/` for object visibility before the
training command. All transformed images keep the original label bytes.

```bash
CUDA_VISIBLE_DEVICES=0 ../env_sam3/bin/python -u src/training/train_fb2048_full_v3.py --confirm-visibility-review
```

The single matrix trains and evaluates the nested 512, 1,024, 1,532 and 2,048
mixed subsets with the frozen YOLO11s settings. The 1,532 subset takes one
image per severity out of the balanced 1,536 prefix, from four distinct
classes and scenes, leaving 12 classes with 96 images and four with 95.
The optional `--preflight-only` mode checks the built dataset without training.

## Historical commands and records

### Reviewed inputs at the 2 December checkpoint

The previous local composition snapshot is under
`data/synthetic/sdxl_fb2048_v2/final_reuse_v3_background128_review/`.
It contains the config, frozen source plan, reviewed catalog, and review table
referencing the available images and masks. These data artifacts are local and
ignored by Git. The earlier tracked v1–v3 configs document historical batches.

- Of the 128 new backgrounds, 114 passed source review and received manually
  marked surface rectangles. Fourteen were rejected and deleted with recorded
  decisions. CPU checks verified at least one compatible object placement for
  every accepted background. Surface widths are approximate placement-scale
  inputs. The first 154 backgrounds already had reviewed placement regions.
- The 24-object diversity pilot contributed three scissors and four saws. The
  12-candidate paired text comparison for hammer, screwdriver, and wrench
  contributed zero accepted objects. Those three classes still have eight each.
- The last full placement probe ran with 268 backgrounds and 161 foregrounds.
  It fit 2,048 pairs using 168 backgrounds and all 161 foregrounds. The
  subsequent full-coverage snapshot has a separate validated plan.

### Historical 512-foreground batch command

The job was started and resumed on the GPU host with the same settings. The
following commands document that historical run:

```bash
tmux new-session -s fg512 -c /data/skelkit/repo_synthetic_data
```

The run used this command for physical GPU 1:

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python -u \
  src/generation/run_fb2048_foregrounds_512.py --gpu 0 \
  2>&1 | tee -a foreground_batch512_v1.log
```

The runner writes to `data/synthetic/sdxl_fb2048_v2/foreground_batch512_v1/`.
The 512 candidates cover all 16 classes, with 56 each for hammer, screwdriver,
and wrench and 24 for battery. The **294 SDXL Base** candidates run first.
The **218 SDXL + ControlNet** candidates use procedural guides for scissors,
hammer, saw, screwdriver, wrench, and battery. Both routes use SDXL for image
generation. The terminal reports progress per route, followed by SAM3 progress.
The route allocation is an engineering choice based on prior reviews.

During the original run, the frozen plan and atomic receipts supported resume
on the same GPU and software environment. Review the raw object and mask independently, looking for wrong
identity, duplicate or disconnected tool parts, clipping, or missing essential
parts. SAM3 also writes alternate padded-crop battery masks under
`battery_mask_alternatives/`. Inspect the visible terminals before choosing
a mask. Record decisions in `source_review.csv`; the batch stops at review,
and import of accepted candidates is a separate step. The runner reads no
target-test images and has no training stage.

### Historical source-reuse command and release protocol

The commands below apply to the earlier source-reuse snapshot. The minimum
source requirements
are 128 distinct backgrounds, at least eight per scene, eight cutouts per class,
and two sleeping-area supports other than a bed.

D041 composition uses deterministic 2D placement, color matching and contact
shadows. It allocates 2,048 images, 128 per class and 32 per compatible
class/scene pair, with balanced 128/512/1024/1536/2048 prefixes. An exact
background/foreground pair can occur at most twice. Report actual source and
pair usage along with the total number of composites.

```bash
cd /data/skelkit/repo_synthetic_data
fb2048_config=data/synthetic/sdxl_fb2048_v2/final_reuse_v3_background128_review/config.yaml
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config "$fb2048_config" --stage compose
```

CPU composition writes atomic `clean/items/<id>/image.png`, `mask.png`,
`label.txt`, and `record.json`; YOLO boxes are calculated from transformed alpha.
Labels exclude contact shadows. `clean/images/<id>.png` and `clean/labels/<id>.txt` provide the standard YOLO
layout using hard links to the audited item files. `clean/subsets/` contains
absolute image lists for that layout, and
`clean/review_sheets/` contains class contact sheets. Candidate images remain
training-forbidden. Review first 128 (two per each of 64 class/scene pairs), all
`auto_flags` in the manifest, and ambiguous images at native resolution. Reject
wrong identity, severe placement failure, invalid labels or extra unlabelled
targets; minor artifacts follow D039 and are not automatic failures.

Record the actual inspected IDs, named reviewer, approval and resolution of all
flags in `clean/final_review.json`; its plan hash must match. Then:

```bash
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config "$fb2048_config" --stage finalize
```

This validates all 2,048 output images/masks/labels and writes a dataset-quality
release. `training_use_forbidden=true` remains set, and training still needs
explicit user approval. Approval of source quality is not detector approval.

Optional experimental mild corruption, after the clean quality release:

```bash
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config "$fb2048_config" --stage derive-light
```

This preserves clean files, copies labels byte for byte, and creates 1,536 clean
copies plus 512 mildly degraded images in `light25/`, balanced within every
class and quantity prefix. Each item has a deterministic seed and receipt for
resume. `light25/review_sheets/` supports a separate visibility review. Its
manifest stays `pending_visibility_review` and training-forbidden. There is no
automatic derivative release or training step.

## Interpretation and limitations

This practical pipeline freezes successful conditioning and synthetic controls;
it cannot guarantee success at every new seed or optimal detector performance.
Physical sizes, crop, flat projection and contact shadows approximate 3D geometry.
Source similarity and repeated cutouts/pairs induce correlation; report this
alongside actual usage counts. Some transparent interiors or tiny nonessential
parts in accepted masks remain imperfect under the calibrated D039 review.
Support/readability checks catch clipping and tiny placements; they do not prove
visual realism. Final visual review is necessary. No target test metrics were
used to choose this protocol. The new clean and light datasets have no detector
results until separately authorized experiments actually run.
