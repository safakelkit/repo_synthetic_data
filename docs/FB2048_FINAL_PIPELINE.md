# FB2048 final source-reuse pipeline

Updated 2026-12-02. The reviewed source pool contains **268 backgrounds with
marked placement surfaces and 168 masked foregrounds across 16 classes**.
The researcher started the separate 512-foreground candidate batch. The 2,048
final composites and their detector training are separate upcoming stages.

## Reviewed inputs

The local composition snapshot is under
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
  It fit 2,048 pairs using 168 backgrounds and all 161 foregrounds. Recompute
  source usage for the 168-foreground catalog when planning the final composites.

## 512-foreground batch

The operator starts and resumes the job with the same GPU and command. From
the GPU host, open a tmux session:

```bash
tmux new-session -s fg512 -c /data/skelkit/repo_synthetic_data
```

Inside tmux, run the following command for physical GPU 1:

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

The frozen plan and atomic receipts support resume on the same GPU and software
environment. Review the raw object and mask independently, looking for wrong
identity, duplicate or disconnected tool parts, clipping, or missing essential
parts. SAM3 also writes alternate padded-crop battery masks under
`battery_mask_alternatives/`. Inspect the visible terminals before choosing
a mask. Record decisions in `source_review.csv`; the batch stops at review,
and import of accepted candidates is a separate step. The runner reads no
target-test images and has no training stage.

## Final composition and review

Use the reviewed local snapshot when the accepted pool is frozen and the user
authorizes composition. Import any approved additions into that snapshot and
refresh its frozen source plan before composing. The minimum source requirements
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
