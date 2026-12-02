# FB2048 final source-reuse pipeline

Prepared 2026-12-02. **No source generation, composition generation or detector
training was started during preparation. Training requires separate explicit
user authorization.** There is no training stage in this runner.

## Frozen scope

Entry point: `src/generation/run_fb2048_final_pipeline.py`.
Configuration: `configs/generation/fb2048_final_reuse_v3.yaml`.
Output: `data/synthetic/sdxl_fb2048_v2/final_reuse_v3/`.

D041 records the new source-reuse method. The earlier unique-source production
config remains locked and unchanged; earlier detector results are historical
experiments, not results from this method. Existing successful images, recipes,
controls and masks are reused without overwriting their files.

The current catalog contains 134 distinct background quality candidates: 103
registered sources and 31 additional candidates that still need observed support
geometry. User-directed reassessment accepted 14 further sources without obvious
defects. Earlier catalogs/plans and historical reviews are preserved; use the explicit
v3 configuration in every command below. Do not run the superseded plans.
Generator input hashes changed to support explicit candidate counts, so earlier
frozen source plans intentionally refuse this newer code rather than overwrite data.
There are 74 accepted cutouts: 16 pilot masks plus 58 reviewed additional masks.
One old cigarette-package source has an empty mask and is excluded pending repair.
The selected successful foreground recipes and exact synthetic ControlNet maps
are retained; new seeds provide variants, not independent source distributions.

The user-requested v3 batch plans **32 backgrounds and 118 foreground candidates**.
An explicit allocation generates 12 washroom candidates and four each for sleeping,
maintenance, storage, common-room and desk scenes. This broadens the pool beyond
the nominal remaining source gaps, using retained per-scene recipes. New seeds
start at 2814000; `background_candidate_counts` fixes exact candidate counts.
Previously excluded photographic basin surrounds/rims and small supports can
qualify for compatible objects; a large ideal vanity is not required.
Washroom's dry-counter prompt is a prospective repair, not a proven success.
New masks cover the 118 foreground candidates without automatic person flags,
plus an alternate-text repair of the old cigarette-package mask. Thus at most
119 masks are planned. Empty or geometrically invalid masks cannot be accepted.

Source admission requires at least 128 distinct decoded background images,
at least eight per each of eight scenes, eight cutouts per class, and two
sleeping-area non-bed supports. These are **acceptance targets**, not guaranteed
yields of the 150-candidate batch. Rejected/conditional sources never satisfy
quotas. If yields fall short, retain completed work and prepare a versioned,
targeted supplement rather than changing the frozen batch in place.

Final composition uses fully generated sources, deterministic color matching
and contact shadows, with no diffusion refinement. It writes 2,048 images,
128 per each of 16 unchanged classes and 32 per compatible class/scene pair.
Nested 128/512/1024/1536/2048 prefixes are class/scene balanced. Reusing an exact
background/foreground pair is limited to twice; every rendered RGB image must
be distinct. This is a finite source pool with reuse, not 2,048 independent
backgrounds and 2,048 independent objects. Actual source and pair usage is saved.

## Commands and review boundaries

Run commands from `/data/skelkit/repo_synthetic_data`. Preparation-only command:

```bash
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config configs/generation/fb2048_final_reuse_v3.yaml --stage preflight
```

This checks cached model/config/source hashes and both text encoders without
loading a diffusion model onto a GPU. It writes metadata and the review table.
Only this preparation stage was run by the assistant.

After the researcher elects to start source generation, this is the single GPU
source-batch command (choose an available physical GPU; the runner sees logical
GPU zero):

```bash
CUDA_VISIBLE_DEVICES=1 ../env_sam3/bin/python \
  src/generation/run_fb2048_final_pipeline.py --config configs/generation/fb2048_final_reuse_v3.yaml --stage all --gpu 0
```

`all` generates the finite source batch, screens for people, runs pinned SAM3
and writes review artifacts. It **stops at source review**. It does not silently
accept new images, compose the final set, or start training. Completed items
are checked and reused on rerun; hash mismatches fail instead of overwriting.
The separate `generate-sources` and `segment` stages support diagnosis/recovery.

Inspect `raw/`, `review_sheets/`, and `masks/items/<id>/review.jpg` at native size
when uncertain. Record decisions in `source_review.csv`:

- Background: `review_status=accepted`, `target_free=yes`, `no_human=yes`,
  `photorealistic=yes`, observed `support_type`, normalized
  `support_x1,support_y1,support_x2,support_y2`. Do not fill guessed coordinates
  just to satisfy a quota. Reject unresolved extra targets or wrong scenes.
- Foreground: correct identity and retained essential parts, mask boundary and
  RGBA review; set `identity_correct=yes`, `mask_correct=yes`, `no_human=yes`,
  `photorealistic=yes`, and `review_status=accepted` only after inspection.
- `support_width_m` is an approximate physical prior, default 0.5 m, not a scene
  measurement. The supported surfaces are `tabletop`, `dry_counter`, `shelf`,
  and `bed_top`. Upright aerosol/battery/alcohol placements do not use bedding.
- Keep provenance fields and artifact hashes unchanged. Person flags and invalid
  geometry cannot be overridden by writing `accepted`. Source replacement needs
  a new version, not edits to an old immutable item.

The 31 imported geometry-pending candidates are quality-screened but cannot be
used for final composition until the support fields and acceptance are complete.
`--stage source-status` refreshes reviews while preserving manual decisions.

After source review and quotas pass:

```bash
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config configs/generation/fb2048_final_reuse_v3.yaml --stage compose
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
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config configs/generation/fb2048_final_reuse_v3.yaml --stage finalize
```

This validates all 2,048 output images/masks/labels and writes a dataset-quality
release. `training_use_forbidden=true` remains set, and training still needs
explicit user approval. Approval of source quality is not detector approval.

Optional experimental mild corruption, after the clean quality release:

```bash
../env_sam3/bin/python src/generation/run_fb2048_final_pipeline.py --config configs/generation/fb2048_final_reuse_v3.yaml --stage derive-light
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
