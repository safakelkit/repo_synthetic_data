# Project Context

## Current FB2048 checkpoint — 2026-12-02

The reviewed pool contains **268 placement-ready backgrounds and 168 masked
objects** across 16 classes. The 128-background expansion retained 114 after
deleting 14 clear failures. Placement surfaces were marked by visual inspection,
and CPU geometry checks verified compatible placements. Seven foregrounds from
the small diversity pilot were imported. The later 12-candidate prompt comparison
added none. The 2,048-image composition has yet to run.

The researcher started a separate **512-candidate foreground batch**. It plans
294 SDXL Base images followed by 218 SDXL + ControlNet images, then SAM3 masks
and alternate cropped battery masks. Candidate acceptance and import remain
after visual review. The exact command and local output paths are in
[FB2048_FINAL_PIPELINE.md](FB2048_FINAL_PIPELINE.md). Training requires the
user's explicit approval.

## Historical v3 batch preparation — 2026-12-02

User explicitly requested 32 new backgrounds. Batch config:
`configs/generation/fb2048_final_reuse_v3.yaml`; output `final_reuse_v3`.
Fixed allocation: washroom12, sleeping4, maintenance4, storage4, common4, desk4.
Foreground candidates remain118, plus pinned masks and the old empty-mask repair.
New seed range starts2814000; retained successful scene recipes remain unchanged.
Earlier 8-background
v2 and 32-background v1 counts below are historical. The engine now supports
explicit per-scene counts; earlier frozen plans detect the code change and stop,
without overwriting their files. This entry describes preparation before the researcher ran the batch.
Training still requires separate explicit user approval; no training stage.


## Historical v2 source review update — 2026-12-02

User-directed reassessment accepted 14 further backgrounds at source-quality
level. V2 imports 134 distinct background quality candidates (31 support-geometry
reviews pending) and 74 cutouts. Its finite batch plans 8 washroom backgrounds
and 118 foreground candidates plus masks/repair. V1 and historical reviews remain
preserved. The v2 configuration is retained as a historical checkpoint.
No generation or training started; source/final review and training approval remain.

## Historical v1 preparation checkpoint — 2026-12-02

The final source-reuse runner is prepared separately under D041. It imports 120
background quality candidates (17 still need observed support geometry) and 74
accepted cutouts, and schedules 32 new backgrounds plus 118 foreground candidates
and one empty-mask repair. No new raw generation, final composition or detector
training was started during preparation. Source review, quotas and final visual
review remain mandatory. Training needs explicit user approval, even after a
clean quality release. See [final pipeline](FB2048_FINAL_PIPELINE.md).

Historical locked unique-source settings and detector results remain unchanged.

## Objective

The INSP-MOT-DET project within MAIJA evaluates whether class-balanced
synthetic data can improve pretrained YOLO11s mAP50-95 on both video-derived
INSP-MOT-DET easy and hard without unacceptable loss on clean INSP-DET.

Generators:

1. context-constrained cut-paste;
2. Stable Diffusion XL + Canny ControlNet full-scene generation;
3. Qwen-Image + ControlNet full-scene generation;
4. the SDXL foreground/background-separated follow-up (16-image pilot accepted
   at assistant screening level; production and detector results pending).

## Data and taxonomy

| Split | Role | Images | Boxes |
|---|---|---:|---:|
| INSP-DET train | real training | 2,215 | 4,435 |
| INSP-DET validation | `best.pt` selection | 276 | 530 |
| INSP-DET test | clean reporting | 278 | 546 |
| INSP-MOT-DET easy test | target reporting | 352 | 750 |
| INSP-MOT-DET hard test | target reporting | 457 | 1,172 |

The fixed class order is: Lighter, Matches, Scissors, Pliers, Knife, Shaver,
Hammer, Cigarettes, Saw, Screwdriver, Wrench, Aerosol can, Battery, Alcohol,
Mobile phone, Laptop. Class IDs 0--15 may not be renamed, merged, reordered, or
removed. Hard has no Lighter annotations, so hard class-0 AP is unavailable.

## Frozen detector protocol

- pretrained YOLO11s only;
- 60 epochs, image size 640, global batch 16;
- detector seed 0 and deterministic training for the initial matrix;
- AdamW and all augmentation values frozen in `configs/train_baseline.yaml`;
- source-validation `best.pt` is the only official checkpoint;
- clean, easy, and hard tests are reporting-only;
- one independent single-GPU run per RTX 3090, no DDP.

Exact optimizer, augmentation, environment, and evaluation values are recorded
once in `METHODOLOGY_TRACEABILITY.md`.

## Experiment matrix

The planned comparison uses nested class-balanced budgets of 512, 1,024, 1,536, and
2,048 synthetic images: 32, 64, 96, and 128 primary targets per class. Together
with E000 this gives 13 planned core configurations per detector seed. Nine
core runs and two clean-SDXL ablations are complete (11 seed-0 runs); Qwen and
FB2048 detector results remain pending.

| Prefix | Generator | Status |
|---|---|---|
| E000 | real only | complete, seed 0 |
| CP-B* | cut-paste | four quantities complete, seed 0 |
| SDXL-M* | SDXL + ControlNet, mixed degradation | four quantities complete, seed 0 |
| SDXL-C0512/C2048 | SDXL + ControlNet, clean only | two ablations complete, seed 0 |
| QW-B* | Qwen + ControlNet | canonical data not generated |

## Cut-paste baseline

The accepted canonical dataset contains 2,048 images stored once, with four
nested manifests. It uses all 2,750 audited SAM3 object assets, class-specific
INSP-DET-train size distributions, and 527 human-reviewed bed/table support
regions. Its fixed degradation mix is 25% clean, 37.5% light, 25% medium, and
12.5% heavy. Automatic QC passed; the researcher accepted its visible
perspective, contact, orientation, and scale limitations before detector
results were observed.

The seed-0 cut-paste matrix improved both target splits at every quantity. The
response was non-monotonic: CP-B1536 was strongest on hard, CP-B2048 on easy,
and CP-B1024 best preserved clean performance. Exact results and hashes are in
`RESULTS_SUMMARY.md` and `EXPERIMENT_LOG.md`.

## Full-scene GenAI baseline

The final SDXL pipeline uses generated structured background plates,
class-specific source initialization and target-only Canny geometry, including
the validated upright spray-can treatment for Aerosol. Canonical clean generation produced
2,048 images and pose-derived YOLO labels. The paired mixed dataset applies
full-frame degradation without changing annotation geometry. Researcher review
and independent integrity/visibility QC approved both manifests for training.
Scene contexts overlap across classes to reduce background shortcuts. Qwen
model feasibility is established, but its canonical work remains pending.

## Current stage

1. Preserve the complete SDXL-M seed-0 result matrix without test-driven
   generator retuning.
2. After full object-source review and background rejection recheck, active
   FB2048 pools contain 94 registered backgrounds and 75 quality-screened foregrounds.
   122 background images and 89 foreground images were pruned; metadata is in
   each pool's `.history/cleanup_20261125/` and `pruned_records`. Eight background
   support boxes were corrected before deletion. All source-quality decisions
   are complete. `foregrounds/source_quality_review.csv` is the 75-source bank;
   `foregrounds/review.csv` deliberately retains the exact 16 pilot selections.
   Its 59 pending rows mean pending new-batch selection, not unreviewed quality.
   Sixteen masks and the 16-image v4 release remain unchanged. Background quota
   readiness is 86/128, with 42 open slots; the source-count foreground shortage
   is at least 53 for 8/class. The legacy Saw support remains excluded from the
   generic composer gate. Failed completion schedules are retired, not resumable
   after pruning. Plan from the active inventory, then review scale, geometry,
   masks and final placement before any 128-image release or production unlock.
   D037 retains earlier qualified backgrounds alongside later revisions under
   common final-composite QC and revision/lineage reporting. The matched layout
   diagnostic is complete: uncontrolled 4/8 versus Canny 1/8 joint passes; the
   controlled expansion gate failed. Five candidates passed quality, and four
   independent sources were registered (one per matched pair), preserving all
   prior sources. The experiment is closed; its audit checks archived candidate
   integrity. Use `src/maintenance/audit_fb2048_sources.py` for current pool counts.
   Next validate real object placement on the newly selected sources before a
   larger reference-path batch. Manuscript notes record the failed condition.
   D039 prospectively relaxes perfection-driven review: small desks, narrow
   counters, shelves and bed-tops can be tried with suitable objects; minor
   shadow/perspective/scale artifacts are recorded rather than auto-rejected.
   Identity, labels, no-human and complete extra-target annotation remain gates.
   The bed-top and discussion D/E images are conditional trials, not new bank
   accepts. Keep original paired acceptance counts; v2 reassessment is separate.
3. Complete the planned Qwen baseline under the same detector protocol.
4. Decide additional detector seeds and the numerical clean-loss tolerance.

## Validity boundaries

- Easy/hard results cannot tune prompts, models, controls, QC thresholds,
  checkpoints, stopping, or dataset acceptance.
- A requested class or expected ControlNet region is not automatically a label.
- Additional visible project-class objects must be annotated or the image
  rejected.
- Report clean-domain cost beside easy/hard gains and all valid configurations,
  not only the best result.
- Initial results use one detector seed; variance claims require additional
  predeclared seeds.
- Do not claim planned components as implemented without code and verified run
  evidence.

## Local artifact status (verified 2026-11-25)

The historical canonical SDXL image files were deleted in the earlier requested
reset; detector results, evaluation plots, and all `best.pt`/`last.pt` files are
preserved. Authorized cleanup now removed 410 obsolete/rejected files (10.34 GB),
including 132 periodic optimizer-bearing checkpoints from completed runs. Active
FB2048 sources, masks, v3 parent, v4 release and the saw replay remain local.
Cut-paste images/labels, the 527 eligible background pool and 2,750 object assets
are unchanged. Its 2,048-image release used 497 backgrounds and 1,744 object assets.
See `reviews/artifact_cleanup_20261125.json` for exact deletions and
`reviews/active_source_inventory_20261125.json` for current source counts.


### Pending researcher command: relaxed composition diagnostic (2026-11-25)

`src/generation/pilot_fb2048_relaxed_compositions.py --preflight-only`, then the
same script without the flag. CPU only: six object-specific pairings / 12 paste
and mild color-shadow composites, existing conditional sources and accepted
cutouts. Config: `configs/generation/fb2048_relaxed_composition_pilot_v1.yaml`.
Output is isolated at `data/synthetic/sdxl_fb2048_v2/relaxed_composition_pilot_v1/`;
canonical rendering has not yet been run. Review six sheets after researcher run.
All labels are primary-only and pending full-scene review; utility vessels are
still uncertain. No new source admission; 94 backgrounds / 75 foregrounds remain.


### Completed relaxed trial review (supersedes pending command above)

Researcher produced all 12 v1 composites. Assistant verified hashes/labels and
reviewed all six pairs: four bed composites pass; eight counter composites are
oversized. Preserved v1 and rendered eight replacements on CPU using separate
`fb2048_relaxed_composition_scale_v2.yaml` / `relaxed_composition_scale_v2/`.
Four corrected inspection composites pass; four utility composites remain pending
small-target readability and unidentified background vessels. Evidence:
`docs/reviews/relaxed_composition_review_20261125.json`. No training release or
source registration: active counts still 94 / 75 / 16 masks. Next focus is source
bank completion, compatible pairing bookkeeping and additional foreground masks,
not a broad composition run. Both arms of one pair share sources and do not add
to source diversity. Do not rerun v1 to fix scale; original outputs are evidence.


### Current priority: replay-first prompt development (D040, 2026-11-25)

User explicitly accepted preserving successful settings and changing only prompts.
Prepared `pilot_fb2048_background_prompts.py` and
`fb2048_background_prompt_ablation_v1.yaml`. First run only --stage replay: 8
original accepted recipes, exact historical seeds/text/CFG, same pinned SDXL base,
30 steps and 1024 square. Config/model hashes and PNG fingerprints reconstruct.
No GPU run yet. All 66 tests and CPU preflight passed. Historical runtime details
are incomplete, so record pixel comparisons and inspect before prompt changes.
Output: `data/synthetic/sdxl_fb2048_v2/background_prompt_ablation_v1/`.
`replay_review.csv` hash-bound approvals are required before --stage compare.
Later 16 variants change only the primary surface sentence and then the secondary
support/view sentence; negatives/settings fixed, runtime frozen. Preserve 94/75
sources and 16 masks. Correlated replay/variant jobs do not add source diversity.
Further expansion waits for visual comparison and new-seed testing. Relevant
paper preparation files remain unrelated user changes and must be preserved.


### Latest checkpoint — 2026-11-26: replay gate passed

Researcher generated eight replays, all native decoded RGB pixel-identical to
original accepted sources (independently recomputed); all paired sheets inspected,
source/output hashes verified, no automatic person flags. replay_review.csv now
has eight hash-bound reproduction approvals. This is not fresh source-quality
acceptance. Bank stays 94/75. Prompt variants are still ungenerated.

Next command uses `continue_fb2048_background_prompts.py --stage compare --gpu 0`
with CUDA_VISIBLE_DEVICES=1. Fresh Python process exposed nondeterministic ordering
of informational scheduler_config._use_default_values. Separate receipt-frozen
adapter normalizes only identical unique metadata members before the original
strict runtime check; any real setting change still fails. Do not alter original
runner, plan or runtime. Adapter preflight and fresh scheduler probe pass, along
with all 69 tests. Evidence: background_prompt_replay_review_20261126.json and
output execution_compatibility.json. Follow up by reviewing all 16 variants under
v2, then plan new-seed stability tests; no broad pool expansion yet.


### Latest checkpoint — all 16 prompt variants reviewed (2026-11-26)

24/24 outputs verified, all eight four-way sheets and native support/ambiguity
crops inspected. V2: 10 source_eligible / 6 conditional (5/3 in each arm).
These are source-pairing candidates, no placement-coordinate freeze, registration
or training release. See background_prompt_variant_review_20261126.json and
output v2_source_review.csv; legacy review.csv is not promoted automatically.
No universal camera benefit: workshop camera arm loses table; storage camera arm
has useful long bench. Bed needs lying objects behind rails. Wash lacks separate
dry support; utility has uncertain vessels/devices. Preserve original desk and
workshop recipes. Four modified candidates for inspection/sleep/storage/common
plus those two originals are proposed for 12-image new-seed stability check
(2 unused seeds each), not a claim of superiority without matched new-seed controls.
No new GPU job started; bank remains 94/75, original sources unchanged. Next work
is prepare this stability plan and separately improve wash/utility text.


### Prepared researcher run — 12 new-seed backgrounds (2026-11-26)

User requested continuation. Clarify: eight original-seed successes replayed
pixel-identically; new-seed stability is still unknown. Prepared
`pilot_fb2048_background_stability.py` and
`fb2048_background_prompt_stability_v1.yaml`, own sibling output
`data/synthetic/sdxl_fb2048_v2/background_prompt_stability_v1/`.
Six recipes, two unused seeds each (2314000–2314011), selected texts/negatives/CFG
unchanged. Original desk/workshop retained. Same pinned SDXL base, 1024 square,
30 steps and replay runtime (physical GPU 1 mapped to logical 0). Source/parent
hash guards, duplicate warnings and resumable output; manual v2 review required.
74 tests and CPU preflight pass; no GPU generation started. Next user command:
--stage plan, --stage preflight, CUDA_VISIBLE_DEVICES=1 --stage generate --gpu 0.
Review six two-seed sheets afterwards. No source registration yet (94/75).
Do not edit the parent prompt trial, its review records or frozen selection
report while this run is active. Evidence: background_prompt_stability_preflight_20261126.json.


### Latest checkpoint — 2026-11-27: 103 registered backgrounds

Researcher completed all 12 new-seed backgrounds. Inspected all six sheets,
native scenes and support/ambiguity crops. Nine accepted sources registered,
three retained conditional (distant inspection ledge, uncertain workshop objects,
distant locker-aisle ledge). Counts by scene: desk 2/2, inspection 1/2, sleeping
2/2, workshop 1/2, storage 1/2, common 2/2. No auto-person/dHash<=4 warnings.
Active bank now 103 backgrounds / 75 foregrounds / 16 accepted pilot masks.
Some supports need small objects/lying poses/reframing; no final-composite release.
Generic rectangle/class-scene quota remains 86/128, 42 gaps, seven latest source
passes excluded by generic composer size (not source QC rejection).

Both prompt diagnostics are closed; exact launch inventory (94 backgrounds) is
archived. Do NOT rerun their mutable-state GPU runners/audits against the updated
registry. Use src/maintenance/audit_closed_fb2048_trial.py --root <trial directory>
for frozen historical evidence; use audit_fb2048_sources.py for the current bank.
All 76 tests pass. Evidence: background_prompt_stability_review_20261127.json;
source subset/receipts live in background_prompt_stability_v1. No images deleted.
Next priority: separately frozen new-seed expansion of desk/sleep/common recipes,
shallow support composition and additional foreground masks; do not claim a
universal 9/12 yield from only two seeds per scene. Wash/utility unresolved.


### Current plan — staged 96 expansion, masks and missing scenes (2026-11-27)

User accepted 96 candidates (desk/sleep/common 32 each), checkpoint first 24 (8
each). Prepared expand_fb2048_background_sources.py/config, CPU preflight and all
80 tests pass. First researcher command --stage checkpoint stops after 24; a
separate --stage continue requires hash-bound review and explicit scene approval,
then generates up to 72 only for approved scenes. No GPU run started. Own output:
data/synthetic/sdxl_fb2048_v2/background_source_expansion_v1/.

Do not postpone object readiness/missing scenes until 96 complete. Source plan
additional_foreground_mask_plan_20261127.json lists 59 candidates, preserves 16
pilot masks, and specifies isolated additional_foreground_masks_v1 output. GPU
runner is pending. fb2048_missing_scenes_prompt_draft_v1.yaml defines 8 draft jobs
(wash/utility x 2 unused seeds x baseline/revised positive bundle), token checked;
GPU runner pending. After first 24 review prioritize those two GPU queues before
remaining 72, or use another GPU if available. Keep existing foreground selection,
source quality records, masks and registry unchanged while expansion is active.
New masks/small diagnostics must be isolated. Bank still 103/75/16. No automatic
registration; eight foreground sources/class still needs 53 additional raw sources.


### Latest — 2026-11-30: checkpoint reviewed; two isolated runners ready

First 24 verified; NOT all 96. Desk 7/8, sleeping 5/8, common 4/8 provisional
source passes (16 total), 7 conditional, one rejected line drawing. Full sources
remain 103 / 75 / 16 masks; none of this checkpoint registered yet. Hash-bound
checkpoint_decision.json approves desk/sleep only (48 remainder) and defers
common-room 24. Run mask + missing-scene queue before that continuation.

segment_fb2048_additional_foregrounds.py: 59 retained non-pilot foregrounds,
pinned offline SAM3 revision 3c879f39826c281e95690f02c7821c4de09afae7, per-item atomic
mask/RGBA/review.jpg/record sidecar under additional_foreground_masks_v1/items/.
Journaled publication/recovery, no manual review overwrite or visual auto-pass;
empty/disconnected/edge masks require native review. All old 16 source masks and
selections remain frozen. CPU hash/model/processor preflight passed.

pilot_fb2048_missing_scenes.py: 8 paired washroom/utility baseline vs rewritten
positive bundles, pinned SDXL/runtime/negatives/CFG; separate output
background_missing_scenes_prompt_v1. CPU tokenizer/hash preflight passed.
All 88 tests passed. Next GPU commands: mask --stage segment --gpu 0, then missing
--stage generate --gpu 0, both CUDA_VISIBLE_DEVICES=1. No GPU task started locally.
Keep source registry and original source/mask records unchanged while expansion
is active; new results live in isolated pools. Inspect these next outputs before
production use or changing the common-room allocation.


### Latest status audit — 2026-11-30

Both newest jobs are already complete: 59/59 additional masks (58 geometry passes,
empty fg_c07_0051) and 8/8 missing-scene backgrounds. Audits pass; visual review
is pending. Do not ask user to rerun completed jobs. Current retained backgrounds:
174 candidate files / 166 unique decoded RGB images, 103 registered. Foreground
sources 75, mask outputs 16 accepted + 59 pending, final accepted pilot 16; no
FB2048 full dataset or detector run. CP has verified 2,048 image/label pairs;
11 old detector runs complete. Prior SDXL 2,048 base scenes were produced and
used, but raw retired training dataset is no longer present; results retained.

User prioritizes finishing. Important unresolved planning mismatch: intermediate
TODO aims for 128 background slots and 8 foreground sources/class (53 shortage),
but production config still requires 2,048 distinct backgrounds and 128 foreground
sources/class. Do not claim 75 sources suffice or that only 53 new objects finish
the original unique-source protocol. Need explicit source-reuse policy alignment,
then registry/composer integration, 128 composition QA, 2,048 final generation,
final labels/degradations/QC and FB detector evaluation/paper update. No policy
changed by status audit. Evidence: project_progress_snapshot_20261130.json.
