# Experiment Log

## 2026-12-04 — Full v3 training, evaluation and cleanup

- Full v3 rendered all 2,048 composites from 480 approved backgrounds and
  471 cutouts. It reproduced 25 visually approved placements and replanned
  the 60 open cases. The researcher accepted all clean composites after
  review of 204 images.
- The derivative used the cut-paste recipe: 512 clean, 768 light, 512 medium,
  and 256 heavy. The 1,532 subset has four classes with 95 images and twelve
  with 96. Each run used 2,215 real training images and started from the same
  pretrained YOLO11s weights, with 60 epochs, batch 16 and seed 0.
- Clean/easy/hard mAP50–95: FBM0512 0.69689/0.43693/0.13674;
  FBM1024 0.70001/0.42916/0.15986; FBM1532 0.68959/0.40297/0.13496;
  FBM2048 0.69748/0.41903/0.15723. Local artifacts:
  `runs/evaluation/fb2048_full_v3/`.
- Researcher-approved cleanup removed 4,096 old v2/v3 RGB composites, their
  4,096 YOLO hard links and 1,893 verified source copies, freeing about 5.57 GB.
  The active source snapshot, full-v3 training data, and all four best
  checkpoints passed post-cleanup hash checks. Local records:
  `runs/maintenance/full_v3_cleanup_20261204/`.

## 2026-12-03 — FB2048 source review, full render and repaired v2

- The foreground batch produced 512 candidates using 294 SDXL Base and 218
  SDXL + ControlNet jobs. Review retained 303 primary SAM3 cutouts and rejected
  209 candidates. The 256-background batch retained 212 and rejected 44.
  Together with the previous snapshot, the accepted batches raised the pool
  to **480 placement-ready backgrounds and 471 masked foregrounds**.
- The first full-coverage render produced 2,048 unique image, mask and YOLO-label
  triples using all 951 approved sources. Structural checks passed for all items.
  Visual review of the first 128 balanced items yielded 53 suitable, 60 uncertain
  and 15 requiring repair. A further 32 risk-selected items yielded 22 uncertain
  and 10 requiring repair. The first render remains pending visual approval.
  Output and review records are under `data/synthetic/sdxl_fb2048_v2/final_reuse_v3_ready480/full_source_coverage/`.
- The isolated 25-case repair pilot improved 21 cases, left one borderline and
  found three requiring further repair. Four targeted follow-ups passed after
  checking observed surface boundaries and contact. The pilot and follow-ups
  remain separate from the 2,048-image set.
- Repaired v2 adds inset placement regions, visible-alpha readability checks,
  a local contrast check and footprint-based contact shadows. Its frozen plan
  covers 480 backgrounds and 471 foregrounds in 2,048 unique pairs with 32 per
  compatible class/scene pair. The researcher started the CPU render.
  The output is `data/synthetic/sdxl_fb2048_v2/final_reuse_v3_repaired_v2/clean/`. Final visual approval and detector training remain
  pending. See the [FB2048 runbook](FB2048_FINAL_PIPELINE.md).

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


## 2026-12-02 — User-directed relaxed background reassessment

- Reviewed all 54 retained background records outside the v1 import catalog in
  contact sheets, with native inspection of ambiguous equipment, vessels, glass,
  bedding and tools. Do not treat lack of a large ideal tabletop or mild rendering
  artifacts alone as a source-quality failure. D039 already allows this distinction.
- Accepted 14 further source candidates. Three additional images pass image
  quality but lack verified compatible support; kept outside composition quota.
  Exact replays and correlated unselected alternatives do not inflate source count.
  Obvious sketch style and unresolved extra-target cases remain outside admission.
- One source originally prompted as maintenance is visibly a shared activity
  room; corrected its prospective scene assignment to communal_day_room and
  recorded the original assignment. This is not a successful maintenance prompt.
- Wrote a new v2 catalog/config/output plan; old catalogs, reviews and all images
  remain unchanged. Quality catalog: 134 backgrounds, 31 still need observed
  support geometry; 74 accepted cutouts. Revised finite batch: 8 washroom
  backgrounds / 118 foregrounds plus pinned masks and empty-mask repair.
  Candidate yields and geometry-pending sources are not guaranteed usable outputs.
- V2 CPU preflight passed. No raw generation, composition generation or training
  launched; training remains forbidden. Evidence:
  `reviews/background_relaxed_reassessment_20261202.json`.


## 2026-12-02 — Complete final source-reuse pipeline preparation (no GPU launch)

- Prepared D041 as a separate source-reuse method; original unique-source config
  remains locked. Imported 120 background quality candidates (103 with accepted
  support geometry, 17 pending geometry) and 74 accepted cutouts (16 + 58).
  The empty cigarette-package mask remains excluded and gets an isolated repair.
- Frozen finite batch: 32 backgrounds (28 washroom/four sleeping tabletop),
  118 foreground candidates, pinned SAM3 masks plus one repair. Successful recipes
  and exact synthetic controls are preserved. Washroom dry-counter prompt is a
  prospective fix, not a validated success. Source acceptance may need supplements.
- Implemented atomic/resumable sources, people screen, masks, manual review table,
  deterministic 2048 composition, visible-mask labels, standard YOLO export and
  balanced prefixes. Pair reuse <=2 and unique final RGB checks are enforced.
  Reviewed final quality release remains training-forbidden. Optional 75/25 light
  derivative preserves labels and requires a separate visibility review.
- CPU-only verification: 106 tests passed; pinned model/source/config/hash and
  prompt-token preflight passed. A fixed-seed geometry probe found a fitting
  existing source pair for every one of 64 class/scene combinations; it is not
  visual approval. Actual source validator refused incomplete quotas before any
  clean output. CLI rejects a training stage. All stages share one pipeline lock.
- No new raw generation, final composition generation, or detector training was
  started. The user explicitly requires approval before training. No data removed;
  zero-output preparation plan revisions were retained as local metadata history.
- Handoff: `FB2048_FINAL_PIPELINE.md`; evidence:
  `reviews/fb2048_final_pipeline_preflight_20261202.json`. Prospective manuscript
  note: `paper/FINAL_SOURCE_REUSE_PROTOCOL.md`; existing detector results unchanged.


## 2026-11-30 — Review first 24; prepare additional masks and missing scenes

- Completed artifacts confirm first 24 expansion candidates, not all 96. Tmux
  socket was unavailable in this tool environment; completion verified from
  manifests/images/audit. All hashes/PNG/runtime/source guards pass, no automatic
  person flags or dHash<=4 collisions. Inspected three eight-image sheets and
  native ambiguous equipment, bed/glass, empty-space and sketch outputs.
- Checkpoint: desk 7 accepted candidates / 1 conditional; sleeping 5 / 2 / 1
  rejected photographic-style failure (architectural line drawing); common 4 / 4.
  Total 16 source candidates / 7 conditional / 1 rejected. No image deletion or
  source registration: current bank remains 103 backgrounds / 75 foregrounds.
- Hash-bound continuation decision approves desk/sleep only (48 remainder images)
  and defers common-room remainder (24). This is a post-review resource allocation,
  not a predeclared numerical gate. Prioritize masks/missing-scene test before
  remaining expansion. Frozen recipes/model/runtime unchanged; old exact replay
  evidence remains valid and does not guarantee success at arbitrary new seeds.
- Implemented isolated 59-source SAM3 runner. Pinned cached revision, processor,
  settings and model hashes; existing 16 masks/source selections protected. Each
  source publishes mask/RGBA/preview/record atomically; item-sidecar recovery and
  journaled manifest/review preserve completed work and manual decisions. Largest
  component removal is recorded, empty masks become warnings; no auto-acceptance.
- Implemented eight-candidate washroom/utility baseline versus positive-bundle
  rewrite diagnostic. Same paired seeds, negatives/guidance/settings/runtime; at
  most one arm per pair can enter source bank. Positive encoders not separately
  attributed. Both isolated runners pass CPU preflight; SAM3 processor smoke test
  verifies native-size inputs. All 88 tests pass. No GPU jobs started by assistant.
- Evidence: reviews/background_expansion_checkpoint_review_20261130.json and
  reviews/masks_and_missing_scenes_preflight_20261130.json; source plan now marks
  additional-mask runner ready. Next researcher queue: 59 masks, then 8 missing
  scene backgrounds, preserving registry/16 pilot masks while 96-plan remains open.

## 2026-11-27 — Prepare staged 96-background expansion and parallel work queues

- Researcher accepted 96 candidates on three stronger recipes, with a hard review
  boundary after 24, and requested timing for missing scenes and object readiness.
  These queues are not deferred until all 96 complete.
- Prepared background_source_expansion_v1: desk/sleep/common 32 seeds each,
  checkpoint 8 each (24), remainder 24 each (72). All prompt/negative/CFG text,
  model, size, steps and replay runtime retained. New seeds 2514000–2514095 are
  checked against retained/pruned manifests; output isolated and resumable.
- Continue stage requires all 24 hash-bound source decisions plus a hash-bound
  explicit approved-scene decision. It generates remaining candidates only for
  approved scenes. No auto source registration or numerical success claim.
- Independently prepared 59 additional-foreground mask candidates from 75 retained
  quality passes minus the 16 frozen pilot selections; source/mask/RGBA hashes
  verified. Additional masks must go to a separate pool and be visually reviewed.
  GPU runner for this queue remains to be implemented; no SAM3 job launched.
- Prepared missing-scene draft: washroom and utility, two unused seeds each,
  original versus revised positive text bundles (8 images). Negatives/guidance
  unchanged; token checks pass. GPU runner remains to be implemented. Combined
  positive rewrites do not isolate the two encoder fields from one another.
- Schedule: first 24 backgrounds; inspect them, then prioritize additional masks
  and the small missing-scene experiment before the approved remainder. If another
  GPU is available, separate jobs may overlap; this session schedules no GPU jobs.
  Keep all extra masks isolated so frozen source/16-mask records stay unchanged.
- All 80 tests pass, including 24/72 separation, per-scene continuation, missing
  checkpoint refusal, hash-bound approvals and human-screen safeguard. Current
  bank remains 103 backgrounds / 75 foregrounds / 16 pilot masks. Masking alone
  does not close the 53-source deficit to eight foreground sources per class.

## 2026-11-27 — Review twelve new seeds and register nine sources

- Researcher finished all 12 stability images. Hash/PNG/runtime/source guards
  passed; no automatic person flags or dHash<=4 collisions. Reviewed six sheets,
  native scenes, uncertain equipment and cropped observed support regions.
- Source decisions: desk 2/2, inspection 1/2, sleeping 2/2, workshop 1/2, storage
  1/2, common room 2/2: nine source-quality passes, three conditional, no deletions.
  Conditions: distant shallow inspection ledge/readability, uncertain workshop
  equipment/vessels, and distant locker-aisle ledge. Some passes require small
  objects, lying bed-top poses or validated reframing; none is a final composite.
- Registered the nine new-seed source realizations through a selected manifest/
  review subset and lineage validation. Old assets unchanged; active bank 94 to
  103 backgrounds, foregrounds 75 and accepted masks 16. No held-out metrics used.
- Legacy class-scene/rectangle accounting remains 86/128 eligible quota slots,
  42 gaps. Seven new passes are excluded by that generic rectangle gate. This
  is a composer/coverage limitation, not reversal of object-specific source QC;
  source growth must not be reported as quota completion or production readiness.
- Closed both completed prompt diagnostics before advancing the live registry;
  archived exact 94-source launch inventory. New read-only audit verifies frozen
  trial artifacts/inputs against snapshots without requiring the live registry to
  remain old. Historical counts remain labelled. All 76 tests passed.
- Evidence: reviews/background_prompt_stability_review_20261127.json, updated
  active_source_inventory_20261125.json (date/last registration 2026-11-27), and
  source_manifest/source_review/experiment_closed.json in the stability directory.
- Next: prioritize new-seed source expansion with the three 2/2 recipes, object-
  specific use of shallow supports, and remaining foreground selection/masks.
  Wash/utility source problems remain unresolved; no new GPU generation started.

## 2026-11-26 — Prepare twelve-image new-seed recipe stability check

- Researcher requested continuation and confirmation that early successes remain
  reproducible. Confirmed the existing evidence precisely: all eight old-seed
  replays are pixel-identical; general new-seed success has not been established.
- Prepared isolated background_prompt_stability_v1: six reviewed recipes, two
  unused seeds each (2314000–2314011). Original desk/workshop text retained;
  selected inspection/sleeping/storage camera variants and common-room surface
  variant frozen verbatim, including negative prompts and guidance. No new text
  edits, model/control methods, resolution or step changes in this trial.
- Guarded source banks, parent diagnostic assets/decisions and replay runtime.
  Seeds checked against retained/pruned manifests; output seeds excluded on resume.
  Records preserve prompt-recipe lineage separately from independent new-seed
  source identity. No automatic bank registration, quota completion or training.
- CPU token/person-model/source preflight and all 74 tests pass. Added tests for
  preserved text, seed collision/pruned reservations, setting drift, safe rerun
  and output tampering. No GPU run launched; researcher command documented in
  GENERATION_PIPELINE.md. Source counts remain 94 backgrounds / 75 foregrounds.
- Evidence: reviews/background_prompt_stability_preflight_20261126.json. Two
  seeds per recipe provide descriptive stability evidence, not production yield
  guarantees or superiority over unpaired historical images.

## 2026-11-26 — Review all sixteen prompt variants

- Researcher completed 16 variants; total trial 24/24 (8 exact replays, 8 surface,
  8 surface_camera). Frozen source/plan/output/adapter hashes and person metadata
  pass; no automatic person flags. Inspected all eight four-way sheets plus
  native crops for support, bed rails, ambiguous devices and containers.
- Prospective v2 assessments: 10 source_eligible, 6 conditional; each variant arm
  has 5 eligible / 3 conditional. These are source-pairing candidates, not final
  composites, frozen placement boxes or new registered source instances.
- Camera edit is not consistently helpful: workshop loses its workbench; storage
  gains a long clear bench. Bed variants permit only lying-object patches avoiding
  rails. Common-room surface variant provides accessible table but changes styling.
  Inspection surface stays generic classroom/lab-like; surface_camera gives a
  usable counter with weak inspection cues. Wash variants show bathtub/basin
  without a separate verified dry ledge. Utility devices/vessels remain uncertain.
- Keep original desk/workshop recipes as fallback. Freeze four modified candidates
  (inspection, sleeping, storage, common) and the two original recipes for a
  proposed 12-image stability check: two unused seeds each. This is post-review
  selection, not proof of general prompt superiority. Wash/utility need separate
  text work. No new GPU run launched and no old asset deleted or replaced.
- Decisions: reviews/background_prompt_variant_review_20261126.json and output
  v2_source_review.csv. Legacy review.csv is intentionally not promoted to
  production/source registration: object-specific placement coordinates and final
  composites remain unfrozen. Bank remains 94 backgrounds / 75 foregrounds.

## 2026-11-26 — Eight historical background recipes reproduced exactly

- Researcher completed eight replay images. Frozen input/output hashes, PNG
  fingerprints, person-screen metadata and all paired sheets verified. Independently
  recomputed decoded native RGB equality for every source/replay pair: 8/8 exact,
  mean/max channel error zero; all automatic person flags false.
- Recorded accepted/reproduction_valid=yes in hash-bound replay_review.csv;
  require_replay_review passes. This approves reproduction only, not a new scene
  suitability decision, target-free certification or source-bank expansion.
  Some inherited references have generic furnishings/shallow supports.
- Fresh-process CPU scheduler check exposed different ordering of Diffusers
  scheduler_config._use_default_values, with all actual values unchanged. Strict
  raw-list equality would falsely block the next GPU stage. Added separately
  hash-recorded continuation adapter; original runner, plan, runtime and source
  guards unchanged. Only identical unique string members may be reordered to
  the frozen metadata order; actual sampler/GPU/software differences still fail.
- Continuation preflight and fresh-process normalization check passed. All 69
  tests passed, including actual-setting/member-change rejection. No new GPU
  images generated by assistant. Next researcher stage: 16 same-seed surface
  and surface_camera variants through continue_fb2048_background_prompts.py.
- Evidence: reviews/background_prompt_replay_review_20261126.json plus the
  isolated output execution_compatibility.json receipt. Bank remains 94/75.

## 2026-11-25 — Freeze successful recipes before prompt-only background trials

- User accepted replay-first, prompt-only development after successful examples
  regressed in later pipelines. Extracted one original accepted reference per
  scene (8 total), with both positive/negative text encoders, seed, guidance,
  historical config/model/code hashes and original generation specification.
- Historical config was recovered from git ee19b5e and its SHA-256 matched the
  original manifest. All eight source PNG fingerprints reconstruct exactly from
  the recorded recipe. Model configuration, 1024x1024 size and 30 steps match.
  Historical GPU/CUDA/library versions are incomplete; identical pixels are not
  assumed. Replay reports exact pixel equality and channel error for inspection.
- Added isolated background_prompt_ablation_v1: eight replay jobs first; then
  sixteen gated variants at the same seeds. Surface changes only the foreground
  support sentence in prompt; surface_camera additionally replaces only the
  short support/view sentence in prompt_2. All other wording, negatives, guidance,
  model and generation settings stay unchanged. No ControlNet/refiner is added.
- Compare stage requires all eight replay_review.csv rows accepted with current
  source/output hashes and reproduction_valid=yes; automatic person flags block
  acceptance. Runtime GPU/driver/CUDA/scheduler/dtype/software is recorded/frozen
  across replay and comparison. Success of later variants requires visual review
  under D039 and subsequent new-seed testing in a separate plan.
- CPU preflight passed all 24 jobs without tokenizer truncation. All 66 tests
  passed, including staged execution, failed replay/hash gates, runtime drift,
  unchanged negatives/seeds and one-conditioning-field changes. Source guards
  protect 374 files. No GPU generation launched; bank remains 94/75, masks 16.
- Evidence: reviews/background_prompt_references_20261125.json and
  reviews/background_prompt_preflight_20261125.json. Runtime entry point:
  src/generation/pilot_fb2048_background_prompts.py. D040 records the protocol.

## 2026-11-25 — Review relaxed placement trial and repair counter scale

- Researcher completed all 12 v1 composites. Frozen input/output hashes and all
  visible-mask-derived primary labels verified. Reviewed all six paired sheets
  and contact crops. Bed phone/matches pass in both arms (4); eight counter
  composites fail excessive size relative to cabinets, not source suitability.
- Preserved v1 images/manifest and recorded decisions in its editable review.csv.
  Prepared separate scale_v2 plan: inspection objects threefold smaller and utility
  objects fourfold smaller, without aspect distortion. Rendered eight CPU-only
  replacements locally, then verified artifact hashes, labels and paired sheets.
- Corrected inspection lighter/battery pass in both arms (4). Utility examples
  remain review_pending (4): tiny target readability and unresolved background
  vessels. Mild color/shadow provides no clear categorical advantage here.
- Four current pairings pass, two remain conditional; two arms do not represent
  independent source diversity. Scale choice was post-review visual calibration,
  not a predeclared success or detector finding. Training remains forbidden.
- Bed and inspection sources are object-specifically eligible under v2, but are
  not registered in the active bank. No change to 94 backgrounds / 75 foregrounds
  / 16 masks or the historical closed Canny experiment. Next priority is source
  expansion/review and segmentation of additional retained foregrounds.
- Evidence: reviews/relaxed_composition_review_20261125.json and separate
  configs/generation/fb2048_relaxed_composition_scale_v2.yaml.

## 2026-11-25 — Prepare isolated object-specific composition diagnostic

- Prepared six pairings on the three conditional v2 sources: bed-top phone and
  matches; small upright lighter and battery on inspection/utility counters.
  Each pairing has paste and mild color/contact-shadow arms: 12 images total.
- Reuses accepted SAM3 cutouts and existing backgrounds; CPU only, no diffusion,
  new source generation, corruption, source registration or detector training.
  Scale/pose are fixed before rendering. Aspect ratio is retained (projection 1).
- Dedicated output, frozen source/config/core hashes, visible-alpha-derived labels,
  paired review sheets and atomic publication protect earlier work. Reruns verify
  existing artifacts; changed sources/outputs stop rather than overwrite.
- Utility-room vessels remain uncertain. All labels are explicitly primary-only
  and all outputs remain forbidden for training until full-scene visual review.
- All 60 tests passed, including narrow upright support, identical paired masks,
  class lineage, source tampering, mask-derived labels, safe rerun and failed-write
  cleanup. `git diff --check` passed.
- CPU preflight and temporary in-memory layout inspection passed; the canonical
  12-image output has not been published. Researcher will run the command below
  in GENERATION_PIPELINE.md. Active source counts remain 94 backgrounds / 75
  quality-screened foregrounds; prior closed diagnostic results are unchanged.

## 2026-11-25 — User-directed relaxation of perfection-driven source screening

- User requested more tolerant review, noting that accepted cut-paste examples
  are imperfect. Checked documented baseline perspective/contact/scale limitations.
  Recorded D039 and prospective `fb2048_review_policy_v2`; no target-test metric
  influenced this change and historical methods are not relabeled as identical QC.
- Implemented source/composite assessment helpers: technical geometry mismatch,
  uncertain small objects and object-specific fit can be conditional rather than
  source rejection; mild artifacts do not alone fail a source/composite. Humans,
  wrong identity, severe failures, invalid labels and unannotated extra targets
  remain failures. Helpers do not infer visual facts or auto-admit sources.
- Separately reassessed three retained images: sleeping-cell bed-top, discussion
  D inspection counter, discussion E utility room. They now require object-specific
  trial/native inspection under v2; they are not new accepted bank members.
  No images were deleted and no GPU generation or composite was run in this step.
- Kept original matched diagnostic 4/8 uncontrolled vs 1/8 Canny and the failed
  predeclared gate unchanged. Active bank remains 94 backgrounds / 75 foregrounds.
- Evidence: `reviews/review_policy_reassessment_20261125.json`, policy config and
  `paper/REVIEW_POLICY_CALIBRATION_20261125.md`. All 54 tests passed, including
  tolerance of mild artifacts, conditional small supports/uncertain objects,
  and retained final annotation/human safeguards.

## 2026-11-25 — Review matched layout pilot and register independent source passes

- Researcher generated all 16 off/on candidates. Image fingerprints, frozen
  source guards, automatic person metadata and near-duplicate audit passed.
  No person detection or dHash <=4 collision was reported; these are screens,
  not visual acceptance. No assistant GPU generation was launched.
- Reviewed all pairs plus native candidate images, support crops for every
  accept and a magnified utility-container crop. Uncontrolled accepted 4/8;
  Canny accepted 1/8. The proposed surfaces were not copied as observed boxes.
  Controlled images frequently show panels/trays/shelving and lose some scene
  cues. One seed per scene limits interpretation; no statistical or detector
  effectiveness claim follows. Controlled pass-count, gain and mandatory-scene
  expansion requirements failed.
- Five source-quality passes yield four independent selected pairs: storage
  controlled (larger observed support than its passing baseline), workshop/desk/
  common-room uncontrolled. No target-test metric guided selection. Registered
  only these 4 in source_manifest/source_review; preserve 16 trial images as
  paired comparison evidence and avoid double-counting the valid storage pair.
- Active bank: 94 backgrounds, 75 foregrounds, 16 masks. Existing 90 backgrounds,
  foregrounds and accepted pilot provenance unchanged. Quota readiness 86/128,
  42 open slots. No new final composite, mask, training run or release occurred.
- Added registered-pool lineage/hash/duplicate audit and dynamic pool reading.
  Closed the completed diagnostic: its audit verifies frozen candidate artifacts
  and launch-time counts; future generation requires a new version/output/seed.
  The original launch inventory remains archived. Prior source hashes verified
  unchanged after registration; inventory/code updates are deliberate.
- Evidence: `reviews/background_layout_review_20261125.json`, current active
  inventory, experiment selection/closed artifacts, and
  `paper/BACKGROUND_LAYOUT_DIAGNOSTIC_20261125.md`. Keep this failed condition
  and all denominators in the development record. Next real-placement check on
  the four new sources precedes any larger reference-path batch.
- All 48 tests passed; registered source lineage, duplicates, quota counts and
  existing mask alignment independently audited. Production remains locked.

## 2026-11-25 — Record retained-source policy and prepare paired layout diagnostic

- User explicitly requested paper documentation of retaining earlier qualified
  backgrounds alongside later generator outputs. Recorded D037 and manuscript
  wording in `paper/source_pool_policy.tex` / `SOURCE_POOL_POLICY.md`; draft
  ongoing-work text calls the new paragraph. Numerical results and claims remain
  unchanged; the existing Overleaf package was not rebuilt.
- Earlier text-only diagnostic failures motivate a spatial-control comparison:
  8 scenes x 2 arms = 16 candidates, same prompts/seed/model per pair, same
  ControlNet pipeline with conditioning strength 0 versus 0.65, ending at 70%
  of denoising steps. Four procedural tabletop layouts provide convex planned
  surfaces; no real or retained source pixels supply control.
- Joint acceptance is predeclared: ordinary background checks plus observed
  scene evidence, surface geometry and actual manual support coordinates. A
  larger scene-specific pilot requires >=6/8 controlled joint passes, >=2 gain
  over baseline and sleeping/wash/workshop passes, after all reviews complete.
  These are local diagnostic thresholds, not literature-validated performance.
- Existing 90 backgrounds, 75 foregrounds, 16 masks and accepted pilot provenance
  are read-only/protected; candidate output is in `background_layout_pilot_v1/`.
  Candidate fingerprint resuming and recoverable review publication preserve
  previous decisions. Near-duplicate audit and parent/pair lineage remain part
  of final selection; at most one correlated member per pair enters a release.
- Tests cover inset support geometry, matched prompts/seeds/token lengths,
  incomplete/critical-scene gate failure and actual control arguments plus resume
  preservation. No GPU generation was launched: NVIDIA driver unavailable.
  Production stays locked; no detector or dataset release count changed.
- CPU preflight passed, including installed runtime API and both 77-token
  limits (max positive 54/55; max negative 56/50). All 45 tests passed.
  Verified 365 protected inputs unchanged; preparation evidence is in
  `docs/reviews/background_layout_preflight_20261125.json`.

## 2026-11-25 — Full source review and user-authorized artifact cleanup

- User requested source review, direct deletion of rejected/unused files, and
  cut-paste inventory counts. Reviewed all 164 foreground candidates on class
  sheets with a targeted native battery-terminal check; 75 quality passes,
  89 rejects. Preserved all original 16 pilot selections. Prior phone source
  `fg_c14_0131` passes bank identity but remains unselected for the frozen pilot.
- Rechecked all 130 prior background rejects, with native surface crops for
  rescue proposals. Corrected 8 support-box false rejections; retained 90 total
  backgrounds and deleted the other 122 source images. Historical counts below
  describe the pre-cleanup state and are superseded for active inventory.
- Applied SHA-256/size checked cleanup: 410 files, 10,343,657,584 bytes removed.
  Besides source rejects, removed 67 obsolete unaccepted/duplicate preview assets
  and 132 periodic optimizer-bearing checkpoints from 11 completed 60-epoch runs.
  Kept best/last checkpoints, all cut-paste outputs, evaluation plots/data,
  original real datasets, accepted v3/v4 artifacts, masks and saw replay.
  Verified 4,992 protected file hashes unchanged. User paper edits were untouched.
- Active manifests/review IDs now match retained bytes. Archived original metadata
  under each pool's `.history/cleanup_20261125/`; `pruned_records` retain generation
  history and reserve deleted IDs in the candidate extender. Failed v1/v2 plans
  are explicitly retired. The original core pipeline/config remain unchanged.
- Source quality is fully reviewed: foreground `source_quality_review.csv` has
  75 accepts; canonical `review.csv` keeps exact 16 pilot selections and 59 rows
  pending new-batch selection. These are not pending quality judgments. No new
  masks or final composites were produced. Mask/source alignment still passes.
- Background quota readiness: 82/128 slots, 46 shortages. Minimum object-count
  shortage: 53 for 8/class. No retained background dHash <=4 collision or retained
  within-class foreground dHash <=3 pair was found; this is not semantic-diversity
  or final-placement proof. Thin legacy Saw support remains excluded.
- Cut-paste metadata confirms 2,048 image/label pairs, 497 unique backgrounds and
  1,744 unique object assets; eligible pools contain 527 backgrounds and 2,750
  objects. The 512/1,024/1,536/2,048 manifests are nested prefixes.
- Evidence: `docs/reviews/artifact_cleanup_20261125.json`,
  `active_source_inventory_20261125.json`, `foreground_source_review_20261125.json`.
  Forty-one tests passed after pruning; production remains locked and detector
  results are unchanged.

## 2026-11-25 — V2 eight-scene diagnostic completed and reviewed

- Researcher generated all 8 diagnostic candidates. Audit verified original/v1
  protected hashes, v2 image provenance, frozen plan metadata and review IDs.
  Automatic person screen reported no detections; no dHash <=4 candidate
  collision was reported. Those are screening results, not visual acceptance.
- Assistant reviewed all 8 scene sheets and native-resolution storage, desk,
  workshop and utility images. Accepted 0, rejected 8: 6 lack a usable verified
  dry support in the original framing; workshop has visible scissors/hammer-like
  targets; utility room bottle-like objects prevent target-free certification.
- Scene cues improved over v1, but foreground support was omitted or too shallow.
  Do not continue the remaining 94 v2 jobs unchanged. All originals and generated
  images remain preserved; only the 8 pending v2 review rows were completed.
- Combined pools: 212 backgrounds, 82 accepted / 130 rejected / 0 pending.
  Quota readiness remains 77/128; 51 slots still need support/source resolution.
- A non-destructive square-crop feasibility preview of the distant desk shows a
  potentially usable support without GPU generation. It is an analysis image
  with an overlay, not an accepted dataset asset; no quota credit was assigned.
  Next prioritize measured crop/reframing rescue and joint scene/support checks.
- Evidence: `docs/reviews/background_scene_retry_diagnostic_20261125.json` and
  v2 `review_sheets/diagnostic_review/`. No pipeline code, frozen generation plan,
  existing accepted review, v4 release or detector result was changed. No new
  GPU process was launched by the assistant; production remains locked.

## 2026-11-25 — Review table-first diagnostic and prepare scene-first correction

- Researcher generated the first 12 v1 completion candidates. Image provenance,
  frozen-source guards, person-screen metadata and near-duplicate audit passed;
  no automatic person detection or dHash <=4 candidate collision was reported.
- Assistant inspected all scenes, plus native-resolution utility/inspection/day
  room images and support crops. Accepted 2 utility/inspection sources with safe
  support rectangles; rejected 8 for unsupported assigned scene (classroom-like
  collapse), and 2 for absent/occluded usable support. No candidate was relabeled
  merely to fill quotas. All 12 review decisions are recorded.
- Original pool remains 192 images / 80 accepts / 112 rejects. Combined with v1:
  204 images / 82 accepts / 122 rejects / 0 pending; generic-support readiness
  is now 77/128 slots, leaving 51. Existing 16-image v4 release is unchanged.
- V1 diagnostic failed. Do not continue its remaining 94 candidates unchanged.
  A separate scene-first v2 config/runner reuses the frozen generator without
  altering it, preserves v1 files and accounts for the 2 prior accepts. Planned:
  102 candidates for 51 missing slots, first 8 covering all scene families.
- Evidence: `docs/reviews/background_completion_diagnostic_20261125.json`;
  source scenes and accepted-support sheets under v1 `review_sheets/diagnostic_review/`.
  No v2 GPU generation, foreground generation or detector training occurred;
  production remains locked. NVIDIA driver access remains unavailable here.
- All 37 tests passed. CPU preflight checks both CLIP token limits and all
  protected original/v1 inputs; runtime generation files must be committed,
  while unrelated concurrent paper edits are preserved and do not block launch.

## 2026-11-25 — Additive background-completion preparation

- Added a separate completion runner/config; no changes to the original pipeline
  implementation, model config, original review CSVs or generated pilot assets.
  The plan protects 729 source/code/config files with hashes and writes only to
  `sdxl_fb2048_v2/background_completion_v1/`.
- Recomputed 53 missing background slots across 35 class-scene pairs; scheduled
  106 candidates (2 per missing slot), distinct seeds and prompt pairs. Empty
  foreground table framing is emphasized before background scene context.
- CPU preflight checks both cached CLIP tokenizer limits, the frozen person
  detector hash, source/mask alignment and protected source hashes. Resumable
  PNG provenance, recoverable manifest/review publication and preservation of
  existing manual decisions have automated coverage. Candidate duplicate audit
  includes original backgrounds; accepted duplicates cannot fill quotas.
- All 31 repository tests passed; all 722 pre-existing pilot file hashes and
  all 164 foreground source hashes were verified unchanged/valid. Preflight
  evidence: `docs/reviews/background_completion_preflight_20261125.json`.
- First 12 candidates form a diagnostic batch. No new background image has been
  generated or accepted here: NVIDIA driver access was unavailable. The quota
  remains 75 eligible slots / 53 shortages; production remains locked.
- Foreground inventory is 164 candidates, with 8–20/class. Review 8 distinct
  valid objects/class before generating additional objects or masks. Existing
  16 accepted foregrounds/masks and the v4 release remain preserved.

## 2026-11-24 — Final background screening for the 128-image diversity pilot

- Completed all 152 previously pending decisions: 64 accepted and 88 rejected.
  Complete 192-image pool: 80 accepted / 112 rejected / 0 pending. The latest
  128-image extension contributes 48 accepts and 80 rejects. All prior 16
  accepted rows and prior non-pending decisions remain exactly unchanged.
- Review used all pending scene sheets plus native-resolution support and
  suspicious-object crops. New accepted support boxes pass the composer gate.
  Rejections include unsuitable/occluded supports, uncertain target contamination
  and blur; support rejection does not imply that the entire image is unusable
  under every possible placement method. This is assistant source screening,
  not researcher production approval or final-composite acceptance.
- Manual inspection found a small person at the window in `bg_c04_retry_0007`
  despite a negative automatic screen. A laptop-like device in
  `bg_c07_retry_0009` and other uncertain target-like objects were rejected.
  Automatic detector metadata was preserved rather than overwritten.
- The retained Saw source `bg_c08_0001` has a 0.02-high legacy support box,
  below the generic composer's 0.03 minimum. Its v4 custom placement/release
  is preserved; exclude it from generic 128-image readiness until re-review.
- After that exclusion and the 2-per-class-scene cap, 75/128 slots are eligible;
  53 slots across 35 pairs remain. The earlier five-slot initial estimate below
  is superseded. Revisit conservative support rejects if placement improves,
  then generate only measured replacements; no replacement run was launched.
- Verified all 192 source hashes, manifest/review identity, 64 new accepted
  support boxes and the unchanged v4 release SHA-256. Evidence and quotas are
  versioned in `docs/reviews/background_review_20261124.json`; local before/after
  CSVs, decisions, native-crop sheets and person/device crops are under
  `pilot/backgrounds/review_sheets/pilot128/final_review/`. The original initial
  retry estimate is preserved there; active retry requirements now use final quotas.
- Foreground selection (8 distinct instances/class), new masks and 128 final
  compositions remain outstanding. Production remains locked; no GPU run,
  detector training or numerical-result changes occurred.

## 2026-11-24 — 128-background extension and initial diversity-pilot triage

- The researcher completed `extend_sdxl_fb2048_candidates.py --pool backgrounds
  --count-per-class 8` for all 16 classes. The last extension records exactly
  128 new candidates, 8/class and 2 for each assigned class-scene pair. The
  complete background pool now contains 192 images, 12/class.
- All 192 image hashes, unique file bytes, 1024x1024 RGB dimensions, decoding,
  manifest/review alignment and prior accepted review fields passed. No pair
  had dHash Hamming distance <=4. This does not establish perceptual/semantic
  diversity by itself.
- Automatic person screening rejected `bg_c04_retry_0009` (0.464058) and
  `bg_c09_retry_0010` (0.82221); their automatic rejection remains unchanged.
- Assistant contact-sheet triage covered all 192 backgrounds, with targeted
  full-resolution inspection of collage/sketch/target-contamination examples.
  Fifteen additional new candidates were rejected for lack of a clear support
  surface, collage panels, heavy blur/vignette or wireframe rendering. Five
  older pending backgrounds without a usable support were also rejected.
  The already-rejected phone-containing old background remained rejected.
- Current reviews: new extension 111 pending / 17 rejected; complete pool
  16 accepted / 152 pending / 24 rejected. The existing 16 accepted source rows
  were preserved exactly. Pending is not visual acceptance; safe surface
  rectangles and full-resolution final source selection remain unfinished.
- Under the intended 2 backgrounds/class-scene allocation, unrejected candidate
  counts leave at least 5 missing slots: Cigarettes/communal_day_room,
  Screwdriver/cell_storage_area, Wrench/maintenance_service_area,
  Aerosol/cell_storage_area and Battery/cell_storage_area. The quota-based
  ceiling is 123/128 even if every remaining candidate passes further review;
  it is not a count of accepted usable backgrounds.
- Evidence: `pilot/backgrounds/review_sheets/pilot128/` under the current FB2048
  root contains 16 class comparison sheets, `audit.json` and
  `targeted_retry_requirements.json`. The latter records a suggestion of 10
  targeted candidates for the 5 shortages; no retry was launched here.
- Existing 164 foreground candidates still require selection of 8/class and
  segmentation review. No 128-image final composition or detector run occurred.
  The accepted 16-image v4 release remains unchanged; production stays locked.

## 2026-11-24 — Documentation reconciliation and retired GenAI cleanup

- Reconciled current Markdown status with the September/November conversation
  records, current source manifests, accepted masks and finalized v4 pilot.
  PROJECT_CONTEXT/TODO/README no longer describe segmentation/composition as
  unexecuted. Traceability, paper outline, decisions and figure inventory now
  distinguish the finalized assistant pilot from pending production/detector work.
- At researcher request, deleted 12 PNGs (8 generated candidates and 4 synthetic
  controls) from the retired standalone `sdxl_shape_guided_v1` and
  `sdxl_shape_guided_pliers_v2` experiments: 9,445,457 bytes (9.01 MiB).
  Their original manifests remain as historical metadata; referenced image
  files in those manifests are intentionally absent after cleanup.
- Path/size/SHA-256 deletion inventory:
  `runs/maintenance/genai_cleanup_20261124.json`. It records the completed action
  and exact matching before/after tree hashes for the entire current FB2048
  pipeline, cut-paste dataset and evaluation artifacts. Training checkpoint
  presence, size and modification timestamps were also unchanged.
- Preserved all current FB2048 pools, masks, v3 parent files, v4 release/reviews,
  code, configurations, logs, checkpoints and numerical/plot results. V3 is a
  live repair/provenance dependency, so it is not an unused-image cleanup target.
- Verified figure inventory: 11 `*_results_plots` folders with five PNG plots
  each, plus `augmentation_matrix_summary.png`. No FB2048 detector plot exists.

## 2026-11-24 — FB2048 placement-v4 deterministic repair pilot

- The placement-v3 GPU run completed 16/16 finals. Assistant review accepted
  12 and rejected Scissors/Shaver/Hammer/Saw for local generated contours,
  insufficient readability, or excessive foreshortening. Files and label
  geometry passed structural checks; no detector was trained on these images.
- The researcher executed `repair_fb2048_pilot.py` from revision `f07c22f`.
  Placement-v4 contains 16 finals: the other 12 images, labels, masks and
  controls are byte-identical (48 unchanged files), and the four repairs match
  deterministic source replay pixel for pixel. No repair GPU was required.
- All 16 class IDs occur exactly once; image/mask sizes, artifact hashes,
  source/plan provenance, file/perceptual uniqueness and exact mask-derived
  boxes/YOLO labels passed. Repaired boxes at 1024 pixels: Scissors 82x37,
  Shaver 88x29, Hammer 162x54, Saw 126x21.
- Assistant full-scene and detail review accepted the four repairs for this
  pilot: no added scissors blade contours or hacksaw internal rails; improved
  razor readability and hammer proportions. All 16 assistant review rows are
  accepted. This records assistant screening, not researcher production approval
  or evidence of detector effectiveness. Approximate 2D geometry remains a
  limitation; no new learned final-image person screen was run for CPU repairs.
- Evidence: `data/synthetic/sdxl_fb2048_v2/pilot/final_placement_v4/manifest.json`,
  `review.csv`, `assistant_review_20261124.json`, and `review_sheets/`.
- Production remains locked and training forbidden. The class-specific pilot
  rectangles and two close camera crops are not a validated 2,048-image
  placement policy. Freeze scalable source diversity/placement/QC policy before
  authorizing production; preserve the executed baseline detector results.

## 2026-11-18 — FB2048 foreground identity retries

- The first all-class foreground pilot completed with 128 images (8/class).
  Structural QC passed: all 128 images are 1024x1024, hashes are unique and
  match the manifest. One Screwdriver candidate was automatically rejected for
  person detection; all other rows remain pending researcher review.
- Visual review found malformed Scissors, Pliers, Saw and PP3 Battery geometry,
  plus unreliable Aerosol identity. A synthetic filled-shape Canny retry with
  class-specific prompts and 0.55–0.65 ControlNet scales added four candidates
  each for those five classes (20 total) on GPU 2. Scissors, Pliers, Saw and
  Battery now have recognizable pilot candidates. The four controlled Aerosol
  outputs still lacked a dependable spray actuator and remain unapproved.
- A four-image `spray-paint aerosol` text retry produced extinguisher-like
  heads and failed visual screening as a prompt route. A four-image `deodorant body-spray`
  text retry produced two clear spray-can candidates (`fg_c11_retry_0009` and
  `fg_c11_retry_0012`); the other two have a cap or multiple containers.
- The foreground pool now has 156 manifest/review rows, 156 unique matching
  file hashes, valid 1024x1024 images, 155 pending decisions and one automatic
  rejection. No candidate was accepted for segmentation or training. The
  production lock remains active.
- Review sheets: `data/synthetic/sdxl_fb2048_v2/pilot/foregrounds/review_sheets/`.

## 2026-11-18 — GenAI image reset and isolated shape-guided foreground pilot

- The researcher requested removal of all current GenAI synthetic image
  outputs. Local SDXL synthetic directories and GenAI conditioning previews
  were deleted; `data/synthetic/cp_v1_seed42/`, detector checkpoints, and
  evaluation results were retained. Historical SDXL manifest/image paths in
  earlier entries below are no longer locally resolvable.
- `src/generation/run_shape_guided_foreground_pilot.py` generated six images
  for Scissors, Pliers, and 9V Battery with synthetic geometry, SDXL 1.0,
  SDXL Canny ControlNet, 30 steps, guidance 5.0, Canny scale 0.55, seeds
  83200–83201, 83300–83301, and 84200–84201 on physical GPU 2.
  Outputs: `data/synthetic/sdxl_shape_guided_v1/`.
- A revised short-jaw Pliers control and prompt generated two more images
  with seeds 83300–83301 in `data/synthetic/sdxl_shape_guided_pliers_v2/`.
- Visual result: Scissors are single assembled tools but have blunt blade
  details; 9V Battery is a single box with two terminals but has imperfect
  terminal/material detail. Revised Pliers is identifiable in one example,
  but handle/jaw structure remains synthetic. None is approved for training.
- Next action: improve these class-specific geometries and verify more than
  one seed before regenerating the all-class FB2048 pilot.

Add one entry per verified run. Do not overwrite earlier entries. Use `TBD` for missing facts and link raw artifacts instead of pasting terminal output.

## Active experiment registry

| ID | Generator | Synthetic count | Status |
|---|---|---:|---|
| E000 | None | 0 | Complete |
| CP-B0512 | Cut-paste | 512 | Complete |
| CP-B1024 | Cut-paste | 1,024 | Complete |
| CP-B1536 | Cut-paste | 1,536 | Complete |
| CP-B2048 | Cut-paste | 2,048 | Complete |
| SDXL-M0512 | SDXL + ControlNet, mixed degradation | 512 | Complete |
| SDXL-M1024 | SDXL + ControlNet, mixed degradation | 1,024 | Complete |
| SDXL-M1536 | SDXL + ControlNet, mixed degradation | 1,536 | Complete |
| SDXL-M2048 | SDXL + ControlNet, mixed degradation | 2,048 | Complete |
| SDXL-C0512 | SDXL + ControlNet, clean only | 512 | Complete |
| SDXL-C2048 | SDXL + ControlNet, clean only | 2,048 | Complete |
| QW-B0512 | Qwen + ControlNet | 512 | Planned |
| QW-B1024 | Qwen + ControlNet | 1,024 | Planned |
| QW-B1536 | Qwen + ControlNet | 1,536 | Planned |
| QW-B2048 | Qwen + ControlNet | 2,048 | Planned |

The clean-only SDXL ablations completed on 2026-09-10 with detector seed 0.
Their source-validation-selected checkpoints and three-domain evaluation files
are recorded in `runs/evaluation/sdxl/clean_ablation_status.json` and
`runs/evaluation/sdxl/clean/`. SDXL-C0512 achieved clean/easy/hard mAP50-95
of 0.693644/0.432565/0.129857; SDXL-C2048 achieved
0.687818/0.433054/0.115202. These are additional ablations, not part of the
original 13-configuration baseline matrix.

## E000 - Real-only baseline

- **Status:** Complete
- **Date:** 2026-09-02
- **Code revision:** `30531abd3ee84a791348627d5e7daf7d4f535d66`
- **Config:** `configs/train_baseline.yaml`
- **Seed:** 0 (initial matrix)
- **Model and initialization:** pretrained `yolo11s.pt`
- **Training data:** INSP-DET real only
- **Training budget:** 60 epochs, image size 640, batch 16
- **Checkpoint rule:** source-validation `best.pt`
- **Selected checkpoint:** `runs/train/real_only_yolo11s_seed0/weights/best.pt`
- **Checkpoint SHA-256:** `9fcc2ca4ef62caf06bb1de76ace07ad41d622cfe41ccc1b68bd730d311392e82`
- **INSP-DET mAP50-95:** 0.688407
- **INSP-MOT-DET easy mAP50-95:** 0.414322
- **INSP-MOT-DET hard mAP50-95:** 0.111021
- **Supporting overall results (precision / recall / mAP50):** clean 0.882184 / 0.792164 / 0.845998; easy 0.755445 / 0.509286 / 0.536149; hard 0.265208 / 0.133092 / 0.137603
- **Source-validation result:** epoch 60; precision 0.86009; recall 0.74789; mAP50 0.79945; mAP50-95 0.65733
- **Training duration:** 2,111.68 seconds (0.587 hours)
- **Evaluation artifacts:** `runs/evaluation/baseline/E000_results.json`; `runs/evaluation/baseline/real_only_yolo11s_seed0/`; `runs/evaluation/baseline/E000_results_plots/`
- **Evaluation JSON SHA-256:** `4b0a0d8ed13c736030042317b0a8657038d92034614cafdcc2f14cb27e962783`
- **Main observation:** Relative to clean mAP50-95, easy drops 0.274086 (39.8%) and hard drops 0.577386 (83.9%), confirming the target-domain gap.
- **Class-wise observation:** Easy is strongest for Alcohol (0.7522), Shaver (0.7479), and Pliers (0.7143). Hard is strongest for Laptop (0.5327), Alcohol (0.3239), and Aerosol can (0.2330); Matches, Knife, and Shaver are 0.0. Hard Lighter is unavailable because the split has no class-0 annotations.
- **Problems or validity concerns:** None observed. Target test results are reporting evidence and must not be used to retune the frozen cut-paste generator.
- **Next action:** Use E000 as the fixed reference for the completed cut-paste matrix and future GenAI baselines.

## Verified cut-paste matrix — detector seed 0

All four runs used code revision `f72caff2f068aacebaeb0078b0b0e1461512bcea`,
pretrained YOLO11s, generator seed 42, 60 epochs, image size 640, batch 16,
and source-validation-selected `best.pt`. Ultralytics loaded the exact expected
2,727/3,239/3,751/4,263 training images with zero corrupt samples. The matrix
ran on one NVIDIA GeForce RTX 3090 using Ultralytics 8.4.46 and Torch
2.7.1+cu118. Results below are single-seed evidence.

| ID | Best epoch | Val mAP50-95 | Clean | Delta clean | Easy | Delta easy | Hard | Delta hard | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CP-B0512 | 55 | 0.655150 | 0.678076 | -0.010331 | 0.455601 | +0.041279 | 0.127215 | +0.016194 | 2,208.64 |
| CP-B1024 | 54 | 0.682050 | 0.686670 | -0.001737 | 0.459600 | +0.045278 | 0.131242 | +0.020221 | 2,215.96 |
| CP-B1536 | 59 | 0.677100 | 0.686050 | -0.002357 | 0.455120 | +0.040799 | 0.161818 | +0.050797 | 2,262.81 |
| CP-B2048 | 49 | 0.665610 | 0.675311 | -0.013097 | 0.470741 | +0.056419 | 0.146286 | +0.035265 | 2,346.82 |

Checkpoint and evaluation evidence:

| ID | `best.pt` SHA-256 | Evaluation JSON SHA-256 |
|---|---|---|
| CP-B0512 | `8b0339e5b13197ba8f71556bd5d03ebb47f117f39e665e8259a7c33170a28dae` | `10f5b355d19a233c351ecbb2dbc3902eb64fcd75018cee52f1eb981b24c5545d` |
| CP-B1024 | `83643105bad327fbebce0aeba89e3728d63ff0f74e063bcf94ea8dda74ae317d` | `991eb361159d928cfdaeb1f34275583e047e59ee9d2e0e5bb887b531ece94977` |
| CP-B1536 | `475b0d0912b8877b0020c72235648172d5e5f2c7ed581e81f4d5d0711250db24` | `b231ffd6c65da93e74697e6c60b49c890294fd0168f976a2ae3a7412ef341e1a` |
| CP-B2048 | `4c2f4da413ecbe5a3460d3ad4051f28ccdab9e071700711e8920796d4d1d9dce` | `9de19abf705238a1497f2ecffa9a2e700c61c64caed1732d98e7f208880dd4dc` |

- **Artifacts:** `runs/train/CP-B*_yolo11s_seed0/`, `runs/evaluation/cut_paste/CP-B*_yolo11s_seed0_results.json`, domain evaluation folders, per-run plots, `runs/evaluation/cut_paste/matrix_summary.csv`, and `matrix_summary.png`.
- **Validity:** Matrix status is `complete`; every expected dataset scan reports zero corrupt samples; the log contains no traceback, runtime error, CUDA OOM, or NaN.
- **Main finding:** Every cut-paste quantity improves both target splits while decreasing clean mAP50-95. CP-B1024 gives the smallest clean loss; CP-B1536 gives the highest hard result; CP-B2048 gives the highest easy result. Quantity response is not monotonic.
- **Restriction:** These target-test results must not be used to revise `cp_v1_seed42` and rerun the same comparison. Additional detector seeds are required before strong variability or significance claims.

---

## Baseline experiment entry template

### EXPERIMENT_ID - Short descriptive name

- **Status:** Planned / Running / Complete / Invalid
- **Date:** YYYY-MM-DD
- **Code revision:** TBD
- **Training config:** `configs/train_baseline.yaml`
- **Detector seed:** 0 for the initial matrix
- **Generator seed:** 42 for synthetic generators unless superseded by a versioned config
- **Model and initialization:** pretrained `yolo11s.pt`
- **Generator:** None / Cut-paste / Stable Diffusion + ControlNet / Qwen + ControlNet
- **Allocation:** None / Class-balanced
- **Real image count:** 2,215
- **Synthetic image count:** TBD
- **Total training image count:** TBD
- **Generator/config version:** TBD
- **Generation mode:** None / Cut-paste composite / Complete-scene generation
- **Scene taxonomy and class-to-scene allocation:** TBD or N/A
- **Prompt and spatial-conditioning manifest/checksum:** TBD or N/A
- **Generation model(s), immutable revisions, and licenses:** TBD or N/A
- **Placement/support policy:** Cut-paste support-region version or GenAI
  spatial-control version; TBD or N/A
- **Segmentation/annotation model and revision:** TBD or N/A
- **Synthetic manifest:** TBD
- **Class-allocation manifest:** TBD
- **Annotation/QC evidence:** TBD
- **Training budget:** 60 epochs, image size 640, batch 16
- **Checkpoint rule:** source-validation `best.pt`
- **Evaluation settings:** clean/easy/hard test; confidence 0.001; NMS IoU 0.7; max detections 300
- **Selected checkpoint:** TBD
- **INSP-DET mAP50-95:** TBD
- **INSP-MOT-DET easy mAP50-95:** TBD
- **INSP-MOT-DET hard mAP50-95:** TBD
- **mAP50, precision, recall, and class-wise results:** TBD
- **Clean-domain change versus E000:** TBD
- **Artifacts:** TBD
- **Main observation:** TBD
- **Problems or validity concerns:** TBD
- **Next action:** TBD

## Cut-paste matrix execution rule

CP-B0512, CP-B1024, CP-B1536, and CP-B2048 execute sequentially in ascending
order. After each training run, `best.pt` is evaluated on clean/easy/hard and
plots are rendered before the next run begins. The fixed pipeline is fail-fast;
progress and errors are written to the Git-ignored
`runs/evaluation/cut_paste/matrix_status.json`. Metrics never alter later runs.

### Invalid CP-B0512 launch (2026-09-02)

- **Status:** Invalid and interrupted during epoch 2; no result is reportable.
- **Cause:** Nested manifest entries `./../images/...` were mis-expanded by Ultralytics 8.4.46. The loader marked all 512 synthetic images corrupt and retained only 2,215 real images (139 batches at batch size 16).
- **Detection:** The terminal batch count differed from the expected 171 batches and the training log reported `2215 images ... 512 corrupt`.
- **Correction:** Manifests now live at the dataset root with `./images/...` entries. Preflight requires exact expected image/label counts and rejects missing or duplicate paths.
- **Restriction:** The interrupted checkpoint, metrics, and plots must not be included in any comparison or paper result.

## Pre-generation placement pilot

- **Pilot ID:** SP-SAM3-P01
- **Status:** Complete; revision required before approval
- **Purpose:** Evaluate semantic support-region proposals; generates no detector-training images
- **Model:** `facebook/sam3`
- **Exact model revision:** `3c879f39826c281e95690f02c7821c4de09afae7`
- **License:** SAM License
- **Sampling:** 10 deterministic backgrounds per category; seed 42
- **Config:** `configs/placement/support_masks_sam3_v1.yaml`
- **Implementation:** `src/placement/propose_support_masks_sam3.py`
- **GPU/environment:** NVIDIA GeForce RTX 3090; Python 3.10.12; Torch 2.7.1+cu118; Transformers 5.5.4; OpenCV 4.13.0
- **Manifest:** `data/processed/background_support_masks/sam3_v1/pilot/support_region_proposals.csv`; SHA-256 `e1a4d939ade27424ac3445163820be8d98edd605ef8d1bbad8c639187b32ca6f`
- **Outputs:** 178 proposed masks, 39 no-proposal rows, 30 overlays, and 3 category contact sheets; integrity checks passed
- **Technical review:** Revise prompts and add duplicate suppression; do not approve full-pool preprocessing
- **Researcher decision:** Accept v1 revision finding; proceed with a clean v2 pilot
- **Artifact retention:** Local v1 masks/manifest/visualizations deleted by researcher decision after evidence was recorded; no v1 artifact is active

## SP-SAM3-P02 - Revised pre-generation placement pilot

- **Status:** Complete; semantic front-end promising, raw anchor masks rejected
- **Model revision:** `3c879f39826c281e95690f02c7821c4de09afae7`
- **Sampling:** Same deterministic 10 backgrounds per category as v1; seed 42
- **Revision:** Score-ordered within-prompt mask-IoU suppression at provisional 0.85; explicit bed/table/desk/nightstand surface prompts
- **Config:** `configs/placement/support_masks_sam3_v2.yaml`
- **Implementation:** `src/placement/propose_support_masks_sam3.py`
- **Outputs:** 259 retained masks, 30 no-proposal rows, 30 overlays, 3 contact sheets
- **Deduplication:** 275 raw area-filtered proposals; 16 removed; no retained within-prompt pair above mask IoU 0.85
- **Manifest:** `data/processed/background_support_masks/sam3_v2/pilot/support_region_proposals.csv`; SHA-256 `ff1c3db49b87898f85f29f21cf576c9dd38117a95c1d54a13201d4c9ae94e8ad`
- **Technical review:** Use SAM3 proposals as input to deterministic support-plane geometry; do not use raw masks directly for anchors
- **Researcher decision:** Accepted geometry-postprocessing plan; geometry-v1 executed

## SP-GEOM-P01 - Support-geometry postprocessing pilot

- **Status:** Complete and reviewed; full-pool preprocessing approved
- **Date:** 2026-08-28
- **Input:** Retained SAM3 v2 proposals on the same deterministic 30 backgrounds
- **Config:** `configs/placement/support_geometry_v1.yaml`
- **Implementation:** `src/placement/derive_support_geometry.py`
- **Outputs:** 60 manifest rows; 24 floor, 17 bed-top, and 9 dining-table-top candidate regions
- **Traceability:** raw geometry manifest SHA-256 `9111b3124e1bb16e7d21fe2b91d6db445ea3a350dc0c3f601f646a5607de4331`; reviewed manifest SHA-256 `883d666b97e826c50fe6df9d6915bedc100605e8c86128978fbfe1d18033b4ce`
- **Artifacts:** `data/processed/background_support_masks/sam3_v2/geometry_v1/` (Git-ignored)
- **Safety:** No SAM3 inference, copy-paste image, synthetic dataset, or detector training was produced
- **Review:** Accepted 24 floor, 12 bed-top, and 9 dining-table-top regions; rejected every no-valid-region row and five unsafe bed-top candidates
- **Next action:** Run the frozen proposal and geometry pipeline on all 1,166 backgrounds, then review the full manifest

## SP-SAM3-F01 - Full-background support proposals

- **Status:** Complete; integrity verified
- **Date:** 2026-08-29
- **Backgrounds:** 382 bedroom, 387 dining room, 397 hotel room; 1,166 total
- **Model:** `facebook/sam3` commit `3c879f39826c281e95690f02c7821c4de09afae7`; RTX 3090
- **Outputs:** 9,296 area-filtered proposals, 327 duplicates removed, 8,969 retained; 10,298 manifest rows
- **Manifest SHA-256:** `bcb346c5d74741dc7c6c16b521149d334d7849431d4af3c1645d61b09a5bba01`
- **Validity:** No copy-paste image or detector run was produced; all mask files and checksums passed

## SP-GEOM-F01 - Full-background geometry derivation (superseded)

- **Status:** Complete; superseded by largest-component geometry-v2
- **Date:** 2026-08-29
- **Input:** Verified SP-SAM3-F01 manifest
- **Outputs:** 2,332 decision rows; 911 floor, 625 bed-top, and 334 dining-table-top regions derived (1,870 total)
- **Manifest SHA-256:** `3751f84e27e428b61845c20d8f4884cf71a0f31669d1067b36cb33bea5ab0979`
- **Integrity:** Every generated region file, pixel count, and checksum passed
- **Visual finding:** Stratified overlays are generally useful; occasional false bed/bench/side-furniture regions require rejection
- **Disposition:** Preserved as development evidence; not used by the generator

## SP-GEOM-F02 - Full-background geometry-v2 review

- **Status:** Complete; accepted for cut-paste placement
- **Date:** 2026-09-01
- **Change:** Keep only the largest connected component and disable floor placement because 2D masks do not model foreground occlusion/depth
- **Derived regions:** 904 floor, 622 bed-top, 331 dining-table-top
- **Review protocol:** Conservative numeric triage; reject all risk-group rows; inspect every one of the 608 automatic bed/table candidates; reject explicit visual failures
- **Visual candidate failures:** bed 75/381 (19.7%), table 6/227 (2.6%), combined 81/608 (13.3%)
- **Accepted production pool:** 306 bed-top and 221 table-top regions across 527 backgrounds
- **Reviewed manifest SHA-256:** `758ed5959fcd40fd838e98be6c1b8beeb0a173bd56b7e47aee0fa1d7bfd0c702`
- **Safety:** No copy-paste image or detector training was produced

## CP-DEG-V1 - Frozen cut-paste degradation implementation

- **Status:** Implemented and evidenced in accepted `cp_v1_seed42`
- **Date:** 2026-09-01
- **Distribution per class/32:** 8 clean, 12 light, 8 medium, 4 heavy
- **Operations:** Gaussian/motion blur, downscale-upscale resolution loss, brightness/contrast, JPEG compression, and Gaussian sensor noise
- **Application:** Complete composite, after placement and before image encoding
- **Seed:** 44 (generator seed 42 + offset 2)
- **Verification:** Exact severity counts passed at every 32/64/96/128 per-class prefix; repeated calls with the same seed produced identical pixels and metadata
- **Evidence boundary:** Scheduling and transforms behaved as specified; visual compositing limitations are reported separately

## CP-QC-V1 - First canonical-candidate validation

- **Status:** Automatic pass; visual limitations reviewed and accepted for baseline use
- **Date:** 2026-09-01
- **Automatic coverage:** All 2,048 images plus labels, metadata, hashes, duplicates, geometry consistency, manifests, and class×severity prefix balance
- **Manual coverage:** 256 deterministic images, four per class×severity cell
- **Release rule:** Automatic pass plus complete stratified review and an explicit dataset-level researcher disposition before training
- **Candidate:** `data/synthetic/cp_v1_seed42`; generated from commit `6c14f12012f3c6c46be89b91dd87095f5730b08e`
- **Automatic result:** Pass; 2,048 unique images, 128 per class, exact `32/48/32/16` severity allocation per class
- **Manual finding:** Labels and degradation scheduling are generally sound; orientation/perspective, support-depth scale, and contact integration remain visible limitations, especially for long tools, aerosol/alcohol, and laptops.
- **Disposition:** Researcher accepted the dataset as a simple cut-paste baseline before detector results; approved for the fixed CP matrix without generator retuning

## CP-BG-V1 - Reviewed production-background eligibility

- **Status:** Complete
- **Date:** 2026-09-01
- **Input:** Full geometry-v2 candidate review plus prior researcher inspection
- **Eligible:** 527 backgrounds (306 bed-top, 221 table-top)
- **Manifest SHA-256:** `c15243e14a888d284c84e0bce66d46998f14437ac8a3eb573c712bb3e8161f09`
- **Finding:** No visible target instance confirmed in accepted backgrounds; small/occluded-instance risk remains a stated limitation
- **Safety:** No synthetic image or detector run was produced

## Verified SDXL mixed-degradation matrix — detector seed 0

- **Status:** Complete
- **Date:** 2026-09-09
- **Training code revision:** `bff18a34859364c4f851a511d282fbc0787c89cc`
- **Generator:** Canonical SDXL structured-background, source-initialized target-only Canny pipeline
- **Canonical data:** 2,048 images, 128/class, 1024x1024 RGB; nested 512/1,024/1,536/2,048 manifests
- **Degradation:** 512 clean, 768 light, 512 medium, 256 heavy; exact 32/48/32/16 per class
- **Dataset QC:** 4,096 clean/mixed files decoded; zero label/pair errors; 512 clean pairs unchanged; 1,536 degraded pairs changed; researcher and independent review passed
- **Detector:** pretrained YOLO11s; 60 epochs; image size 640; batch 16; detector seed 0; deterministic; frozen `configs/train_baseline.yaml`
- **Runtime:** physical GPU 1 exposed as logical CUDA device 0; NVIDIA GeForce RTX 3090; Ultralytics 8.4.46; Torch 2.7.1+cu118
- **UTC interval:** 2026-09-09T15:13:47.126728+00:00 to 2026-09-09T18:01:16.729623+00:00

| ID | Best epoch | Val mAP50-95 | Clean | Delta clean | Easy | Delta easy | Hard | Delta hard | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDXL-M0512 | 60 | 0.678520 | 0.697123 | +0.008716 | 0.409061 | -0.005261 | 0.121801 | +0.010779 | 2,257.88 |
| SDXL-M1024 | 58 | 0.650530 | 0.684565 | -0.003843 | 0.420388 | +0.006066 | 0.118238 | +0.007217 | 2,360.33 |
| SDXL-M1536 | 60 | 0.658960 | 0.673075 | -0.015333 | 0.433494 | +0.019172 | 0.099994 | -0.011027 | 2,687.29 |
| SDXL-M2048 | 60 | 0.665780 | 0.664612 | -0.023796 | 0.428149 | +0.013827 | 0.090928 | -0.020093 | 2,744.09 |

| ID | `best.pt` SHA-256 | Evaluation JSON SHA-256 |
|---|---|---|
| SDXL-M0512 | `487fe13da0570f903ef5a40e0abffa5716c29291e752f99a4d7f31c3b3cbd754` | `5e048aced83812f4ed1f35adfcbbcad11fc1c5aa7a3fb1c4cf644e74ebb81369` |
| SDXL-M1024 | `ba6044a77ad820f451dd1229783c449a232dd2340976b0113b5918acee1af895` | `74f873072b14ec25833109fc2eae776d1b088f23aa334cf7d1dd77a22147be25` |
| SDXL-M1536 | `84fd32cec374df77afc9734e445ae31eed4d9229b074dcef04bf72b1d50d04b9` | `8bc2c5df13591f9c79779409cebdf5db2f9cf6074433792d828fed2fee572ccc` |
| SDXL-M2048 | `330461fa72ee671c935e8d49670c0c8adb2380a4947eec747d6a0acbaf9c5f19` | `76ef27adfdfc45075f4f6cf587eec3004e8ba4f92812c13bf39c802ed149ff88` |

- **Main finding:** SDXL quantity response is adverse beyond 512 for clean and hard. Easy peaks at 1,536 but remains below equal-size cut-paste. Only SDXL-M0512 improves both clean and hard over E000; none of the four improves both easy and hard while preserving clean.
- **Aerosol:** Every SDXL quantity exceeds E000 for Aerosol mAP50-95 on clean, easy, and hard. The best SDXL Aerosol values are clean 0.723839 (M1536), easy 0.678787 (M1536), and hard 0.280044 (M1024).
- **Persistent failures:** Matches, Pliers, Shaver, and Battery remain near zero on hard, as they already did under E000. This is a cross-method hard-domain failure rather than evidence limited to SDXL generation.
- **Artifacts:** `runs/train/SDXL-M*_yolo11s_seed0/`, `runs/evaluation/sdxl/mixed_degradation/`, and `runs/evaluation/comparisons/`.
- **Validity:** Single detector seed. Target results are report-only and may not retune the executed generator.

### Evaluation artifact organization (2026-09-10)

Evaluation artifacts were grouped under `baseline/`, `cut_paste/`,
`sdxl/mixed_degradation/`, and `comparisons/`. JSON `eval_project` fields and
matrix result paths were updated to the new locations, so the path-containing
E000 and CP evaluation JSON hashes changed without changing any metric. The
current hashes shown above are post-organization hashes; checkpoint hashes are
unchanged. Future runners write directly into the grouped layout.
