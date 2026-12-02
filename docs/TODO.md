# TODO

This file contains the active queue and milestone summary only. Run history is
in `EXPERIMENT_LOG.md`; accepted methodology is in `DECISIONS.md`; exact paper
values are in `METHODOLOGY_TRACEABILITY.md`.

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

- [ ] Finish the 512-candidate job and review RGB, SAM3 masks, and battery alternatives.
- [ ] Import accepted specimens and recompute the 2,048-image placement plan.
- [ ] Produce the composites when authorized and complete the final visual review.
- [ ] Obtain explicit user approval before detector training.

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


## Historical checkpoint — 2026-11-25

The v4 16-image pilot is finalized as `pilot_accepted` after assistant visual
screening. This is not researcher production approval; production is locked,
training is forbidden, and no FB2048 detector result exists. Historical entries
below retain earlier milestones. Active registered sources: 103 backgrounds,
75 quality-screened foregrounds, 16 selected foregrounds and 16 accepted masks.
All sources in the active bank are reviewed. Three latest-batch conditional
backgrounds remain outside the bank; new-batch selection and final placement
approval remain separate gates.

## Source review update — 2026-12-02

User permits backgrounds without obvious defects; do not reject solely for a
small surface, bed-only support, mild reflection or missing ideal prompt fixture.
Reassessed 54 images outside the v1 catalog: 14 additional sources qualify; v2
catalog now has 134 distinct quality candidates, of which 31 need observed support
geometry. Three further images pass image quality but lack verified compatible
support and are not counted in the composition source pool. Original reviews,
images and v1 plans remain unchanged. V2 CPU preflight plans 8 washroom background
candidates plus 118 foregrounds, not the superseded v1 32+118 plan below. No GPU
jobs or training started. Use `configs/generation/fb2048_final_reuse_v2.yaml`
explicitly; commands are in `FB2048_FINAL_PIPELINE.md`.

## Historical v1 pipeline preparation — 2026-12-02

- [x] Isolated source-reuse protocol D041 and final runner prepared; see
  [FB2048_FINAL_PIPELINE.md](FB2048_FINAL_PIPELINE.md).
- [x] Import 74 accepted cutouts (16 pilot + 58 additional); old empty cigarette
  mask excluded and scheduled for isolated repair. Existing pilot unchanged.
- [x] Plan 32 background and 118 foreground candidates, pinned SAM3 masks,
  deterministic 2048 composition, review-gated clean release and 75/25 derivative.
- [ ] Researcher chooses when to run the finite source batch; assistant has not
  started it. Review new sources and 17 imported background support geometries.
- [ ] Fulfil accepted quotas, compose, inspect final samples/flags, release quality.
- [ ] Obtain explicit user approval before any detector training. There is no
  training stage; dataset-quality release retains the training prohibition.

The earlier staged queues below are historical/preparatory. Do not launch them
alongside the new frozen batch; existing successful artifacts remain preserved.

## Current priority — staged expansion with object/missing-scene queues

- [x] Prepare 96 desk/sleep/common candidates, 32 each, exact retained texts and
  settings, with first 24 (8 each) as a mandatory review boundary; 80 tests pass.
- [x] Researcher completed first 24; verified hashes, source guards and screenshots.
- [x] Review first 24: 16 candidate passes / 7 conditional / 1 sketch rejection.
  Desk/sleep continuation approved (48), common-room remainder deferred (24).
- [x] Prepare isolated additional-mask source plan: 59 candidates, 16 old masks
  protected; mask geometry/identity review required before additional cutout use.
- [x] Implement/preflight isolated 59-source SAM3 runner, pin cached model revision
  and verify processor/native-size inputs; 16 pilot masks protected.
- [x] Researcher generated all 59 additional masks; source/model audits pass.
  58 automatic geometry passes, one empty mask fg_c07_0051.
- [ ] Inspect all 59 new cutouts and repair/exclude the empty mask before release.
- [x] Prepare two-scene / 8-image washroom/utility prompt draft and CPU token check.
- [x] Implement/preflight paired 8-image missing-scene GPU runner.
- [x] Researcher generated all 8 washroom/utility candidates; source/runtime audit passes.
- [ ] Review all 8 missing-scene outputs; no automatic registration/training release.
- [ ] After mask/missing-scene queue continue approved desk/sleep for 48 images;
  common-room 24 remain deferred. Keep source registry unchanged while active.
- [ ] Review/register new sources after trial completion; plan targeted foreground
  source generation for remaining class deficits (masking does not add raw objects).

## Current priority — replay-first prompt development (D040)

- [x] Recover eight original accepted reference recipes and validate historical
  config hashes plus source PNG generation fingerprints.
- [x] Freeze isolated 8-replay + 16-variant plan; pass token/source preflight and
  all 66 tests. Preserve existing generation pipelines and source banks.
- [x] Researcher completed eight reference replays; all are pixel-identical.
- [x] Inspect all eight pairs, independently recompute zero RGB error and record
  hash-bound reproduction approvals. Original source decisions remain unchanged.
- [x] Handle unordered Diffusers metadata through separately frozen continuation
  adapter; original generator/plan/runtime retained; 69 tests passed.
- [x] Run and audit all 16 matched-seed variants; full diagnostic 24/24.
- [x] Assess all variants under v2: 10 eligible candidates / 6 conditional,
  recorded separately without source registration or retrospective source changes.
- [x] Record six recipe candidates: original desk/workshop; modified inspection,
  sleeping, storage and common-room prompts. No universal winner established.
- [x] Prepare 12-image stability trial with frozen text/runtime, unused seeds,
  isolated output, provenance and CPU preflight; all 74 tests pass.
- [x] Researcher completed all 12 stability images; original source guards pass.
- [x] Review both seeds: 9 source passes / 3 conditional, with nine independent
  new-seed sources registered; active background bank is 103.
- [x] Close both prompt trials with launch-inventory snapshots and read-only
  closed-trial integrity audits; old assets unchanged.
- [ ] Extend desk/sleep/common recipes (2/2 here) in a separately frozen seed
  schedule; treat this tiny sample as descriptive, not guaranteed success.
- [ ] Revise washroom/utility text separately; resolve shallow-support placement
  before counting those sources toward production class-scene coverage.
- [ ] Freeze object-specific support geometry and final review before registering
  independent new-seed sources; correlated old-seed variants do not grow bank.

## Completed diagnostic / next joint placement check

- [x] Record D037: retain earlier qualified backgrounds and combine eligible
  revisions only after common final-composite QC; report lineage/version counts.
- [x] Add manuscript wording in `paper/source_pool_policy.tex` and the source-pool
  note; connect it to the ongoing-work paragraph without changing detector claims.
- [x] Prepare paired 8-scene / 16-candidate spatial-control diagnostic with four
  procedural tabletop layouts, retained-source guards and CPU preflight.
- [x] Review all 16 candidates: uncontrolled 4/8, Canny 1/8 joint passes; the
  controlled expansion gate failed. Close this experiment without a larger run.
- [x] Register 4 independent sources from 5 quality passes, one per pair, with
  lineage/duplicate validation; source bank is now 94 and old sources unchanged.
- [ ] Check real object scale/contact/placement on these 4 selected sources
  before a larger batch using the working reference path. Sleeping/washroom
  failures remain unresolved; no production-wide reliability claim is supported.

## Active — pragmatic object-specific review (D039)

- [x] Record prospective v2 criteria calibrated to accepted cut-paste limitations;
  preserve original diagnostic results and source counts.
- [x] Reclassify bed-top / discussion D / discussion E as conditional trials in a
  separate review record; no automatic bank acceptance or deletion.
- [x] Prepare isolated 6-pair / 12-image CPU diagnostic with paste versus mild
  color/shadow, source guards, primary-only labels and review sheets.
- [x] Researcher completed 12 images; assistant reviewed all pairs and verified hashes/labels.
- [x] Repair oversized counter objects in isolated CPU scale_v2: 4 inspection
  composites pass; 4 utility composites remain pending vessels/readability.
- [ ] Integrate eligible bed/inspection sources with versioned lineage and
  object-specific class compatibility before recomputing diversity deficits.
- [x] Trial lying phone/matches on bed and small lighter/battery on D counter.
- [ ] Resolve E utility vessels and very small primary-target readability.
- [x] Record actual target visibility/labels and the severity of imperfections;
  do not use the old global rectangle minimum as source-quality rejection.

## Active — 128-image diversity pilot preparation

- [x] Extend the background pool by 128 candidates (8/class, 2/class-scene),
  reaching 192 total; verify all file hashes, decoding and 1024x1024 RGB sizes.
- [x] Screen all 192 contact-sheet candidates; record 15 new visual rejections
  plus 2 new automatic person rejections, and 5 additional old pending rejects.
  Preserve all 16 prior accepted source reviews and the accepted v4 pilot.
- [x] Finish all 152 pending background decisions using scene sheets and native
  support/suspicious-object crops: 64 accepted, 88 rejected this pass. Complete
  pool: 80 accepted / 112 rejected / 0 pending; prior 16 accepts preserved.
- [x] Implement isolated, hash-guarded background completion without changing
  original assets/reviews: 106 candidates targeted to 53 missing slots across
  35 pairs, with CPU preflight, resumable output and duplicate/acceptance audit.
- [x] Review the first 12 completion candidates: 2 accepted / 10 rejected.
  Diagnostic failed scene fidelity; preserve all outputs and do not continue
  the remaining 94 v1 candidates with the same prompts.
- [x] Prepare separate v2 scene-first retries accounting for the 2 v1 accepts:
  102 candidates for 51 remaining slots; first 8 cover all scene families.
- [x] Review the first 8 v2 candidates: 0 accepted / 8 rejected (6 insufficient
  supports, 2 target-free failures/uncertainty). Preserve outputs; do not run
  the remaining 94 v2 candidates with unchanged conditioning.
- [x] Recheck prior support rejects before cleanup; rescue 8 native-verified
  surface boxes. The earlier desk-crop overlay remains analysis evidence only;
  its rejected source was pruned and is not an active dataset candidate.
- [ ] Validate object scale/contact on retained supports before preparing new
  targeted candidates for the remaining allocation gaps.
- [x] Complete full foreground source-quality review and background rejection
  recheck: retain 75 objects and 90 backgrounds; rescue 8 support rejections.
- [x] Delete 122 rejected background images, 89 rejected object images, obsolete
  preview assets and 132 completed-run periodic checkpoints; verify 4,992 protected
  files unchanged and preserve cut-paste/evaluation/best/last artifacts.
- [ ] Complete the 128-background class-scene allocation: 86 eligible slots,
  42 shortages. Review/re-mark the legacy Saw support
  `bg_c08_0001` (too thin for generic composition), or replace it. Rejected raw
  files have been pruned; archived generation metadata is historical evidence,
  and new source proposals require fresh review. The earlier five-slot estimate was only
  an initial-triage lower bound; subsequent diagnostics and cleanup are recorded
  in the experiment log.
  See `reviews/active_source_inventory_20261125.json` for current quotas.
- [ ] Build a new selection from the 75 source-quality passes for 8/class:
  minimum count shortage 53; 59 additional mask outputs now need visual review.
  Preserve the exact existing 16 pilot selections/masks. Failed v1/v2 completion
  schedules are retired after pruning; replan from active inventories.
- [ ] Implement/review source-specific support placement and assemble 128
  distinct pairs. No 128-image composition has been run; production stays locked.

## Active — SDXL full-synthetic foreground/background follow-up

- [x] Preserve the executed SDXL matrix and prohibit target-test-driven
  revision of its generator.
- [x] Implement a review-gated all-class pilot runner for independent background
  generation, foreground generation, SAM3 masking, pairing, harmonization, and
  final mask-derived labels; keep production mechanically locked.
- [x] Generate the initial 32-background/32-foreground candidate pools; verify
  64/64 image integrity, unique hashes, resolution, and exact class counts.
- [x] Delete the old local GenAI synthetic images on researcher request while
  preserving cut-paste data and historical detector results.
- [x] Run an isolated shape-guided SDXL pilot: six initial images and two
  revised Pliers images. Scissors and 9V Battery improve in object count and
  broad silhouette; Pliers improves in the revised pilot but still has
  geometry/artifact defects.
- [x] Generate the revised all-class 128-image foreground pilot and 28 focused
  retry candidates; verify all 156 image hashes, dimensions and review rows.
  Shape-guided retries improved Scissors, Pliers, Saw and Battery; the
  deodorant body-spray prompt yielded two identifiable Aerosol candidates.
- [x] Complete source selection, SAM3 segmentation and assistant mask review:
  16/16 accepted masks, including the repaired phone selection.
- [ ] Obtain researcher production disposition after scalable policy/QC freeze;
  distinguish it from the recorded assistant pilot decisions.
- [x] Replace the production background prompt schedule with explicit support,
  layout, wear, occupancy, camera, and lighting axes; add a same-policy organic
  all-class retry before freezing production.
- [x] Add real-pixel-free synthetic Canny retry geometry for Scissors,
  Cigarettes, Saw, and Battery after text-only retries failed shape/count QC.
- [x] Harden the v2 implementation with provenance-bound resume, structured
  hard review gates, automatic person screening, reviewed support rectangles,
  class-specific scale, unique foreground prompt schedules, perceptual duplicate
  checks, balanced nested manifests, and a finalizer integrity gate.
- [x] Add a read-only source review audit and reject review rows whose class,
  scene, or image path differs from the immutable manifest.
- [x] Order the revised stages foreground identity → reviewed segmentation →
  diverse backgrounds → clean composition → optional light-only derivation.
  Background generation is gated by all-class foreground acceptance; the
  production scene schedule checks independent diversity axes.
- [x] Implement a separate experimental 75% clean / 25% light derivation that
  requires a reviewed 2,048-image clean release and preserves clean originals.
- [ ] Visually review any derived degradation set and compare its detector
  result against the clean set under a predeclared evaluation protocol.
- [x] Generate and inspect the historical v2 pilot candidate pool: 64
  backgrounds and 204 foregrounds. Its local files were subsequently deleted
  on researcher request; no candidate was manually accepted.
- [ ] Decide whether filled-proxy controlled retry earns approval from its
  separate experimental pilot; do not use it in production before approval.
- [x] Compose, assistant-review and finalize the 16-image v4 pilot; retain the
  v3 parent and its hashes. Keep the production lock in place.
- [ ] Generalize support/scale/camera rules beyond the 16 pilot rectangles, and
  freeze when deterministic appearance matching replaces diffusion.
- [ ] Freeze the v2 foreground and background prompt/control schedules before
  production; final pixels must not come from real object or background assets.
- [ ] Generate at least 2,560 background candidates and accept exactly 2,048
  genuinely distinct, target-free scenes (one per final image).
- [ ] Generate at least 2,592 isolated-object candidates, with a 50% candidate
  surplus for Aerosol, and accept exactly 128 foregrounds per class.
- [ ] Segment every accepted foreground, reject malformed/duplicate/wrong-class
  candidates, and retain the mask used to derive the final YOLO box.
- [ ] Pair production sources one-to-one with support-aware placement and the
  explicitly frozen appearance-matching policy. The v4 pilot bypasses diffusion
  for four classes; do not silently treat it as an all-diffusion production run.
- [ ] Verify 2,048 unique background layouts, 2,048 unique foreground instances,
  exact 128/class balance, labels, hashes, image integrity, and visual quality.
- [ ] Release nested 512/1,024/1,536/2,048 manifests only after the frozen QC
  gate passes; then run a separately named detector comparison.

## Completed — SDXL result analysis

- [x] Train and evaluate the clean-only SDXL-C0512/C2048 ablations; record
  their three-domain results alongside the mixed-degradation runs.
- [x] Reset failed generation versions, outputs, and detailed failure logs while
  preserving successful profiles and reusable methodology decisions.
- [x] Build and preflight the historical one-pass `sdxl_generation_v1` pilot (superseded by the canonical pipeline).
- [x] Preserve the successful class-specific SDXL/Canny profiles for 15 classes.
- [x] Validate structured background generation, target-only Canny geometry,
  support-aware scale, and the upright spray-can intervention.
- [x] Generate and approve 2,048 clean SDXL images and pose-derived YOLO labels.
- [x] Derive and approve the paired mixed-degradation dataset with exact
  25/37.5/25/12.5% clean/light/medium/heavy allocation.
- [x] Train and evaluate SDXL-M0512/1024/1536/2048 with frozen YOLO11s.
- [x] Compare E000, cut-paste, and SDXL overall and per-class results.
- [ ] Determine whether the additional detector-seed experiment should focus
  on E000, CP-B1536, and SDXL-M0512 before making stability claims.
- [x] Analyze the hard-domain collapse for Matches, Pliers, Shaver, and Battery
  without retuning the executed SDXL generator using target-test results; the
  prospective remedy is broader source generation and is not selected from
  target-test outcomes.

## Next — Qwen baseline

- [x] Freeze exact Qwen/ControlNet revisions and verify single-image execution
  on RTX 3090.
- [ ] Resume a small all-class Qwen pilot only after the shared annotation/QC
  method is frozen.
- [ ] Resolve Qwen-specific quality/runtime failures without changing the fair
  class, scene, quantity, and degradation policies.
- [ ] Generate/validate QW-B0512/1024/1536/2048.
- [ ] Train and evaluate all four Qwen configurations.

## Final baseline analysis

- [ ] Complete the remaining Qwen configurations in the 13-configuration table.
- [ ] Compare generators only at equal accepted synthetic quantities.
- [ ] Analyze easy/hard gains, clean cost, quantity response, class-wise changes,
  candidate yield, and generation cost.
- [ ] Repeat central comparisons with additional predeclared detector seeds if
  compute permits.
- [ ] Update the paper outline with supported claims, figures, limitations, and
  all failed/invalid runs.

## Open decisions

- [ ] Numerical clean-domain mAP50-95 loss tolerance.
- [ ] Additional detector seed count and compute budget.
- [x] Candidate surplus: 25% standard; 50% Aerosol until measured production yield.
- [x] Implement mask-derived annotations and the FB2048 finalizer integrity
  checks; validate them on the composition pilot before production.
- [ ] Capture physical GPU assignment, NVIDIA driver, CUDA/software environment,
  and wall time for every remaining paper run.

## Completed milestone summary

- Repository paths, datasets, labels, manifests, and experiment output safety
  were audited and corrected.
- The SAM3 object bank (2,750 assets) and source-only object-size distributions
  were audited.
- Context-aware cut-paste placement was derived from all 1,166 backgrounds; 527
  support regions were accepted after full review.
- The canonical 2,048-image cut-paste dataset passed automatic QC and stratified
  visual review and was accepted with documented limitations.
- E000 and CP-B0512/1024/1536/2048 training, three-domain evaluation, plots,
  hashes, and paper records are complete.
- The canonical SDXL clean/mixed dataset passed complete structural QC and
  researcher review; all four mixed-degradation quantity runs and three-domain
  evaluations are complete.
- Evaluation artifacts are grouped by baseline, cut-paste, SDXL, and combined
  comparisons under `runs/evaluation/`.
- Superseded dataset/config paths were removed.
