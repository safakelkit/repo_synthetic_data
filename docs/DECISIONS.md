# Methodology Decisions

This file records decisions that Codex must preserve unless the researcher explicitly revises them.

## D002 - Active experiment matrix

- **Status:** Accepted
- **Decision:** Run one real-only baseline and four synthetic-data quantities for each of three generators.
- **Synthetic quantities:** 512, 1,024, 1,536, and 2,048 images.
- **Generators:** existing cut-paste pipeline, Stable Diffusion + ControlNet, and Qwen + ControlNet.
- **Total active configurations:** 13 per seed: one real-only plus 12 synthetic configurations.

## D003 - Generation is class-balanced

- **Status:** Accepted
- **Decision:** Generate exactly the same number of primary-target images for each of the 16 classes.
- **Allocation:** Use budgets divisible by 16: 32, 64, 96, and 128 primary-target images per class, producing totals of 512, 1,024, 1,536, and 2,048.
- **Ordering:** Generate one image per class in each deterministically shuffled block of 16. The smaller quantities are nested prefixes of one canonical 2,048-image dataset.
- **Multi-class images:** The quota refers to the requested primary target class; all visible objects must still be annotated.
- **Background implication:** A background containing an existing target-class object cannot be used as an unlabeled negative; it must be excluded or fully annotated before production.

## D004 - Synthetic images represent the hard target domain

- **Status:** Accepted
- **Decision:** Synthetic images should include target-domain characteristics such as motion/Gaussian blur, resolution loss, lighting/exposure and contrast variation, compression artifacts, partial occlusion, and varied backgrounds.
- **Requirement:** Declare, version, and log the applicable generation or degradation configuration for every experiment.

## D005 - SAM3 object assets are available

- **Status:** Accepted
- **Decision:** The project has class-specific object assets collected with SAM3, including object masks, RGB crops, and RGBA crops.
- **Requirement:** Audit the assets for class identity, file integrity, duplicates, mask quality, and usable provenance before large-scale generation.
- **Researcher validation:** The current object bank was manually cleaned by the researcher before this audit. All assets currently retained in the bank are intentional and remain eligible for generation; automated visual observations do not independently remove assets.

## D006 - Both GenAI pipelines must be evaluated

- **Status:** Accepted
- **Decision:** Stable Diffusion + ControlNet and Qwen + ControlNet are separate experimental baselines. Do not silently select one and omit the other.
- **Placement control:** Both pipelines must use ControlNet for object placement as intended by the research plan. Verify technical compatibility and document the exact model and conditioning implementation before full generation.
- **Pilot rule:** Validate a small pilot for realism, class correctness, placement, annotation quality, duplicates, and leakage before generating full datasets.

## D007 - Official checkpoint uses source validation

- **Status:** Accepted
- **Decision:** Use Ultralytics `best.pt` selected by INSP-DET validation.
- **Reason:** INSP-MOT-DET easy and hard are target test sets, not checkpoint-selection sets during the active baseline phase.

## D008 - Metrics and fair comparison

- **Status:** Accepted
- **Primary success criterion:** Improve mAP50-95 on both INSP-MOT-DET easy and INSP-MOT-DET hard relative to E000, while respecting the clean-domain preservation rule in D011.
- **Decision:** Use mAP50-95 as the primary metric and report mAP50, precision, recall, and class-wise AP.
- **Decision:** Evaluate every official checkpoint on INSP-DET test, INSP-MOT-DET easy test, and INSP-MOT-DET hard test.
- **Fairness:** Paired comparisons must use equivalent initialization, seed policy, training budget, evaluation protocol, and synthetic-image count.

## D011 - Clean-domain preservation

- **Status:** Accepted; threshold unresolved
- **Decision:** Always report INSP-DET performance alongside target-domain gains.
- **Open value:** acceptable INSP-DET mAP50-95 decrease relative to E000 = `TBD`.

## D012 - Direct canonical generation and production gate

- **Status:** Accepted and implemented as an execution safeguard
- **Decision:** Do not create a separate 160-image cut-paste pilot. Once the methodology is frozen, the default command creates the canonical 2,048-image dataset and its nested manifests.
- **Decision:** Generation remains blocked until placement, degradation, background eligibility, and QC are approved. Those methodological gates and the explicit release switch are now approved; the clean committed-worktree check and researcher-only manual launch still prevent accidental execution. The generated canonical set must be validated before detector training.
- **Source:** `configs/generation/copy_paste_v1.yaml` and `src/augmentation/generate_copypaste_dataset.py`.

## D013 - Explicit training and evaluation parameters

- **Status:** Accepted and implemented
- **Decision:** Pin Ultralytics 8.4.46, matching the verified training environment before any frozen-protocol run, and write the critical optimizer, augmentation, reproducibility, and evaluation thresholds explicitly rather than relying on changeable library defaults.
- **Source:** `requirements.txt`, `configs/train_baseline.yaml`, `src/training/train.py`, and `src/evaluate_yolo.py`.
- **Paper record:** Exact values and code mappings are maintained in `METHODOLOGY_TRACEABILITY.md`.

## D014 - Freeze the effective optimizer

- **Status:** Accepted and implemented
- **Decision:** Replace `optimizer=auto` with the verified effective choice for this matrix: AdamW, initial learning rate 0.0005, beta1 0.9, and warmup bias learning rate 0.0. These explicit values were revalidated under Ultralytics 8.4.46.
- **Reason:** `auto` ignores the YAML `lr0` and `momentum` values and derives them internally. Making the effective values explicit preserves the current behavior while preventing a library or experiment-size change from silently changing optimization.

## D015 - Detector architecture is YOLO11s

- **Status:** Accepted
- **Decision:** Use pretrained YOLO11s for the complete planned experiment matrix. Do not add a YOLO11 model-size ablation.
- **Reason:** Holding detector capacity fixed isolates the effects of generator type and synthetic-data quantity.

## D016 - Preserve clean synthetic images across nested cut-paste budgets

- **Status:** Accepted and implemented; exact operations/ranges frozen by D018
- **Decision:** Assign each class and every nested 32-image allocation block to 25% clean composite, 37.5% light degradation, 25% medium degradation, and 12.5% heavy degradation.
- **Exact per-class allocation per 32 images:** 8 clean, 12 light, 8 medium, and 4 heavy.
- **Reason:** The allocation is exact and nested for CP-B0512 through CP-B2048, preserves a substantial clean synthetic component, and limits the heavy-degradation share.
- **Restriction:** Do not tune the frozen operations or ranges using easy/hard test performance.

## D017 - Context-aware cut-paste placement uses verified semantic support surfaces

- **Status:** Accepted and implemented; full-pool review complete
- **Date:** 2026-08-11
- **Decision:** Replace the provisional fixed normalized placement bands with automatically proposed semantic support-surface masks followed by human verification. The fixed-band implementation is not an approved production method.
- **Precomputation:** Infer support masks once for the background pool, store the masks and a versioned manifest, and reuse the accepted regions during deterministic generation. Record the segmentation model, exact revision, software environment, input/background checksum, mask checksum, accepted support classes, and reviewer status.
- **Pilot gate:** The deterministic 30-background pilot is complete and approves full-pool proposal preprocessing with the frozen v2 configuration.
- **Placement geometry:** For objects intended to lie on a surface, require the transformed object footprint to fit inside an accepted support region. For upright objects, align the bottom alpha-contact region with a valid support anchor. Table-like objects require a top/support boundary rather than arbitrary pixels from the full table mask.
- **Human role:** Human review validates or rejects automatically proposed support regions; it does not manually choose every generated object coordinate. Generation samples deterministic anchors only from accepted regions.
- **Validity boundary:** Semantic masks constrain plausible 2D location but do not recover full 3D geometry, lighting, shadows, or physical interaction. These limitations must remain part of QC and paper reporting.
- **Frozen proposal model:** `facebook/sam3`, SAM License, commit `3c879f39826c281e95690f02c7821c4de09afae7`; score 0.30, mask 0.50, minimum mask-area ratio 0.001, within-prompt mask-IoU suppression 0.85.
- **Frozen geometry:** Geometry-v2 keeps only the largest connected component for each derived region. Production supports `bed_top` and `dining_table_top`; `floor` is disabled because a 2D floor mask cannot prevent pasted objects from appearing over foreground furniture or at implausible depth. Lying objects must fit inside the region, upright objects use bottom-alpha contact, and laptop uses asset-preserved bottom contact. Rotation is disabled. Exact class mapping is in `configs/placement/class_orientation_support_v2.yaml`.
- **Restriction:** Do not tune model, prompts, geometry, or orientation policy using INSP-MOT-DET easy or hard results.
- **Methodological context:** Random copy-paste is supported by *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation* (CVPR 2021), while context-aware placement is supported by *Modeling Visual Context is Key to Augmenting Object Detection Datasets* (ECCV 2018). The semantic support-mask workflow is this project's reproducible implementation choice, not a mandatory standardized stage from either paper.
- **References:** https://openaccess.thecvf.com/content/CVPR2021/html/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_CVPR_2021_paper.html ; https://arxiv.org/abs/1807.07428
- **Model sources/license:** Official model card: https://huggingface.co/facebook/sam3 ; license: https://huggingface.co/facebook/sam3/blob/main/LICENSE
- **Pilot evidence:** V2 retained 259 of 275 area-filtered proposals after removing 16 duplicates. Geometry-v1 produced 24 floor, 17 bed-top, and 9 dining-table-top candidates. Review accepted 24 floor, 12 bed-top, and 9 table-top regions (45 total across 28 backgrounds) and rejected invalid or unsafe regions.
- **Implementation:** `propose_support_masks_sam3.py` -> `derive_support_geometry.py` -> `finalize_support_geometry_review.py` -> reviewed manifest consumed by `generate_copypaste_dataset.py`.
- **Full-pool evidence, 2026-08-29:** SAM3 processed 1,166 backgrounds and retained 8,969 masks. Geometry-v2 derived 904 floor, 622 bed-top, and 331 table-top regions after largest-component filtering. Conservative triage plus complete review of all 608 automatic bed/table candidates retained 306 bed-top and 221 table-top regions across 527 backgrounds. The reviewed manifest SHA-256 is `758ed5959fcd40fd838e98be6c1b8beeb0a173bd56b7e47aee0fa1d7bfd0c702`.
- **Review evidence:** Within the automatic candidate group, 75/381 bed regions (19.7%) and 6/227 table regions (2.6%) failed visual review, 81/608 combined (13.3%). All automatic risk-group rows and every floor row were rejected conservatively.

## D018 - Cut-paste degradation-v1 uses a fixed clean-to-heavy mixture

- **Status:** Accepted and implemented
- **Date:** 2026-09-01
- **Allocation:** Within every class-specific block of 32 synthetic images: 8 clean, 12 light, 8 medium, and 4 heavy. This remains exact at every 512-image experiment boundary.
- **Operations:** Blur (Gaussian or motion), downscale-upscale resolution loss, brightness/contrast, JPEG compression, and Gaussian sensor noise are applied after compositing so object and background share the same camera-like corruption.
- **Ranges:** The complete probabilities and numeric ranges are frozen in `configs/generation/copy_paste_v1.yaml`; every sampled operation and value is written to per-image metadata.
- **Determinism:** Degradation seed is generator seed + 2 (`44`). Non-clean severity always applies at least one operation.
- **Rationale:** Preserve 25% clean synthetic data while exposing the detector to varied common corruptions. The full CP-B2048 training set still contains 2,215 real images plus 512 clean synthetic images, so degraded samples are approximately 36% of all training images.
- **Restriction:** Do not alter the distribution or ranges based on INSP-MOT-DET easy/hard test results.
- **Context:** The chosen corruption families follow common-corruption robustness literature, including ImageNet-C and AugMix; their use here is a fixed project-specific distribution, not a reproduction of either benchmark.
- **References:** https://openreview.net/forum?id=Bygh9j09KX ; https://openreview.net/forum?id=S1gmrxHFvB

## D019 - Canonical cut-paste release requires automatic and stratified manual QC

- **Status:** Accepted, implemented, and executed
- **Date:** 2026-09-01
- **Automatic scope:** Validate all 2,048 images, labels, metadata links, dimensions, SHA-256 values, exact duplicates, normalized boxes, realized-vs-labelled area (maximum 5% relative difference), nested manifests, and exact class×severity counts at every experiment prefix.
- **Manual scope:** Deterministically sample four images from every class×severity cell, totaling 256 images. Review class identity, scale, support placement, alpha/blending, box alignment, degradation plausibility, and unlabeled target objects.
- **Release rule:** Automatic QC must pass; the complete stratified sample must be reviewed; and the researcher must record an explicit dataset-level accept/reject disposition before detector training.
- **Implementation:** Automatic thresholds and sampling originated in executed `copy_paste_qc_v1.yaml`; the pre-results researcher acceptance rule is versioned in active `configs/quality/copy_paste_qc_v1_1.yaml`. Both use `src/validation/validate_copypaste_dataset.py`.

## D020 - Production backgrounds are restricted to the reviewed support pool

- **Status:** Accepted and implemented
- **Date:** 2026-09-01
- **Eligible pool:** 527 backgrounds, each with exactly one accepted geometry-v2 support region (306 bed-top, 221 dining-table-top).
- **Evidence:** The researcher's prior background inspection plus complete contact-sheet review of all 608 automatic bed/table candidates. The visibly confirmed laptop-containing background was rejected during that review.
- **Manifest:** `data/processed/background_support_masks/sam3_v2/full_geometry_v2/eligible_backgrounds.csv`, SHA-256 `c15243e14a888d284c84e0bce66d46998f14437ac8a3eb573c712bb3e8161f09`.
- **Interpretation:** No visible target-class instance was confirmed in the accepted pool. This is a human-review result, not an exhaustive object-detector guarantee; very small or occluded instances may escape visual review.
- **Enforcement:** The generator can only select backgrounds appearing through accepted support rows in the reviewed geometry manifest.

## D021 - cp_v1 is accepted as a simple baseline with visual limitations

- **Status:** Accepted
- **Date:** 2026-09-01
- **Evidence:** The candidate generated from commit `6c14f12` contains 2,048 unique images and passed QC-v1 automatic checks. The complete deterministic 256-image class-by-severity visual sample was inspected.
- **Decision:** Accept `cp_v1_seed42` for the fixed CP-B0512--CP-B2048 matrix. This decision was made before observing detector results.
- **Limitations:** Lying assets can retain unsuitable 2D orientation, object scale is not conditioned on support depth, upright/laptop contact can be implausible, and no perspective/contact-shadow treatment integrates objects with the surface.
- **Rationale:** These limitations are intrinsic to the deliberately simple cut-paste baseline; solving them would substantially expand the method without guaranteed detector benefit. Automatic label/integrity checks passed, objects remain recognizable, and four nested quantities can measure whether artifacts help or harm detection.
- **Future work:** Any realism-enhanced generator must use a new version and repeat QC; do not overwrite `cp_v1_seed42`.
- **Restriction:** Do not use easy/hard test performance to tune these corrections.

## D022 - The cut-paste quantity matrix runs sequentially and fail-fast

- **Status:** Accepted and implemented
- **Date:** 2026-09-02
- **Order:** CP-B0512, CP-B1024, CP-B1536, CP-B2048.
- **Execution:** Train each run to completion, evaluate its source-validation `best.pt` on the three frozen test domains, render plots, then start the next quantity.
- **Safety:** Preflight validates all selected runs before the first starts. Existing train/evaluation outputs cause an error. Any training, evaluation, or plotting failure stops the matrix and records state in `runs/evaluation/cut_paste/matrix_status.json`.
- **Validity:** The pipeline does not inspect metrics or change later configurations; sequential evaluation is reporting only and does not adapt generation.
- **Implementation:** `src/training/train_copypaste_baselines.py --experiment all --evaluate`.

## D023 - Dataset manifests must be validated with Ultralytics path semantics

- **Status:** Accepted and implemented
- **Date:** 2026-09-02
- **Incident:** The first CP-B0512 launch used nested manifest entries of the form `./../images/...`. Although these paths resolve with standard filesystem semantics, Ultralytics 8.4.46 replaces every `./` substring and produced invalid duplicated paths. All 512 synthetic images were ignored and the interrupted run loaded only the 2,215 real images; that attempt is invalid and must not be reported.
- **Decision:** Store the four manifests at the canonical dataset root and use `./images/...` entries. Do not duplicate image files.
- **Safety:** Dataset YAMLs declare the exact expected training-image count. Preflight resolves lists with the pinned Ultralytics semantics and requires the exact number of existing, unique image/label pairs before creating a run.
- **Expected counts:** 2,727; 3,239; 3,751; and 4,263 total training images for CP-B0512 through CP-B2048.
- **Implementation:** `create_subset_manifests()` and `validate_training_dataset()`.

## D024 - GenAI baselines generate complete MAIJA-aligned scenes

- **Status:** Historical method-family decision retained; SDXL execution superseded by D030; Qwen pending
- **Date:** 2026-09-02
- **Decision:** Stable Diffusion and Qwen baselines generate both the background and target object as new image content. They do not reuse a real Places365 background or paste an object-bank RGBA crop into the generated image.
- **Fixed taxonomy:** The existing 16 classes and IDs in `configs/data_insp.yaml` are immutable. GenAI generation may vary object appearance, subtype, viewpoint, and background, but must not add, remove, merge, rename, or reorder experimental classes.
- **Scene policy:** Backgrounds are not restricted to bedroom, hotel room, and dining room. They follow the frozen correctional-facility policy grounded in MAIJA's detention-room-search scenario and specified in D025.
- **Context balance:** A class may use physically plausible contexts, but no class may be tied to one unique background family. Multiple scene families must overlap across classes to reduce class prediction from background shortcuts. Freeze the class-to-scene allocation before target-test evaluation.
- **Spatial control:** ControlNet may receive a layout, contour, silhouette, depth, or other non-photographic spatial condition. It must not receive real background pixels or an RGBA object composite in the active full-scene method.
- **Allocation:** Preserve 2,048 images/backend, exactly 128 primary targets/class, with balanced nested prefixes of 512/1,024/1,536/2,048.
- **Annotation:** A requested class or control region is not automatically a valid label. Recover the visible generated target with SAM3 and reject absent, wrong-class, duplicate, malformed, implausibly scaled, or unlocalizable outputs. Any additional visible project-class instance must be annotated or the image rejected.
- **Pilot:** Before production, generate and inspect the same-size deterministic pilot for both backends, covering every class and the planned scene families. Record immutable model revisions, prompts, controls, seeds, runtime/VRAM, QC, and provenance.
- **Restriction:** Do not choose scene families, prompts, models, controls, or acceptance thresholds using INSP-MOT-DET easy/hard results.

## Open decisions

- Resolve the four remaining unreliable SDXL classes and freeze candidate-surplus/quality-gate rules.
- Freeze SAM3 annotation thresholds and quality-control acceptance criteria.
- Seed count and compute budget.
- Clean-domain tolerance.

## D025 - Frozen GenAI scene taxonomy and balanced context matrix

- **Status:** Accepted and frozen before GenAI generation
- **Date:** 2026-09-02
- **Source of truth:** `configs/generation/genai_scene_policy_v1.yaml`
- **Evidence:** The official MAIJA description places the mobile assistant in a correctional-facility context. The INSP dataset description narrows the object-recognition scenario to detention-room searches and reports varied indoor scenes, clutter, partial occlusion, and non-uniform lighting.
- **Scene families:** Cell sleeping area, cell desk area, cell storage area, cell wash area, communal day room, property-inspection station, correctional workshop, and maintenance/service area.
- **Domain weighting:** Five families represent detention living spaces, one is a controlled property-inspection reference, and two are supervised operational spaces. Assignment frequency gives each 512-image block 272/128/112 images from these three groups respectively.
- **Semantic matrix:** Every class is assigned exactly four compatible scene families. The property-inspection station is shared by all 16 classes; other families overlap across 4--8 classes. Each 32-image class block allocates eight images to each assigned family. Exact class balance is mandatory, but equal scene totals are deliberately not forced when that would introduce implausible class-scene pairs.
- **Class boundary:** Scene assignment never changes the existing class label. Subtype and appearance variation may be defined later only within the fixed semantic meaning of that class.
- **Validity boundary:** This matrix was designed before easy/hard test evaluation and accepted by the researcher before generation. It must not be revised using target-test results.
- **Sources:** https://cvl.tuwien.ac.at/project/maija/ and https://repositum.tuwien.at/bitstream/20.500.12708/224661/1/Bernhart%20Costin%20-%202025%20-%20Real-Time%20Multi-Object%20Tracking%20under%20Resource...pdf

## D026 - Parallel runs use one independent experiment per GPU

- **Status:** Accepted
- **Date:** 2026-09-02
- **Hardware:** Three host-visible NVIDIA GeForce RTX 3090 GPUs are currently available; availability must be rechecked immediately before launch.
- **Decision:** Do not distribute one detector run across three GPUs. Launch up to three independent experiment processes concurrently, each restricted to one physical GPU with `CUDA_VISIBLE_DEVICES` and using logical `device: 0`.
- **Protocol preservation:** Every run retains global batch 16, detector seed 0, pretrained YOLO11s initialization, 60 epochs, and all other frozen settings. DDP is excluded from the active matrix because three-way distribution would require changing the batch protocol and execution mode used by E000 and cut-paste.
- **Isolation:** Every process must have a unique experiment ID, run directory, evaluation directory, progress record, and log. A failure in one process must not overwrite or invalidate another.
- **Resource caution:** Three runs may contend for CPU workers, RAM, and storage bandwidth. Measure utilization at launch; if worker count must change, freeze one common value for all GenAI detector experiments and document the deviation before results are observed.
- **Evidence:** Record physical GPU ID, logical GPU ID, GPU model, driver/CUDA environment, start/end UTC, wall time, and concurrent workloads for every run.
- **Generation:** Full-scene generation may also use one independent deterministic worker per GPU, provided sample-level seeds and output ownership make results invariant to worker scheduling.

## D027 - Frozen full-scene feasibility model pairs

- **Status:** Both model pairs accepted for continued pilot development; canonical production remains blocked
- **Date:** 2026-09-02
- **Source of truth:** `configs/generation/genai_models_v1.yaml`
- **Stable Diffusion:** `stabilityai/stable-diffusion-xl-base-1.0` at commit `462165984030d82259a11f4367a4eed129e94a7b` with `diffusers/controlnet-canny-sdxl-1.0` at `eb115a19a10d14909256db740ed109532ab1483c`; OpenRAIL++; FP16; no refiner.
- **Qwen:** `Qwen/Qwen-Image` at commit `75e0b4be04f60ec59a75f475837eced720f823b6` with `InstantX/Qwen-Image-ControlNet-Union` at `b13036f066d6dee7c20513e263d3d673055e9de8`; Apache-2.0; Canny control; BF16 compute.
- **Why original Qwen-Image:** The selected InstantX ControlNet explicitly documents compatibility with the original Qwen-Image base. Qwen-Image-2512 is therefore not substituted without separate compatibility evidence.
- **RTX 3090 evidence:** Qwen transformer and text encoder used bitsandbytes NF4 4-bit quantization while ControlNet remained BF16 with model CPU offload. V2 completed with 16.634/16.859 GiB peak allocated/reserved memory, 2,127.631 s model load, 142.715 s inference, and 2,270.781 s wall time.
- **Fair feasibility input:** Both backends receive the same programmatically drawn 1024x1024 Canny condition, class (`Scissors`, ID 2), scene (`property_inspection_station`), seed 42, 30 inference steps, and ControlNet scale 0.8. Model-specific guidance remains SDXL 5.0 and Qwen true-CFG 4.0.
- **Boundary:** A generated feasibility image is not training data and has no automatic YOLO annotation. Canonical generation stays blocked until both outputs are visually reviewed and the all-class annotation/QC pilot is approved.
- **Primary sources:** https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 ; https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0 ; https://huggingface.co/Qwen/Qwen-Image ; https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union ; https://huggingface.co/docs/diffusers/quantization/bitsandbytes .

## D028 - GenAI diversity and degradation are controlled independently

- **Status:** Accepted and implemented for SDXL candidates; finalization pending
- **Date:** 2026-09-02
- **Source of truth:** `configs/generation/genai_generation_policy_v1.yaml` and `configs/generation/genai_degradation_v1.yaml`
- **Diversity:** A single control image or layout must never be reused across the canonical dataset. Every class-scene block uses deterministic but distinct scene geometry, camera framing, target position/scale/orientation, lighting, clutter/material, prompt wording, and sample seed combinations. Each eight-image class-scene increment requires eight unique layouts and at least four class-specific shape/pose variants.
- **Fair comparison:** SDXL and Qwen receive the same class, scene, variation schedule, target geometry, and sample seed for corresponding canonical indices; their output pixels remain independently generated.
- **Clean-first rule:** Generate and validate the clean complete scene first. The one-image feasibility tests remain clean so degradation cannot hide a failed object or scene generator.
- **Canonical degradation:** After localization/annotation, apply the exact executed cut-paste degradation-v1 mixture and numerical ranges to the complete generated image: 25% clean, 37.5% light, 25% medium, and 12.5% heavy in every 32-image per-class block.
- **Operations:** Gaussian or motion blur, downscale-upscale resolution loss, brightness/contrast, JPEG compression, and Gaussian sensor noise; every non-clean image receives at least one operation.
- **Post-degradation QC:** Recheck target visibility and unchanged label geometry after degradation. Do not tune diversity or degradation using easy/hard results.

## D029 - Restart SDXL generation from retained successful profiles

- **Status:** Superseded after its reusable findings led to D030
- **Date:** 2026-09-06
- **Source of truth:** `configs/generation/sdxl_generation_v1.yaml` and
  `src/generation/generate_sdxl_dataset.py`
- **Decision:** Reset the experimental generation versions and remove failed
  pilot histories while preserving reusable model, scene, diversity,
  degradation, and class-profile decisions.
- **Image construction:** Generate every output as one complete image in one
  diffusion pass. Do not composite, paste, or inpaint generated foregrounds.
- **Retained profiles:** Fifteen classes use the silhouette-Canny settings that
  yielded usable canonical-test examples. Matches, Shaver, Mobile phone,
  Pliers, 9V Battery, and open Laptop retain their validated specialized shapes.
- **Aerosol branch:** Generate a complete scene from concise retail
  spray-paint/body-spray prompts without target Canny. This branch must pass the
  same predeclared class and scene review as every other class.
- **Gate:** The 64-image acceptance run requires at least 3/4 accepted images
  per class and at least 56/64 overall. Production remains locked.
- **Preservation:** Their accepted class profiles and review decision remain as
  design evidence. The earlier ignored PNG outputs had already been removed;
  the restarted acceptance test creates the new retained visual evidence.

## D030 - Release and evaluate the canonical paired SDXL degradation matrix

- **Status:** Accepted, implemented, and executed
- **Date:** 2026-09-09
- **Decision:** Release the reviewed 2,048-image canonical SDXL dataset and its paired mixed-degradation derivative for detector training. Preserve nested 512/1,024/1,536/2,048 class-balanced subsets and train the mixed variants sequentially under the frozen YOLO11s protocol.
- **Generation:** Use the validated structured-background, support-aware pose, target-only Canny, source-initialization pipeline. Aerosol uses the accepted upright cylindrical spray-can geometry and explicit cap/nozzle prompt treatment.
- **Annotation:** Use the realized pose alpha box for YOLO geometry. Full-frame degradation never changes the label coordinates.
- **Degradation:** Per class and 32-image block, retain 8 clean, 12 light, 8 medium, and 4 heavy images. Apply corruption to the complete rendered image.
- **QC:** All 4,096 clean/mixed files decode as 1024x1024 RGB; paired annotations match; every non-clean image changed; every clean member remained unchanged; class, severity, and nested-subset counts are exact. Researcher visual review and independent stratified review passed.
- **Result:** More SDXL data did not monotonically improve detector generalization. SDXL-M0512 was strongest overall among SDXL runs; M1536/M2048 reduced clean and hard performance. The Aerosol intervention improved over E000 in every domain at all four quantities, while several other classes retained hard-domain failure.
- **Validity boundary:** Preserve and report the complete executed matrix. Do not revise this generator version using easy/hard test results. Additional causal or variance claims require predeclared follow-up experiments and detector seeds.
- **Artifacts:** `runs/evaluation/sdxl/mixed_degradation/` and `runs/evaluation/comparisons/`.

## D031 - Separate fully generated foreground/background follow-up

- **Status:** Accepted design; candidate pilot generated, manual review and production pending
- **Date:** 2026-09-13
- **Decision:** Preserve the executed SDXL matrix unchanged. The next SDXL
  follow-up generates background and isolated foreground pools independently,
  composes accepted pairs from retained masks, and uses localized diffusion
  harmonization. Exactly 2,048 final images provide 128 targets per class.
- **Purity boundary:** Final foreground and background pixels must be generated;
  real INSP-DET objects and Places365 backgrounds may support analysis or prompt
  design but may not be pasted into SDXL-FB2048 outputs.
- **Uniqueness:** Require one accepted background and one accepted foreground
  instance per final image. Verify perceptual/layout and object-appearance
  near-duplicates in addition to exact file hashes.
- **Candidate policy:** Generate at least 25% surplus for backgrounds and normal
  classes, and 50% foreground surplus for Aerosol. Freeze rejection criteria
  before production.
- **Annotation:** Segment each isolated foreground before composition, retain
  its mask through harmonization, and derive the final box from the visible
  final mask. Reject wrong, duplicate, malformed, truncated, or unlocalizable
  targets.
- **Validity:** No clean/easy/hard test result may choose prompts, generators,
  similarity thresholds, rejection thresholds, quantities, or release status.
- **Implementation gate:** `run_sdxl_fb2048_pipeline.py` exposes separate
  background, foreground, segmentation, and composition stages. Immutable
  manifests are authoritative; review CSV files may select candidates but may
  not alter their paths or metadata. Production remains mechanically locked.
- **Pilot correction:** Background prompts vary support, layout, wear,
  occupancy cues, camera, and lighting explicitly rather than relying on seeds.
  Geometry-sensitive foreground failures may use programmatic synthetic Canny
  controls; these contain no real pixels and do not weaken the purity boundary.

## D032 - SDXL-FB2048 v2 hardening after pilot audit

- **Status:** Implemented; v2 candidate pools generated and subsequently removed
  on researcher request before manual acceptance
- **Date:** 2026-09-14
- **Reason:** The first generated pools exposed people, irrelevant content,
  render-like objects, incomplete scene coverage, fixed-coordinate placement,
  seed-heavy foreground diversity, and unsafe partial-output reuse.
- **Version boundary:** Preserve `data/synthetic/sdxl_fb2048_v1/` as historical
  rejected pilot evidence. All revised outputs use the independent
  `data/synthetic/sdxl_fb2048_v2/` root and embedded generation fingerprints.
- **Review boundary:** Automatic person detections cannot be overridden.
  Manual yes/no checks for identity, object count, human absence, realism,
  support validity, mask quality, placement, and annotation are mandatory.
- **Placement:** Every accepted background supplies a reviewed normalized safe
  support rectangle. Composition uses that region plus class-specific scale;
  fixed scene-wide placement centers are prohibited.
- **Diversity:** Production uses 160 unique prompts per normal foreground class
  and 192 for Aerosol. The 64-background pilot covers all four assigned scenes
  for every class.
- **Release:** Exact/near-duplicate checks, manifest hashes, balanced nested
  prefixes, final label validation, and complete final review are mechanical
  release gates. Production remains locked until the revised pilot passes.

## D033 - Route foreground classes by observed generation failure

- **Status:** Implemented; focused foreground retry candidates generated, manual review pending
- **Date:** 2026-09-15
- **Evidence:** The v2 pilot produced complete, unique files and broader prompt
  coverage, but exact single-unit compliance remained weak. Failures clustered
  in articulated tools, packaged contents, and product classes commonly shown
  as sets. One screwdriver also contained a hand.
- **Prompt correction:** Positive prompts contain only desired identity and
  connected geometry. Every class has its own negative prompt for its observed
  duplicate, neighboring-class, detached-part, and human-context failures.
  Container classes describe one packaged unit so contained matches or
  cigarettes do not contradict the global single-unit instruction.
- **Routing:** Lighter, Knife, and Shaver remain primary text-to-image classes.
  Matches, Hammer, Screwdriver, Wrench, Aerosol, Alcohol, Mobile phone, and
  Laptop use text-to-image with strict review. Scissors, Pliers, Cigarettes,
  Saw, and Battery require a separate synthetic-Canny controlled pilot.
- **Automatic screening boundary:** The frozen person detector remains a hard
  automatic rejection. Generic component counting is not an acceptance oracle:
  legitimate handles, blades, contained items, gaps, and shadows can appear as
  separate regions. `single_object` therefore remains a manual hard gate.
- **Release boundary:** Controlled routing is still experimental until its
  class-wise pilot is reviewed. Neither prompt improvements nor automatic
  screens are assumed successful before generated evidence exists.

## D034 - Fall back from over-constrained controls for three foreground classes

- **Status:** Focused fallback candidates generated; manual review pending
- **Date:** 2026-09-15
- **Evidence:** The controlled v2 retry suppressed duplicate instances for all
  five routed classes. Scissors retained usable identity and Cigarettes became
  a single packaged unit. Pliers became scissor/tong-like, Saw became an
  abstract frame, and Battery became a generic rectangular block. Their Canny
  proxies were therefore controlling silhouette more strongly than SDXL could
  recover class identity and material detail.
- **Decision:** Keep Scissors and Cigarettes on the experimental controlled
  route. Move Pliers, Saw, and Battery to strict-review text-to-image and test
  their already frozen class-specific positive and negative prompts with four
  new candidates per class. Do not modify successful backgrounds or rerun the
  complete foreground pool.
- **Execution:** The named `failed_control_text_fallback` plan appends exactly
  twelve candidates to the existing manifest with provenance and person
  screening. Production routing remains provisional until those outputs are
  reviewed.


## D035 - Finalize the repaired pilot without unlocking production

- **Status:** Implemented and assistant-reviewed pilot finalized, 2026-11-24;
  researcher production disposition and scalable policy freeze remain pending.
- **Evidence:** `final_placement_v4/release_manifest.json` records 16 accepted
  pilot finals. Twelve image/label/mask/control sets are byte-identical to v3;
  Scissors, Shaver, Hammer and Saw use the deterministic repair in `f07c22f`.
- **Current-state amendment to D031–D034:** Source identity/mask review and
  all-class pilot composition have now run. The current pools have 64
  backgrounds, 164 foregrounds and 16 accepted masks. Earlier pending states
  above describe their dated historical stages.
- **Later source-pool update (2026-11-24):** Background expansion reached 192
  candidates; final assistant source screening accepted 80 and rejected 112,
  with no pending decisions. This does not expand the accepted final pilot.
  The 128-image class-scene allocation has 75 eligible slots and 53 shortages;
  the thin legacy Saw support is excluded until re-review. Evidence is in
  `reviews/background_review_20261124.json`.
- **Geometry/appearance:** Do not regenerate topology around approved blades
  or frame holes. The four repair rows use existing LAB color adjustment and
  contact shadow; Shaver/Hammer use square crops of their generated plates.
  This is a pilot ablation, not a validated production-wide geometry policy.
- **Boundary:** Pilot review is attributed to the assistant. Production remains
  mechanically locked and training forbidden. No target-test feedback chose
  these repairs, and no FB2048 detector effectiveness claim is supported.
- **Storage:** Retain current source pools, masks, v3 parent and v4 artifacts,
  code/configuration history, detector checkpoints and evaluation plots.
  Retired standalone shape-guided PNGs were deleted on 2026-11-24 as requested;
  their manifest metadata and path/hash deletion inventory are preserved.

## D036 - Retain reviewed active sources and prune rejected/obsolete bytes

- **Status:** User-authorized and completed, 2026-11-25.
- **Source retention:** Keep 90 background images and 75 source-quality accepted
  foreground images. Preserve exact 16 pilot foreground selections, masks and
  v4 release. Eight earlier background support rejections were corrected.
- **Deletion:** Remove 122 rejected background images, 89 rejected object images,
  obsolete unaccepted/duplicate previews and periodic checkpoints from completed
  training. Keep best/last checkpoints, cut-paste assets/data, real source data,
  evaluation evidence, v3 provenance and saw replay.
- **Provenance:** Keep original manifests/reviews in `.history/cleanup_20261125/`,
  plus generation/review tombstones in `pruned_records`. Reserve deleted attempts
  in the candidate extender. Failed completion plans are retired after pruning;
  new generation schedules must use current active inventories.
- **Boundary:** Source-quality acceptance does not select a source for a batch,
  approve a mask or approve final placement. Existing pilot selections remain
  frozen. Production stays locked and no detector-result claim changes.
- **Evidence:** `reviews/artifact_cleanup_20261125.json` and
  `reviews/active_source_inventory_20261125.json`; 410 deletions / 10.34 GB,
  4,992 protected files unchanged, 41 tests passed.

## D037 - Accumulate qualified sources across generator revisions

- **Status:** User-directed reporting and selection policy recorded, 2026-11-25.
- **Retention:** The existing 90 backgrounds are eligible source material for
  future datasets, not solely disposable tests. Later successful generator
  revisions do not automatically replace or disqualify earlier qualified sources.
- **Common acceptance:** All versions must meet the same final-composite scene,
  target-free/no-human, realism, visibility, scale, contact/perspective, annotation
  and uniqueness/diversity checks. Initial source screening does not guarantee
  final use. Preserve the 75 reviewed foregrounds and existing 16 masks/pilot.
- **Traceability:** Record source/parent/pair IDs, prompts, seeds, model/code/config
  revisions and review history; final release must report selection and exclusions
  by generator revision. Freeze selection before detector training/evaluation.
- **Development separation:** Report attempted conditions and their acceptance
  denominators. At most one member of a matched off/on pair, or derivative of a
  shared parent, may count as an independent background in a final release.
  No target-test result may tune generation, stopping or source acceptance.
- **Next diagnostic:** `fb2048_background_layout_pilot_v1.yaml` defines 8 matched
  scene pairs, Canny table-layout conditioning off/on, same model/prompts/seeds.
  Four procedural worktable layouts test joint scene/support preservation; no
  real source pixels or previously accepted source pixels are composited.
- **Boundary:** Six of eight controlled joint passes, at least two more than the
  baseline, and passes for sleeping/wash/workshop are required before a larger
  scene-specific pilot. These are local diagnostic thresholds, not literature
  guarantees. No GPU outputs or detector results exist for this diagnostic yet.
- **Manuscript note:** `paper/source_pool_policy.tex` and
  `paper/SOURCE_POOL_POLICY.md`; inserted into the draft's ongoing-work section.

## D038 - Close the failed Canny expansion condition and retain qualified sources

- **Status:** Assistant review and source registration completed, 2026-11-25.
- **Observed diagnostic:** 16 candidates; joint passes 4/8 uncontrolled and 1/8
  Canny. The controlled pass-count, gain and mandatory-scene requirements failed.
  Do not scale this configuration. One seed per scene is insufficient for a
  statistical ranking or production-reliability claim.
- **Selection:** Five source-quality passes produce four independent selected
  sources, one per matched pair. Storage uses the larger verified controlled
  support; workshop/desk/common-room use uncontrolled sources. Retain both-arm
  evidence and all acceptance denominators. No target-test metric chose sources.
- **Active bank:** 94 backgrounds / 75 foregrounds / 16 accepted masks; 86/128
  background quota slots eligible, 42 missing. All previous sources and the
  accepted 16-image v4 pilot are unchanged; no final release is expanded.
- **Maintenance:** Registered-pool auditing rejects duplicate IDs, same-parent
  variants, both pair members and perceptual duplicates. Closed-experiment audit
  checks frozen trial artifacts and labels its source counts as launch-time.
  Future plans read registered pools; completed output cannot resume generation.
- **Next check:** Actual object scale, contact and perspective on the four
  selected sources before any larger reference-path generation batch.
- **Evidence:** `reviews/background_layout_review_20261125.json`, active source
  inventory and `paper/BACKGROUND_LAYOUT_DIAGNOSTIC_20261125.md`; 48 tests passed.

## D039 - Calibrate review strictness to usable composites, not ideal backgrounds

- **Status:** User-directed prospective review revision, 2026-11-25; policy
  `configs/generation/fb2048_review_policy_v2.yaml`.
- **Rationale:** Accepted cut-paste data already contain approximate perspective,
  weak/missing contact shadows and some scale/contact artifacts. Do not demand
  perfect furniture, exact prompt fixtures or studio-quality scenes from GenAI.
  This calibrates future review; it does not imply identical historical QC.
- **Source decision:** A source need only support a suitable compatible object,
  not every class. Small desks, shelves, dry counters and bed-tops can qualify.
  A global rectangle limit or missing ideal table means a conditional pairing
  trial, not automatic image-quality rejection. Object-specific geometry and
  readable size are judged on the actual composite.
- **Minor artifacts:** Record mild rendering, shadow, color, scale or perspective
  imperfections without automatically rejecting the source/final image.
- **Retained boundaries:** Confirmed humans, wrong target identity, severe shape
  or placement failures, invalid labels and unresolved unannotated extra targets
  remain failures. Uncertain small objects require inspection; annotatable extra
  targets require complete annotation before any final acceptance.
- **Traceability:** Keep historical thresholds and the original 4/8 vs 1/8 result.
  Reassessment under v2 is separate, not a retrospective predeclared result.
  No detector test performance is used to calibrate these decisions.
- **Current cases:** Sleeping-cell bed-top plus discussion examples D/E are now
  conditional pairing/inspection cases in
  `reviews/review_policy_reassessment_20261125.json`; they are not yet accepted
  training sources. Active counts remain 94 backgrounds / 75 foregrounds.


## D040 - Replay accepted recipes before prompt-only source expansion

- **Status:** User accepted, 2026-11-25.
- **Decision:** Preserve successful source recipes and existing bank. Reproduce
  eight accepted backgrounds first with their exact recorded text/seed/settings.
  Investigate reproduction differences before treating changes as prompt effects.
- **Prompt diagnostic:** Keep model/revision, steps, resolution, guidance, seed,
  negatives and runtime fixed. Compare original text with a surface-sentence edit,
  then add a short support/view edit in the second text encoder. Use separate
  versioned output and record all arms, including failures. No new control method
  in this experiment. Same-seed arms are correlated, not additional source count.
- **Review boundary:** All reproductions need hash-bound reproduction approval
  before variants run. Historical environment is incompletely recorded; pixel
  equality is measured, not promised. Further stability testing uses new seeds
  only after visual review, in another frozen plan. No target-test tuning or
  automatic source registration; D039 governs object-specific visual review.

## D041 - Prepare a finite source-reuse FB2048 production method

- **Status:** Prepared 2026-12-02 under the user's request to finish the pipeline;
  generation and training have not been started. Training explicitly requires
  separate user approval; no training stage is implemented.
- **Revision:** For `fb2048_source_reuse_release_v1` only, replace D031's distinct
  source-per-final-image design with an explicitly reused generated-source pool.
  The historical unique-source config remains locked and its results unchanged.
- **Sources:** Import 120 background quality candidates (17 need support geometry)
  and 74 accepted cutouts; target >=128 accepted backgrounds, >=8 per scene,
  >=8 cutouts per class and >=2 non-bed sleeping-area supports. Freeze the finite
  batch of 32 background / 118 foreground candidates and one old empty-mask
  repair. Acceptance yields may require a separate targeted supplement.
- **Method:** Reuse successful prompt/settings and exact synthetic controls with
  new seeds. No real source pixels. Compose without diffusion: deterministic
  color matching/contact shadows, observed supports and approximate physical
  scale. Exact background/foreground pair reuse <=2; distinct final RGB required.
  Log actual source/pair frequencies; do not describe the 2048 set as containing
  2048 independent source objects/backgrounds.
- **Review:** D039 remains in force. New sources and observed supports require
  review; first128 covers all64 class/scene pairs twice, plus all flagged final
  composites and ambiguous native-size cases. Hash-bound acceptance gates the
  final quality release, which remains training-forbidden. The experimental
  75/25 light derivative requires its own visibility review.
- **Scope:** Nested prefixes remain class/scene balanced with unchanged taxonomy.
  Source/pair correlation and approximate 2D placement are disclosed. This is a
  prepared method, not a proven ideal generator or a new detector result.
  See `FB2048_FINAL_PIPELINE.md`; no target-test tuning.

### D041 source review update — 2026-12-02

User explicitly permits previously unaccepted backgrounds without obvious defects.
Reassessment adds 14 quality candidates in a new v2 catalog/config, preserving all
historical reviews. Pool becomes 134 quality candidates (31 geometry-pending),
74 cutouts. V2 plans 8 washroom/118 foreground candidates; earlier 32/118 figures
remain the v1 checkpoint. Surface size or lack of ideal prompt fixtures alone
cannot reject a source. Image-quality-only passes lacking compatible supports
are retained but do not count toward usable composition quotas; duplicate replay
and correlated alternative families do not count as additional independent sources.
This changes source selection, not the no-training directive or final label checks.
