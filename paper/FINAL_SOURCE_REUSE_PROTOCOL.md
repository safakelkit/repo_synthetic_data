# FB2048 source-reuse method — updated 4 December 2026

The current source snapshot contains 480 generated, placement-ready backgrounds
across eight scene families and 471 masked foregrounds across 16 classes. The
latest 256-background batch retained 212. The latest 512-foreground batch
retained 303 after visual RGB and primary SAM3-mask review. That foreground
batch used SDXL Base for 294 candidates and SDXL + ControlNet for 218. Controls
used synthetic shape guides.

The first full-coverage set rendered 2,048 unique background/foreground pairs
using the entire reviewed pool. All items passed structural checks. Visual
review examined 128 stratified images plus 32 additional risk-selected images.
Placement/contact and readability failures kept the set pending visual approval.
The 25-item repair pilot improved 21 cases. All four targeted follow-up cases
passed visual checks after revising surface boundaries or contact placement.

For the repaired v2 run, source images are generated independently. CPU
composition uses observed support rectangles, edge insets, approximate scale,
class-specific foreshortening and readability checks, a local contrast check, and
contact shadows constrained to the support. YOLO boxes derive from the
transformed alpha mask. The v2 plan contains 2,048 unique pairs with 128 per
class and 32 per compatible class/scene pair. The repaired v2 run preceded the full-v3 render.

Full v3 rerendered 2,048 unique pairs from the approved sources, preserving
25 verified placements and replanning the 60 unresolved cases. The researcher
accepted the clean set. The separate training derivative uses 25% clean,
37.5% light, 25% medium, and 12.5% heavy degradation. The 512, 1,024, 1,532,
and 2,048 subsets completed the frozen seed-0 detector protocol. FBM1024
scored 0.70001, 0.42916, and 0.15986 mAP50–95 on clean, easy, and hard,
respectively. The full matrix is recorded in the
[experiment log](../docs/EXPERIMENT_LOG.md). See the
[FB2048 runbook](../docs/FB2048_FINAL_PIPELINE.md) for reproduction.

## Historical preparation — 2 December 2026

Subsequent source-review update on the same date: user-authorized relaxed review
added 14 source-quality passes, producing a v2 catalog of 134 distinct candidates,
31 still awaiting support geometry. V2 plans eight washroom and 118 foreground
candidates. Original 120-source/v1 figures below are historical preparation counts,
not additional generated data. Full reassessment denominators are retained in
`docs/reviews/background_relaxed_reassessment_20261202.json`. Minor artifacts and
small/bed supports are not automatic failures; final placement checks remain.

This note records prospective method D041 for later manuscript integration.
It is not a new experimental result and does not replace the completed 11-run
comparison in the current draft. No FB2048 production dataset or detector run
has been completed under this method at the preparation checkpoint.

Previously accepted backgrounds and cutouts remain eligible across generator
versions. The frozen import has 120 background quality candidates (103 registered
and 17 still awaiting observed support geometry) and 74 accepted cutouts. A
finite batch plans 32 backgrounds and 118 foreground candidates plus SAM3
segmentation and one repair of an empty historical cigarette-package mask.
The 28 washroom candidates test a dry-counter prompt that is not yet validated.
Candidate counts are not accepted counts; record attempted and accepted totals
when production actually runs. The remaining four backgrounds target sleeping
area tabletop coverage.

The planned final set reuses at least 128 distinct reviewed backgrounds and at
least eight cutouts per class. It contains 2,048 deterministic composites with
128 per class, 32 per compatible class/scene pair, and nested balanced prefixes.
An exact background/foreground pair can occur at most twice. Report actual
source usage and pair counts, not only rendered-image uniqueness. Repeated
cutouts, recipes and synthetic control maps create correlations and do not
constitute independent object samples. This explicitly revises the historical
D031 one-source-per-final-image design for this version only.

Composition uses approximate physical scale, observed support rectangles,
deterministic foreground color matching and contact shadows without diffusion
refinement. Boxes derive from the transformed foreground alpha, excluding the
shadow. 2D placement, imperfect transparent interiors and small nonessential
mask omissions remain limitations. Apply calibrated D039 review to source and
final composites, inspecting the first 128 stratified images plus every flagged
image and uncertain native-size case. Severe identity/placement errors, people,
invalid labels and unresolved unannotated extra targets fail acceptance.

Only after clean quality acceptance may an experimental derivative retain 75%
clean images and mildly degrade 25%, with the same labels and per-class/prefix
balance. It requires separate visibility review. Neither dataset-quality release
nor derivative creation grants training permission. The user explicitly requires
approval before training. No target-test detector metrics have informed source
selection, prompts or this protocol. State detector effectiveness only after the
separately authorized comparisons have actually completed.

Reproduction commands and artifact paths: `docs/FB2048_FINAL_PIPELINE.md`.
