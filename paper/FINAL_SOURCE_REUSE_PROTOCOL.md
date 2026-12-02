# Final FB2048 source-reuse method — prepared 2 December 2026

Latest prospective allocation: the user requested exactly32 new background
candidates. V3 plans12 washroom and4 each sleeping, maintenance, storage,
common-room and desk candidates, alongside118 foreground candidates. These are
planned counts, not generated or accepted outputs; previous v1/v2 counts below
remain historical. The current import is still134 background quality candidates
(31 geometry-pending) and74 cutouts. No detector result or GPU launch is implied.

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
