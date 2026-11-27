# Prospective review calibration — 25 November 2026

The user requested less perfection-driven source filtering, referencing the
accepted cut-paste baseline's documented approximate perspective, missing contact
shadows and scale/contact limitations. This concerns future GenAI development
review; it does not make historical cut-paste and GenAI QC identical.

A source can be useful for a suitable object without being suitable for every
class. Small desks, narrow dry counters, shelves and bed-tops are eligible for
object-specific trials. Technical placement-box limitations, missing ideal
fixtures and mild rendering/shadow/perspective/scale artifacts should not alone
cause image-quality rejection. Final review must retain recognizable targets,
valid visible-object labels, complete extra-target annotation, no people and no
severe geometry failure. Uncertain small objects require inspection rather than
being assumed either to be targets or to be harmless.

Source assessments are now classified as rejected, conditional or source-eligible;
conditional images are not automatically training-ready. The sleeping-cell
bed-top and discussion examples D/E were separately reassessed for lying/small
object placement and native inspection. Active counts remain 94 backgrounds and
75 foregrounds until these trials are resolved.

This policy was revised after observing the diagnostic outputs. Keep the original
4/8 uncontrolled and 1/8 Canny acceptance results under the original protocol;
report any new decisions separately under `fb2048_review_policy_v2`. Do not
reinterpret the old expansion gate as predeclared under the new policy. No
held-out detector performance informed this calibration.

Evidence: `configs/generation/fb2048_review_policy_v2.yaml` and
`docs/reviews/review_policy_reassessment_20261125.json`.


### Object-specific diagnostic follow-up

The researcher completed six pairings with paste and mild color/shadow arms
(12 composites). Bed-top phone/matches passed assistant visual review in both
arms; eight counter composites had excessive object scale. A separate, post-review
CPU correction reduced object size threefold in the inspection room and fourfold
in the utility room. Corrected inspection composites passed (4); utility outputs
remain conditional (4) because of small-target readability and unidentified
background vessels. These replacements are not independent source samples or a
predeclared acceptance-rate experiment. No categorical advantage of mild matching
was established, no detector was trained, and active source counts remain 94/75.
All composites remain forbidden for training. Decisions and hashes are recorded
in `docs/reviews/relaxed_composition_review_20261125.json`.


### New-seed follow-up — 27 November 2026

Six selected recipes were sampled at two unused seeds each, with text, model,
CFG, resolution, inference steps and replay-verified runtime held fixed. Nine of
12 passed object-specific source review; three remain conditional. Desk, sleeping
and common-room recipes passed both samples; inspection, workshop and storage
passed one each. This is a small descriptive sample after recipe selection, not
an unbiased success-rate estimate or evidence of downstream detector gain.
Nine new-seed source realizations were registered, increasing backgrounds from
94 to 103 while preserving 75 foreground sources and all accepted masks. Several
supports are shallow or bed-top; final placement/label review is still required.
The inherited generic class-scene quota remains 86/128 (42 gaps), so source-bank
growth is not production readiness. No image was deleted, no detector trained,
and uncertain workshop equipment was not certified target-free. Evidence:
`docs/reviews/background_prompt_stability_review_20261127.json`.
