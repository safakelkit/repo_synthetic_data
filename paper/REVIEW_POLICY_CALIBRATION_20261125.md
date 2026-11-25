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
