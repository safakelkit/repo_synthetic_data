# Background layout diagnostic — 25 November 2026

This is development evidence for the ongoing FB2048 follow-up, not a detector
experiment or a controlled claim about downstream detection performance.

Eight scenes were generated with matched prompts, seeds, SDXL settings and the
same ControlNet pipeline. Canny strength was 0 versus 0.65 (control active over
the first 70% of denoising). All 16 candidates were visually reviewed, with native
support crops for accepted candidates and a targeted utility-container check.

| Scene | Uncontrolled joint pass | Canny joint pass |
|---|---|---|
| Sleeping cell | No | No |
| Storage | Yes | Yes |
| Washroom | No | No |
| Workshop | Yes | No |
| Cell desk | Yes | No |
| Common room | Yes | No |
| Property inspection | No | No |
| Maintenance | No | No |
| Total | 4/8 | 1/8 |

The controlled configuration did not meet the predeclared expansion gate
(>=6/8 joint passes, gain >=2 and sleeping/wash/workshop passes). In these outputs,
its dominant surfaces often resemble inclined panels, trays or shelving, and
some lose the requested scene cues. This qualitative observation should not be
stated as a general property of ControlNet: there was only one seed per scene.

Five candidates passed source quality. Four independent sources were registered:
three uncontrolled (workshop, cell desk, common room), and one controlled (storage).
Both storage candidates passed; the one with the larger verified clear support
was retained, so the pair contributes only one independent background. The active
pool increased from 90 to 94 backgrounds; 75 foregrounds and the accepted masks
remain unchanged. Source acceptance does not guarantee final-composite use.

All 16 diagnostic images are retained as paired comparison evidence; only the
selected four count toward the active source bank. No target-test metric guided
review or selection. Keep this failed development condition and its denominator
in the method-development record even if a later generator is selected.

Evidence: `docs/reviews/background_layout_review_20261125.json`,
`docs/reviews/active_source_inventory_20261125.json`, and the experiment's
`source_selection.json`, `source_manifest.json` and `final_diagnostic_audit.json`.
