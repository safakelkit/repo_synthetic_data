# Background source-pool policy — 25 November 2026

This note records the user's decision for the ongoing FB2048 follow-up. It does
not change the completed cut-paste/SDXL experiments or support a new performance
claim. Manuscript-ready English text is in `source_pool_policy.tex`.

- Retain the 90 currently reviewed backgrounds as eligible source material.
  They are not solely disposable tests, and they are not guaranteed final data.
- Accumulate later candidates under versioned provenance. A successful later
  generator does not automatically disqualify earlier accepted sources.
- Apply common final-composite criteria across versions: assigned scene,
  no people/unannotated extra targets, realism, readable target scale,
  perspective/contact, visible-mask annotation, and uniqueness/diversity.
- Record candidate/parent/pair IDs, prompt, seed, model and code/config revisions,
  source-quality review, final-composite decisions, and final counts per version.
  Report all attempted development conditions and their acceptance denominators.
- Paired off/on generation is a diagnostic. At most one correlated member of a
  matched pair may contribute to the same final release. No crop/variant of a
  shared parent counts as an independent source solely because its bytes differ.
- Freeze final selection/allocation before detector training and target-domain
  evaluation. Target-test results must not guide generator or source acceptance.
- Current 16-image pilot and all upcoming layout trials remain separate from
  detector effectiveness claims. The layout trial is now complete; its 1/8 controlled versus 4/8 uncontrolled
  joint passes failed the expansion gate. See `BACKGROUND_LAYOUT_DIAGNOSTIC_20261125.md`.

The new trial has 8 matched scene pairs (16 candidates), with the same prompt,
seed, SDXL model and settings within a pair. Only Canny conditioning strength
changes (0 versus 0.65); both arms use the same ControlNet pipeline. Four
procedural table layouts vary foreground geometry. Their masks and proposed
rectangles are planning aids, not measured generated supports or object labels.

Before expansion, all reviews must be complete, the controlled arm must pass
joint scene/support/target-free/no-human/realism checks in at least 6 of 8 scenes,
exceed the uncontrolled arm by at least 2 passes, and pass sleeping, washroom and
workshop scenes. Expansion remains limited to passing scenes and requires a
larger pilot; 8 pairs establish neither production reliability nor detector gains.

These thresholds and settings are local diagnostic design choices, not values
validated by the cited literature. ControlNet's spatial-conditioning mechanism
and API are documented in the [original paper](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html)
and [Diffusers documentation](https://huggingface.co/docs/diffusers/api/pipelines/controlnet_sdxl).

Outcome update: 5 candidates passed source quality; 4 independent sources were
registered (one per passing matched pair). Active backgrounds are now 94, with
the original 90 preserved. The controlled configuration is not approved for
expansion; valid individual outputs remain eligible under the cross-version
source policy. This update adds no detector-effectiveness claim.
