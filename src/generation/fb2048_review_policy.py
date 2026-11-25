"""Separate source suitability from final annotation/identity validity.

These functions classify recorded human assessments; they do not infer visual
facts, change old reviews, or make a conditional source training-ready.
"""
from __future__ import annotations

POLICY_ID='fb2048_review_policy_v2'


def review_source(assessment: dict) -> dict:
    hard=[]
    for field in ['human_present','wrong_target_identity','severe_geometry_defect']:
        if assessment.get(field) is True:hard.append(field)
    if hard:return dict(policy_id=POLICY_ID,status='rejected',reasons=hard)
    pending=[]
    if assessment.get('human_present') is not False:pending.append('verify_no_humans')
    if assessment.get('scene_compatible') is not True:pending.append('verify_compatible_observed_scene')
    extra=assessment.get('extra_targets_status','uncertain')
    if extra not in ['none','annotated']:pending.append('inspect_or_annotate_extra_targets')
    if assessment.get('object_specific_support_verified') is not True:pending.append('trial_object_specific_support_and_scale')
    # Rectangle size, missing ideal fixtures and minor imperfections are not hard failures.
    return dict(policy_id=POLICY_ID,status='conditional' if pending else 'source_eligible',reasons=pending,minor_imperfections_recorded=assessment.get('minor_imperfections',[]),final_composite_review_required=True)


def review_composite(assessment: dict) -> dict:
    failures=[];pending=[]
    for field in ['target_recognizable','all_project_targets_annotated','visible_object_labels_valid','no_humans','no_severe_geometry_failure']:
        value=assessment.get(field)
        if value is False:failures.append(field)
        elif value is not True:pending.append(field)
    return dict(policy_id=POLICY_ID,status='rejected' if failures else 'review_pending' if pending else 'accepted',reasons=failures or pending,minor_imperfections_recorded=assessment.get('minor_imperfections',[]))
