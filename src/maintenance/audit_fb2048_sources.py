"""Audit or refresh the growing, versioned FB2048 source inventory."""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY=ROOT/'docs/reviews/active_source_inventory_20261125.json'


def load_core():
    spec=importlib.util.spec_from_file_location('registered_fb_sources',ROOT/'src/generation/run_sdxl_fb2048_pipeline.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def default_background_pools(base):
    root=Path(base['output_root'])
    return [dict(pool_id=name,manifest=str(root/name/'manifest.json'),review=str(root/name/'review.csv')) for name in ['pilot/backgrounds','background_completion_v1','background_completion_v2']]


def validate_lineage(rows):
    ids=[r['candidate_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate active candidate IDs')
    parents=[r.get('source_parent_candidate_id',r['candidate_id']) for r in rows]
    if len(set(parents))!=len(parents):raise ValueError('Same-parent derivatives cannot count as independent sources')
    pairs=[(r.get('source_experiment_id'),r['pair_id']) for r in rows if r.get('pair_id')]
    if len(set(pairs))!=len(pairs):raise ValueError('Both members of a matched pair cannot enter the active source bank')


def background_records(fb,base,inventory):
    rows=[]
    for pool in inventory.get('background_pools',default_background_pools(base)):
        required=base['quality_gates']['required_manual_checks']['backgrounds']+pool.get('required_extra_checks',[])
        current=fb.accepted_records(fb.repo_path(pool['manifest']),fb.repo_path(pool['review']),required)
        fb.require_manifest_hashes(current,'image_path','sha256',pool['pool_id'])
        for row in current:
            row=dict(row);row.setdefault('source_experiment_id',pool['pool_id']);rows.append(row)
    validate_lineage(rows)
    fb.require_unique_files(rows,'image_path','active backgrounds')
    fb.require_perceptual_uniqueness(rows,'image_path','active backgrounds',4)
    return rows


def refresh_inventory(fb,base,inventory):
    if base['production']['locked'] is not True:raise ValueError('Production must remain locked')
    backgrounds=background_records(fb,base,inventory);root=fb.repo_path(base['output_root'])/'pilot'
    foregrounds=fb.accepted_records(root/'foregrounds/manifest.json',root/'foregrounds/source_quality_review.csv',base['quality_gates']['required_manual_checks']['foregrounds'])
    fb.require_manifest_hashes(foregrounds,'image_path','sha256','foreground quality bank')
    fb.require_foreground_gate_before_backgrounds(base,{'accepted_foregrounds_per_class':1},root)
    eligible=[];excluded=[]
    for row in backgrounds:
        try:fb.reviewed_support_bbox(row,*base['output_size']);eligible.append(row)
        except ValueError:excluded.append(row['candidate_id'])
    counts=Counter((int(r['class_id']),r['scene_name']) for r in eligible)
    scenes=fb.load_yaml(fb.repo_path(base['scene_policy']));quotas=[dict(class_id=int(c),scene_name=s,eligible=counts[(int(c),s)],missing=max(0,2-counts[(int(c),s)])) for c,values in scenes['class_to_scene_families'].items() for s in values]
    report=dict(inventory);report.update(status='registered_source_pools_hash_verified',retained_backgrounds=len(backgrounds),retained_foregrounds=len(foregrounds),background_eligible_quota_slots=sum(min(2,q['eligible']) for q in quotas),background_missing_slots=sum(q['missing'] for q in quotas),class_scene_quotas=quotas,legacy_support_excluded=excluded,background_counts_by_source_experiment=dict(Counter(r['source_experiment_id'] for r in backgrounds)),registered_pool_lineage_and_duplicates_passed=True,production_locked=True,training_use_forbidden=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inventory',type=Path,default=DEFAULT_INVENTORY);parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    fb=load_core();path=fb.repo_path(args.inventory);inventory=json.loads(path.read_text());base=fb.load_yaml(ROOT/'configs/generation/sdxl_fb2048_v2.yaml');report=refresh_inventory(fb,base,inventory)
    if args.refresh:fb.write_json(path,report)
    print(json.dumps({k:report[k] for k in ['retained_backgrounds','retained_foregrounds','background_eligible_quota_slots','background_missing_slots','background_counts_by_source_experiment','registered_pool_lineage_and_duplicates_passed']},indent=2))


if __name__=='__main__':main()
