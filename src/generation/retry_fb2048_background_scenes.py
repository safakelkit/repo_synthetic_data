"""Scene-first diagnostic after the failed table-first background completion.

Reuse the frozen completion generator without modifying its code or v1 plan.
Account for reviewed v1 successes before scheduling a new isolated pool.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT/'configs/generation/fb2048_background_completion_v2.yaml'


def load_completion():
    spec = importlib.util.spec_from_file_location('frozen_background_completion', REPO_ROOT/'src/generation/complete_fb2048_backgrounds.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def previous_sources(fb, completion, config, base):
    root = fb.repo_path(config['previous_pool'])
    rows = completion.read_rows(root/'review.csv')
    if not rows or any(r['review_status']=='pending' for r in rows):
        raise ValueError('Finish previous diagnostic review before a new scene retry')
    previous_plan = json.loads((root/'plan.json').read_text())
    completion.require_snapshot(fb, previous_plan['protected_files'])
    # Provenance, image hashes, review alignment, person and support hard gates.
    completion.audit_outputs(fb, previous_plan, base, root)
    accepted = fb.accepted_records(root/'manifest.json', root/'review.csv', base['quality_gates']['required_manual_checks']['backgrounds'])
    return root, accepted


def build_plan(fb, completion, config, config_path, base):
    plan = completion.build_plan(fb, config, config_path, base)
    previous, accepted = previous_sources(fb, completion, config, base)
    output = fb.repo_path(config['output_root']).resolve()
    if output == previous.resolve() or output.is_relative_to(previous.resolve()):
        raise ValueError('New retry must not overwrite or extend the previous pool')
    counts = Counter((int(r['class_id']),r['scene_name']) for r in accepted)
    pairs=[]
    for pair in plan['pairs']:
        remaining=max(0,pair['missing']-counts[(pair['class_id'],pair['scene_name'])])
        if remaining:
            pairs.append(dict(pair,missing=remaining))
    needed={(p['class_id'],p['scene_name']):p['missing']*int(config['candidates_per_missing_slot']) for p in pairs}
    jobs=[]
    for job in plan['jobs']:
        pair=(job['class_id'],job['scene_name'])
        if needed.get(pair,0)<1:
            continue
        needed[pair]-=1
        job=dict(job)
        job['candidate_id']=job['candidate_id'].replace('bg_completion_','bg_completion_v2_',1)
        job['image_path']=str((output/'images'/f"{job['candidate_id']}.png").relative_to(REPO_ROOT))
        jobs.append(job)
    # Put one example of every deficient scene first, then finish the schedule.
    first=[];seen=set()
    for job in jobs:
        if job['scene_name'] not in seen:
            first.append(job);seen.add(job['scene_name'])
    first_ids={j['candidate_id'] for j in first}
    jobs=first+[j for j in jobs if j['candidate_id'] not in first_ids]
    prior=json.loads((previous/'manifest.json').read_text())['records']
    if {r['candidate_id'] for r in prior} & {j['candidate_id'] for j in jobs}:
        raise ValueError('Candidate IDs collide with previous pool')
    if {r['seed'] for r in prior} & {j['seed'] for j in jobs}:
        raise ValueError('Seeds collide with previous pool')
    plan.update(pairs=pairs,jobs=jobs,missing_slots=sum(p['missing'] for p in pairs),candidates=len(jobs),previous_pool=config['previous_pool'],previous_accepted_ids=[r['candidate_id'] for r in accepted],diagnostic_scene_count=len(first))
    plan['protected_files'].update(completion.snapshot(fb,previous))
    plan['protected_files'][str(Path(__file__).relative_to(REPO_ROOT))]=fb.sha256(Path(__file__))
    return plan


def audit(fb, completion, plan, config, base, output):
    result=completion.audit_outputs(fb,plan,base,output)
    _,previous=previous_sources(fb,completion,config,base)
    source=fb.repo_path(base['output_root'])/'pilot/backgrounds'
    checks=base['quality_gates']['required_manual_checks']['backgrounds']
    original=fb.accepted_records(source/'manifest.json',source/'review.csv',checks)
    new=fb.accepted_records(output/'manifest.json',output/'review.csv',checks) if (output/'manifest.json').exists() else []
    all_accepted=original+previous+new
    fb.require_unique_files(all_accepted,'image_path','all accepted background pools')
    fb.require_perceptual_uniqueness(all_accepted,'image_path','all accepted background pools',int(base['quality_gates']['perceptual_hash']['background_max_hamming_distance']))
    eligible=[]
    for row in all_accepted:
        try:
            fb.reviewed_support_bbox(row,*base['output_size'])
            eligible.append(row)
        except ValueError:
            if row not in original:
                raise
    counts=Counter((int(r['class_id']),r['scene_name']) for r in eligible)
    original_records=json.loads((source/'manifest.json').read_text())['records']
    pairs={(int(r['class_id']),r['scene_name']) for r in original_records}
    missing=sum(max(0,2-counts[p]) for p in pairs)
    result.update(previous_accepted=len(previous),accepted_all_pools=len(all_accepted),remaining_class_scene_slots=missing,background_quota_complete=missing==0)
    # Include cross-candidate warnings against rejected/accepted previous outputs too.
    prior_records=json.loads((fb.repo_path(config['previous_pool'])/'manifest.json').read_text())['records']
    current=json.loads((output/'manifest.json').read_text())['records'] if (output/'manifest.json').exists() else []
    previous_hashes=[(r['candidate_id'],fb.difference_hash(fb.repo_path(r['image_path']))) for r in prior_records]
    for row in current:
        value=fb.difference_hash(fb.repo_path(row['image_path']))
        for cid,other in previous_hashes:
            distance=(value^other).bit_count()
            if distance<=int(base['quality_gates']['perceptual_hash']['background_max_hamming_distance']):
                result['near_duplicate_candidates_for_review'].append(dict(left=cid,right=row['candidate_id'],hamming_distance=distance))
    return result


def generation_context(fb, plan):
    """Freeze generation inputs while allowing unrelated concurrent paper edits."""
    state=fb.git_state()
    if not state['dirty']:
        return fb
    tracked=subprocess.run(['git','diff','--name-only','-z','HEAD'],cwd=REPO_ROOT,check=True,capture_output=True,text=True).stdout
    untracked=subprocess.run(['git','ls-files','--others','--exclude-standard','-z'],cwd=REPO_ROOT,check=True,capture_output=True,text=True).stdout
    changed=set((tracked+untracked).split('\0'))-{''}
    blocked=changed & set(plan['protected_files'])
    if blocked:
        raise RuntimeError(f'Commit changed generation inputs before launch: {sorted(blocked)}')
    # The frozen generator receives the same helpers, with a scoped Git guard.
    # Every runtime input is also hash-checked before and after generation.
    context=SimpleNamespace(**vars(fb))
    context.git_state=lambda:dict(state,dirty=False,unrelated_dirty_paths=sorted(changed))
    return context


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','generate','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    completion=load_completion();fb=completion.load_core()
    path=fb.repo_path(args.config);config=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(config['base_config']))
    expected=build_plan(fb,completion,config,path,base)
    if args.limit is not None and not 1<=args.limit<=expected['candidates']:
        parser.error('--limit must be within the planned candidate count')
    output=fb.repo_path(config['output_root'])
    with fb.stage_lock(output,'background_completion'):
        plan_path=output/'plan.json'
        if args.stage=='plan':
            if plan_path.exists() and json.loads(plan_path.read_text())!=expected:
                raise ValueError('Existing scene retry plan differs; refusing overwrite')
            if not plan_path.exists():
                fb.write_json(plan_path,expected)
            print(json.dumps(dict(status='planned',missing_slots=expected['missing_slots'],candidates=expected['candidates'],diagnostic_scene_count=expected['diagnostic_scene_count']),indent=2));return
        plan=json.loads(plan_path.read_text())
        completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:
            raise ValueError('Scene retry plan differs from protected sources/config')
        completion.recover_publish(fb,output)
        if args.stage in ['preflight','generate']:
            fb.validate_background_conditionings(completion.tokenizers_only(fb,base),plan['jobs'])
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:
                raise ValueError('Frozen person detector changed')
        audit(fb,completion,plan,config,base,output)
        if args.stage=='generate':
            completion.generate(generation_context(fb,plan),plan,base,output,args.gpu,args.limit)
        result=audit(fb,completion,plan,config,base,output)
        completion.require_snapshot(fb,plan['protected_files'])
        report=dict(stage=args.stage,protected_sources_unchanged=True,**result)
        fb.write_json(output/'audit.json',report)
        print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
