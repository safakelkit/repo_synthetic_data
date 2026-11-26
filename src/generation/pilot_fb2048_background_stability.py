"""Test six reviewed background recipes at two new seeds, without changing text.

Reuse the pinned plain SDXL inference path and replay-verified runtime. All new
sources remain isolated and require object-specific review before registration.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

import pilot_fb2048_background_prompts as prompt
import continue_fb2048_background_prompts as compatibility

fb=prompt.fb
DEFAULT_CONFIG=fb.REPO_ROOT/'configs/generation/fb2048_background_prompt_stability_v1.yaml'


def reserved_seeds(root, output):
    seeds=set()
    for path in root.rglob('manifest.json'):
        if path.is_relative_to(output):
            continue
        manifest=json.loads(path.read_text())
        for row in manifest.get('records',[])+manifest.get('pruned_records',[]):
            seed=row.get('seed')
            if isinstance(seed,int):seeds.add(seed)
    return seeds


def build_plan(config,path,base):
    if (config['policy_id']!='fb2048_review_policy_v2' or config['training_use_forbidden'] is not True
            or base['production']['locked'] is not True or int(config['seeds_per_scene'])!=2):
        raise ValueError('This isolated trial requires v2, locked production and two seeds per recipe')
    parent=fb.repo_path(config['parent_output'])
    parent_plan=json.loads((parent/'plan.json').read_text())
    prompt.completion.require_snapshot(fb,parent_plan['protected_files'])
    prompt.audit(parent_plan,parent)
    prompt.require_replay_review(parent_plan,parent)
    report=json.loads(fb.repo_path(config['selection_evidence']).read_text())
    if report['manifest_sha256']!=fb.sha256(parent/'manifest.json'):
        raise ValueError('Selected parent experiment changed after review')
    if report['policy_id']!=config['policy_id']:
        raise ValueError('Selection policy mismatch')
    recipes=report['new_seed_recipe_candidates']
    if len(recipes)!=6 or len({r['scene_name'] for r in recipes})!=6:
        raise ValueError('Exactly six reviewed scene recipes required')
    state,protected=prompt.layout.source_state(fb,config,base)
    output=fb.repo_path(config['output_root']).resolve()
    if output.parent!=fb.repo_path(base['output_root']).resolve() or output.name!=config['experiment_id']:
        raise ValueError('Output must be a dedicated sibling of source pools')
    frozen_runtime=json.loads((parent/'runtime.json').read_text())
    if base['output_size']!=parent_plan['output_size'] or base['inference_steps']!=parent_plan['inference_steps']:
        raise ValueError('Size and steps must match replay')
    versions={n:importlib.metadata.version(n) for n in ['diffusers','transformers','torch','Pillow']}
    if versions!=frozen_runtime['software_versions']:
        raise ValueError('Software versions differ from replay')
    originals={j['candidate_id']:j for j in parent_plan['jobs']}
    jobs=[]
    for i,r in enumerate(recipes):
        old=originals[r['selected_candidate_id']]
        if old['scene_name']!=r['scene_name'] or any(old[k]!=r[k] for k in prompt.CONDITIONING):
            raise ValueError('Selected text or guidance changed after review')
        for n in range(2):
            candidate=f'bg_stability_{i:02d}_{n:02d}'
            jobs.append(dict(candidate_id=candidate,class_id=old['class_id'],class_name=old['class_name'],
                             scene_name=old['scene_name'],seed=int(config['seed'])+i*2+n,
                             prompt_recipe_parent_id=old['candidate_id'],recipe_arm=old['arm'],
                             source_experiment_id=config['experiment_id'],source_parent_candidate_id=candidate,
                             image_path=str((output/'images'/f'{candidate}.png').relative_to(fb.REPO_ROOT)),
                             **{k:r[k] for k in prompt.CONDITIONING}))
    if len({j['seed'] for j in jobs})!=12 or {j['seed'] for j in jobs}&reserved_seeds(fb.repo_path(base['output_root']),output):
        raise ValueError('New-seed schedule collides with an existing/pruned source')
    for file in [path,fb.repo_path(config['selection_evidence']),fb.repo_path(config['source_inventory']),
                 fb.DEFAULT_CONFIG,fb.repo_path(base['models_config']),fb.repo_path(base['scene_policy']),
                 fb.repo_path('configs/generation/fb2048_review_policy_v2.yaml'),Path(__file__),Path(fb.__file__),
                 Path(prompt.__file__),Path(compatibility.__file__),Path(prompt.completion.__file__),
                 Path(prompt.layout.__file__),Path(prompt.scoped.__file__),
                 fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py'),
                 fb.repo_path('src/maintenance/audit_fb2048_sources.py')]:
        protected[str(file.relative_to(fb.REPO_ROOT))]=fb.sha256(file)
    protected.update(prompt.completion.snapshot(fb,parent))
    return dict(experiment_id=config['experiment_id'],policy_id=config['policy_id'],source_state=state,
                protected_files=protected,jobs=jobs,output_size=base['output_size'],inference_steps=base['inference_steps'],
                frozen_runtime=frozen_runtime,software_versions=versions,training_use_forbidden=True,target_test_used=False,
                interpretation='Two new seeds per selected recipe; not a matched comparison against alternative prompts. No automatic source admission.')


def spec_for(plan,job):
    return dict(job=job,plan_sha256=fb.generation_fingerprint(plan),size=plan['output_size'],steps=plan['inference_steps'])


def audit(plan,output):
    mpath=output/'manifest.json'
    if mpath.exists()!=(output/'review.csv').exists():raise ValueError('Incomplete publication')
    m=json.loads(mpath.read_text()) if mpath.exists() else {}
    rows=m.get('records',[]);jobs={r['candidate_id']:r for r in plan['jobs']}
    if m and m['plan_sha256']!=fb.generation_fingerprint(plan):raise ValueError('Manifest plan changed')
    if len({r['candidate_id'] for r in rows})!=len(rows):raise ValueError('Duplicate IDs')
    for r in rows:
        j=jobs[r['candidate_id']]
        if any(r.get(k)!=v for k,v in j.items()):raise ValueError('Job metadata changed')
        path=fb.repo_path(r['image_path'])
        if fb.sha256(path)!=r['sha256'] or 'auto_person_detected' not in r:raise ValueError('Image or person metadata changed')
        fb.verified_existing_image(path,tuple(plan['output_size']),spec_for(plan,j))
    if m and fb.sha256(output/'runtime.json')!=m['runtime_sha256']:raise ValueError('Runtime changed')
    reviews=prompt.completion.read_rows(output/'review.csv')
    ids=[r['candidate_id'] for r in reviews]
    if len(ids)!=len(set(ids)) or set(ids)!={r['candidate_id'] for r in rows}:raise ValueError('Review/manifest IDs differ')
    # Warn about similarity without letting an automated hash decide visual quality.
    previous=plan['source_state'].get('background_source_records',[])
    hashes=[(r['candidate_id'],fb.difference_hash(fb.repo_path(r['image_path']))) for r in previous]
    collisions=[]
    for r in rows:
        value=fb.difference_hash(fb.repo_path(r['image_path']))
        for candidate,other in hashes:
            distance=(value^other).bit_count()
            if distance<=4:collisions.append(dict(left=candidate,right=r['candidate_id'],distance=distance))
        hashes.append((r['candidate_id'],value))
    return dict(generated=len(rows),planned=len(jobs),generated_by_scene=dict(Counter(r['scene_name'] for r in rows)),
                near_duplicates_for_review=collisions,training_use_forbidden=True,source_registration_automatic=False)


def sheets(output,records):
    ext=prompt.completion.load_extension()
    for scene in dict.fromkeys(r['scene_name'] for r in records):
        group=[r for r in records if r['scene_name']==scene]
        ext.save_retry_sheet(group,output/'review_sheets'/f'{scene}.jpg')


def generate(plan,base,output,gpu):
    prompt.scoped.generation_context(fb,plan)
    old=json.loads((output/'manifest.json').read_text())['records'] if (output/'manifest.json').exists() else []
    known={r['candidate_id'] for r in old};todo=[j for j in plan['jobs'] if j['candidate_id'] not in known]
    if not todo:sheets(output,old);return
    if not torch.cuda.is_available() or not 0<=gpu<torch.cuda.device_count():raise RuntimeError('Logical CUDA device unavailable')
    pipe=fb.load_base_pipeline(fb.load_yaml(fb.repo_path(base['models_config'])),gpu)
    added=[]
    try:
        expected=plan['frozen_runtime']
        runtime=dict(expected,gpu_name=torch.cuda.get_device_name(gpu),logical_gpu=gpu,cuda=torch.version.cuda,
                     gpu_capability=list(torch.cuda.get_device_capability(gpu)),
                     pipeline_class=type(pipe).__name__,scheduler_class=type(pipe.scheduler).__name__,
                     scheduler_config=dict(pipe.scheduler.config),torch_dtype=str(pipe.unet.dtype),
                     cuda_visible_devices=prompt.os.environ.get('CUDA_VISIBLE_DEVICES'))
        driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True)
        runtime['driver_versions']=sorted(set(driver.stdout.splitlines()))
        runtime=compatibility.normalize_default_metadata(runtime,expected)
        if runtime!=expected:raise ValueError('Actual GPU/runtime differs from the verified replay')
        runtime_hash=prompt.freeze_runtime(output,runtime)
        fb.validate_background_conditionings(pipe,todo)
        for j in todo:
            started=time.monotonic();path=fb.repo_path(j['image_path'])
            resumed=fb.verified_existing_image(path,tuple(plan['output_size']),spec_for(plan,j))
            if not resumed:
                image=pipe(**{k:j[k] for k in prompt.CONDITIONING},width=plan['output_size'][0],height=plan['output_size'][1],
                           num_inference_steps=plan['inference_steps'],generator=torch.Generator(device='cpu').manual_seed(j['seed'])).images[0]
                fb.save_image_atomic(image,path,spec_for(plan,j))
            added.append(dict(j,sha256=fb.sha256(path),resumed_existing=resumed,seconds=round(time.monotonic()-started,3)))
            print(f'[{len(added)}/{len(todo)}] {j["candidate_id"]}',flush=True)
    finally:
        del pipe;fb.release(None)
    fb.apply_person_screen(base,added,gpu)
    reviews=prompt.completion.read_rows(output/'review.csv')
    reviews=prompt.completion.load_extension().append_review_rows(reviews,added,'v2_source_assessment_and_object_specific_pairing_required',fb.REVIEW_FIELDS)
    prompt.completion.require_snapshot(fb,plan['protected_files'])
    prompt.completion.publish(fb,output,dict(plan_sha256=fb.generation_fingerprint(plan),records=old+added,
                                           runtime_sha256=runtime_hash,training_use_forbidden=True,git=fb.git_state()),reviews)
    sheets(output,old+added)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','generate','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args();path=fb.repo_path(args.config);config=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(config['base_config']))
    expected=build_plan(config,path,base);output=fb.repo_path(config['output_root'])
    with fb.stage_lock(output,'background_prompt_stability'):
        p=output/'plan.json'
        if args.stage=='plan':
            if p.exists() and json.loads(p.read_text())!=expected:raise ValueError('Existing plan differs')
            if not p.exists():fb.write_json(p,expected)
            print(json.dumps(dict(status='planned',images=12,scenes=6,seeds_per_scene=2),indent=2));return
        plan=json.loads(p.read_text());prompt.completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:raise ValueError('Frozen inputs differ')
        prompt.completion.recover_publish(fb,output)
        if args.stage in ['preflight','generate']:
            fb.validate_background_conditionings(prompt.completion.tokenizers_only(fb,base),plan['jobs'])
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:raise ValueError('Person model changed')
        audit(plan,output)
        if args.stage=='generate':generate(plan,base,output,args.gpu)
        prompt.completion.require_snapshot(fb,plan['protected_files'])
        report=dict(audit(plan,output),stage=args.stage,protected_files_unchanged=True)
        fb.write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
