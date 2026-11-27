"""96 new-seed backgrounds, with a hard review boundary after the first 24."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import torch

import pilot_fb2048_background_stability as stable
verify_closed=stable.prompt.layout.load_module('expansion_closed_audit','src/maintenance/audit_closed_fb2048_trial.py').verify_closed

fb=stable.fb
DEFAULT_CONFIG=fb.REPO_ROOT/'configs/generation/fb2048_background_expansion_v1.yaml'


def build_plan(config,path,base):
    if (config['per_scene']!=32 or config['checkpoint_per_scene']!=8 or len(set(config['scenes']))!=3
            or len(config['scenes'])!=3 or config['training_use_forbidden'] is not True or base['production']['locked'] is not True):
        raise ValueError('Requires 3 scenes, 32 each, checkpoint 8 each and locked production')
    parent=fb.repo_path(config['parent_output']);verify_closed(parent)
    review=json.loads(fb.repo_path(config['review_evidence']).read_text())
    if review['source_manifest_sha256']!=fb.sha256(parent/'source_manifest.json'):
        raise ValueError('Reviewed parent selection changed')
    old=json.loads((parent/'plan.json').read_text())
    runtime=json.loads((parent/'runtime.json').read_text())
    versions={n:importlib.metadata.version(n) for n in ['diffusers','transformers','torch','Pillow']}
    if versions!=runtime['software_versions'] or old['output_size']!=base['output_size'] or old['inference_steps']!=base['inference_steps']:
        raise ValueError('Software/size/steps must match verified parent')
    state,protected=stable.prompt.layout.source_state(fb,config,base)
    output=fb.repo_path(config['output_root']).resolve()
    if output.parent!=fb.repo_path(base['output_root']).resolve() or output.name!=config['experiment_id']:
        raise ValueError('Output must be an isolated sibling')
    jobs=[]
    for i,scene in enumerate(config['scenes']):
        if review['by_scene'][scene]!={'accepted':2}:
            raise ValueError('This expansion includes only scenes with two reviewed passes')
        recipe=next(j for j in old['jobs'] if j['scene_name']==scene)
        for n in range(32):
            candidate=f'bg_expand_{i:02d}_{n:03d}'
            jobs.append(dict(candidate_id=candidate,class_id=recipe['class_id'],class_name=recipe['class_name'],
                             scene_name=scene,seed=int(config['seed'])+i*32+n,phase='checkpoint' if n<8 else 'remainder',
                             source_experiment_id=config['experiment_id'],source_parent_candidate_id=candidate,
                             prompt_recipe_parent_id=recipe['prompt_recipe_parent_id'],recipe_arm=recipe['recipe_arm'],
                             image_path=str((output/'images'/f'{candidate}.png').relative_to(fb.REPO_ROOT)),
                             **{k:recipe[k] for k in stable.prompt.CONDITIONING}))
    jobs.sort(key=lambda j:j['phase']!='checkpoint')
    if {j['seed'] for j in jobs}&stable.reserved_seeds(fb.repo_path(base['output_root']),output):
        raise ValueError('Seed collision with retained/pruned sources')
    for file in [path,fb.DEFAULT_CONFIG,fb.repo_path(base['models_config']),fb.repo_path(base['scene_policy']),
                 fb.repo_path(config['source_inventory']),fb.repo_path(config['review_evidence']),Path(__file__),
                 Path(stable.__file__),Path(stable.prompt.__file__),Path(stable.compatibility.__file__),
                 Path(stable.prompt.completion.__file__),Path(stable.prompt.layout.__file__),Path(stable.prompt.scoped.__file__),
                 Path(fb.__file__),fb.repo_path('src/maintenance/audit_closed_fb2048_trial.py'),
                 fb.repo_path('src/maintenance/audit_fb2048_sources.py'),fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py')]:
        protected[str(file.relative_to(fb.REPO_ROOT))]=fb.sha256(file)
    protected.update(stable.prompt.completion.snapshot(fb,parent))
    return dict(experiment_id=config['experiment_id'],policy_id=config['policy_id'],jobs=jobs,
                output_size=base['output_size'],inference_steps=base['inference_steps'],source_state=state,
                frozen_runtime=runtime,software_versions=versions,protected_files=protected,
                training_use_forbidden=True,target_test_used=False,
                protocol='24 checkpoint images require hash-bound review and scene approval before any remaining image; no automatic source admission')


def require_checkpoint(plan,output):
    rows=json.loads((output/'manifest.json').read_text()).get('records',[]) if (output/'manifest.json').exists() else []
    expected={j['candidate_id'] for j in plan['jobs'] if j['phase']=='checkpoint'}
    generated={r['candidate_id']:r for r in rows if r['candidate_id'] in expected}
    review=stable.prompt.completion.read_rows(output/'checkpoint_review.csv')
    if len(expected)!=24 or set(generated)!=expected or len(review)!=24 or {r['candidate_id'] for r in review}!=expected:
        raise ValueError('Generate and review all 24 checkpoint images first')
    for row in review:
        if row['review_status']=='accepted' and generated[row['candidate_id']].get('auto_person_detected') is not False:
            raise ValueError('A person-screen flag cannot be accepted at checkpoint')
        if row['review_status'] not in ['accepted','conditional','rejected'] or row['image_sha256']!=generated[row['candidate_id']]['sha256']:
            raise ValueError('Checkpoint review incomplete or not bound to current images')
    decision_path=output/'checkpoint_decision.json'
    if not decision_path.exists():raise ValueError('Checkpoint scene continuation decision required')
    d=json.loads(decision_path.read_text())
    current={key:r['sha256'] for key,r in generated.items()}
    if (d.get('approved') is not True or d.get('plan_sha256')!=fb.generation_fingerprint(plan)
            or d.get('review_sha256')!=fb.sha256(output/'checkpoint_review.csv') or d.get('image_hashes')!=current):
        raise ValueError('Continuation decision is not bound to the frozen plan/review/images')
    approved=d.get('approved_scenes',[])
    if not approved or len(approved)!=len(set(approved)) or not set(approved)<={j['scene_name'] for j in plan['jobs']}:
        raise ValueError('Explicit valid scene approvals required')
    return set(approved)


def checkpoint_sheet(output,records):
    rows=stable.prompt.completion.read_rows(output/'checkpoint_review.csv')
    known={r['candidate_id'] for r in rows}
    for r in records:
        if r['phase']=='checkpoint' and r['candidate_id'] not in known:
            rows.append(dict(candidate_id=r['candidate_id'],scene_name=r['scene_name'],image_sha256=r['sha256'],review_status='pending',notes=''))
    if rows:
        import csv
        p=output/'.checkpoint_review.csv.partial'
        with p.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=['candidate_id','scene_name','image_sha256','review_status','notes'],lineterminator='\n');w.writeheader();w.writerows(rows)
        p.replace(output/'checkpoint_review.csv')
    # Keep native files plus manageable sheets of eight rather than a 32-image sheet.
    ext=stable.prompt.completion.load_extension()
    for scene in dict.fromkeys(r['scene_name'] for r in records):
        group=[r for r in records if r['scene_name']==scene]
        for index in range(0,len(group),8):
            ext.save_retry_sheet(group[index:index+8],output/'review_sheets'/f'{scene}_{index//8:02d}.jpg')



def pending_jobs(plan, records, stage, approved_scenes):
    if stage not in ['checkpoint','continue']:
        raise ValueError('Unknown generation stage')
    known={r['candidate_id'] for r in records}
    return [j for j in plan['jobs'] if j['candidate_id'] not in known and
            ((stage=='checkpoint' and j['phase']=='checkpoint') or
             (stage=='continue' and j['phase']=='remainder' and j['scene_name'] in approved_scenes))]


def generate(plan,base,output,gpu,stage):
    stable.prompt.scoped.generation_context(fb,plan)
    approved=require_checkpoint(plan,output) if stage=='continue' else set()
    old=json.loads((output/'manifest.json').read_text())['records'] if (output/'manifest.json').exists() else []
    todo=pending_jobs(plan,old,stage,approved)
    if not todo:checkpoint_sheet(output,old);return
    if not torch.cuda.is_available() or not 0<=gpu<torch.cuda.device_count():raise RuntimeError('Logical GPU unavailable')
    pipe=fb.load_base_pipeline(fb.load_yaml(fb.repo_path(base['models_config'])),gpu);added=[]
    try:
        expected=plan['frozen_runtime']
        runtime=dict(expected,gpu_name=torch.cuda.get_device_name(gpu),logical_gpu=gpu,cuda=torch.version.cuda,
                     gpu_capability=list(torch.cuda.get_device_capability(gpu)),pipeline_class=type(pipe).__name__,
                     scheduler_class=type(pipe.scheduler).__name__,scheduler_config=dict(pipe.scheduler.config),
                     torch_dtype=str(pipe.unet.dtype),cuda_visible_devices=stable.prompt.os.environ.get('CUDA_VISIBLE_DEVICES'))
        driver=stable.subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True)
        runtime['driver_versions']=sorted(set(driver.stdout.splitlines()))
        runtime=stable.compatibility.normalize_default_metadata(runtime,expected)
        if runtime!=expected:raise ValueError('Runtime differs from verified parent')
        runtime_hash=stable.prompt.freeze_runtime(output,runtime)
        fb.validate_background_conditionings(pipe,todo)
        for j in todo:
            start=time.monotonic();path=fb.repo_path(j['image_path'])
            resumed=fb.verified_existing_image(path,tuple(plan['output_size']),stable.spec_for(plan,j))
            if not resumed:
                image=pipe(**{k:j[k] for k in stable.prompt.CONDITIONING},width=plan['output_size'][0],height=plan['output_size'][1],num_inference_steps=plan['inference_steps'],generator=torch.Generator(device='cpu').manual_seed(j['seed'])).images[0]
                fb.save_image_atomic(image,path,stable.spec_for(plan,j))
            added.append(dict(j,sha256=fb.sha256(path),resumed_existing=resumed,seconds=round(time.monotonic()-start,3)))
            print(f'[{len(added)}/{len(todo)}] {j["candidate_id"]}',flush=True)
    finally:
        del pipe;fb.release(None)
    fb.apply_person_screen(base,added,gpu)
    reviews=stable.prompt.completion.read_rows(output/'review.csv')
    reviews=stable.prompt.completion.load_extension().append_review_rows(reviews,added,'v2_source_review_before_admission',fb.REVIEW_FIELDS)
    stable.prompt.completion.require_snapshot(fb,plan['protected_files'])
    stable.prompt.completion.publish(fb,output,dict(plan_sha256=fb.generation_fingerprint(plan),records=old+added,runtime_sha256=runtime_hash,training_use_forbidden=True,git=fb.git_state()),reviews)
    checkpoint_sheet(output,old+added)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','checkpoint','continue','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args();path=fb.repo_path(args.config);config=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(config['base_config']))
    expected=build_plan(config,path,base);output=fb.repo_path(config['output_root'])
    with fb.stage_lock(output,'background_source_expansion'):
        p=output/'plan.json'
        if args.stage=='plan':
            if p.exists() and json.loads(p.read_text())!=expected:raise ValueError('Existing plan differs')
            if not p.exists():fb.write_json(p,expected)
            print(json.dumps(dict(status='planned',total=96,checkpoint=24,remainder=72),indent=2));return
        plan=json.loads(p.read_text());stable.prompt.completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:raise ValueError('Frozen inputs differ')
        stable.prompt.completion.recover_publish(fb,output)
        if args.stage in ['preflight','checkpoint','continue']:
            fb.validate_background_conditionings(stable.prompt.completion.tokenizers_only(fb,base),plan['jobs'])
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:raise ValueError('Person model changed')
        stable.audit(plan,output)
        if args.stage in ['checkpoint','continue']:generate(plan,base,output,args.gpu,args.stage)
        stable.prompt.completion.require_snapshot(fb,plan['protected_files'])
        report=dict(stable.audit(plan,output),stage=args.stage,checkpoint_limit=24,protected_files_unchanged=True)
        fb.write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
