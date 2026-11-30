"""Eight matched baseline/revised-positive candidates for washroom and utility."""
import argparse
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import expand_fb2048_background_sources as expansion

stable=expansion.stable
fb=stable.fb
DEFAULT_CONFIG=fb.REPO_ROOT/'configs/generation/fb2048_missing_scenes_prompt_v1.yaml'


def validate_schedule(jobs,references):
    if len(jobs)!=8 or {j['scene_name'] for j in jobs}!={'cell_wash_area','maintenance_service_area'}:
        raise ValueError('Requires eight candidates in exactly two deficient scenes')
    groups={}
    for j in jobs:groups.setdefault((j['scene_name'],j['seed']),{})[j['arm']]=j
    if len(groups)!=4 or Counter(k[0] for k in groups)!=Counter(cell_wash_area=2,maintenance_service_area=2):
        raise ValueError('Two matched unused seeds per scene required')
    for (scene,seed),arms in groups.items():
        if set(arms)!={'baseline','positive_bundle_rewrite'}:raise ValueError('Each seed needs both arms')
        old=references[scene]
        if any(arms['baseline'][k]!=old[k] for k in stable.prompt.CONDITIONING):raise ValueError('Baseline must preserve original conditioning')
        if any(arms['positive_bundle_rewrite'][k]!=old[k] for k in ['negative_prompt','negative_prompt_2','guidance_scale']):
            raise ValueError('Negative text/guidance cannot change with positive rewrite')
        if not any(arms['positive_bundle_rewrite'][k]!=old[k] for k in ['prompt','prompt_2']):raise ValueError('Positive variant must differ')


def build_plan(config,path,base):
    if config['training_use_forbidden'] is not True or base['production']['locked'] is not True:
        raise ValueError('Diagnostic only; production locked')
    parent=fb.repo_path(config['parent_output']);expansion.verify_closed(parent)
    checkpoint=fb.repo_path(config['checkpoint_output'])
    cp=json.loads((checkpoint/'plan.json').read_text());expansion.require_checkpoint(cp,checkpoint)
    references={r['scene_name']:r for r in json.loads(fb.repo_path(config['reference_recipes']).read_text())['records']}
    validate_schedule(config['jobs'],references)
    state,protected=stable.prompt.layout.source_state(fb,config,base)
    output=fb.repo_path(config['output_root']).resolve()
    if output.parent!=fb.repo_path(base['output_root']).resolve() or output.name!=config['experiment_id']:
        raise ValueError('Missing-scene output must be isolated')
    jobs=[]
    for j in config['jobs']:
        ref=references[j['scene_name']]
        jobs.append(dict(j,class_id=ref['class_id'],class_name=ref['class_name'],
                         pair_id=f"{j['scene_name']}_{j['seed']}",source_experiment_id=config['experiment_id'],
                         source_parent_candidate_id=j['candidate_id'],prompt_recipe_parent_id=ref['candidate_id'],
                         image_path=str((output/'images'/f"{j['candidate_id']}.png").relative_to(fb.REPO_ROOT))))
    if {j['seed'] for j in jobs}&stable.reserved_seeds(fb.repo_path(base['output_root']),output):raise ValueError('Seed collision')
    runtime=json.loads((parent/'runtime.json').read_text());versions={n:importlib.metadata.version(n) for n in ['diffusers','transformers','torch','Pillow']}
    parent_plan=json.loads((parent/'plan.json').read_text())
    if versions!=runtime['software_versions'] or base['output_size']!=parent_plan['output_size'] or base['inference_steps']!=parent_plan['inference_steps']:
        raise ValueError('Software/size/steps differ from verified reference')
    for file in [path,fb.DEFAULT_CONFIG,fb.repo_path(base['models_config']),fb.repo_path(base['scene_policy']),
                 fb.repo_path(config['source_inventory']),fb.repo_path(config['reference_recipes']),Path(__file__),
                 Path(expansion.__file__),Path(stable.__file__),Path(stable.prompt.__file__),Path(stable.compatibility.__file__),
                 Path(stable.prompt.layout.__file__),Path(stable.prompt.completion.__file__),Path(stable.prompt.scoped.__file__),
                 Path(fb.__file__),fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py'),
                 fb.repo_path('src/maintenance/audit_closed_fb2048_trial.py'),fb.repo_path('src/maintenance/audit_fb2048_sources.py'),
                 checkpoint/'checkpoint_review.csv',checkpoint/'checkpoint_decision.json']:
        protected[str(file.relative_to(fb.REPO_ROOT))]=fb.sha256(file)
    # Freeze only checkpoint images, so later approved background additions do not
    # invalidate this independent diagnostic's source evidence.
    for r in json.loads((checkpoint/'manifest.json').read_text())['records']:
        if r['phase']=='checkpoint':protected[r['image_path']]=r['sha256']
    protected.update(stable.prompt.completion.snapshot(fb,parent))
    return dict(experiment_id=config['experiment_id'],policy_id=config['policy_id'],jobs=jobs,protected_files=protected,
                source_state=state,frozen_runtime=runtime,software_versions=versions,output_size=base['output_size'],
                inference_steps=base['inference_steps'],training_use_forbidden=True,target_test_used=False,
                interpretation='Combined positive-encoder rewrite with unchanged negatives/guidance; two new seeds/scene, not separate encoder-effect attribution. At most one arm per matched seed may enter the source bank.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','generate','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args();path=fb.repo_path(args.config);config=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(config['base_config']))
    expected=build_plan(config,path,base);output=fb.repo_path(config['output_root'])
    with fb.stage_lock(output,'missing_scene_prompt'):
        p=output/'plan.json'
        if args.stage=='plan':
            if p.exists() and json.loads(p.read_text())!=expected:raise ValueError('Existing plan differs')
            if not p.exists():fb.write_json(p,expected)
            print(json.dumps(dict(status='planned',images=8,scenes=2,pairs=4),indent=2));return
        plan=json.loads(p.read_text());stable.prompt.completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:raise ValueError('Frozen inputs changed')
        stable.prompt.completion.recover_publish(fb,output)
        if args.stage in ['preflight','generate']:
            fb.validate_background_conditionings(stable.prompt.completion.tokenizers_only(fb,base),plan['jobs'])
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:raise ValueError('Person model changed')
        stable.audit(plan,output)
        if args.stage=='generate':stable.generate(plan,base,output,args.gpu)
        stable.prompt.completion.require_snapshot(fb,plan['protected_files'])
        result=dict(stable.audit(plan,output),stage=args.stage,protected_sources_unchanged=True)
        fb.write_json(output/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
