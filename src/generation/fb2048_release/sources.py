"""Frozen finite source batch, pinned SAM3, and a manual source-review boundary."""
from __future__ import annotations

import csv
import importlib.metadata
import json
import math
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

import pilot_fb2048_background_prompts as prompt
import pilot_fb2048_background_stability as stability
import segment_fb2048_additional_foregrounds as segmentation
import generate_sdxl_fb2048_controlled_retries as controlled

fb=prompt.fb
DEFAULT_CONFIG=fb.REPO_ROOT/'configs/generation/fb2048_final_reuse_v1.yaml'
FIELDS=['kind','candidate_id','class_id','class_name','scene_name','image_path','sha256','mask_path','mask_sha256','rgba_path','rgba_sha256','review_status','identity_correct','mask_correct','target_free','no_human','photorealistic','support_type','support_x1','support_y1','support_x2','support_y2','support_width_m','auto_person_detected','notes']


def load(config_path):
    path=fb.repo_path(config_path);c=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(c['base_config']))
    if (c['policy_id']!='fb2048_source_reuse_release_v1' or c['source_reuse_allowed'] is not True
            or c['final_images']!=2048 or c['images_per_class']!=128 or c['minimum_foregrounds_per_class']<8
            or c['minimum_backgrounds']<128 or c['minimum_backgrounds_per_scene']<8
            or base['production']['locked'] is not True
            or c['maximum_pair_reuse'] not in [1,2]
            or c['release']['automatic_training'] is not False
            or c['release']['training_requires_explicit_user_approval'] is not True
            or c['release']['training_use_forbidden_until_review'] is not True
            or c['release']['target_test_used'] is not False):
        raise ValueError('Invalid source-reuse release protocol')
    output=fb.repo_path(c['output_root'])
    if output.is_symlink() or output.resolve().parent!=fb.repo_path(base['output_root']).resolve() or not output.name.startswith('final_reuse_'):
        raise ValueError('Output must be an isolated final_reuse version')
    return path,c,base,output


def schedule(c,catalog,scenes):
    counts=Counter(r['scene_name'] for r in catalog['backgrounds'])
    need={s:max(0,c['minimum_backgrounds_per_scene']-counts[s]) for s in scenes['scene_families']}
    tabletop=sum(r['scene_name']=='cell_sleeping_area' and r['support_type']=='tabletop' for r in catalog['backgrounds'])
    need['cell_sleeping_area']=max(need['cell_sleeping_area'],c['minimum_sleep_tabletop_backgrounds']-tabletop)
    while len(catalog['backgrounds'])+sum(need.values())<c['minimum_backgrounds']:
        scene=min(need,key=lambda s:(counts[s]+need[s],s));need[scene]+=1
    explicit=c.get('background_candidate_counts')
    if explicit is not None:
        if not isinstance(explicit,dict) or set(explicit)-set(need) or any(type(n) is not int or n<0 for n in explicit.values()):
            raise ValueError('Background candidate counts must be nonnegative integers for known scenes')
        if any(explicit.get(scene,0)<gap for scene,gap in need.items()):
            raise ValueError('Explicit background batch cannot undershoot nominal source deficits')
    jobs=[]
    for scene,deficit in need.items():
        if explicit is None:
            if not deficit:continue
            multiplier=c['washroom_candidate_multiplier'] if scene=='cell_wash_area' else c['background_candidate_multiplier']
            n=max(c['minimum_candidates_per_deficit'],math.ceil(deficit*multiplier))
        else:n=explicit.get(scene,0)
        if not n:continue
        recipe=catalog['background_profiles'][scene]
        for i in range(n):
            jobs.append(dict(candidate_id=f'release_bg_{scene}_{i:03d}',kind='background',scene_name=scene,class_id=-1,class_name='',
                             requested_support_type='tabletop',engine='base',recipe_parent_id=recipe['candidate_id'],
                             **{k:recipe[k] for k in prompt.CONDITIONING}))
    fcount=Counter(int(r['class_id']) for r in catalog['foregrounds']);deficits={i:max(0,c['minimum_foregrounds_per_class']-fcount[i]) for i in range(16)}
    for class_id,deficit in deficits.items():
        if not deficit:continue
        pool=[r for r in catalog['foregrounds'] if int(r['class_id'])==class_id]
        controlled_pool=[r for r in pool if r['recipe'].get('controlled_retry')]
        if class_id in [2,3,8,12] and controlled_pool:pool=controlled_pool
        multiplier=c['aerosol_candidate_multiplier'] if class_id==11 else c['foreground_candidate_multiplier']
        n=max(c['minimum_candidates_per_deficit'],math.ceil(deficit*multiplier))
        for i in range(n):
            r=pool[i%len(pool)];recipe=r['recipe'];job=dict(candidate_id=f'release_fg_c{class_id:02d}_{i:03d}',kind='foreground',class_id=class_id,class_name=r['class_name'],scene_name='',
              engine='control' if recipe.get('controlled_retry') else 'base',recipe_parent_id=r['candidate_id'],
              prompt=recipe['prompt'],prompt_2=recipe.get('prompt_2',recipe['prompt']),negative_prompt=recipe['negative_prompt'],negative_prompt_2=recipe.get('negative_prompt_2',recipe['negative_prompt']),guidance_scale=recipe['guidance_scale'])
            if job['engine']=='control':
                if recipe.get('real_pixels_reused') is not False:raise ValueError('Only synthetic control pixels permitted')
                job.update(control_path=recipe['control_path'],control_sha256=recipe['control_sha256'],controlnet_conditioning_scale=recipe['controlnet_conditioning_scale'])
            jobs.append(job)
    for i,j in enumerate(jobs):j['seed']=int(c['seed'])+i
    # JSON object keys are strings. Keep the regenerated and saved plans equal.
    return jobs,dict(background_needs=need,foreground_needs={str(cid): gap for cid, gap in deficits.items()},
                     existing_usable_cutouts=sum(fcount.values()),existing_background_quality_candidates=len(catalog['backgrounds']))


def build_plan(path,c,base,output):
    if output.resolve().parent!=fb.repo_path(base['output_root']).resolve():raise ValueError('Release output must be an isolated sibling')
    catalog=json.loads(fb.repo_path(c['source_catalog']).read_text());scenes=fb.load_yaml(fb.repo_path(base['scene_policy']))
    jobs,summary=schedule(c,catalog,scenes)
    if {j['seed'] for j in jobs}&stability.reserved_seeds(fb.repo_path(base['output_root']),output.resolve()):raise ValueError('Source seeds collide with existing/pruned data')
    protected={}
    for r in catalog['backgrounds']+catalog['foregrounds']+[catalog['repair_foreground']]:
        protected[r['image_path']]=r['sha256']
        for k in ['mask','rgba']:
            if k+'_path' in r:protected[r[k+'_path']]=r[k+'_sha256']
    for j in jobs:
        j['image_path']=str((output/'raw'/f"{j['candidate_id']}.png").relative_to(fb.REPO_ROOT))
        if j['engine']=='control':protected[j['control_path']]=j['control_sha256']
    for p in [path,fb.repo_path(c['source_catalog']),fb.DEFAULT_CONFIG,fb.repo_path(base['models_config']),fb.repo_path(base['scene_policy']),
              Path(__file__),Path(__file__).parent/'__init__.py',Path(__file__).parent/'compose.py',Path(__file__).parent/'degradation.py',
              fb.repo_path(c['light_degradation_policy']),fb.repo_path('src/augmentation/derive_fb_light_degradation.py'),
              fb.repo_path('src/augmentation/generate_copypaste_dataset.py'),fb.repo_path('src/generation/run_fb2048_final_pipeline.py'),
              Path(fb.__file__),Path(prompt.__file__),Path(prompt.completion.__file__),Path(prompt.scoped.__file__),Path(controlled.__file__),
              Path(segmentation.__file__),fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py')]:
        protected[str(p.relative_to(fb.REPO_ROOT))]=fb.sha256(p)
    prompt.completion.require_snapshot(fb,protected)
    _,model_files=segmentation.model_snapshot(json.loads(json.dumps(base['segmentation'])),c['model_revision_sam3'])
    return dict(policy_id=c['policy_id'],config=c,catalog=catalog,jobs=jobs,summary=summary,protected_files=protected,
                model_files_sam3=model_files,model_revision_sam3=c['model_revision_sam3'],output_size=base['output_size'],steps=base['inference_steps'],
                software_versions={k:importlib.metadata.version(k) for k in ['torch','diffusers','transformers','Pillow']},
                training_authorization_required=True,automatic_training=False,training_use_forbidden=True,target_test_used=False)


def spec(plan,j):return dict(plan_sha256=fb.generation_fingerprint(plan),job=j)


def raw_records(plan,output):
    p=output/'raw_manifest.json';rows=json.loads(p.read_text())['records'] if p.exists() else []
    jobs={j['candidate_id']:j for j in plan['jobs']}
    if p.exists() and json.loads(p.read_text())['plan_sha256']!=fb.generation_fingerprint(plan):raise ValueError('Raw plan changed')
    if len({r['candidate_id'] for r in rows})!=len(rows):raise ValueError('Duplicate raw IDs')
    for r in rows:
        j=jobs[r['candidate_id']]
        if type(r.get('auto_person_detected')) is not bool:raise ValueError('Missing person-screen result')
        if any(r.get(k)!=v for k,v in j.items()) or fb.sha256(fb.repo_path(r['image_path']))!=r['sha256']:raise ValueError('Raw source changed')
        fb.verified_existing_image(fb.repo_path(r['image_path']),tuple(plan['output_size']),spec(plan,j))
    return rows


def generate(plan,base,output,gpu):
    prompt.scoped.generation_context(fb,plan)
    rows=raw_records(plan,output);known={r['candidate_id'] for r in rows}
    todo=[j for j in plan['jobs'] if j['candidate_id'] not in known]
    if not todo:return rows
    if not torch.cuda.is_available() or not 0<=gpu<torch.cuda.device_count():raise RuntimeError('CUDA unavailable; run this job on the GPU host')
    runtime=dict(gpu_name=torch.cuda.get_device_name(gpu),logical_gpu=gpu,cuda=torch.version.cuda,software_versions=plan['software_versions'])
    prompt.freeze_runtime(output,runtime)
    for engine in ['base','control']:
        subset=[j for j in todo if j['engine']==engine]
        if not subset:continue
        models=fb.load_yaml(fb.repo_path(base['models_config']))
        pipe=fb.load_base_pipeline(models,gpu) if engine=='base' else controlled.load_control_pipeline(models,gpu)
        try:
            fb.validate_background_conditionings(pipe,subset)
            for index,j in enumerate(subset):
                path=fb.repo_path(j['image_path'])
                if not fb.verified_existing_image(path,tuple(plan['output_size']),spec(plan,j)):
                    args={k:j[k] for k in prompt.CONDITIONING}
                    if engine=='control':
                        with Image.open(fb.repo_path(j['control_path'])) as im:args.update(image=im.convert('RGB'),controlnet_conditioning_scale=j['controlnet_conditioning_scale'])
                    image=pipe(**args,width=plan['output_size'][0],height=plan['output_size'][1],num_inference_steps=plan['steps'],generator=torch.Generator(device='cpu').manual_seed(j['seed'])).images[0]
                    fb.save_image_atomic(image,path,spec(plan,j))
                # Screen each completed item before publishing its resumable receipt.
                r=dict(j,sha256=fb.sha256(path));fb.apply_person_screen(base,[r],gpu)
                rows.append(r);fb.write_json(output/'raw_manifest.json',dict(plan_sha256=fb.generation_fingerprint(plan),records=rows,training_use_forbidden=True))
                print(f'[{engine} {index+1}/{len(subset)}] {j["candidate_id"]}',flush=True)
        finally:
            del pipe;fb.release(None)
    prompt.completion.require_snapshot(fb,plan['protected_files'])
    return rows


def segment(plan,base,output,gpu):
    raw=raw_records(plan,output)
    if len(raw)!=len(plan['jobs']):raise ValueError('Complete raw source batch before segmentation')
    repair=plan['catalog']['repair_foreground']
    jobs=[dict(candidate_id=r['candidate_id'],class_id=r['class_id'],class_name=r['class_name'],image_path=r['image_path'],sha256=r['sha256']) for r in raw if r['kind']=='foreground' and not r['auto_person_detected']]
    jobs.append(dict(candidate_id='release_repair_fg_c07_0051',class_id=7,class_name='Cigarettes',image_path=repair['image_path'],sha256=repair['sha256']))
    settings=json.loads(json.dumps(base['segmentation']));settings['class_text_prompts']['7']='a cigarette package'
    mask_plan=dict(jobs=jobs,settings=settings,model_revision=plan['model_revision_sam3'],protected_files=dict(plan['protected_files']),model_files=plan['model_files_sam3'],
                   software_versions=plan['software_versions'],training_use_forbidden=True)
    mask_plan['protected_files'].update({j['image_path']:j['sha256'] for j in jobs})
    mask_root=output/'masks';mask_root.mkdir(exist_ok=True)
    p=mask_root/'plan.json'
    if p.exists() and json.loads(p.read_text())!=mask_plan:raise ValueError('Pinned mask schedule differs')
    if not p.exists():fb.write_json(p,mask_plan)
    return segmentation.segment(mask_plan,mask_root,gpu)


def write_reviews(plan,output):
    rows=[]
    for r in plan['catalog']['backgrounds']:
        row=dict(kind='background',**{k:r[k] for k in ['candidate_id','scene_name','image_path','sha256']},review_status=r['review_status'],target_free='yes',no_human='yes',photorealistic='yes',support_type=r['support_type'],support_width_m=.5,notes=r['notes'])
        if r['support_xyxy']:row.update(dict(zip(['support_x1','support_y1','support_x2','support_y2'],r['support_xyxy'])))
        rows.append(row)
    for r in plan['catalog']['foregrounds']:
        rows.append(dict(kind='foreground',**{k:r[k] for k in ['candidate_id','class_id','class_name','image_path','sha256','mask_path','mask_sha256','rgba_path','rgba_sha256']},review_status='accepted',identity_correct='yes',mask_correct='yes',no_human='yes',photorealistic='yes',notes=r['notes']))
    raw=raw_records(plan,output);mask_manifest=output/'masks/manifest.json'
    masks={r['candidate_id']:r for r in json.loads(mask_manifest.read_text())['records']} if mask_manifest.exists() else {}
    for r in raw:
        row=dict(kind=r['kind'],**{k:r[k] for k in ['candidate_id','class_id','class_name','scene_name','image_path','sha256']},auto_person_detected=str(r['auto_person_detected']).lower(),review_status='rejected' if r['auto_person_detected'] else 'pending',notes='New source requires visual review; requested surface/identity is not observed truth.')
        if r['candidate_id'] in masks:
            m=masks[r['candidate_id']];row.update({k:m[k] for k in ['mask_path','mask_sha256','rgba_path','rgba_sha256']})
            if not m['automatic_geometry_valid']:row['notes']='Mask geometry warning; inspect/repair before acceptance.'
        rows.append(row)
    if 'release_repair_fg_c07_0051' in masks:
        m=masks['release_repair_fg_c07_0051'];rows.append(dict(kind='foreground',candidate_id=m['candidate_id'],class_id=7,class_name='Cigarettes',image_path=m['source_path'],sha256=m['source_sha256'],review_status='pending',notes='Alternate-text repair of old empty mask; requires review.',**{k:m[k] for k in ['mask_path','mask_sha256','rgba_path','rgba_sha256']}))
    p=output/'source_review.csv';previous_rows=prompt.completion.read_rows(p)
    old={r['candidate_id']:r for r in previous_rows}
    if len(old)!=len(previous_rows):raise ValueError('Duplicate source review IDs')
    if not set(old)<={r['candidate_id'] for r in rows}:raise ValueError('Source review contains unknown IDs')
    for i,r in enumerate(rows):
        if r['candidate_id'] in old:
            previous=old[r['candidate_id']]
            for k in ['kind','image_path','sha256','class_id','class_name','scene_name','mask_path','mask_sha256','rgba_path','rgba_sha256','auto_person_detected']:
                if previous.get(k,'') and previous[k]!=str(r.get(k,'')):raise ValueError('Source review provenance changed')
            merged=dict(r);merged.update({k:v for k,v in previous.items() if v!=''});rows[i]=merged
    temp=p.with_suffix('.csv.partial')
    with temp.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=FIELDS,lineterminator='\n');w.writeheader();w.writerows({k:r.get(k,'') for k in FIELDS} for r in rows)
    temp.replace(p)
    # Contact sheets remain review artifacts, not acceptance decisions.
    ext=prompt.completion.load_extension()
    for kind in ['background','foreground']:
        group=[r for r in raw if r['kind']==kind]
        for i in range(0,len(group),16):ext.save_retry_sheet(group[i:i+16],output/'review_sheets'/f'{kind}_{i//16:02d}.jpg')
    return rows


def run(args):
    path,c,base,output=load(args.config);expected=build_plan(path,c,base,output)
    with fb.stage_lock(output,'fb2048_release_pipeline'):
        p=output/'source_plan.json'
        if p.exists() and json.loads(p.read_text())!=expected:raise ValueError('Frozen release source plan differs; create a new version')
        if not p.exists():
            if args.stage not in ['plan','preflight','all']:raise FileNotFoundError('Prepare the source plan first')
            fb.write_json(p,expected)
        plan=json.loads(p.read_text());prompt.completion.require_snapshot(fb,plan['protected_files'])
        if args.stage in ['preflight','all','generate-sources']:
            fb.validate_background_conditionings(prompt.completion.tokenizers_only(fb,base),plan['jobs'])
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:raise ValueError('Person-screen model changed')
        if args.stage in ['all','generate-sources']:generate(plan,base,output,args.gpu)
        if args.stage in ['all','segment']:segment(plan,base,output,args.gpu)
        rows=write_reviews(plan,output)
        prompt.completion.require_snapshot(fb,plan['protected_files'])
        report=dict(stage=args.stage,planned_raw_sources=len(plan['jobs']),planned_by_kind=dict(Counter(j['kind'] for j in plan['jobs'])),
                    generated=len(raw_records(plan,output)),review_counts=dict(Counter(r['review_status'] for r in rows)),summary=plan['summary'],source_review=str(output/'source_review.csv'),
                    status='pending_source_review',training_use_forbidden=True,automatic_training=False)
        fb.write_json(output/'source_status.json',report);print(json.dumps(report,indent=2))
