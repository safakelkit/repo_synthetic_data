"""Paired scene/support diagnostic: identical prompts/seeds, Canny off versus on.

Existing reviewed sources are read-only inputs to the eligibility audit. All
control pixels are procedural; generated candidates are isolated and review-gated.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import importlib.metadata
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT=Path(__file__).resolve().parents[2]
DEFAULT_CONFIG=REPO_ROOT/'configs/generation/fb2048_background_layout_pilot_v1.yaml'
EXTRA_FIELDS=['scene_valid','surface_geometry_valid','fixture_evidence']


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,REPO_ROOT/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def helpers():
    completion=load_module('layout_completion','src/generation/complete_fb2048_backgrounds.py')
    fb=completion.load_core()
    controlled=load_module('layout_controlled','src/generation/generate_sdxl_fb2048_controlled_retries.py')
    scoped=load_module('layout_scoped','src/generation/retry_fb2048_background_scenes.py')
    return completion,fb,controlled,scoped


def render_layout(layout,size,thresholds):
    width,height=size
    vertices=np.array(layout['tabletop_xy'],np.int32)
    if vertices.shape!=(4,2) or not cv2.isContourConvex(vertices):
        raise ValueError('Tabletop must be a convex four-corner polygon')
    if np.any(vertices<0) or np.any(vertices[:,0]>=width) or np.any(vertices[:,1]>=height):
        raise ValueError('Tabletop extends outside the canvas')
    mask=np.zeros((height,width),np.uint8);cv2.fillConvexPoly(mask,vertices,255)
    bbox=layout['proposed_support_xyxy']
    x1,y1,x2,y2=[round(v*s) for v,s in zip(bbox,[width,height,width,height])]
    if not (0<=x1<x2<=width and 0<=y1<y2<=height) or x2-x1<0.3*width or y2-y1<0.12*height:
        raise ValueError('Proposed support needs substantial visible width and depth')
    interior=cv2.erode(mask,np.ones((17,17),np.uint8))
    if not np.all(interior[y1:y2,x1:x2]==255):
        raise ValueError('Proposed support rectangle is outside the inset tabletop')
    plate=np.full((height,width),105,np.uint8)
    # Front fascia/legs make this a worktable cue rather than a floating rectangle.
    left,right=vertices[3],vertices[2]
    cv2.fillConvexPoly(plate,np.array([left,right,right+[0,20],left+[0,20]],np.int32),125)
    for point in [left,right]:
        foot=(int(np.clip(point[0],10,width-11)),height-8)
        cv2.line(plate,tuple(point),foot,70,13)
    cv2.fillConvexPoly(plate,vertices,190)
    edges=cv2.Canny(plate,*map(int,thresholds))
    return Image.fromarray(np.repeat(edges[:,:,None],3,axis=2)),Image.fromarray(mask),Image.fromarray(np.repeat(plate[:,:,None],3,axis=2))


def source_state(fb,config,base):
    root=fb.repo_path(base['output_root']);protected={}
    inventory=json.loads(fb.repo_path(config['source_inventory']).read_text())
    registry=load_module('layout_registered_sources','src/maintenance/audit_fb2048_sources.py')
    backgrounds=registry.background_records(fb,base,inventory)
    foreground_dir=root/'pilot/foregrounds'
    foregrounds=fb.accepted_records(foreground_dir/'manifest.json',foreground_dir/'source_quality_review.csv',base['quality_gates']['required_manual_checks']['foregrounds'])
    fb.require_manifest_hashes(foregrounds,'image_path','sha256','registered foreground bank')
    pools=inventory.get('background_pools',registry.default_background_pools(base))
    metadata=[fb.repo_path(pool[key]) for pool in pools for key in ['manifest','review']]
    metadata.extend([foreground_dir/'manifest.json',foreground_dir/'source_quality_review.csv'])
    for path in metadata:protected[str(path.relative_to(REPO_ROOT))]=fb.sha256(path)
    for row in backgrounds+foregrounds:protected[row['image_path']]=row['sha256']
    fb.require_foreground_gate_before_backgrounds(base,{'accepted_foregrounds_per_class':1},root/'pilot')
    # Preserve the exact existing selections/masks and accepted composition provenance.
    for directory in ['pilot/segmented_foregrounds','pilot/final_placement_v3','pilot/final_placement_v4','pilot/reproductions']:
        for path in sorted((root/directory).rglob('*')):
            if path.is_file():protected[str(path.relative_to(REPO_ROOT))]=fb.sha256(path)
    selection=root/'pilot/foregrounds/review.csv';protected[str(selection.relative_to(REPO_ROOT))]=fb.sha256(selection)
    eligible=[]
    for row in backgrounds:
        try:fb.reviewed_support_bbox(row,*base['output_size']);eligible.append(row)
        except ValueError:pass # Legacy frozen pilot support is recorded separately in the inventory.
    scenes=fb.load_yaml(fb.repo_path(base['scene_policy']))
    counts=Counter((int(r['class_id']),r['scene_name']) for r in eligible)
    pairs=[dict(class_id=int(c),scene_name=s,missing=max(0,2-counts[(int(c),s)])) for c,ss in scenes['class_to_scene_families'].items() for s in ss]
    inventory=json.loads(fb.repo_path(config['source_inventory']).read_text())
    if (len(backgrounds),len(foregrounds),sum(p['missing'] for p in pairs))!=(inventory['retained_backgrounds'],inventory['retained_foregrounds'],inventory['background_missing_slots']):
        raise ValueError('Active sources differ from the reviewed inventory; refresh it before planning')
    return dict(backgrounds=len(backgrounds),foregrounds=len(foregrounds),remaining_slots=sum(p['missing'] for p in pairs),pairs=pairs,background_source_records=[{k:r[k] for k in ['candidate_id','image_path','sha256','seed']} for r in backgrounds]),protected


def build_plan(fb,config,path,base):
    ctl=config['control']
    if config['status']!='diagnostic_only' or ctl['source_pixels']!='procedural_geometry_only':
        raise ValueError('This runner requires an isolated procedural diagnostic')
    if not (0<float(ctl['conditioning_scale'])<=1.5 and 0<=float(ctl['guidance_start'])<float(ctl['guidance_end'])<=1):
        raise ValueError('Invalid control strength or step interval')
    if base['production']['locked'] is not True or base['training_use_forbidden'] is not True:
        raise ValueError('Production must remain locked')
    state,protected=source_state(fb,config,base)
    root=fb.repo_path(base['output_root']).resolve();output=fb.repo_path(config['output_root']).resolve()
    if output.parent!=root or output.name!=config['experiment_id']:
        raise ValueError('Diagnostic output must be its own sibling of the source pools')
    scenes=fb.load_yaml(fb.repo_path(base['scene_policy']))
    if set(config['scenes'])!=set(scenes['scene_families']):raise ValueError('Diagnostic must cover every scene')
    jobs=[];pairs=[]
    for index,(scene,recipe) in enumerate(config['scenes'].items()):
        matching=[p for p in state['pairs'] if p['scene_name']==scene and p['missing']>0]
        if not matching:raise ValueError(f'No remaining assigned slot for scene {scene}')
        class_id=matching[0]['class_id'];layout=config['layouts'][recipe['layout']]
        render_layout(layout,base['output_size'],config['control']['canny_thresholds'])
        values=dict(context=recipe['context'],material=recipe['material'])
        for arm in ['uncontrolled','tabletop_canny']:
            cid=f"bg_layout_{index:02d}_c{class_id:02d}_{arm}"
            jobs.append(dict(candidate_id=cid,pair_id=f'layout_pair_{index:02d}',arm=arm,class_id=class_id,class_name=scenes['class_policy']['names'][class_id],scene_name=scene,seed=int(config['seed'])+index,prompt=config['prompt_template'].format(**values),prompt_2=config['prompt_2_template'].format(**values),negative_prompt=config['negative_prompt'],negative_prompt_2=config['negative_prompt_2'],guidance_scale=4.6,controlnet_conditioning_scale=0.0 if arm=='uncontrolled' else float(config['control']['conditioning_scale']),control_guidance_start=float(config['control']['guidance_start']),control_guidance_end=float(config['control']['guidance_end']),layout_name=recipe['layout'],required_fixture_evidence=recipe['required_fixture_evidence'],proposed_support_xyxy=layout['proposed_support_xyxy'],image_path=str((output/'images'/f'{cid}.png').relative_to(REPO_ROOT)),control_path=str((output/'controls'/f'{recipe["layout"]}.png').relative_to(REPO_ROOT))))
        pairs.append(dict(class_id=class_id,scene_name=scene))
    existing_seeds={r['seed'] for r in state.get('background_source_records',[])}
    if existing_seeds & {j['seed'] for j in jobs}:raise ValueError('Diagnostic seeds overlap existing backgrounds')
    for item in [path,fb.repo_path(config['base_config']),fb.repo_path(base['models_config']),fb.repo_path(base['scene_policy']),fb.repo_path(config['source_inventory']),Path(__file__),REPO_ROOT/'src/generation/run_sdxl_fb2048_pipeline.py',REPO_ROOT/'src/generation/complete_fb2048_backgrounds.py',REPO_ROOT/'src/generation/generate_sdxl_fb2048_controlled_retries.py',REPO_ROOT/'src/generation/extend_sdxl_fb2048_candidates.py',REPO_ROOT/'src/generation/retry_fb2048_background_scenes.py',REPO_ROOT/'src/maintenance/audit_fb2048_sources.py']:
        protected[str(item.relative_to(REPO_ROOT))]=fb.sha256(item)
    return dict(format_version=1,completion_id=config['experiment_id'],experiment_id=config['experiment_id'],status='paired_diagnostic_not_a_release',software_versions={n:importlib.metadata.version(n) for n in ['diffusers','transformers','torch','Pillow']},source_state=state,protected_files=protected,output_root=str(output.relative_to(REPO_ROOT)),pairs=pairs,jobs=jobs,candidates=len(jobs),output_size=base['output_size'],inference_steps=base['inference_steps'],control=config['control'],layouts=config['layouts'],acceptance=config['acceptance'],training_use_forbidden=True,production_locked=True,paired_seed_correlation_note='Same-prompt same-seed arms are development pairs, not independent source instances. At most one may enter a later final release after review.')


def prepare_controls(fb,plan,output):
    for name,layout in plan['layouts'].items():
        edge,mask,plate=render_layout(layout,plan['output_size'],plan['control']['canny_thresholds'])
        for folder,image in [('controls',edge),('proposed_surface_masks',mask),('layout_diagrams',plate)]:
            path=output/folder/f'{name}.png'
            if path.exists():
                with Image.open(path) as existing:
                    if not np.array_equal(np.asarray(existing),np.asarray(image)):
                        raise ValueError(f'Control artifact changed: {path}')
            else:fb.save_image_atomic(image,path)


def spec_for(fb,plan,job):
    return dict(**job,plan_sha256=fb.generation_fingerprint(plan),control_sha256=fb.sha256(fb.repo_path(job['control_path'])),size=plan['output_size'],steps=plan['inference_steps'])


def audit(fb,completion,plan,output,base):
    path=output/'manifest.json';review=output/'review.csv'
    if path.exists()!=review.exists():raise ValueError('Incomplete candidate manifest/review publication')
    m=json.loads(path.read_text()) if path.exists() else {};records=m.get('records',[]);jobs={j['candidate_id']:j for j in plan['jobs']}
    if m and m['plan_sha256']!=fb.generation_fingerprint(plan):raise ValueError('Candidate plan provenance changed')
    if len({r['candidate_id'] for r in records})!=len(records):raise ValueError('Duplicate candidate IDs')
    for row in records:
        job=jobs[row['candidate_id']]
        if any(row.get(k)!=v for k,v in job.items()):raise ValueError('Candidate metadata changed')
        image=fb.repo_path(row['image_path'])
        if fb.sha256(image)!=row['sha256'] or 'auto_person_detected' not in row:raise ValueError('Image hash/screening metadata mismatch')
        fb.verified_existing_image(image,tuple(plan['output_size']),spec_for(fb,plan,job))
    required=base['quality_gates']['required_manual_checks']['backgrounds']+['scene_valid','surface_geometry_valid']
    accepted=fb.accepted_records(path,review,required) if path.exists() else []
    for row in accepted:
        fb.reviewed_support_bbox(row,*plan['output_size'])
        if not row['review'].get('fixture_evidence','').strip():
            raise ValueError('Accepted scene needs observed fixture evidence')
    rows=completion.read_rows(review);pair_results={}
    for job in plan['jobs']:
        row=next((r for r in rows if r['candidate_id']==job['candidate_id']),None)
        pair_results.setdefault(job['pair_id'],{'scene_name':job['scene_name']})[job['arm']]=row['review_status'] if row else 'not_generated'
    collisions=[]
    if records:
        old_hashes=[(r['candidate_id'],fb.difference_hash(fb.repo_path(r['image_path']))) for r in plan['source_state'].get('background_source_records',[])]
        for row in records:
            value=fb.difference_hash(fb.repo_path(row['image_path']))
            for name,other in old_hashes:
                distance=(value^other).bit_count()
                if distance<=int(base['quality_gates']['perceptual_hash']['background_max_hamming_distance']):
                    collisions.append(dict(left=name,right=row['candidate_id'],hamming_distance=distance))
            old_hashes.append((row['candidate_id'],value))
    gate=review_gate(pair_results,plan['acceptance'])
    return dict(near_duplicates_for_review=collisions,release_selection_required=True,generated=len(records),planned=len(jobs),remaining=len(jobs)-len(records),review_counts=dict(Counter(r['review_status'] for r in rows)),accepted_candidates=len(accepted),paired_scene_results=pair_results,diagnostic_gate=gate,source_backgrounds_unchanged=plan['source_state']['backgrounds'],source_foregrounds_unchanged=plan['source_state']['foregrounds'],training_use_forbidden=True,production_locked=True,note='Planned support masks and edge alignment cannot certify actual scene/support geometry; acceptance requires image review.')


def review_gate(pair_results,settings):
    complete=len(pair_results)==8 and all(p.get(a) in ['accepted','rejected'] for p in pair_results.values() for a in ['uncontrolled','tabletop_canny'])
    controlled=[p['scene_name'] for p in pair_results.values() if p.get('tabletop_canny')=='accepted']
    baseline=sum(p.get('uncontrolled')=='accepted' for p in pair_results.values())
    mandatory=set(settings['mandatory_pass_scenes']).issubset(controlled)
    passed=complete and len(controlled)>=settings['min_controlled_joint_passes'] and len(controlled)-baseline>=settings['min_gain_over_uncontrolled'] and mandatory
    return dict(all_reviews_complete=complete,controlled_joint_passes=len(controlled),uncontrolled_joint_passes=baseline,mandatory_scenes_passed=mandatory,qualified_for_larger_scene_specific_pilot=passed,passing_controlled_scenes=controlled,note='Eight development pairs cannot establish production reliability or detector gains; unresolved scenes remain blocked.')


def generate(fb,completion,controlled,scoped,plan,output,base,gpu,limit):
    import torch
    scoped.generation_context(fb,plan) # Reject dirty runtime inputs, allow unrelated paper edits.
    if not torch.cuda.is_available() or not 0<=gpu<torch.cuda.device_count():raise RuntimeError(f'Logical CUDA device {gpu} unavailable')
    old=json.loads((output/'manifest.json').read_text())['records'] if (output/'manifest.json').exists() else []
    known={r['candidate_id'] for r in old};todo=[j for j in plan['jobs'][:limit] if j['candidate_id'] not in known]
    if not todo:return
    pipe=controlled.load_control_pipeline(fb.load_yaml(fb.repo_path(base['models_config'])),gpu)
    added=[]
    try:
        fb.validate_background_conditionings(pipe,todo)
        for job in todo:
            path=fb.repo_path(job['image_path']);spec=spec_for(fb,plan,job)
            resumed=fb.verified_existing_image(path,tuple(plan['output_size']),spec)
            if not resumed:
                with Image.open(fb.repo_path(job['control_path'])) as control:
                    image=pipe(**{k:job[k] for k in ['prompt','prompt_2','negative_prompt','negative_prompt_2','guidance_scale','controlnet_conditioning_scale','control_guidance_start','control_guidance_end']},image=control.convert('RGB'),width=plan['output_size'][0],height=plan['output_size'][1],num_inference_steps=plan['inference_steps'],generator=torch.Generator(device='cpu').manual_seed(job['seed'])).images[0]
                fb.save_image_atomic(image,path,spec)
            added.append(dict(job,sha256=fb.sha256(path),resumed_existing=resumed))
            print(f'[{len(added)}/{len(todo)}] {job["candidate_id"]}',flush=True)
    finally:
        del pipe;fb.release(None)
    fb.apply_person_screen(base,added,gpu)
    ext=load_module('layout_reviews','src/generation/extend_sdxl_fb2048_candidates.py')
    fields=fb.REVIEW_FIELDS+EXTRA_FIELDS
    rows=completion.read_rows(output/'review.csv')
    rows=ext.append_review_rows(rows,added,'review_scene_and_actual_support_not_the_planned_geometry',fields)
    completion.require_snapshot(fb,plan['protected_files'])
    context=SimpleNamespace(**vars(fb));context.REVIEW_FIELDS=fields
    completion.publish(context,output,dict(records=old+added,plan_sha256=fb.generation_fingerprint(plan),git=fb.git_state(),training_use_forbidden=True),rows)
    for pair in set(r['pair_id'] for r in old+added):
        ext.save_retry_sheet([r for r in old+added if r['pair_id']==pair],output/'review_sheets'/f'{pair}.jpg')


def closed_experiment_audit(fb,completion,output):
    closed=json.loads((output/'experiment_closed.json').read_text())
    completion.require_snapshot(fb,closed['artifact_hashes'])
    report=json.loads((output/'final_diagnostic_audit.json').read_text())
    return dict(report,audit_mode='closed_experiment_artifact_integrity',source_counts_are_at_launch=True,closed_experiment_artifacts_unchanged=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','generate','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--limit',type=int,default=16,help='Even number of candidates, preserving complete off/on pairs')
    args=parser.parse_args()
    if args.limit<2 or args.limit>16 or args.limit%2:parser.error('--limit must be even and between 2 and 16')
    completion,fb,controlled,scoped=helpers();path=fb.repo_path(args.config);config=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(config['base_config']))
    output=fb.repo_path(config['output_root'])
    if (output/'experiment_closed.json').exists():
        if args.stage!='audit':raise RuntimeError('This diagnostic is complete and closed. Use a new versioned config/output and unused seeds for any further experiment.')
        print(json.dumps(closed_experiment_audit(fb,completion,output),indent=2));return
    expected=build_plan(fb,config,path,base)
    with fb.stage_lock(output,'background_layout_pilot'):
        plan_path=output/'plan.json'
        if args.stage=='plan':
            if plan_path.exists() and json.loads(plan_path.read_text())!=expected:raise ValueError('Existing plan differs; refusing overwrite')
            if not plan_path.exists():fb.write_json(plan_path,expected)
            prepare_controls(fb,expected,output)
            print(json.dumps(dict(status='planned',candidates=16,paired_scenes=8,protected_files=len(expected['protected_files']),existing_backgrounds=expected['source_state']['backgrounds'],existing_foregrounds=expected['source_state']['foregrounds']),indent=2));return
        plan=json.loads(plan_path.read_text())
        completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:raise ValueError('Frozen diagnostic plan differs from current inputs')
        prepare_controls(fb,plan,output);completion.recover_publish(fb,output)
        if args.stage in ['preflight','generate']:
            fb.validate_background_conditionings(completion.tokenizers_only(fb,base),plan['jobs'])
            from diffusers import StableDiffusionXLControlNetPipeline
            required={'image','controlnet_conditioning_scale','control_guidance_start','control_guidance_end','prompt_2'}
            if not required.issubset(inspect.signature(StableDiffusionXLControlNetPipeline.__call__).parameters):raise RuntimeError('Installed pipeline lacks required control arguments')
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:raise ValueError('Person-screen model changed')
        audit(fb,completion,plan,output,base)
        if args.stage=='generate':generate(fb,completion,controlled,scoped,plan,output,base,args.gpu,args.limit)
        report=audit(fb,completion,plan,output,base)
        completion.require_snapshot(fb,plan['protected_files']);report.update(stage=args.stage,protected_files_unchanged=True)
        fb.write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
