"""Isolated SAM3 masks for 59 retained sources; preserve the 16 pilot masks.

Each candidate is atomically published with a sidecar, mask, RGBA and comparison
preview. Interrupted manifest publication is recoverable; no visual auto-accept.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from huggingface_hub import snapshot_download

import pilot_fb2048_background_prompts as prompt

fb=prompt.fb
DEFAULT_CONFIG=fb.REPO_ROOT/'configs/generation/fb2048_additional_masks_v1.yaml'


def model_snapshot(settings,revision):
    root=Path(snapshot_download(settings['model_id'],revision=revision,local_files_only=True))
    return root,{str(p.relative_to(root)):fb.sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def build_plan(config,path,base):
    source_plan=json.loads(fb.repo_path(config['source_plan']).read_text())
    settings=json.loads(json.dumps(base['segmentation']))
    if config['training_use_forbidden'] is not True or base['production']['locked'] is not True:
        raise ValueError('Additional masks require locked production')
    if settings!=source_plan['segmentation_settings']:
        raise ValueError('Segmentation settings changed from source plan')
    root=fb.repo_path(base['output_root'])/'pilot'
    fb.require_segmented_source_alignment(base,root)
    foregrounds=fb.accepted_records(root/'foregrounds/manifest.json',root/'foregrounds/source_quality_review.csv',base['quality_gates']['required_manual_checks']['foregrounds'])
    old=json.loads((root/'segmented_foregrounds/manifest.json').read_text())['records']
    selected={r['candidate_id'] for r in old};jobs=source_plan['records']
    if len(old)!=16 or len(jobs)!=59 or {r['candidate_id'] for r in jobs}!={r['candidate_id'] for r in foregrounds}-selected:
        raise ValueError('Additional source set must be exactly 75 retained minus 16 pilot selections')
    source={r['candidate_id']:r for r in foregrounds}
    protected={}
    for j in jobs:
        if any(j[k]!=source[j['candidate_id']][k] for k in ['class_id','class_name','image_path','sha256']):
            raise ValueError('Additional source metadata mismatch')
        protected[j['image_path']]=j['sha256']
    for p in (root/'segmented_foregrounds').rglob('*'):
        if p.is_file():protected[str(p.relative_to(fb.REPO_ROOT))]=fb.sha256(p)
    for p in [root/'foregrounds/manifest.json',root/'foregrounds/review.csv',root/'foregrounds/source_quality_review.csv',
              path,fb.repo_path(config['source_plan']),fb.DEFAULT_CONFIG,Path(__file__),Path(fb.__file__),Path(prompt.__file__),
              Path(prompt.completion.__file__),Path(prompt.scoped.__file__),fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py')]:
        protected[str(p.relative_to(fb.REPO_ROOT))]=fb.sha256(p)
    prompt.completion.require_snapshot(fb,protected)
    output=fb.repo_path(config['output_root']).resolve()
    if output.parent!=fb.repo_path(base['output_root']).resolve() or output.name!=config['experiment_id']:
        raise ValueError('Additional mask output must be isolated from the pilot')
    snapshot,files=model_snapshot(settings,config['model_revision'])
    if snapshot.name!=config['model_revision'] or 'model.safetensors' not in files:
        raise ValueError('Pinned complete SAM3 snapshot required')
    return dict(experiment_id=config['experiment_id'],jobs=jobs,settings=settings,model_revision=config['model_revision'],
                model_files=files,protected_files=protected,preserved_masks=16,training_use_forbidden=True,
                software_versions={n:importlib.metadata.version(n) for n in ['torch','transformers','Pillow','opencv-python']})


def mask_geometry(mask,settings):
    binary=(np.asarray(mask)>0).astype(np.uint8)
    components,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
    original_area=int(binary.sum())
    if components>1:
        largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));binary=(labels==largest).astype(np.uint8)
    ys,xs=np.where(binary>0);h,w=binary.shape;area=float(binary.mean());clearance=int(settings['border_clearance_px'])
    valid=bool(len(xs) and float(settings['min_mask_area_ratio'])<=area<=float(settings['max_mask_area_ratio'])
               and xs.min()>=clearance and ys.min()>=clearance and xs.max()<w-clearance and ys.max()<h-clearance)
    return binary,dict(mask_area_ratio=area,automatic_geometry_valid=valid,
                       discarded_component_fraction=(1-float(binary.sum())/original_area) if original_area else 0.0,
                       empty_mask=not bool(len(xs)))


def publish_item(output,plan,job,rgb,mask,score):
    final=output/'items'/job['candidate_id']
    if final.exists():raise FileExistsError('Refusing to replace a completed mask item')
    binary,geometry=mask_geometry(mask,plan['settings'])
    with tempfile.TemporaryDirectory(prefix='.mask_item_',dir=output) as temporary:
        item=Path(temporary)/'item';item.mkdir()
        spec=dict(plan_sha256=fb.generation_fingerprint(plan),source_sha256=job['sha256'],candidate_id=job['candidate_id'])
        mask_image=Image.fromarray(binary*255);rgba=Image.fromarray(np.dstack([np.asarray(rgb.convert('RGB')),binary*255]))
        fb.save_image_atomic(mask_image,item/'mask.png',spec);fb.save_image_atomic(rgba,item/'rgba.png',spec)
        fb.save_mask_review_preview(rgb, binary, item/'review.jpg')
        record=dict(candidate_id=job['candidate_id'],class_id=job['class_id'],class_name=job['class_name'],scene_name='',
                    source_path=job['image_path'],source_sha256=job['sha256'],sam_score=float(score),
                    sam_text_prompt=plan['settings']['class_text_prompts'][str(job['class_id'])],
                    model_revision=plan['model_revision'],plan_sha256=fb.generation_fingerprint(plan),
                    training_use_forbidden=True,review_status='pending',**geometry)
        for key,name in [('mask','mask.png'),('rgba','rgba.png'),('preview','review.jpg')]:
            record[key+'_path']=str((final/name).relative_to(fb.REPO_ROOT));record[key+'_sha256']=fb.sha256(item/name)
        record['image_path']=record['rgba_path']
        fb.write_json(item/'record.json',record)
        final.parent.mkdir(exist_ok=True);item.rename(final)
    return record


def read_items(plan,output):
    jobs={j['candidate_id']:j for j in plan['jobs']};records=[]
    if (output/'items').exists():
        for directory in sorted((output/'items').iterdir()):
            if not directory.is_dir() or directory.name not in jobs:raise ValueError('Unexpected mask item')
            r=json.loads((directory/'record.json').read_text());j=jobs[directory.name]
            if r['candidate_id']!=directory.name or r['source_sha256']!=j['sha256'] or r['class_id']!=j['class_id'] or r['plan_sha256']!=fb.generation_fingerprint(plan):
                raise ValueError('Mask item source/plan changed')
            for key in ['mask','rgba','preview']:
                path=fb.repo_path(r[key+'_path'])
                expected=directory/('review.jpg' if key=='preview' else key+'.png')
                if path!=expected or fb.sha256(path)!=r[key+'_sha256']:raise ValueError('Mask artifact changed')
            with Image.open(fb.repo_path(r['mask_path'])) as mask,Image.open(fb.repo_path(r['rgba_path'])) as rgba:
                if mask.mode!='L' or rgba.mode!='RGBA' or mask.size!=rgba.size or not np.array_equal(np.asarray(mask),np.asarray(rgba.getchannel('A'))):
                    raise ValueError('Retained RGBA alpha differs from mask')
            records.append(r)
    return records


def sync_manifest(plan,output):
    prompt.completion.recover_publish(fb,output)
    records=read_items(plan,output)
    old_path=output/'manifest.json'
    if old_path.exists()!=(output/'review.csv').exists():raise ValueError('Incomplete mask manifest/review publication')
    if old_path.exists():
        old=json.loads(old_path.read_text())
        if old['plan_sha256']!=fb.generation_fingerprint(plan):raise ValueError('Mask manifest plan changed')
        current={r['candidate_id']:r for r in records}
        if any(current.get(r['candidate_id'])!=r for r in old['records']):raise ValueError('Published mask record changed')
    reviews=prompt.completion.read_rows(output/'review.csv');ids=[r['candidate_id'] for r in reviews]
    if len(ids)!=len(set(ids)) or not set(ids)<={r['candidate_id'] for r in records}:raise ValueError('Mask review IDs differ')
    added=[r for r in records if r['candidate_id'] not in set(ids)]
    if added or (records and not old_path.exists()):
        reviews=prompt.completion.load_extension().append_review_rows(reviews,added,'manual_mask_boundary_identity_and_cutout_review_required',fb.REVIEW_FIELDS)
        prompt.completion.publish(fb,output,dict(plan_sha256=fb.generation_fingerprint(plan),status='pending_mask_review',
                                               records=records,training_use_forbidden=True,git=fb.git_state()),reviews)
    return records


def segment(plan,output,gpu):
    prompt.scoped.generation_context(fb,plan)
    current=sync_manifest(plan,output);known={r['candidate_id'] for r in current};todo=[j for j in plan['jobs'] if j['candidate_id'] not in known]
    if not todo:return current
    if not torch.cuda.is_available() or not 0<=gpu<torch.cuda.device_count():raise RuntimeError('Logical GPU unavailable')
    from transformers import Sam3Model,Sam3Processor
    settings=plan['settings'];args=dict(revision=plan['model_revision'],local_files_only=True)
    processor=Sam3Processor.from_pretrained(settings['model_id'],**args)
    model=Sam3Model.from_pretrained(settings['model_id'],**args).to(f'cuda:{gpu}').eval()
    runtime=dict(model_revision=plan['model_revision'],gpu_name=torch.cuda.get_device_name(gpu),logical_gpu=gpu,
                 cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),cuda=torch.version.cuda,
                 software_versions=plan['software_versions'])
    prompt.freeze_runtime(output,runtime)
    try:
        for i,j in enumerate(todo):
            with Image.open(fb.repo_path(j['image_path'])) as image:rgb=image.convert('RGB')
            inputs=processor(images=rgb,text=settings['class_text_prompts'][str(j['class_id'])],return_tensors='pt').to(f'cuda:{gpu}')
            with torch.no_grad():outputs=model(**inputs)
            processed=processor.post_process_instance_segmentation(outputs,threshold=float(settings['score_threshold']),mask_threshold=float(settings['mask_threshold']),target_sizes=inputs.get('original_sizes').tolist())[0]
            if processed.get('masks') is None or len(processed['masks'])==0:
                mask=np.zeros((rgb.height,rgb.width),np.uint8);score=0.0
            else:mask,score=fb.best_sam_mask(processed,(rgb.height,rgb.width))
            record=publish_item(output,plan,j,rgb,mask,score)
            current=sync_manifest(plan,output)
            print(f'[{i+1}/{len(todo)}] {j["candidate_id"]} geometry_valid={record["automatic_geometry_valid"]}',flush=True)
    finally:
        del model,processor;fb.release(None)
    return current


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','segment','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args();path=fb.repo_path(args.config);config=fb.load_yaml(path);base=fb.load_yaml(fb.repo_path(config['base_config']))
    expected=build_plan(config,path,base);output=fb.repo_path(config['output_root'])
    with fb.stage_lock(output,'additional_foreground_masks'):
        p=output/'plan.json'
        if args.stage=='plan':
            if p.exists() and json.loads(p.read_text())!=expected:raise ValueError('Frozen mask plan differs')
            if not p.exists():fb.write_json(p,expected)
            print(json.dumps(dict(status='planned',additional=59,preserved=16,model_revision=expected['model_revision']),indent=2));return
        plan=json.loads(p.read_text());prompt.completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:raise ValueError('Frozen sources/model/software changed')
        records=sync_manifest(plan,output)
        if args.stage=='segment':records=segment(plan,output,args.gpu)
        prompt.completion.require_snapshot(fb,plan['protected_files'])
        report=dict(stage=args.stage,generated=len(records),planned=59,preserved_pilot_masks=16,
                    geometry_warnings=sum(not r['automatic_geometry_valid'] for r in records),
                    training_use_forbidden=True,all_new_masks_require_visual_review=True,protected_sources_unchanged=True)
        fb.write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
