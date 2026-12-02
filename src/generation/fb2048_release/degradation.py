"""Resumable experimental light derivative; clean release and training lock retained."""
from __future__ import annotations

import importlib.util
import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import compose, sources

fb=sources.fb


def helper():
    path=fb.repo_path('src/augmentation/derive_fb_light_degradation.py')
    spec=importlib.util.spec_from_file_location('fb2048_light_release_helper',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def allocation(records,policy):
    positions=Counter();jobs=[];severity_for=helper().severity_for
    for index,row in enumerate(records):
        cid=int(row['class_id']);severity=severity_for(cid,positions[cid]);positions[cid]+=1
        jobs.append(dict(candidate_id=row['candidate_id'],class_id=cid,severity=severity,seed=int(policy['seed'])+index,
                         clean_source_path=row['image_path'],clean_source_sha256=row['image_sha256'],
                         clean_label_path=row['label_path'],clean_label_sha256=row['label_sha256']))
    return jobs


def publish_item(output,job,policy):
    """An interruption leaves either a complete checked item or no item."""
    final=output/'items'/job['candidate_id'];final.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.light_',dir=output) as temporary:
        item=Path(temporary)/'item';item.mkdir()
        original=fb.repo_path(job['clean_source_path']);operations=[]
        if job['severity']=='clean':shutil.copy2(original,item/'image.png')
        else:
            image=cv2.imread(str(original),cv2.IMREAD_COLOR)
            if image is None:raise ValueError('Unreadable clean source')
            result,operations=helper().apply_degradations(image,'light',{'levels':{'light':policy['light_profile']}},random.Random(job['seed']))
            if np.array_equal(image,result):raise ValueError('Light operations left pixels unchanged; review this candidate')
            if not cv2.imwrite(str(item/'image.png'),result):raise OSError('Cannot write derivative')
        shutil.copy2(fb.repo_path(job['clean_label_path']),item/'label.txt')
        row=dict(job,operations=operations,training_use_forbidden=True,derivative_plan_sha256=fb.sha256(output/'plan.json'))
        for key in ['image','label']:
            name='image.png' if key=='image' else 'label.txt'
            row[key+'_path']=str((final/name).relative_to(fb.REPO_ROOT));row[key+'_sha256']=fb.sha256(item/name)
        fb.write_json(item/'record.json',row);item.rename(final)
    return row


def audit(output,jobs):
    records=[];expected={j['candidate_id'] for j in jobs}
    if (output/'items').exists() and {p.name for p in (output/'items').iterdir()}-expected:raise ValueError('Unexpected derivative item')
    for job in jobs:
        directory=output/'items'/job['candidate_id']
        if not directory.exists():continue
        r=json.loads((directory/'record.json').read_text())
        if any(r.get(k)!=v for k,v in job.items()) or r.get('derivative_plan_sha256')!=fb.sha256(output/'plan.json'):raise ValueError('Derivative receipt changed')
        for key in ['image','label']:
            name='image.png' if key=='image' else 'label.txt'
            if fb.repo_path(r[key+'_path'])!=directory/name or fb.sha256(directory/name)!=r[key+'_sha256']:raise ValueError('Derivative bytes changed')
        if r['label_sha256']!=job['clean_label_sha256']:raise ValueError('Derivative changed source label')
        original=cv2.imread(str(fb.repo_path(job['clean_source_path'])),cv2.IMREAD_COLOR)
        image=cv2.imread(str(directory/'image.png'),cv2.IMREAD_COLOR)
        if image is None or original is None or image.shape!=original.shape:raise ValueError('Invalid derivative image')
        if job['severity']=='clean':
            if r['image_sha256']!=job['clean_source_sha256'] or r['operations']:raise ValueError('Clean copy changed')
        elif np.array_equal(image,original) or not r['operations']:raise ValueError('Missing actual light degradation')
        records.append(r)
    return records


def derive(root,plan,config):
    release=compose.finalize(root,plan)  # Revalidates source/final reviews and all clean files.
    source=root/'clean/release.json';policy_path=fb.repo_path(config['light_degradation_policy'])
    policy=fb.load_yaml(policy_path)
    if policy.get('status')!='experimental_pending_visibility_review' or policy.get('clean_fraction')!=.75 or policy.get('light_fraction')!=.25:
        raise ValueError('Expected frozen experimental 75/25 policy')
    output=root/'light25';output.mkdir(exist_ok=True);jobs=allocation(release['records'],policy)
    frozen=dict(jobs=jobs,source_release_sha256=fb.sha256(source),policy_sha256=fb.sha256(policy_path),
                implementation_sha256=fb.sha256(Path(__file__)),training_use_forbidden=True,automatic_training=False)
    p=output/'plan.json'
    if p.exists() and json.loads(p.read_text())!=frozen:raise ValueError('Frozen derivative plan changed')
    if not p.exists():fb.write_json(p,frozen)
    records=audit(output,jobs);known={r['candidate_id'] for r in records}
    for j in jobs:
        if j['candidate_id'] not in known:publish_item(output,j,policy)
    records=audit(output,jobs)
    exported=compose.export_yolo(output,records)
    for n in [128,512,1024,1536,2048]:
        subset=records[:n]
        if Counter(r['severity'] for r in subset)!=Counter(clean=n*3//4,light=n//4):raise ValueError('Severity prefix imbalance')
        if Counter((r['class_id'],r['severity']) for r in subset)!=Counter({(c,s):n//16*(3 if s=='clean' else 1)//4 for c in range(16) for s in ['clean','light']}):raise ValueError('Per-class severity imbalance')
        target=output/'subsets';target.mkdir(exist_ok=True)
        (target/f'FB{n:04d}.txt').write_text(''.join(exported[r['candidate_id']]+'\n' for r in subset))
    fb.write_json(output/'manifest.json',dict(status='pending_visibility_review',records=records,distribution=dict(Counter(r['severity'] for r in records)),
                  derivative_plan_sha256=fb.sha256(p),training_use_forbidden=True,training_requires_explicit_user_approval=True,automatic_training=False))
    ext=sources.prompt.completion.load_extension()
    for cid in range(16):
        rows=[r for r in records if r['class_id']==cid and r['severity']=='light']
        for i in range(0,len(rows),16):ext.save_retry_sheet(rows[i:i+16],output/'review_sheets'/f'light_class_{cid:02d}_{i//16:02d}.jpg')
    print(json.dumps(dict(status='pending_visibility_review',images=len(records),clean=1536,light=512,training_use_forbidden=True,automatic_training=False)))
