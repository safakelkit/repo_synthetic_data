"""CPU composition, mask-derived labels, reviewed release and light derivative.

No training entry point exists. Dataset quality acceptance does not grant training
permission. Sources remain review-gated; paired reuse and all transforms are logged.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import sources

fb=sources.fb
LENGTH_M={0:.065,1:.065,2:.22,3:.20,4:.23,5:.16,6:.32,7:.09,8:.45,9:.24,10:.28,11:.22,12:.048,13:.24,14:.17,15:.34}
MIN_LONG={2:48,3:48,4:48,5:36,6:60,8:80,9:48,10:48,11:36,13:36,14:50,15:100}
UPRIGHT={0,7,11,12,13}


def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode()+image.mode.encode()+image.tobytes()).hexdigest()


def provenance(plan,root):
    known={r['candidate_id']:dict(r,kind='background') for r in plan['catalog']['backgrounds']}
    known.update({r['candidate_id']:dict(r,kind='foreground') for r in plan['catalog']['foregrounds']})
    raw=sources.raw_records(plan,root);known.update({r['candidate_id']:r for r in raw})
    p=root/'masks/manifest.json'
    if p.exists():
        manifest=json.loads(p.read_text());mask_plan=json.loads((root/'masks/plan.json').read_text())
        if manifest['plan_sha256']!=fb.generation_fingerprint(mask_plan):raise ValueError('Mask manifest plan changed')
        masks=sources.segmentation.read_items(mask_plan,root/'masks')
        if masks!=manifest['records']:raise ValueError('Mask manifest/item receipts differ; rerun segment to recover')
        for m in masks:
            if m['candidate_id']=='release_repair_fg_c07_0051':
                repair=plan['catalog']['repair_foreground']
                known[m['candidate_id']]=dict(candidate_id=m['candidate_id'],kind='foreground',class_id=7,class_name='Cigarettes',image_path=repair['image_path'],sha256=repair['sha256'])
            if m['candidate_id'] not in known:raise ValueError('Unknown source mask')
            source=known[m['candidate_id']]
            if m['source_path']!=source['image_path'] or m['source_sha256']!=source['sha256'] or m['class_id']!=source['class_id']:
                raise ValueError('Mask source/class mismatch')
            known[m['candidate_id']]=dict(known[m['candidate_id']],**{k:m[k] for k in ['mask_path','mask_sha256','rgba_path','rgba_sha256']},automatic_geometry_valid=m['automatic_geometry_valid'])
    return known


def validate_sources(plan,root,config,scenes):
    known=provenance(plan,root);rows=sources.prompt.completion.read_rows(root/'source_review.csv')
    if len(rows)!=len({r['candidate_id'] for r in rows}):raise ValueError('Duplicate source reviews')
    backgrounds=[];foregrounds=[];pixel_seen={};fg_pixels={}
    for r in rows:
        if r['candidate_id'] not in known:raise ValueError('Unknown reviewed source ID')
        k=known[r['candidate_id']]
        for key in ['kind','image_path','sha256']:
            if r[key]!=str(k[key]):raise ValueError('Source provenance changed in review')
        if r['review_status']!='accepted':continue
        if r['no_human']!='yes' or r['photorealistic']!='yes' or r.get('auto_person_detected')=='true' or k.get('auto_person_detected') is True:
            raise ValueError('Accepted source lacks human/style checks')
        if fb.sha256(fb.repo_path(r['image_path']))!=r['sha256']:raise ValueError('Accepted source bytes changed')
        if r['kind']=='background':
            if r['target_free']!='yes' or r['scene_name']!=k['scene_name'] or r['scene_name'] not in scenes['scene_families']:
                raise ValueError('Background scene/extra-target check incomplete')
            box=[float(r[key]) for key in ['support_x1','support_y1','support_x2','support_y2']]
            if not (all(math.isfinite(v) for v in box) and 0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
                raise ValueError('Observed support must be finite and inside image')
            support_type=r['support_type']
            if support_type=='tabletop_or_counter':support_type='tabletop'
            if support_type not in ['tabletop','dry_counter','shelf','bed_top']:raise ValueError('Observed support type required')
            meters=float(r['support_width_m'] or config['composition']['support_width_m_prior'])
            if not math.isfinite(meters) or not .05<=meters<=5:raise ValueError('Invalid support scale prior')
            with Image.open(fb.repo_path(r['image_path'])) as im:ph=pixel_hash(im.convert('RGB'))
            if ph in pixel_seen:raise ValueError('Pixel-identical backgrounds cannot count twice')
            pixel_seen[ph]=r['candidate_id']
            backgrounds.append(dict(r,support_xyxy=box,support_type=support_type,support_width_m=meters))
        else:
            if r['identity_correct']!='yes' or r['mask_correct']!='yes' or int(r['class_id'])!=int(k['class_id']) or r['class_name']!=k['class_name']:
                raise ValueError('Foreground class/mask review incomplete')
            if k.get('automatic_geometry_valid') is False:raise ValueError('Mask geometry warning unresolved')
            for key in ['mask_path','mask_sha256','rgba_path','rgba_sha256']:
                if r[key]!=k.get(key):raise ValueError('Foreground artifact substitution is not permitted')
            for key in ['mask','rgba']:
                if fb.sha256(fb.repo_path(r[key+'_path']))!=r[key+'_sha256']:raise ValueError('Mask/cutout bytes changed')
            with Image.open(fb.repo_path(r['mask_path'])) as mask,Image.open(fb.repo_path(r['rgba_path'])) as im:
                rgba=im.convert('RGBA');alpha=rgba.getchannel('A')
                if mask.size!=rgba.size or not np.array_equal(np.asarray(mask.convert('L')),np.asarray(alpha)) or not alpha.getbbox():
                    raise ValueError('RGBA/mask mismatch or empty cutout')
                ph=pixel_hash(rgba.crop(alpha.getbbox()))
            cid=int(r['class_id'])
            if (cid,ph) in fg_pixels:raise ValueError('Pixel-identical cutouts cannot count as different sources')
            fg_pixels[cid,ph]=r['candidate_id'];foregrounds.append(dict(r,class_id=cid))
    counts=Counter(r['class_id'] for r in foregrounds)
    missing={c:config['minimum_foregrounds_per_class']-counts[c] for c in range(16) if counts[c]<config['minimum_foregrounds_per_class']}
    bcount=Counter(r['scene_name'] for r in backgrounds)
    gaps={s:config['minimum_backgrounds_per_scene']-bcount[s] for s in scenes['scene_families'] if bcount[s]<config['minimum_backgrounds_per_scene']}
    if len(backgrounds)<config['minimum_backgrounds'] or missing or gaps:
        raise ValueError(f'Source review/quota incomplete: backgrounds={len(backgrounds)}, foreground_gaps={missing}, scene_gaps={gaps}')
    if sum(r['scene_name']=='cell_sleeping_area' and r['support_type']!='bed_top' for r in backgrounds)<config['minimum_sleep_tabletop_backgrounds']:
        raise ValueError('Insufficient reviewed non-bed sleeping-area supports')
    return backgrounds,foregrounds


@functools.lru_cache(maxsize=32)
def read_image(path,mode):
    with Image.open(fb.repo_path(path)) as im:return im.convert(mode)


@functools.lru_cache(maxsize=128)
def cutout(path,class_id,mode):
    im=read_image(path,'RGBA');im=im.crop(im.getchannel('A').getbbox())
    if mode=='flat' and class_id not in [1,7]:
        ys,xs=np.where(np.asarray(im.getchannel('A'))>32)
        stride=max(1,len(xs)//2048);points=np.stack([xs[::stride],ys[::stride]])
        if points.shape[1]>2:
            _,vectors=np.linalg.eigh(np.cov(points));v=vectors[:,-1];angle=math.degrees(math.atan2(v[1],v[0]))
            im=im.rotate(angle,Image.Resampling.BICUBIC,expand=True)
            im=im.crop(im.getchannel('A').getbbox())
    elif mode=='flat' and im.height>im.width:
        im=im.rotate(90,Image.Resampling.BICUBIC,expand=True)
    if mode=='flat':
        projection=.30 if class_id==8 else .60
        im=fb.project_cutout_to_tabletop(im,projection)
        im=im.crop(im.getchannel('A').getbbox())
    return im


def geometry(bg,fg,config,seed):
    cid=int(fg['class_id']);kind=bg['support_type']
    if kind=='bed_top' and cid in [11,12,13]:raise ValueError('Standing container/battery not placed on soft bedding')
    mode='seated' if cid==15 else 'flat' if kind=='bed_top' or cid not in UPRIGHT else 'upright'
    background=read_image(bg['image_path'],'RGB');w,h=background.size
    if w!=h:raise ValueError('Reviewed source must be square; no aspect distortion')
    x1,y1,x2,y2=[v*w for v in bg['support_xyxy']]
    side=min(w,max(config['composition']['minimum_crop_side'],round(max((x2-x1)/.35,(y2-y1)/.12))))
    left=max(0,min(w-side,round((x1+x2-side)/2)));top=max(0,min(h-side,round((y1+y2)/2-side*.60)))
    ratio=1024/side;sx1,sy1,sx2,sy2=[round(v*ratio) for v in [x1-left,y1-top,x2-left,y2-top]]
    if not(0<=sx1<sx2<=1024 and 0<=sy1<sy2<=1024):raise ValueError('Support cannot fit crop')
    im=cutout(fg['rgba_path'],cid,mode)
    ppm=(sx2-sx1)/bg['support_width_m'];rng=random.Random(seed)
    target=LENGTH_M[cid]*ppm*rng.uniform(.90,1.08)
    if mode=='flat':scale=min(target/max(im.size),.85*(sx2-sx1)/im.width,.80*(sy2-sy1)/im.height)
    elif mode=='seated':scale=min(target/im.width,.85*(sx2-sx1)/im.width,(.5*(sy2-sy1))/(.30*im.height),.30*1024/im.height)
    else:scale=min(target/im.height,.65*(sx2-sx1)/im.width,.24*1024/im.height)
    tw,th=max(1,round(im.width*scale)),max(1,round(im.height*scale))
    minimum=max(config['composition']['minimum_long_side_px'],MIN_LONG.get(cid,24))
    if max(tw,th)<minimum or min(tw,th)<config['composition']['minimum_thin_side_px']:
        raise ValueError('Object below readability floor on this support')
    x=round((sx1+sx2-tw)/2+rng.uniform(-.25,.25)*(sx2-sx1-tw))
    y=round((sy1+sy2-th)/2+rng.uniform(-.2,.2)*(sy2-sy1-th)) if mode=='flat' else round((sy1+sy2)/2-th)
    if not(0<=x and x+tw<=1024 and 0<=y and y+th<=1024):raise ValueError('Object clips image')
    if mode=='flat' and not(sx1<=x and x+tw<=sx2 and sy1<=y and y+th<=sy2):raise ValueError('Flat object leaves support')
    return dict(crop=[left,top,left+side,top+side],support=[sx1,sy1,sx2,sy2],mode=mode,x=x,y=y,width=tw,height=th)


def render(bg,fg,config,base,seed):
    g=geometry(bg,fg,config,seed)
    background=read_image(bg['image_path'],'RGB').crop(g['crop']).resize((1024,1024),Image.Resampling.LANCZOS)
    im=cutout(fg['rgba_path'],int(fg['class_id']),g['mode']).resize((g['width'],g['height']),Image.Resampling.LANCZOS)
    im=fb.color_match_foreground(im,background,g['x'],g['y'],config['composition']['color_match_strength'])
    settings=dict(base['composition'],flat_lay_class_ids=[int(fg['class_id'])] if g['mode']=='flat' else [],contact_shadow_opacity=config['composition']['shadow_opacity'])
    canvas=fb.add_contact_shadow(background,im,g['x'],g['y'],int(fg['class_id']),settings).convert('RGBA');canvas.alpha_composite(im,dest=(g['x'],g['y']))
    mask=Image.new('L',(1024,1024));mask.paste(im.getchannel('A'),(g['x'],g['y']))
    box=mask.getbbox()
    if box is None:raise ValueError('Empty rendered mask')
    x1,y1,x2,y2=box
    label=f"{fg['class_id']} {(x1+x2)/2048:.8f} {(y1+y2)/2048:.8f} {(x2-x1)/1024:.8f} {(y2-y1)/1024:.8f}\n"
    return canvas.convert('RGB'),mask,label,g


def schedule(backgrounds,foregrounds,config,scenes):
    """Class/scene-balanced prefixes, bounded pair reuse, deterministic fit search."""
    pools={c:sorted([f for f in foregrounds if f['class_id']==c],key=lambda r:r['candidate_id']) for c in range(16)}
    ledger=[];used=Counter();fallbacks=[]
    for round_index in range(128):
        order=list(range(16));random.Random(config['seed']+round_index).shuffle(order)
        for cid in order:
            families=scenes['class_to_scene_families'][cid];si=round_index%4;scene=families[si]
            fs=pools[cid];start=(round_index//4+si*3)%len(fs);chosen=None
            bgs=sorted([b for b in backgrounds if b['scene_name']==scene],key=lambda r:r['candidate_id'])
            random.Random(config['seed']+cid*100+si).shuffle(bgs)
            for foffset in range(len(fs)):
                fg=fs[(start+foffset)%len(fs)]
                for reuse_pass in range(config['maximum_pair_reuse']):
                    for bg in bgs:
                        pair=(bg['candidate_id'],fg['candidate_id'])
                        if used[pair]!=reuse_pass:continue
                        seed=config['seed']+400000+len(ledger)
                        try:g=geometry(bg,fg,config,seed)
                        except ValueError:continue
                        chosen=dict(candidate_id=f'fb_{len(ledger):05d}',class_id=cid,scene_name=scene,
                                    background_id=pair[0],foreground_id=pair[1],seed=seed,geometry=g,
                                    pair_use_index=used[pair]+1,auto_flags=['reused_pair'] if used[pair] else [])
                        if foffset:chosen['auto_flags'].append('foreground_fit_fallback')
                        used[pair]+=1;break
                    if chosen:break
                if chosen:break
            if not chosen:raise ValueError(f'No readable unused pairing for class {cid} / {scene}; review support geometry or source coverage')
            ledger.append(chosen)
    return ledger


def audit_clean(output,ledger):
    fingerprints=set();records=[]
    expected_ids={j['candidate_id'] for j in ledger}
    if (output/'items').exists() and {p.name for p in (output/'items').iterdir()}-expected_ids:
        raise ValueError('Unexpected composition item')
    for j in ledger:
        directory=output/'items'/j['candidate_id']
        if not directory.exists():continue
        r=json.loads((directory/'record.json').read_text())
        if r.get('composition_plan_sha256')!=fb.sha256(output/'plan.json'):raise ValueError('Receipt plan changed')
        if any(r.get(k)!=v for k,v in j.items()):raise ValueError('Composition receipt changed')
        for key in ['image','mask','label']:
            expected=directory/('label.txt' if key=='label' else key+'.png')
            if fb.repo_path(r[key+'_path'])!=expected or fb.sha256(expected)!=r[key+'_sha256']:raise ValueError('Composition artifact changed')
        with Image.open(directory/'mask.png') as mask:
            box=mask.getbbox()
            if mask.size!=(1024,1024) or mask.mode!='L':raise ValueError('Wrong mask format')
            if box is None or list(box)!=r['bbox_xyxy']:raise ValueError('Empty/wrong box')
            x1,y1,x2,y2=box;w,h=mask.size
            values=list(map(float,(directory/'label.txt').read_text().split()))
            wanted=[r['class_id'],(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h]
            if len(values)!=5 or not np.allclose(values,wanted,rtol=0,atol=1e-8):raise ValueError('Label differs from visible mask')
        with Image.open(directory/'image.png') as im:
            if im.size!=(1024,1024) or im.mode!='RGB':raise ValueError('Wrong final image format')
            ph=pixel_hash(im)
        if ph!=r['pixel_sha256'] or ph in fingerprints:raise ValueError('Duplicate/changed final pixels')
        fingerprints.add(ph);records.append(r)
    return records


def export_yolo(output,records):
    """Standard images/<id>.png and labels/<id>.txt, without starting training."""
    expected={r['candidate_id'] for r in records};paths={}
    for key,folder,suffix in [('image','images','.png'),('label','labels','.txt')]:
        target=output/folder;target.mkdir(exist_ok=True)
        if {p.stem for p in target.iterdir()}-expected:raise ValueError('Unexpected YOLO export item')
        for r in records:
            path=target/(r['candidate_id']+suffix);source=fb.repo_path(r[key+'_path'])
            if path.exists():
                if path.is_symlink() or fb.sha256(path)!=r[key+'_sha256']:raise ValueError('YOLO export changed')
            else:os.link(source,path)
            if key=='image':paths[r['candidate_id']]=str(path)
    return paths


def compose(root,plan,config,base,scenes):
    backgrounds,foregrounds=validate_sources(plan,root,config,scenes)
    ledger=schedule(backgrounds,foregrounds,config,scenes);out=root/'clean';out.mkdir(exist_ok=True)
    frozen=dict(ledger=ledger,source_plan_sha256=fb.generation_fingerprint(plan),source_review_sha256=fb.sha256(root/'source_review.csv'),
                composer_sha256=fb.sha256(Path(__file__)),config=config,training_use_forbidden=True,automatic_training=False)
    p=out/'plan.json'
    if p.exists() and json.loads(p.read_text())!=frozen:raise ValueError('Frozen composition plan differs; do not overwrite existing outputs')
    if not p.exists():fb.write_json(p,frozen)
    records=audit_clean(out,ledger);known={r['candidate_id'] for r in records};pixels={r['pixel_sha256'] for r in records}
    bg={r['candidate_id']:r for r in backgrounds};fg={r['candidate_id']:r for r in foregrounds}
    for j in ledger:
        if j['candidate_id'] in known:continue
        image,mask,label,g=render(bg[j['background_id']],fg[j['foreground_id']],config,base,j['seed'])
        if g!=j['geometry']:raise ValueError('Non-deterministic placement')
        ph=pixel_hash(image)
        if ph in pixels:raise ValueError('Duplicate final pixels; review source diversity')
        with tempfile.TemporaryDirectory(prefix='.composite_',dir=out) as temporary:
            item=Path(temporary)/'item';item.mkdir()
            image.save(item/'image.png');mask.save(item/'mask.png');(item/'label.txt').write_text(label)
            final=out/'items'/j['candidate_id'];final.parent.mkdir(exist_ok=True)
            record=dict(j,composition_plan_sha256=fb.sha256(p),bbox_xyxy=list(mask.getbbox()),pixel_sha256=ph,training_use_forbidden=True)
            for key in ['image','mask','label']:
                name='label.txt' if key=='label' else key+'.png';record[key+'_path']=str((final/name).relative_to(fb.REPO_ROOT));record[key+'_sha256']=fb.sha256(item/name)
            fb.write_json(item/'record.json',record);item.rename(final)
        pixels.add(ph);records.append(record)
    records=audit_clean(out,ledger)
    fb.write_json(out/'manifest.json',dict(status='pending_final_review',records=records,training_use_forbidden=True,automatic_training=False,composition_plan_sha256=fb.sha256(p)))
    exported=export_yolo(out,records)
    for n in [128,512,1024,1536,2048]:
        subset=records[:n]
        if Counter(r['class_id'] for r in subset)!=Counter({c:n//16 for c in range(16)}):raise ValueError('Class prefix imbalance')
        target=out/'subsets';target.mkdir(exist_ok=True)
        (target/f'FB{n:04d}.txt').write_text(''.join(exported[r['candidate_id']]+'\n' for r in subset))
    ext=sources.prompt.completion.load_extension()
    for cid in range(16):
        rows=[r for r in records if r['class_id']==cid]
        for i in range(0,len(rows),16):ext.save_retry_sheet(rows[i:i+16],out/'review_sheets'/f'class_{cid:02d}_{i//16:02d}.jpg')
    template=out/'final_review.json'
    if not template.exists():fb.write_json(template,dict(approved=False,reviewer='',composition_plan_sha256=fb.sha256(p),reviewed_candidate_ids=[],all_auto_flags_resolved=False,notes='Review first 128 (all 64 class-scene pairs), every flagged image and native ambiguous cases. Dataset acceptance never starts training.'))
    return records


def finalize(root,plan):
    base=fb.load_yaml(fb.repo_path(plan['config']['base_config']))
    scenes=fb.load_yaml(fb.repo_path(base['scene_policy']))
    validate_sources(plan,root,plan['config'],scenes)
    out=root/'clean';composition=json.loads((out/'plan.json').read_text())
    if composition['source_plan_sha256']!=fb.generation_fingerprint(plan) or composition['source_review_sha256']!=fb.sha256(root/'source_review.csv') or composition['composer_sha256']!=fb.sha256(Path(__file__)) or composition['config']!=plan['config']:
        raise ValueError('Source/composer review snapshot changed')
    rows=audit_clean(out,composition['ledger'])
    if len(rows)!=2048 or Counter(r['class_id'] for r in rows)!=Counter({c:128 for c in range(16)}):raise ValueError('Complete balanced 2048 required')
    export_yolo(out,rows)
    review=json.loads((out/'final_review.json').read_text())
    needed={r['candidate_id'] for r in rows[:128]}|{r['candidate_id'] for r in rows if r['auto_flags']}
    reviewed=set(review.get('reviewed_candidate_ids',[]));allids={r['candidate_id'] for r in rows}
    if review.get('approved') is not True or not review.get('reviewer','').strip() or review.get('composition_plan_sha256')!=fb.sha256(out/'plan.json') or not needed<=reviewed or not reviewed<=allids or review.get('all_auto_flags_resolved') is not True:
        raise ValueError('Final visual review missing or not bound to current outputs')
    release=dict(status='production_accepted',review_scope='first_128_plus_all_auto_flags',records=rows,
                 source_plan_sha256=fb.generation_fingerprint(plan),composition_plan_sha256=fb.sha256(out/'plan.json'),final_review_sha256=fb.sha256(out/'final_review.json'),
                 training_use_forbidden=True,training_requires_explicit_user_approval=True,automatic_training=False,
                 foreground_usage=dict(Counter(r['foreground_id'] for r in rows)),background_usage=dict(Counter(r['background_id'] for r in rows)),
                 distinct_pairs=len({(r['background_id'],r['foreground_id']) for r in rows}),method='fully_generated_sources_reused_deterministic_composition')
    fb.write_json(out/'release.json',release);return release


def run(args):
    _,c,base,root=sources.load(args.config);plan=json.loads((root/'source_plan.json').read_text())
    sources.prompt.completion.require_snapshot(fb,plan['protected_files'])
    if plan['config']!=c:raise ValueError('Frozen configuration differs')
    scenes=fb.load_yaml(fb.repo_path(base['scene_policy']))
    with fb.stage_lock(root,'fb2048_release_pipeline'):
        if args.stage=='compose':
            records=compose(root,plan,c,base,scenes)
            print(json.dumps(dict(status='pending_final_review',images=len(records),training_use_forbidden=True,automatic_training=False)))
        elif args.stage=='finalize':
            release=finalize(root,plan);print(json.dumps(dict(status=release['status'],images=len(release['records']),training_use_forbidden=True,automatic_training=False)))
        else:
            from . import degradation
            degradation.derive(root,plan,c)
    sources.prompt.completion.require_snapshot(fb,plan['protected_files'])
