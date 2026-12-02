"""Generate an isolated, resumable 512-candidate foreground batch for review."""
from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import math
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from fb2048_release import sources
from run_fb2048_foreground_diversity_pilot import SAM_REVISION, control_bytes, frozen_json

fb = sources.fb
OUTPUT = fb.repo_path('data/synthetic/sdxl_fb2048_v2/foreground_batch512_v1')
SEED = 3100000
COUNTS = (32, 24, 12, 36, 32, 32, 56, 14, 14, 56, 56, 32, 24, 32, 36, 24)
CONTROL_SCALE = {2: .55, 6: .60, 8: .70, 9: .60, 10: .60, 12: .55}
SUBTYPES = {
    2: ('wide oval grips and two broad open blades', 'asymmetric grips and two narrowly open tapered blades'),
    6: ('one steel head with a flat striking face and a curved split claw on one straight wood handle',
        'one compact steel rip-claw head on one straight fiberglass handle'),
    8: ('one deep rectangular frame and one thin toothed blade', 'one low angular frame and one thin toothed blade'),
    9: ('one manual flathead screwdriver with a thick molded grip, one shaft and a flat tip',
        'one manual Phillips screwdriver with a slim grip, one shaft and a crosshead tip'),
    10: ('one forged open-end wrench with a fixed U-shaped jaw and a solid handle',
         'one forged ring spanner with one closed circular end and a solid handle',
         'one adjustable wrench with a single jaw assembly, a thumbwheel and a solid handle'),
    12: ('one rectangular PP3 9V battery with a colored wrapper and two unequal snap terminals',
         'one rectangular PP3 9V battery with a dark wrapper and two unequal snap terminals'),
}
NAMES = {
    0:'Lighter', 1:'Matches', 2:'Scissors', 3:'Pliers', 4:'Knife', 5:'Shaver',
    6:'Hammer', 7:'Cigarettes', 8:'Saw', 9:'Screwdriver', 10:'Wrench',
    11:'Aerosol can', 12:'Battery', 13:'Alcohol', 14:'Mobile phone', 15:'Laptop',
}


def draw_tool_control(class_id, subtype, angle):
    """Draw single-tool silhouettes with margins, without real image pixels."""
    canvas = Image.new('L', (512, 512))
    draw = ImageDraw.Draw(canvas)
    if class_id == 6:
        draw.rounded_rectangle((236, 144, 272, 419), radius=13, fill=255)
        draw.polygon([(153, 111), (290, 111), (356, 144 if subtype else 169),
                      (330, 166 if subtype else 191), (276, 148), (153, 159)], fill=255)
        draw.rectangle((144, 108, 164, 164), fill=255)
        draw.polygon([(330, 150), (355, 157), (346, 165), (322, 158)], fill=0)
        draw.line((243, 166, 243, 399), fill=155, width=3)
    elif class_id == 9:
        draw.rounded_rectangle((99, 226, 216, 282), radius=21, fill=255)
        draw.rectangle((210, 246, 392, 260), fill=255)
        tip = [(382, 243),(410, 247),(410, 259),(382, 263)] if subtype == 0 else [
            (381, 244),(409, 249),(409, 257),(381, 262)]
        draw.polygon(tip, fill=255)
        for y in (237, 270):
            draw.line((121, y, 195, y), fill=155, width=4)
    elif class_id == 10:
        draw.rounded_rectangle((108, 239, 354, 273), radius=16, fill=255)
        if subtype == 1:
            draw.ellipse((328, 212, 422, 300), fill=255)
            draw.ellipse((353, 233, 398, 279), fill=0)
        else:
            draw.polygon([(325,242),(355,213),(412,216),(422,233),(389,243),
                          (386,262),(422,277),(409,295),(356,294),(325,270)],fill=255)
            if subtype == 2:
                draw.rounded_rectangle((350, 245, 379, 265), radius=4, fill=95)
                for x in range(354, 376, 5):
                    draw.line((x, 248, x, 262), fill=200, width=2)
    else:
        raise ValueError(f'No tool control for class {class_id}')
    canvas = canvas.rotate(angle, resample=Image.Resampling.BICUBIC)
    gray = np.asarray(canvas.resize((1024, 1024), Image.Resampling.BICUBIC))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 90)
    stream = io.BytesIO()
    Image.fromarray(edges).convert('RGB').save(stream, format='PNG')
    return stream.getvalue()


def candidate_jobs(base, output):
    jobs = []
    for class_id, count in enumerate(COUNTS):
        if class_id not in SUBTYPES:
            attempts = fb.pilot_foreground_attempts(base, class_id, count)
        negative = fb.foreground_negative_prompt(base, class_id)
        for ordinal in range(count):
            cid = f'fgbatch512_v1_c{class_id:02d}_{ordinal:03d}'
            job = dict(candidate_id=cid, kind='foreground', class_id=class_id,
                       class_name=NAMES[class_id], scene_name='', seed=SEED+len(jobs),
                       image_path=str((output/'raw'/f'{cid}.png').relative_to(fb.REPO_ROOT)),
                       engine='control' if class_id in CONTROL_SCALE else 'base',
                       guidance_scale=float(base['foreground_generation']['guidance_scale']),
                       negative_prompt=negative,negative_prompt_2=negative)
            if class_id in SUBTYPES:
                designs = SUBTYPES[class_id]
                variant = ordinal % len(designs)
                view = (ordinal // len(designs)) % 4
                material = ('clean finish', 'light surface wear', 'matte finish', 'brushed finish')[
                    (ordinal // (4*len(designs))) % 4]
                name = NAMES[class_id].lower()
                perspective = 'from slightly above, both top terminals visible' if class_id == 12 else (
                    'side view', 'slight oblique view', 'top-oblique view', 'near-frontal view')[view]
                text = (f'Inventory photo of {name}. {designs[variant]}. {perspective}, {material}. '
                        'One intact object fully in frame with wide margins, on light gray.')
                job.update(prompt=text, prompt_2=text, subtype=variant, view=view)
            else:
                text = fb.foreground_prompt(base, class_id, attempts[ordinal])
                job.update(prompt=text, prompt_2=text, prompt_attempt=attempts[ordinal])
            jobs.append(job)
    if len(jobs) != 512 or len({j['seed'] for j in jobs}) != 512:
        raise ValueError('Expected exactly 512 jobs with independent seeds')
    return jobs


def control_design(class_id, subtype, view):
    if class_id in (2, 8, 12):
        data = control_bytes(class_id, subtype, view % 2)
        if view < 2:
            return data
        with Image.open(io.BytesIO(data)) as image:
            transformed = image.rotate(22 if view == 2 else -22, resample=Image.Resampling.BILINEAR)
            stream = io.BytesIO()
            transformed.save(stream, format='PNG')
        return stream.getvalue()
    return draw_tool_control(class_id, subtype, (-20, 0, 20, 37)[view])


def source_plan(base, jobs, output, settings):
    used = sources.stability.reserved_seeds(output.parent, output)
    for path in output.parent.glob('*/raw_manifest.json'):
        if path.parent != output:
            used.update(r['seed'] for r in json.loads(path.read_text())['records'] if 'seed' in r)
    if {j['seed'] for j in jobs} & used:
        raise ValueError('Foreground batch seed range overlaps earlier sources')
    dependencies = [
        Path(__file__).resolve(), fb.DEFAULT_CONFIG, fb.repo_path(base['models_config']),
        Path(sources.__file__), Path(fb.__file__), Path(sources.controlled.__file__),
        Path(sources.prompt.__file__), Path(sources.prompt.completion.__file__),
        Path(sources.prompt.scoped.__file__), Path(sources.segmentation.__file__),
        fb.repo_path('src/generation/run_fb2048_foreground_diversity_pilot.py'),
        fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py'),
    ]
    screen = base['quality_gates']['person_screen']
    if fb.sha256(fb.repo_path(screen['model'])) != screen['model_sha256']:
        raise ValueError('Person-screen model differs')
    protected = {str(p.relative_to(fb.REPO_ROOT)):fb.sha256(p) for p in dependencies}
    protected[screen['model']] = screen['model_sha256']
    controls = {}
    for job in jobs:
        if job['engine'] != 'control':
            continue
        key = (job['class_id'], job['subtype'], job['view'])
        if key not in controls:
            path = output/'controls'/f'c{key[0]:02d}_type{key[1]}_view{key[2]}.png'
            encoded = control_design(*key)
            if path.exists():
                if path.is_symlink() or path.read_bytes() != encoded:
                    raise ValueError(f'Control file differs from frozen design: {path}')
            else:
                path.parent.mkdir(exist_ok=True)
                partial = path.with_suffix('.partial')
                partial.write_bytes(encoded)
                partial.replace(path)
            name = str(path.relative_to(fb.REPO_ROOT))
            protected[name] = fb.sha256(path)
            controls[key] = (name, protected[name])
        name, digest = controls[key]
        job.update(control_path=name, control_sha256=digest, real_pixels_reused=False,
                   controlnet_conditioning_scale=CONTROL_SCALE[job['class_id']])
    _, files = sources.segmentation.model_snapshot(settings, SAM_REVISION)
    versions = {k:importlib.metadata.version(k) for k in ('torch','diffusers','transformers','Pillow','opencv-python')}
    return dict(jobs=jobs, catalog=dict(backgrounds=[],foregrounds=[]),
                protected_files=protected, software_versions=versions, sam_model_files=files,
                sam_revision=SAM_REVISION, output_size=base['output_size'], steps=base['inference_steps'],
                target_test_used=False, training_use_forbidden=True, automatic_training=False)


def battery_crop(mask, size):
    """Expand around the SAM mask, leaving extra room above for missed terminals."""
    width, height = size
    box = Image.fromarray((mask > 0).astype(np.uint8)).getbbox()
    if box is None:
        return (width//10, height//10, width-width//10, height-height//10)
    x1, y1, x2, y2 = box
    margin = max(24, math.ceil(.18*max(x2-x1, y2-y1)))
    above = max(margin, math.ceil(.30*(y2-y1)))
    return (max(0,x1-margin), max(0,y1-above), min(width,x2+margin), min(height,y2+margin))


def sam_mask(processor, model, image, text, settings, gpu):
    inputs = processor(images=image,text=text,return_tensors='pt').to(f'cuda:{gpu}')
    with torch.inference_mode():
        outputs = model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs, threshold=float(settings['score_threshold']),
        mask_threshold=float(settings['mask_threshold']),
        target_sizes=inputs.get('original_sizes').tolist())[0]
    masks = result.get('masks')
    if masks is None or len(masks) == 0:
        return np.zeros((image.height,image.width),np.uint8), 0.0
    return fb.best_sam_mask(result, (image.height,image.width))


def segment_batch(plan, output, raw, settings, gpu):
    seg = sources.segmentation
    jobs = [{k:r[k] for k in ('candidate_id','class_id','class_name','image_path','sha256')}
            for r in raw if not r['auto_person_detected']]
    mask_plan = dict(jobs=jobs,settings=settings,model_revision=plan['sam_revision'],
                     model_files=plan['sam_model_files'],software_versions=plan['software_versions'],
                     training_use_forbidden=True,
                     protected_files={**plan['protected_files'], **{j['image_path']:j['sha256'] for j in jobs}})
    alt_text = 'a complete rectangular 9 volt battery with both top terminals'
    alt_settings = dict(settings, class_text_prompts={**settings['class_text_prompts'], '12':alt_text})
    alt_plan = dict(mask_plan,jobs=[j for j in jobs if j['class_id']==12],settings=alt_settings,
                    mask_pass='padded_battery_crop')
    roots = (output/'masks', output/'battery_mask_alternatives')
    primary, alt = roots
    for root, recipe in zip(roots, (mask_plan, alt_plan)):
        root.mkdir(exist_ok=True)
        frozen_json(root/'plan.json',recipe)
    known = {r['candidate_id']:r for r in seg.sync_manifest(mask_plan,primary)}
    alternatives = {r['candidate_id'] for r in seg.sync_manifest(alt_plan,alt)}
    todo = [j for j in jobs if j['candidate_id'] not in known
            or (j['class_id']==12 and j['candidate_id'] not in alternatives)]
    if not todo:
        return list(known.values()),len(alternatives)
    sources.prompt.completion.require_snapshot(fb,mask_plan['protected_files'])
    if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
        raise RuntimeError('Logical GPU unavailable for SAM3')
    from transformers import Sam3Model, Sam3Processor
    args = dict(revision=plan['sam_revision'],local_files_only=True)
    runtime = dict(model_revision=plan['sam_revision'], gpu_name=torch.cuda.get_device_name(gpu),
                   logical_gpu=gpu, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                   cuda=torch.version.cuda, software_versions=plan['software_versions'])
    sources.prompt.freeze_runtime(primary,runtime)
    processor = Sam3Processor.from_pretrained(settings['model_id'],**args)
    model = Sam3Model.from_pretrained(settings['model_id'],**args).to(f'cuda:{gpu}').eval()
    try:
        for index,j in enumerate(todo,1):
            cid = j['candidate_id']
            with Image.open(fb.repo_path(j['image_path'])) as source:
                image = source.convert('RGB')
            if cid not in known:
                text = settings['class_text_prompts'][str(j['class_id'])]
                mask,score = sam_mask(processor,model,image,text,settings,gpu)
                known[cid] = seg.publish_item(primary,mask_plan,j,image,mask,score)
            if j['class_id']==12 and cid not in alternatives:
                with Image.open(fb.repo_path(known[cid]['mask_path'])) as saved:
                    bounds = battery_crop(np.asarray(saved),image.size)
                crop_mask,score = sam_mask(processor,model,image.crop(bounds),alt_text,alt_settings,gpu)
                x1,y1,x2,y2 = bounds
                remapped = np.zeros((image.height,image.width),np.uint8)
                remapped[y1:y2,x1:x2] = crop_mask
                seg.publish_item(alt,alt_plan,j,image,remapped,score)
            print(f'[SAM3 {index}/{len(todo)}] {cid}',flush=True)
    finally:
        del model,processor
        fb.release(None)
    # Receipts are atomic per item. One publication pass avoids re-reading every mask after every item.
    return seg.sync_manifest(mask_plan,primary), len(seg.sync_manifest(alt_plan,alt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    args = parser.parse_args()
    base = fb.load_yaml(fb.DEFAULT_CONFIG)
    settings = json.loads(json.dumps(base['segmentation']))
    settings['class_text_prompts']['12'] = 'a complete 9 volt battery with both top terminals'
    with fb.stage_lock(OUTPUT,'foreground_batch512'):
        jobs = candidate_jobs(base,OUTPUT)
        fb.validate_background_conditionings(sources.prompt.completion.tokenizers_only(fb,base),jobs)
        plan = source_plan(base,jobs,OUTPUT,settings)
        frozen_json(OUTPUT/'source_plan.json',plan)
        raw = sources.generate(plan,base,OUTPUT,args.gpu)
        if len(raw) != len(jobs):
            raise ValueError('Complete the raw batch before masking')
        masks,alternatives = segment_batch(plan,OUTPUT,raw,settings,args.gpu)
        reviews = sources.write_reviews(plan,OUTPUT)
        fb.write_json(OUTPUT/'source_status.json',dict(status='pending_visual_review',generated=len(raw),
            masked=len(masks),battery_alternative_masks=alternatives,
            generated_by_class=dict(Counter(r['class_name'] for r in raw)),
            review_counts=dict(Counter(r['review_status'] for r in reviews)),
            training_use_forbidden=True,automatic_training=False))
        print(f'{len(raw)} candidates and {len(masks)} primary masks in {OUTPUT}',flush=True)


if __name__ == '__main__':
    main()
