"""Generate and mask 24 foreground candidates for the FB2048 diversity pilot."""
from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fb2048_release import sources

fb = sources.fb
OUTPUT = fb.repo_path('data/synthetic/sdxl_fb2048_v2/foreground_diversity_pilot_v1')
SEED = 3014000
SAM_REVISION = '3c879f39826c281e95690f02c7821c4de09afae7'
PROFILES = {
    2: ('Scissors', ('wide oval black grips, moderately open short broad blades',
                     'asymmetric amber grips, narrowly open long tapered blades')),
    6: ('Hammer', ('curved claw head with a straight ash handle',
                   'straight rip-claw head with a black rubber grip')),
    8: ('Saw', ('deep rectangular frame with blue molded grip and one toothed blade',
                 'low curved frame with yellow closed grip and one toothed blade')),
    9: ('Screwdriver', ('slotted tip, short straight shaft, thick red fluted handle',
                         'Phillips tip, long straight shaft, slim blue rubber handle')),
    10: ('Wrench', ('forged combination wrench with open jaw and closed ring',
                     'forged adjustable wrench with one adjustable jaw and straight handle')),
    12: ('Battery', ('rectangular PP3 9V battery, blue wrapper, two unequal snap terminals',
                     'rectangular PP3 9V battery, black copper wrapper, two unequal snap terminals')),
}
CONTROL_SCALE = {2: .55, 8: .70, 12: .55}
NEGATIVE = ('extra object, duplicated parts, cropped, hand, person, clutter, '
            'watermark, illustration, deformed object, floating parts')


def control_bytes(class_id, variant, view):
    """Produce Canny edges from procedural drawings with no source image pixels."""
    canvas = Image.new('L', (512, 512))
    draw = ImageDraw.Draw(canvas)
    if class_id == 2:
        pivot = (254, 247)
        tips = ((127, 105), (379, 106)) if variant == 0 else ((211, 52), (302, 70))
        loops = ((176, 340, 250, 417), (274, 340, 355, 418)) if variant == 0 else (
            (148, 340, 254, 419), (280, 339, 348, 402))
        for tip, bounds in zip(tips, reversed(loops)):
            x, y = tip
            draw.polygon([tip, (x + (18 if x < 254 else -18), y + 32),
                          (270, 250), (240, 250)], fill=255)
            left, top, right, bottom = bounds
            draw.line([pivot, ((left + right) // 2, top + 23)], fill=255, width=22)
            draw.ellipse(bounds, fill=255)
        for left, top, right, bottom in loops:
            draw.ellipse((left+14, top+15, right-14, bottom-15), fill=0)
        draw.ellipse((244, 237, 264, 257), fill=140)
    elif class_id == 8:
        top = 171 if variant == 0 else 210
        profile = [(82, 323), (82, top), (390, top), (390, 323)] if variant == 0 else [
            (82, 323), (86, 264), (134, top), (342, top), (388, 267), (390, 323)]
        draw.line(profile, fill=255, width=20, joint='curve')
        draw.rectangle((83, 317, 392, 326), fill=255)
        for x in range(91, 381, 8):
            draw.polygon([(x, 326), (x+5, 326), (x+3, 332)], fill=255)
        draw.rounded_rectangle((371, 270, 444, 361), radius=12, fill=255)
        draw.rounded_rectangle((397, 284, 430, 344), radius=7, fill=0)
    elif class_id == 12:
        shift = 17 if variant == 0 else -23
        draw.polygon([(180, 166), (310, 166), (310+shift, 144), (180+shift, 144)], fill=160)
        draw.rectangle((180, 163, 310, 392), fill=255)
        edge = 310 if shift > 0 else 180
        draw.polygon([(edge, 163), (edge+shift, 144), (edge+shift, 368), (edge, 392)], fill=180)
        draw.ellipse((201, 130, 224, 153), fill=255)
        draw.ellipse((205, 134, 220, 148), fill=80)
        draw.ellipse((267, 124, 282, 146), fill=255)
        draw.line((188, 219, 301, 219), fill=145, width=3)
    else:
        raise ValueError(f'No control design for class {class_id}')
    angle = -13 if view == 0 else 18
    canvas = canvas.rotate(angle, resample=Image.Resampling.BICUBIC)
    image = np.asarray(canvas.resize((1024, 1024), Image.Resampling.BICUBIC))
    edges = cv2.Canny(cv2.GaussianBlur(image, (5, 5), 0), 35, 90)
    buffer = io.BytesIO()
    Image.fromarray(edges).convert('RGB').save(buffer, format='PNG')
    return buffer.getvalue()


def candidate_jobs(output):
    for class_id, (name, profiles) in PROFILES.items():
        for variant, description in enumerate(profiles):
            for view, angle in enumerate(('straight-on view', 'slightly oblique view')):
                ordinal = variant*2 + view
                candidate = f'fgdiv24_v1_c{class_id:02d}_{ordinal:02d}'
                target = {2: 'pair of scissors with one pivot and two finger loops',
                          8: 'manual hacksaw', 12: 'battery'}.get(class_id, name.lower())
                job = dict(candidate_id=candidate, class_id=class_id, class_name=name,
                           kind='foreground', scene_name='', variant=variant, view=view,
                           engine='control' if class_id in CONTROL_SCALE else 'base',
                           prompt=f'Product photo of one complete {target}: {description}. {angle}.',
                           prompt_2=(f'One {target}, {description}. Whole object centered on a plain light gray background. '
                                     'Real studio photo, no other objects.'),
                           negative_prompt=NEGATIVE, negative_prompt_2=NEGATIVE,
                           guidance_scale=5.0, seed=SEED + class_id*4 + ordinal,
                           image_path=str((output/'raw'/f'{candidate}.png').relative_to(fb.REPO_ROOT)))
                yield job


def build_plan(output, base):
    jobs = list(candidate_jobs(output))
    if {j['seed'] for j in jobs} & sources.stability.reserved_seeds(output.parent, output):
        raise ValueError('Pilot seeds overlap historical records')
    dependencies = [
        Path(__file__).resolve(), fb.DEFAULT_CONFIG, fb.repo_path(base['models_config']),
        Path(sources.__file__), Path(fb.__file__), Path(sources.prompt.__file__),
        Path(sources.prompt.completion.__file__), Path(sources.prompt.scoped.__file__),
        Path(sources.controlled.__file__), Path(sources.segmentation.__file__),
        fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py'),
    ]
    protected = {str(p.relative_to(fb.REPO_ROOT)):fb.sha256(p) for p in dependencies}
    for job in jobs:
        if job['engine'] != 'control':
            continue
        path = output/'controls'/f"{job['candidate_id']}.png"
        encoded = control_bytes(job['class_id'], job['variant'], job['view'])
        if path.exists():
            if path.is_symlink() or path.read_bytes() != encoded:
                raise ValueError(f'Control file differs from pinned design: {path}')
        else:
            path.parent.mkdir(exist_ok=True)
            partial = path.with_suffix('.partial')
            partial.write_bytes(encoded)
            partial.replace(path)
        key = str(path.relative_to(fb.REPO_ROOT))
        protected[key] = fb.sha256(path)
        job.update(control_path=key, control_sha256=protected[key],
                   controlnet_conditioning_scale=CONTROL_SCALE[job['class_id']])
    _, sam_files = sources.segmentation.model_snapshot(base['segmentation'], SAM_REVISION)
    return dict(jobs=jobs, catalog=dict(backgrounds=[],foregrounds=[]), protected_files=protected,
                software_versions={k:importlib.metadata.version(k) for k in ['torch','diffusers','transformers','Pillow']},
                model_revision_sam3=SAM_REVISION, model_files_sam3=sam_files,
                output_size=base['output_size'], steps=base['inference_steps'],
                automatic_training=False, training_use_forbidden=True, target_test_used=False)


def frozen_json(path, expected):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f'Frozen plan changed: {path}')
    else:
        fb.write_json(path, expected)


def mask_candidates(plan, base, raw, gpu):
    jobs = [{k:r[k] for k in ('candidate_id','class_id','class_name','image_path','sha256')}
            for r in raw if not r['auto_person_detected']]
    settings = json.loads(json.dumps(base['segmentation']))
    mask_plan = dict(jobs=jobs, settings=settings,
        model_revision=plan['model_revision_sam3'], model_files=plan['model_files_sam3'],
        software_versions=plan['software_versions'], training_use_forbidden=True,
        protected_files={**plan['protected_files'], **{j['image_path']:j['sha256'] for j in jobs}})
    root = OUTPUT/'masks'
    root.mkdir(exist_ok=True)
    frozen_json(root/'plan.json', mask_plan)
    return sources.segmentation.segment(mask_plan, root, gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    base = fb.load_yaml(fb.DEFAULT_CONFIG)
    with fb.stage_lock(OUTPUT, 'foreground_diversity'):
        plan = build_plan(OUTPUT, base)
        sources.prompt.completion.require_snapshot(fb, plan['protected_files'])
        fb.validate_background_conditionings(sources.prompt.completion.tokenizers_only(fb,base),plan['jobs'])
        screen = base['quality_gates']['person_screen']
        if fb.sha256(fb.repo_path(screen['model'])) != screen['model_sha256']:
            raise ValueError('Person-screen model differs')
        frozen_json(OUTPUT/'source_plan.json', plan)
        raw = sources.generate(plan,base,OUTPUT,args.gpu)
        if len(raw) != len(plan['jobs']):
            raise ValueError('Complete the raw batch before masking')
        masks = mask_candidates(plan,base,raw,args.gpu)
        reviews = sources.write_reviews(plan,OUTPUT)
        fb.write_json(OUTPUT/'source_status.json',dict(status='pending_visual_review',
            generated=len(raw), masked=len(masks), generated_by_class=dict(Counter(r['class_name'] for r in raw)),
            review_counts=dict(Counter(r['review_status'] for r in reviews)),
            training_use_forbidden=True, automatic_training=False))


if __name__ == '__main__':
    main()
