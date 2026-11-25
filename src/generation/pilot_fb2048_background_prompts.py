"""Replay accepted SDXL backgrounds, then change only surface/camera wording.

Replay and prompt variants are separate GPU stages with a manual reproduction
review boundary. These correlated diagnostic images are not new source diversity.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import complete_fb2048_backgrounds as completion
import pilot_fb2048_background_layouts as layout
import retry_fb2048_background_scenes as scoped

fb = completion.load_core()
DEFAULT_CONFIG = fb.REPO_ROOT/'configs/generation/fb2048_background_prompt_ablation_v1.yaml'
CONDITIONING = ['prompt', 'prompt_2', 'negative_prompt', 'negative_prompt_2', 'guidance_scale']
REPLAY_FIELDS = ['candidate_id', 'source_candidate_id', 'source_sha256', 'replay_sha256',
                 'review_status', 'reproduction_valid', 'notes']


def prompt_variants(reference, recipe):
    parts = reference['prompt'].split('. ')
    if len(parts) != 4 or reference['prompt_2'].count('Foreground table.') != 1:
        raise ValueError('Reference sentence structure differs; inspect before editing')
    # Preserve scene, original camera sentence, negatives and guidance.
    parts[2] = recipe['surface_sentence'].rstrip('.')
    surface = '. '.join(parts)
    camera = reference['prompt_2'].replace('Foreground table.', recipe['camera_sentence'])
    return [('replay', reference['prompt'], reference['prompt_2']),
            ('surface', surface, reference['prompt_2']),
            ('surface_camera', surface, camera)]


def build_plan(config, path, base):
    references = json.loads(fb.repo_path(config['reference_recipes']).read_text())
    if base['production']['locked'] is not True or config['training_use_forbidden'] is not True:
        raise ValueError('Diagnostic requires locked production and forbidden training')
    if config['policy_id'] != 'fb2048_review_policy_v2':
        raise ValueError('Object-specific review policy required')
    models_path = fb.repo_path(base['models_config'])
    if fb.sha256(models_path) != references['historical_models_sha256']:
        raise ValueError('Model settings differ from the historical reference')
    if base['output_size'] != references['output_size'] or base['inference_steps'] != references['inference_steps']:
        raise ValueError('Reference dimensions/steps must stay unchanged')
    state, protected = layout.source_state(fb, config, base)
    output = fb.repo_path(config['output_root']).resolve()
    if output.parent != fb.repo_path(base['output_root']).resolve() or output.name != config['experiment_id']:
        raise ValueError('Output must be a dedicated sibling of existing source pools')
    source = fb.repo_path(base['output_root'])/'pilot/backgrounds'
    accepted = {r['candidate_id']: r for r in fb.accepted_records(source/'manifest.json', source/'review.csv', base['quality_gates']['required_manual_checks']['backgrounds'])}
    records = {r['candidate_id']: r for r in references['records']}
    scenes = fb.load_yaml(fb.repo_path(base['scene_policy']))
    if set(config['scenes']) != set(scenes['scene_families']):
        raise ValueError('The reference set must cover all eight scenes')
    jobs = []
    for index, (scene, recipe) in enumerate(config['scenes'].items()):
        reference = records[recipe['reference_id']]
        original = accepted[reference['candidate_id']]
        for key in CONDITIONING + ['seed', 'sha256', 'generation_fingerprint', 'scene_name', 'class_id']:
            if reference[key] != original[key]:
                raise ValueError(f'Reference differs from accepted source: {key}')
        if reference['scene_name'] != scene:
            raise ValueError('Reference scene mismatch')
        spec = reference['original_generation_spec']
        if fb.generation_fingerprint(spec) != original['generation_fingerprint']:
            raise ValueError('Historical generation specification mismatch')
        for key in CONDITIONING + ['seed']:
            if spec[key] != original[key]:
                raise ValueError('Historical conditioning differs from reference')
        fb.verified_existing_image(fb.repo_path(reference['image_path']), tuple(base['output_size']), spec)
        for arm, prompt, prompt_2 in prompt_variants(reference, recipe):
            candidate = f'bg_prompt_{index:02d}_{arm}'
            jobs.append(dict(candidate_id=candidate, pair_id=f'prompt_pair_{index:02d}', arm=arm,
                             scene_name=scene, class_id=reference['class_id'], class_name=reference['class_name'],
                             seed=reference['seed'], prompt=prompt, prompt_2=prompt_2,
                             **{k: reference[k] for k in ['negative_prompt', 'negative_prompt_2', 'guidance_scale']},
                             source_candidate_id=reference['candidate_id'], source_sha256=reference['sha256'],
                             source_image_path=reference['image_path'],
                             image_path=str((output/'images'/f'{candidate}.png').relative_to(fb.REPO_ROOT))))
    for item in [path, fb.repo_path(config['reference_recipes']), fb.repo_path(config['source_inventory']),
                 fb.DEFAULT_CONFIG, models_path, fb.repo_path(base['scene_policy']),
                 fb.repo_path('configs/generation/fb2048_review_policy_v2.yaml'),
                 Path(__file__), Path(fb.__file__), Path(completion.__file__),
                 Path(layout.__file__), Path(scoped.__file__),
                 fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py'),
                 fb.repo_path('src/maintenance/audit_fb2048_sources.py')]:
        protected[str(item.relative_to(fb.REPO_ROOT))] = fb.sha256(item)
    return dict(experiment_id=config['experiment_id'], completion_id=config['experiment_id'], policy_id=config['policy_id'],
                source_state=state, protected_files=protected, jobs=jobs,
                output_size=base['output_size'], inference_steps=base['inference_steps'],
                software_versions={n: importlib.metadata.version(n) for n in ['diffusers', 'transformers', 'torch', 'Pillow']},
                protocol=config['review_protocol'], training_use_forbidden=True, target_test_used=False,
                historical_runtime_limitations=references['runtime_limitations'])


def spec_for(plan, job):
    return dict(job=job, plan_sha256=fb.generation_fingerprint(plan),
                size=plan['output_size'], steps=plan['inference_steps'])


def audit(plan, output):
    manifest_path = output/'manifest.json'
    if manifest_path.exists() != (output/'review.csv').exists():
        raise ValueError('Incomplete manifest/review publication')
    m = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    records = m.get('records', [])
    if m and m['plan_sha256'] != fb.generation_fingerprint(plan):
        raise ValueError('Output plan provenance differs')
    if m and fb.sha256(output/'runtime.json') != m['runtime_sha256']:
        raise ValueError('Recorded generation environment changed')
    jobs = {r['candidate_id']: r for r in plan['jobs']}
    if len({r['candidate_id'] for r in records}) != len(records):
        raise ValueError('Duplicate candidate IDs')
    for r in records:
        job = jobs[r['candidate_id']]
        if any(r.get(k) != v for k, v in job.items()):
            raise ValueError('Job metadata differs')
        path = fb.repo_path(r['image_path'])
        if fb.sha256(path) != r['sha256'] or 'auto_person_detected' not in r:
            raise ValueError('Image checksum or person screening missing')
        fb.verified_existing_image(path, tuple(plan['output_size']), spec_for(plan, job))
    reviews = completion.read_rows(output/'review.csv')
    ids = [r['candidate_id'] for r in reviews]
    if len(ids) != len(set(ids)) or set(ids) != {r['candidate_id'] for r in records}:
        raise ValueError('Reviews and generated records differ')
    return dict(generated=len(records), planned=len(jobs),
                generated_by_arm={a: sum(r['arm'] == a for r in records) for a in ['replay', 'surface', 'surface_camera']},
                training_use_forbidden=True, source_bank_unchanged=True,
                replay_pixel_comparisons={r['candidate_id']: r.get('pixel_comparison') for r in records if r['arm']=='replay'})


def require_replay_review(plan, output):
    manifest = json.loads((output/'manifest.json').read_text()) if (output/'manifest.json').exists() else {}
    records = {r['candidate_id']: r for r in manifest.get('records', []) if r['arm']=='replay'}
    rows = completion.read_rows(output/'replay_review.csv')
    reviews = {r['candidate_id']: r for r in rows}
    expected = {j['candidate_id'] for j in plan['jobs'] if j['arm']=='replay'}
    if not expected or len(rows) != len(reviews) or set(reviews) != expected or set(records) != expected:
        raise ValueError('Complete and review all eight reproductions before prompt changes')
    for candidate in expected:
        r, row = records[candidate], reviews[candidate]
        if (row['review_status'] != 'accepted' or row['reproduction_valid'] != 'yes'
                or row['source_candidate_id'] != r['source_candidate_id']
                or row['source_sha256'] != r['source_sha256'] or row['replay_sha256'] != r['sha256']
                or r['auto_person_detected'] is not False):
            raise ValueError(f'Reproduction not accepted against current hashes: {candidate}')


def pixel_comparison(left, right):
    with Image.open(left) as a, Image.open(right) as b:
        delta = np.abs(np.asarray(a.convert('RGB')).astype(np.int16)-np.asarray(b.convert('RGB')).astype(np.int16))
    return dict(exact_pixels=bool(not delta.any()), mean_absolute_channel_error=float(delta.mean()), max_channel_error=int(delta.max()))


def generate(plan, base, output, gpu, stage):
    scoped.generation_context(fb, plan)
    if stage == 'compare':
        require_replay_review(plan, output)
    arm_set = {'replay'} if stage == 'replay' else {'surface', 'surface_camera'}
    old = json.loads((output/'manifest.json').read_text())['records'] if (output/'manifest.json').exists() else []
    known = {r['candidate_id'] for r in old}
    todo = [j for j in plan['jobs'] if j['arm'] in arm_set and j['candidate_id'] not in known]
    if not todo:
        review_assets(output, old)
        return
    if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
        raise RuntimeError(f'Logical CUDA device {gpu} unavailable')
    pipe = fb.load_base_pipeline(fb.load_yaml(fb.repo_path(base['models_config'])), gpu)
    runtime = dict(gpu_name=torch.cuda.get_device_name(gpu), logical_gpu=gpu, cuda=torch.version.cuda,
                   pipeline_class=type(pipe).__name__, scheduler_class=type(pipe.scheduler).__name__,
                   scheduler_config=dict(pipe.scheduler.config), torch_dtype=str(pipe.unet.dtype),
                   software_versions=plan['software_versions'], random_generator_device='cpu')
    added = []
    try:
        runtime['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
        runtime['gpu_capability'] = list(torch.cuda.get_device_capability(gpu))
        driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True, check=True)
        runtime['driver_versions'] = sorted(set(driver.stdout.splitlines()))
        runtime_sha256 = freeze_runtime(output, runtime)
        fb.validate_background_conditionings(pipe, todo)
        for job in todo:
            started = time.monotonic()
            path = fb.repo_path(job['image_path']); spec = spec_for(plan, job)
            resumed = fb.verified_existing_image(path, tuple(plan['output_size']), spec)
            if not resumed:
                image = pipe(**{k: job[k] for k in CONDITIONING}, width=plan['output_size'][0], height=plan['output_size'][1],
                             num_inference_steps=plan['inference_steps'], generator=torch.Generator(device='cpu').manual_seed(job['seed'])).images[0]
                fb.save_image_atomic(image, path, spec)
            record = dict(job, sha256=fb.sha256(path), resumed_existing=resumed, seconds=round(time.monotonic()-started, 3))
            if job['arm']=='replay':
                record['pixel_comparison'] = pixel_comparison(path, fb.repo_path(job['source_image_path']))
            added.append(record)
            print(f'[{len(added)}/{len(todo)}] {job["candidate_id"]}', flush=True)
    finally:
        del pipe; fb.release(None)
    fb.apply_person_screen(base, added, gpu)
    reviews = completion.read_rows(output/'review.csv')
    ext = completion.load_extension()
    reviews = ext.append_review_rows(reviews, added, 'object_specific_v2_visual_review_required_not_auto_source_admission', fb.REVIEW_FIELDS)
    completion.require_snapshot(fb, plan['protected_files'])
    prior = json.loads((output/'manifest.json').read_text()) if (output/'manifest.json').exists() else {}
    completion.publish(fb, output, dict(plan_sha256=fb.generation_fingerprint(plan), records=old+added,
                                       runtime_history=prior.get('runtime_history', [])+[dict(stage=stage, **runtime)],
                                       runtime_sha256=runtime_sha256,
                                       training_use_forbidden=True, target_test_used=False, git=fb.git_state()), reviews)
    review_assets(output, old+added)


def review_assets(output, records):
    """Recover review artifacts after a post-publication interruption."""
    replay_review = output/'replay_review.csv'
    rows = completion.read_rows(replay_review)
    known = {r['candidate_id'] for r in rows}
    for r in records:
        if r['arm']=='replay' and r['candidate_id'] not in known:
            rows.append(dict(candidate_id=r['candidate_id'], source_candidate_id=r['source_candidate_id'],
                             source_sha256=r['source_sha256'], replay_sha256=r['sha256'], review_status='pending',
                             reproduction_valid='', notes='Compare with original; pixel equality is measured separately.'))
    if rows:
        temporary=output/'.replay_review.csv.partial'
        with temporary.open('w', newline='') as h:
            writer=csv.DictWriter(h,fieldnames=REPLAY_FIELDS);writer.writeheader();writer.writerows(rows)
        temporary.replace(replay_review)
    ext=completion.load_extension()
    for scene in dict.fromkeys(r['scene_name'] for r in records):
        group=[r for r in records if r['scene_name']==scene]
        ref=group[0]
        source=dict(ref,candidate_id=ref['source_candidate_id'],image_path=ref['source_image_path'])
        ext.save_retry_sheet([source]+group,output/'review_sheets'/f'{scene}.jpg')


def freeze_runtime(output, runtime):
    path=output/'runtime.json'
    if path.exists():
        if json.loads(path.read_text())!=runtime:
            raise ValueError('Runtime changed since replay; keep the same GPU/software/settings or use a separate diagnostic')
    else:
        fb.write_json(path,runtime)
    return fb.sha256(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['plan','preflight','replay','compare','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args()
    path=fb.repo_path(args.config); config=fb.load_yaml(path); base=fb.load_yaml(fb.repo_path(config['base_config']))
    output=fb.repo_path(config['output_root'])
    expected=build_plan(config,path,base)
    with fb.stage_lock(output,'background_prompt_ablation'):
        plan_path=output/'plan.json'
        if args.stage=='plan':
            if plan_path.exists() and json.loads(plan_path.read_text())!=expected:
                raise ValueError('Existing plan differs; use a separate version')
            if not plan_path.exists():fb.write_json(plan_path,expected)
            print(json.dumps(dict(status='planned',replay_images=8,later_prompt_variants=16,protected_files=len(expected['protected_files'])),indent=2));return
        plan=json.loads(plan_path.read_text())
        completion.require_snapshot(fb,plan['protected_files'])
        if plan!=expected:raise ValueError('Frozen plan differs from current inputs')
        completion.recover_publish(fb,output)
        if args.stage in ['preflight','replay','compare']:
            fb.validate_background_conditionings(completion.tokenizers_only(fb,base),plan['jobs'])
            screen=base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model']))!=screen['model_sha256']:
                raise ValueError('Person-screen model changed')
        audit(plan,output)
        if args.stage in ['replay','compare']:generate(plan,base,output,args.gpu,args.stage)
        completion.require_snapshot(fb,plan['protected_files'])
        report=dict(audit(plan,output),stage=args.stage,protected_files_unchanged=True)
        fb.write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
