"""Generate isolated, review-gated backgrounds for measured class-scene gaps.

The original pilot tree is read-only. Plans freeze every original file hash;
GPU output, resumable checkpoints and reviews live in a separate directory.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / 'configs/generation/fb2048_background_completion_v1.yaml'


def load_core():
    spec = importlib.util.spec_from_file_location('fb2048_completion_core', REPO_ROOT / 'src/generation/run_sdxl_fb2048_pipeline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_extension():
    spec = importlib.util.spec_from_file_location('fb_completion_review', REPO_ROOT/'src/generation/extend_sdxl_fb2048_candidates.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(fb, root):
    if any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Protected pilot must not contain symlinks')
    return {str(p.relative_to(REPO_ROOT)): fb.sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def require_snapshot(fb, expected):
    for name, digest in expected.items():
        path = REPO_ROOT / name
        if not path.is_file() or path.is_symlink() or fb.sha256(path) != digest:
            raise ValueError(f'Protected source changed: {name}')


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_rows(fb, path, rows):
    temporary = path.with_suffix('.csv.partial')
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fb.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def build_plan(fb, config, config_path, base):
    pilot = fb.repo_path(base['output_root']) / 'pilot'
    output = fb.repo_path(config['output_root']).resolve()
    if output == pilot or output.is_relative_to(pilot.resolve()):
        raise ValueError('Completion output must be outside the protected pilot')
    evidence_path = fb.repo_path(config['review_evidence'])
    evidence = json.loads(evidence_path.read_text())['report']
    source = pilot / 'backgrounds'
    rows = read_rows(source / 'review.csv')
    if any(r['review_status'] == 'pending' for r in rows):
        raise ValueError('Finish original background review before planning')
    if fb.sha256(source / 'review.csv') != evidence['review_after_sha256']:
        raise ValueError('Source review differs from the recorded final screening')
    if base['production']['locked'] is not True or base['training_use_forbidden'] is not True:
        raise ValueError('Production must stay locked and training forbidden')
    # The evidence excludes thin legacy Saw support; recompute rather than trust quota totals.
    accepted = fb.accepted_records(source / 'manifest.json', source / 'review.csv', base['quality_gates']['required_manual_checks']['backgrounds'])
    eligible, legacy_failures = [], []
    for row in accepted:
        try:
            fb.reviewed_support_bbox(row, *base['output_size'])
            eligible.append(row)
        except ValueError:
            legacy_failures.append(row['candidate_id'])
    fb.require_foreground_gate_before_backgrounds(base, {'accepted_foregrounds_per_class': 1}, pilot)
    count = Counter((int(r['class_id']), r['scene_name']) for r in eligible)
    pairs = []
    for q in evidence['class_scene_quotas']:
        n = count[(q['class_id'], q['scene_name'])]
        if n != q['eligible_under_generic_support_gate']:
            raise ValueError('Quota evidence does not match current source support gates')
        if n < 2:
            pairs.append(dict(class_id=q['class_id'], class_name=q['class_name'], scene_name=q['scene_name'], missing=2-n))
    copies = int(config['candidates_per_missing_slot'])
    if copies < 1:
        raise ValueError('At least one candidate per missing slot is required')
    jobs = []
    scene_draws = Counter()
    # Round-robin so small diagnostic runs visit different deficient pairs.
    for draw in range(max(p['missing'] * copies for p in pairs)):
        for index, pair in enumerate(pairs):
            if draw >= pair['missing'] * copies:
                continue
            axis = index + draw * len(pairs)
            variant = scene_draws[pair['scene_name']]
            scene_draws[pair['scene_name']] += 1
            material = config['materials'][variant % len(config['materials'])]
            view = config['views'][(variant // len(config['materials'])) % len(config['views'])]
            lighting = config['lighting'][(variant // (len(config['materials'])*len(config['views']))) % len(config['lighting'])]
            context = config['contexts'][pair['scene_name']]
            values = dict(material=material, view=view, lighting=lighting, context=context)
            cid = f"bg_completion_c{pair['class_id']:02d}_{pair['scene_name']}_{draw:02d}"
            jobs.append(dict(candidate_id=cid, class_id=pair['class_id'], class_name=pair['class_name'], scene_name=pair['scene_name'], image_path=str((output / 'images' / f'{cid}.png').relative_to(REPO_ROOT)), seed=int(config['seed'])+axis, prompt=config['prompt_template'].format(**values), prompt_2=config['prompt_2_template'].format(**values), negative_prompt=config['negative_prompt'], negative_prompt_2=config['negative_prompt_2'], guidance_scale=float(config['guidance_scales'][(index+draw) % len(config['guidance_scales'])])))
    original = json.loads((source / 'manifest.json').read_text())['records']
    fb.require_manifest_hashes(original, 'image_path', 'sha256', 'protected backgrounds')
    if {j['seed'] for j in jobs} & {r['seed'] for r in original}:
        raise ValueError('Completion seeds collide with existing backgrounds')
    if len({(j['prompt'], j['prompt_2']) for j in jobs}) != len(jobs):
        raise ValueError('Duplicate completion prompts')
    protected = snapshot(fb, pilot)
    for path in (config_path, fb.repo_path(config['base_config']), fb.repo_path(base['models_config']), evidence_path, Path(__file__), REPO_ROOT / 'src/generation/run_sdxl_fb2048_pipeline.py', REPO_ROOT / 'src/generation/extend_sdxl_fb2048_candidates.py'):
        protected[str(path.relative_to(REPO_ROOT))] = fb.sha256(path)
    return dict(format_version=1, completion_id=config['completion_id'], production_locked=True, training_use_forbidden=True, protected_files=protected, output_root=str(output.relative_to(REPO_ROOT)), pairs=pairs, missing_slots=sum(p['missing'] for p in pairs), candidates=len(jobs), legacy_support_excluded=legacy_failures, jobs=jobs)


def validate_plan(fb, plan, config, config_path, base):
    require_snapshot(fb, plan['protected_files'])
    expected = build_plan(fb, config, config_path, base)
    if plan != expected:
        raise ValueError('Plan differs from the frozen config, schedule or protected source tree')


def tokenizers_only(fb, base):
    from transformers import CLIPTokenizer
    model = fb.load_yaml(fb.repo_path(base['models_config']))['sdxl']['base_model']
    return SimpleNamespace(**{key: CLIPTokenizer.from_pretrained(model['id'], subfolder=key, revision=model['revision'], local_files_only=True) for key in ('tokenizer','tokenizer_2')})


def generation_spec(fb, job, plan, base):
    return dict(**job, completion_plan_sha256=fb.generation_fingerprint(plan), size=base['output_size'], steps=int(base['inference_steps']))


def audit_outputs(fb, plan, base, output):
    manifest_path, review_path = output / 'manifest.json', output / 'review.csv'
    jobs = {j['candidate_id']: j for j in plan['jobs']}
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest and manifest.get('plan_sha256') != fb.generation_fingerprint(plan):
        raise ValueError('Completion manifest has different plan provenance')
    records = manifest.get('records', [])
    if len({r['candidate_id'] for r in records}) != len(records):
        raise ValueError('Duplicate completion candidate IDs')
    for row in records:
        job = jobs[row['candidate_id']]
        for key in job:
            if row[key] != job[key]:
                raise ValueError(f'Completion metadata changed: {row["candidate_id"]}/{key}')
        path = fb.repo_path(row['image_path'])
        if fb.sha256(path) != row['sha256']:
            raise ValueError(f'Completion image hash mismatch: {path}')
        fb.verified_existing_image(path, tuple(base['output_size']), generation_spec(fb, job, plan, base))
        if 'auto_person_detected' not in row:
            raise ValueError('Completion image lacks person screening')
    if manifest_path.exists() != review_path.exists():
        raise ValueError('Completion manifest/review pair is incomplete')
    accepted = fb.accepted_records(manifest_path, review_path, base['quality_gates']['required_manual_checks']['backgrounds']) if manifest_path.exists() else []
    for row in accepted:
        fb.reviewed_support_bbox(row, *base['output_size'])
    reviews = read_rows(review_path)
    original_root = fb.repo_path(base['output_root'])/'pilot/backgrounds'
    original = json.loads((original_root/'manifest.json').read_text())['records']
    original_accepted = fb.accepted_records(original_root/'manifest.json', original_root/'review.csv', base['quality_gates']['required_manual_checks']['backgrounds'])
    # Exact and near duplicates cannot count as distinct accepted backgrounds.
    if accepted:
        fb.require_unique_files(original_accepted+accepted, 'image_path', 'accepted original and completion backgrounds')
        fb.require_perceptual_uniqueness(original_accepted+accepted, 'image_path', 'accepted original and completion backgrounds', int(base['quality_gates']['perceptual_hash']['background_max_hamming_distance']))
    collisions = []
    hashes = [(r['candidate_id'], fb.difference_hash(fb.repo_path(r['image_path']))) for r in original]
    for row in records:
        value = fb.difference_hash(fb.repo_path(row['image_path']))
        for cid, other in hashes:
            distance = (value ^ other).bit_count()
            if distance <= int(base['quality_gates']['perceptual_hash']['background_max_hamming_distance']):
                collisions.append(dict(left=cid, right=row['candidate_id'], hamming_distance=distance))
        hashes.append((row['candidate_id'], value))
    eligible = []
    for row in original_accepted+accepted:
        try:
            fb.reviewed_support_bbox(row, *base['output_size'])
            eligible.append(row)
        except ValueError:
            if row in accepted:
                raise
    counts = Counter((int(r['class_id']),r['scene_name']) for r in eligible)
    pairs = {(int(r['class_id']),r['scene_name']) for r in original}
    missing = sum(max(0,2-counts[pair]) for pair in pairs)
    return dict(generated=len(records), planned=len(jobs), ungenerated=len(jobs)-len(records), review_counts=dict(Counter(r['review_status'] for r in reviews)), accepted_new=len(accepted), remaining_class_scene_slots=missing, near_duplicate_candidates_for_review=collisions, background_quota_complete=missing==0, production_locked=True, training_use_forbidden=True)


def recover_publish(fb, output):
    """Finish an interrupted two-file publication, never overwrite later manual edits."""
    journal = output/'publish_transaction.json'
    if not journal.exists():
        return
    data = json.loads(journal.read_text())
    for name in ('manifest.json', 'review.csv'):
        path = output/name
        current = fb.sha256(path) if path.exists() else None
        if current not in (data['before'][name], data['after'][name]):
            raise ValueError(f'Interrupted publication conflicts with manual edits: {name}')
    for name in ('manifest.json', 'review.csv'):
        path = output/name
        if path.exists() and fb.sha256(path) == data['after'][name]:
            continue
        staged = output/data['staged'][name]
        if fb.sha256(staged) != data['after'][name]:
            raise ValueError(f'Corrupt publication transaction: {name}')
        staged.replace(path)
    journal.unlink()


def publish(fb, output, manifest, reviews):
    recover_publish(fb, output)
    staged = {'manifest.json': 'manifest.publish.json', 'review.csv': 'review.publish.csv'}
    fb.write_json(output/staged['manifest.json'], manifest)
    write_rows(fb, output/staged['review.csv'], reviews)
    before = {n: fb.sha256(output/n) if (output/n).exists() else None for n in staged}
    after = {n: fb.sha256(output/p) for n,p in staged.items()}
    fb.write_json(output/'publish_transaction.json', dict(before=before, after=after, staged=staged))
    recover_publish(fb, output)


def generate(fb, plan, base, output, gpu, limit):
    import torch
    if fb.git_state()['dirty']:
        raise RuntimeError('Commit completion code/config before GPU generation')
    if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
        raise RuntimeError(f'Logical CUDA device {gpu} unavailable')
    audit_outputs(fb, plan, base, output)
    jobs = plan['jobs'][:limit] if limit else plan['jobs']
    # Keep completed records and their manual reviews immutable on resume.
    old_records = json.loads((output/'manifest.json').read_text())['records'] if (output/'manifest.json').exists() else []
    old_ids = {r['candidate_id'] for r in old_records}
    todo = [j for j in jobs if j['candidate_id'] not in old_ids]
    if not todo:
        return
    models = fb.load_yaml(fb.repo_path(base['models_config']))
    pipe = fb.load_base_pipeline(models, gpu)
    fb.validate_background_conditionings(pipe, todo)
    added = []
    try:
        for job in todo:
            path = fb.repo_path(job['image_path'])
            spec = generation_spec(fb, job, plan, base)
            resumed = fb.verified_existing_image(path, tuple(base['output_size']), spec)
            if not resumed:
                image = pipe(**{k:job[k] for k in ('prompt','prompt_2','negative_prompt','negative_prompt_2','guidance_scale')}, width=base['output_size'][0], height=base['output_size'][1], num_inference_steps=int(base['inference_steps']), generator=torch.Generator(device='cpu').manual_seed(job['seed'])).images[0]
                fb.save_image_atomic(image, path, spec)
            added.append(dict(**job, sha256=fb.sha256(path), resumed_existing=resumed))
            print(f'[{len(added)}/{len(todo)}] {job["candidate_id"]}', flush=True)
    finally:
        del pipe
        fb.release(None)
    fb.apply_person_screen(base, added, gpu)
    review_rows = read_rows(output/'review.csv')
    ext = load_extension()
    review_rows = ext.append_review_rows(review_rows, added, 'completion_source_requires_visual_and_support_review', fb.REVIEW_FIELDS)
    require_snapshot(fb, plan['protected_files'])
    publish(fb, output, dict(completion_id=plan['completion_id'], plan_sha256=fb.generation_fingerprint(plan), records=old_records+added, training_use_forbidden=True), review_rows)
    for pair in plan['pairs']:
        subset = [r for r in old_records+added if r['class_id']==pair['class_id'] and r['scene_name']==pair['scene_name']]
        if subset:
            ext.save_retry_sheet(subset, output/'review_sheets'/f"c{pair['class_id']:02d}_{pair['scene_name']}.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--stage', choices=['plan','preflight','generate','audit'], required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--limit', type=int, help='Generate only the first N planned candidates; rerun without limit to finish')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    fb = load_core()
    config_path = fb.repo_path(args.config)
    config = fb.load_yaml(config_path)
    base = fb.load_yaml(fb.repo_path(config['base_config']))
    output = fb.repo_path(config['output_root'])
    # Also validates the output location before a directory or lock can be created.
    expected = build_plan(fb, config, config_path, base)
    if args.limit and args.limit > expected['candidates']:
        parser.error('--limit exceeds planned candidate count')
    with fb.stage_lock(output, 'background_completion'):
        plan_path = output/'plan.json'
        if args.stage=='plan':
            if plan_path.exists() and json.loads(plan_path.read_text()) != expected:
                raise ValueError('Existing plan differs; refusing overwrite')
            if not plan_path.exists():
                fb.write_json(plan_path, expected)
            print(json.dumps(dict(status='planned', missing_slots=expected['missing_slots'], deficient_pairs=len(expected['pairs']), candidates=expected['candidates'], protected_files=len(expected['protected_files'])), indent=2))
            return
        plan = json.loads(plan_path.read_text())
        validate_plan(fb, plan, config, config_path, base)
        recover_publish(fb, output)
        if args.stage in ('preflight','generate'):
            fb.validate_background_conditionings(tokenizers_only(fb, base), plan['jobs'])
            screen = base['quality_gates']['person_screen']
            if fb.sha256(fb.repo_path(screen['model'])) != screen['model_sha256']:
                raise ValueError('Frozen person model hash mismatch')
        if args.stage=='generate':
            generate(fb, plan, base, output, args.gpu, args.limit)
        result = audit_outputs(fb, plan, base, output)
        require_snapshot(fb, plan['protected_files'])
        report = dict(stage=args.stage, protected_sources_unchanged=True, **result)
        fb.write_json(output/'audit.json', report)
        print(json.dumps(report, indent=2))


if __name__=='__main__':
    main()
