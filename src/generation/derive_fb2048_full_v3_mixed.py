"""Apply the executed cut-paste degradation recipe to the accepted full-v3 set."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

from fb2048_release import compose
from extend_sdxl_fb2048_candidates import save_retry_sheet

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'augmentation'))
from generate_copypaste_dataset import apply_degradations, build_degradation_schedule

fb = compose.fb
ROOT = fb.repo_path('data/synthetic/sdxl_fb2048_v2/final_reuse_v3_full_generation')
POLICY = fb.repo_path('configs/generation/genai_degradation_v1.yaml')
CP_POLICY = fb.repo_path('configs/generation/copy_paste_v1.yaml')
COUNTS = (512, 1024, 1532, 2048)
SEED = 60002


def build_plan(root):
    source = root / 'clean' / 'manifest.json'
    acceptance = root / 'clean_acceptance.json'
    approved = json.loads(acceptance.read_text())
    source_hash = fb.sha256(source)
    if approved['manifest_sha256'] != source_hash or approved['accepted_images'] != 2048:
        raise ValueError('Clean acceptance does not match the full-v3 manifest')
    records = json.loads(source.read_text())['records']
    prefix = Counter(row['class_id'] for row in records)
    if len(records) != 2048 or prefix != Counter({index: 128 for index in range(16)}):
        raise ValueError('Expected the complete class-balanced full-v3 manifest')
    policy = fb.load_yaml(POLICY)
    original = fb.load_yaml(CP_POLICY)['degradation']
    if any(policy[key] != original[key] for key in ('per_class_per_32_images', 'levels')):
        raise ValueError('The mixed policy differs from the executed cut-paste recipe')

    per_block = policy['per_class_per_32_images']
    schedules = {c: build_degradation_schedule(n, per_block, SEED + c) for c, n in prefix.items()}
    offsets = Counter()
    jobs = []
    for index, row in enumerate(records):
        cid = row['class_id']
        jobs.append(dict(
            candidate_id=row['candidate_id'], class_id=cid, scene_name=row['scene_name'],
            severity=schedules[cid][offsets[cid]], seed=SEED + index,
            bbox_xyxy=row['bbox_xyxy'], clean_image_path=row['image_path'],
            clean_image_sha256=row['image_sha256'], clean_label_path=row['label_path'],
            clean_label_sha256=row['label_sha256'],
        ))
        offsets[cid] += 1
    subsets = {'512': [j['candidate_id'] for j in jobs[:512]],
               '1024': [j['candidate_id'] for j in jobs[:1024]],
               '2048': [j['candidate_id'] for j in jobs]}
    # Start with the balanced 1,536 prefix. Remove one of each severity from
    # four distinct classes and scenes while keeping the 1,024 prefix intact.
    excluded = set()
    classes, scenes = set(), set()
    for severity in per_block:
        job = next(j for j in reversed(jobs[1024:1536])
                   if j['severity'] == severity and j['class_id'] not in classes and j['scene_name'] not in scenes)
        excluded.add(job['candidate_id'])
        classes.add(job['class_id'])
        scenes.add(job['scene_name'])
    subsets['1532'] = [j['candidate_id'] for j in jobs[:1536] if j['candidate_id'] not in excluded]
    validate_subsets(jobs, subsets, per_block)
    implementation = [Path(__file__), Path(sys.modules[apply_degradations.__module__].__file__)]
    return dict(jobs=jobs, subsets=subsets, clean_manifest_sha256=source_hash,
                clean_acceptance_sha256=fb.sha256(acceptance), policy_sha256=fb.sha256(POLICY),
                implementation={str(path.relative_to(fb.REPO_ROOT)): fb.sha256(path) for path in implementation},
                opencv_version=cv2.__version__, numpy_version=np.__version__), policy


def validate_subsets(jobs, subsets, per_block):
    registry = {j['candidate_id']: j for j in jobs}
    prior = set()
    for count in COUNTS:
        ids = subsets[str(count)]
        if len(set(ids)) != count or len(ids) != count or not prior <= set(ids):
            raise ValueError(f'Invalid nested subset {count}')
        prior = set(ids)
        rows = [registry[cid] for cid in ids]
        blocks = (1536 if count == 1532 else count) // 512
        class_counts = Counter(r['class_id'] for r in rows)
        strata = Counter((r['class_id'], r['severity']) for r in rows)
        if count == 1532:
            if sorted(class_counts.values()) != [95] * 4 + [96] * 12:
                raise ValueError('Expected four classes with 95 images and twelve with 96')
            if Counter(r['severity'] for r in rows) != Counter({s: 48 * n - 1 for s, n in per_block.items()}):
                raise ValueError('The 1,532 subset has unexpected degradation counts')
        elif strata != Counter({(c, s): blocks * n for c in range(16) for s, n in per_block.items()}):
            raise ValueError(f'Unexpected per-class severity counts in {count}')


def publish(output, job, policy, plan_hash):
    final = output / 'items' / job['candidate_id']
    image, label = (fb.repo_path(job[f'clean_{key}_path']) for key in ('image', 'label'))
    for key, path in (('image', image), ('label', label)):
        if fb.sha256(path) != job[f'clean_{key}_sha256']:
            raise ValueError(f'Clean source changed: {path}')
    with tempfile.TemporaryDirectory(prefix='.item_', dir=output) as temp:
        item = Path(temp) / 'item'
        item.mkdir()
        result = item / 'image.png'
        operations = []
        if job['severity'] == 'clean':
            shutil.copyfile(image, result)
        else:
            clean = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if clean is None or clean.shape != (1024, 1024, 3):
                raise ValueError(f'Invalid clean image: {image}')
            degraded, operations = apply_degradations(clean, job['severity'], policy, random.Random(job['seed']))
            if not operations or degraded.shape != clean.shape or np.array_equal(clean, degraded):
                raise ValueError(f'Degradation did not produce the expected image: {image}')
            if not cv2.imwrite(str(result), degraded):
                raise OSError(f'Could not write {result}')
        shutil.copyfile(label, item / 'label.txt')
        row = dict(job, plan_sha256=plan_hash, operations=operations)
        for key, name in (('image', 'image.png'), ('label', 'label.txt')):
            row[key + '_path'] = str((final / name).relative_to(fb.REPO_ROOT))
            row[key + '_sha256'] = fb.sha256(item / name)
        fb.write_json(item / 'record.json', row)
        item.rename(final)


def audit(output, jobs, plan_hash, *, complete=False):
    items = output / 'items'
    if set(p.name for p in items.iterdir()) - {j['candidate_id'] for j in jobs}:
        raise ValueError('Unexpected item in the mixed dataset')
    rows = []
    for job in jobs:
        path = items / job['candidate_id']
        if not path.exists():
            if complete:
                raise FileNotFoundError(path)
            continue
        row = json.loads((path / 'record.json').read_text())
        if row['plan_sha256'] != plan_hash or any(row[k] != v for k, v in job.items()):
            raise ValueError(f'Mixed item provenance changed: {path}')
        for key, name in (('image', 'image.png'), ('label', 'label.txt')):
            if fb.repo_path(row[key + '_path']) != path / name or fb.sha256(path / name) != row[key + '_sha256']:
                raise ValueError(f'Mixed item changed: {path / name}')
        if row['label_sha256'] != job['clean_label_sha256']:
            raise ValueError(f'Mixed label differs from clean label: {path}')
        clean = job['severity'] == 'clean'
        if clean != (row['image_sha256'] == job['clean_image_sha256']) or clean == bool(row['operations']):
            raise ValueError(f'Mixed item does not match its assigned severity: {path}')
        with Image.open(path / 'image.png') as image:
            if image.mode != 'RGB' or image.size != (1024, 1024):
                raise ValueError(f'Unexpected image format: {path}')
        rows.append(row)
    return rows


def derive(output, plan, policy):
    with fb.stage_lock(output, 'fb_full_v3_mixed'):
        plan_path = output / 'plan.json'
        if not plan_path.exists():
            fb.write_json(plan_path, plan)
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing mixed dataset has a different recipe or source')
        plan_hash = fb.sha256(plan_path)
        (output / 'items').mkdir(exist_ok=True)
        existing = {r['candidate_id'] for r in audit(output, plan['jobs'], plan_hash)}
        for index, job in enumerate(plan['jobs'], 1):
            if job['candidate_id'] not in existing:
                publish(output, job, policy, plan_hash)
            if index % 64 == 0:
                print(f'[mixed {index}/{len(plan["jobs"])}]', flush=True)
        records = audit(output, plan['jobs'], plan_hash, complete=True)
        exports = compose.export_yolo(output, records)
        for count in COUNTS:
            path = output / f'FBM{count:04d}.txt'
            path.write_text(''.join(f'./images/{Path(exports[cid]).name}\n' for cid in plan['subsets'][str(count)]),
                            encoding='utf-8')
        for severity in policy['per_class_per_32_images']:
            selection = [r for r in records if r['severity'] == severity]
            for start in range(0, len(selection), 16):
                save_retry_sheet(selection[start:start + 16],
                                 output / 'review_sheets' / f'{severity}_{start // 16:03d}.jpg')
        fb.write_json(output / 'manifest.json', dict(status='pending_visibility_review', records=records,
                      plan_sha256=plan_hash, distribution=dict(Counter(r['severity'] for r in records)),
                      subsets={str(n): fb.sha256(output / f'FBM{n:04d}.txt') for n in COUNTS}))
    print(f'[mixed] 2,048 images ready for visibility review: {output / "review_sheets"}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    plan, policy = build_plan(ROOT)
    if args.preflight_only:
        severities = {job['candidate_id']: job['severity'] for job in plan['jobs']}
        print(json.dumps({count: dict(Counter(severities[cid] for cid in ids))
                          for count, ids in plan['subsets'].items()}))
    else:
        derive(ROOT / 'mixed_cp_recipe', plan, policy)


if __name__ == '__main__':
    main()
