"""Repair four reviewed FB2048 failures without generative geometry editing.

CPU only. Copy twelve reviewed finals byte for byte, rebuild four composites,
and leave the repaired rows pending review. This is a pilot ablation, not a
production release or a replacement for learned image harmonization.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

import run_sdxl_fb2048_pipeline as fb

REPAIR_CLASSES = {2, 5, 6, 8}
DEFAULT_PLAN = fb.REPO_ROOT / 'configs/generation/fb2048_pilot_placement_v4.yaml'


def validate_geometry(record: dict) -> None:
    with Image.open(fb.repo_path(record['mask_path'])) as im:
        box = im.convert('L').getbbox()
        width, height = im.size
    if box is None or list(box) != record['bbox_xyxy']:
        raise ValueError('Retained mask differs from recorded box')
    x1, y1, x2, y2 = box
    values = list(map(float, fb.repo_path(record['label_path']).read_text().split()))
    expected = [record['class_id'], (x1+x2)/(2*width), (y1+y2)/(2*height),
                (x2-x1)/width, (y2-y1)/height]
    if len(values) != 5 or not np.allclose(values, expected, rtol=0, atol=1e-8):
        raise ValueError('Final label does not match retained mask')


def prepare(plan_path: Path):
    config = fb.load_yaml(fb.DEFAULT_CONFIG)
    scenes = fb.load_yaml(fb.repo_path(config['scene_policy']))
    fb.validate_config(config, scenes, 'pilot')
    if config['production']['locked'] is not True:
        raise ValueError('Repair requires locked production')
    plan = fb.load_placement_plan(plan_path)
    if (set(plan.get('repair_class_ids', [])) != REPAIR_CLASSES
            or plan.get('repair_method') != 'deterministic_color_match_contact_shadow_no_diffusion'):
        raise ValueError('Only the four reviewed failures may be repaired')
    root = fb.repo_path(config['output_root']) / 'pilot'
    # Resolve only immediate sibling directories inside this pilot.
    parent_name = plan['repair_parent']
    if Path(parent_name).name != parent_name or not parent_name.startswith('final_'):
        raise ValueError('Invalid repair parent')
    parent = root / parent_name
    if fb.sha256(parent / 'manifest.json') != plan['parent_manifest_sha256']:
        raise ValueError('Parent manifest changed')
    if fb.sha256(parent / 'review.csv') != plan['parent_review_sha256']:
        raise ValueError('Parent review changed; inspect and re-freeze the repair plan')
    old_plan_path = fb.repo_path(plan['parent_placement_plan'])
    if fb.sha256(old_plan_path) != plan['parent_placement_plan_sha256']:
        raise ValueError('Parent placement plan changed')
    old_plan = fb.load_placement_plan(old_plan_path)
    old_rows = {r['class_id']: r for r in old_plan['placements']}
    for row in plan['placements']:
        if row['class_id'] not in REPAIR_CLASSES and row != old_rows[row['class_id']]:
            raise ValueError('Unrepaired class placement must remain unchanged')
    manifest = json.loads((parent / 'manifest.json').read_text())
    if manifest['placement_plan_sha256'] != plan['parent_placement_plan_sha256']:
        raise ValueError('Parent provenance does not match placement plan')
    records = manifest['records']
    if len(records) != 16 or {r['class_id'] for r in records} != set(range(16)):
        raise ValueError('Parent requires all 16 classes exactly once')
    accepted = fb.accepted_records(parent / 'manifest.json', parent / 'review.csv',
                                  config['quality_gates']['required_manual_checks']['final'])
    if {r['class_id'] for r in accepted} != set(range(16)) - REPAIR_CLASSES:
        raise ValueError('The other twelve parent images must have complete accepted reviews')
    with (parent / 'review.csv').open(newline='') as h:
        reviews = {r['candidate_id']: r for r in csv.DictReader(h)}
    if any(reviews[r['candidate_id']]['review_status'] != 'rejected'
           for r in records if r['class_id'] in REPAIR_CLASSES):
        raise ValueError('Repair requires the four rejected parent rows')
    for path_key, hash_key in [('image_path','image_sha256'), ('label_path','label_sha256'),
                               ('mask_path','mask_sha256'), ('control_path','control_sha256')]:
        fb.require_manifest_hashes(records, path_key, hash_key, 'repair parent')
    for record in records:
        validate_geometry(record)
    fb.require_segmented_source_alignment(config, root)
    checks = config['quality_gates']['required_manual_checks']
    backgrounds = fb.accepted_records(root/'backgrounds/manifest.json',root/'backgrounds/review.csv',checks['backgrounds'])
    foregrounds = fb.accepted_records(root/'segmented_foregrounds/manifest.json',root/'segmented_foregrounds/review.csv',checks['segmented_foregrounds'])
    config['_placement_plan'] = plan
    config['_placement_plan_sha256'] = fb.sha256(plan_path)
    rendered = {}
    for class_id in sorted(REPAIR_CLASSES):
        bg = next(r for r in backgrounds if int(r['class_id']) == class_id)
        fg = next(r for r in foregrounds if int(r['class_id']) == class_id)
        rendered[class_id] = fb.planned_composite(config, bg, fg)
    if fb.final_output(config, root).exists():
        raise FileExistsError('Refusing to overwrite repaired final directory')
    return config, root, manifest, reviews, rendered


def repair(plan_path: Path, preflight_only: bool = False) -> None:
    config, root, parent_manifest, reviews, rendered = prepare(plan_path)
    if preflight_only:
        print(json.dumps({'status':'repair_preflight_passed','gpu_required':False,
                          'reuse':12,'repair':4,'output':str(fb.final_output(config,root)),
                          'repaired_boxes':{c:list(item[1].getbbox()) for c,item in rendered.items()}},indent=2))
        return
    if fb.git_state()['dirty']:
        raise RuntimeError('Commit the frozen repair before writing final outputs')
    output = fb.final_output(config, root)
    with fb.stage_lock(root, 'repair_composition'):
        if output.exists():
            raise FileExistsError(output)
        for name in ('images','labels','masks','controls'):
            (output/name).mkdir(parents=True, exist_ok=True)
        records = []
        for original in parent_manifest['records']:
            record = dict(original)
            class_id = record['class_id']
            for key, folder in [('image_path','images'),('label_path','labels'),('mask_path','masks'),('control_path','controls')]:
                destination = output/folder/Path(original[key]).name
                record[key] = str(destination.relative_to(fb.REPO_ROOT))
                if class_id not in REPAIR_CLASSES:
                    shutil.copyfile(fb.repo_path(original[key]), destination)
            record['parent_candidate_id'] = original['candidate_id']
            record['parent_image_sha256'] = original['image_sha256']
            record['composition_method'] = ('deterministic_color_match_contact_shadow_no_diffusion'
                                             if class_id in REPAIR_CLASSES else 'parent_final_byte_copy')
            if class_id in REPAIR_CLASSES:
                image, mask, _, _, _, support = rendered[class_id]
                image.save(fb.repo_path(record['image_path']))
                mask.save(fb.repo_path(record['mask_path']))
                _, control = fb.target_controls(mask, int(config['harmonization']['mask_padding_px']))
                control.save(fb.repo_path(record['control_path']))
                x1,y1,x2,y2 = box = mask.getbbox()
                width,height = image.size
                fb.repo_path(record['label_path']).write_text(
                    f'{class_id} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n')
                record.update(bbox_xyxy=list(box), reviewed_support_xyxy=list(support),
                              seed=None, auto_person_detected=False, auto_person_confidence=0.0,
                              person_screen_method='inherited_reviewed_sources_no_generative_edits')
            for key, hash_key in [('image_path','image_sha256'),('label_path','label_sha256'),
                                  ('mask_path','mask_sha256'),('control_path','control_sha256')]:
                record[hash_key] = fb.sha256(fb.repo_path(record[key]))
                if class_id not in REPAIR_CLASSES and record[hash_key] != original[hash_key]:
                    raise ValueError('Reused output must match parent bytes')
            record['training_use_forbidden'] = True
            validate_geometry(record)
            records.append(record)
        fb.require_unique_files(records,'image_path','repaired final')
        fb.require_perceptual_uniqueness(records,'image_path','repaired final',int(config['quality_gates']['perceptual_hash']['final_max_hamming_distance']))
        fb.write_json(output/'manifest.json', {
            'status':'generated_pending_final_review','training_use_forbidden':True,'target_test_used':False,
            'git':fb.git_state(),'config_sha256':fb.sha256(fb.DEFAULT_CONFIG),
            'models_sha256':fb.sha256(fb.repo_path(config['models_config'])),
            'script_sha256':fb.sha256(Path(__file__)),
            'composition_script_sha256':fb.sha256(Path(fb.__file__)),
            'placement_plan_sha256':config['_placement_plan_sha256'],
            'parent_manifest_sha256':config['_placement_plan']['parent_manifest_sha256'],
            'parent_review_sha256':config['_placement_plan']['parent_review_sha256'],
            'review_boundary':'12 inherited assistant pilot decisions; 4 repaired rows require fresh review',
            'records':records})
        fb.write_review(output/'review.csv', records,'repaired_geometry_no_diffusion_pilot')
        with (output/'review.csv').open(newline='') as h:
            updated=list(csv.DictReader(h))
        for row in updated:
            if int(row['class_id']) not in REPAIR_CLASSES:
                prior=reviews[row['candidate_id']]
                for key in fb.REVIEW_FIELDS:
                    if key not in {'candidate_id','class_id','class_name','scene_name','image_path'}:
                        row[key]=prior[key]
        with (output/'review.csv').open('w',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=fb.REVIEW_FIELDS);writer.writeheader();writer.writerows(updated)
        print(f'Repair complete: 12 byte-identical finals reused; 4 deterministic repairs pending review: {output}')


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--placement-plan',type=Path,default=DEFAULT_PLAN)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    repair(fb.repo_path(args.placement_plan), args.preflight_only)


if __name__ == '__main__':
    main()
