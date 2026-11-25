"""CPU-only, isolated object-specific trials; outputs require visual review."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

import run_sdxl_fb2048_pipeline as fb

DEFAULT_PLAN = fb.REPO_ROOT / 'configs/generation/fb2048_relaxed_composition_pilot_v1.yaml'
ARMS = {'paste': (0.0, 0.0), 'mild_match_shadow': (0.18, 0.16)}
REVIEW_FIELDS = ['candidate_id', 'review_status', 'target_recognizable',
                 'all_project_targets_annotated', 'visible_object_labels_valid',
                 'no_humans', 'no_severe_geometry_failure', 'minor_imperfections', 'notes']


def label_from_mask(mask, class_id):
    box = mask.getbbox()
    if box is None:
        raise ValueError('Empty visible object mask')
    x1, y1, x2, y2 = box
    width, height = mask.size
    return box, (f'{class_id} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} '
                 f'{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n')


def prepare(plan_path):
    plan = fb.load_yaml(plan_path)
    if plan['policy_id'] != 'fb2048_review_policy_v2' or plan['training_use_forbidden'] is not True:
        raise ValueError('This diagnostic must remain outside training')
    for path, digest in plan['guards'].items():
        if fb.sha256(fb.repo_path(path)) != digest:
            raise ValueError(f'Frozen input changed: {path}')
    config = fb.load_yaml(fb.DEFAULT_CONFIG)
    if config['production']['locked'] is not True:
        raise ValueError('Production must remain locked')
    root = fb.repo_path(config['output_root']) / 'pilot'
    fb.require_segmented_source_alignment(config, root)
    segments = fb.accepted_records(root/'segmented_foregrounds/manifest.json',
                                  root/'segmented_foregrounds/review.csv',
                                  config['quality_gates']['required_manual_checks']['segmented_foregrounds'])
    backgrounds = {r['candidate_id']: r for r in plan['backgrounds']}
    fg = {r['candidate_id']: r for r in segments}
    ids = [r['pair_id'] for r in plan['placements']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate pair IDs')
    for row in plan['placements']:
        bg, segment = backgrounds[row['background_id']], fg[row['foreground_id']]
        if row['class_id'] != int(segment['class_id']):
            raise ValueError('Object class must match the selected cutout, not the background plan')
        row['background_id_sha256'] = bg['sha256']
        row['foreground_id_sha256'] = segment['rgba_sha256']
        # Check both retained mask and RGBA lineage, not just the cutout path.
        for key in ['mask', 'rgba']:
            if fb.sha256(fb.repo_path(segment[f'{key}_path'])) != segment[f'{key}_sha256']:
                raise ValueError(f'Changed segmented {key}')
    rendered = []
    for row in plan['placements']:
        for arm, (color, opacity) in ARMS.items():
            local = dict(config)
            local['_placement_plan'] = {'placements': [row]}
            local['harmonization'] = dict(config['harmonization'], foreground_color_match_strength=color)
            local['composition'] = dict(config['composition'], contact_shadow_opacity=opacity)
            image, mask, *_ = fb.planned_composite(local, backgrounds[row['background_id']], fg[row['foreground_id']])
            box, label = label_from_mask(mask, row['class_id'])
            rendered.append((row, arm, image, mask, box, label))
    fingerprint = fb.generation_fingerprint({
        'plan_sha256': fb.sha256(plan_path), 'script_sha256': fb.sha256(Path(__file__)),
        'core_sha256': fb.sha256(Path(fb.__file__)), 'arms': ARMS})
    return plan, rendered, fingerprint


def audit(output, fingerprint):
    manifest = json.loads((output/'manifest.json').read_text())
    if manifest['fingerprint'] != fingerprint:
        raise ValueError('Existing output belongs to another plan or implementation')
    if manifest['training_use_forbidden'] is not True:
        raise ValueError('Diagnostic training lock changed')
    for relative, digest in manifest['artifacts'].items():
        if fb.sha256(output/relative) != digest:
            raise ValueError(f'Output modified or incomplete: {relative}')
    for r in manifest['records']:
        with Image.open(output/r['mask']) as mask:
            box, label = label_from_mask(mask, r['class_id'])
        if list(box) != r['bbox_xyxy'] or (output/r['label']).read_text() != label:
            raise ValueError('Visible mask and label differ')
    return manifest


def compose(plan_path, preflight_only=False):
    plan, rendered, fingerprint = prepare(plan_path)
    output = fb.repo_path(plan['output_root'])
    if output.exists():
        manifest = audit(output, fingerprint)
        print(json.dumps({'status': 'existing_outputs_verified', 'images': len(manifest['records']),
                          'output': str(output)}))
        return
    if preflight_only:
        print(json.dumps({'status': 'preflight_passed', 'gpu_required': False,
                          'pairs': len(plan['placements']), 'images': len(rendered),
                          'training_use_forbidden': True, 'output': str(output)}, indent=2))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with fb.stage_lock(output.parent, 'relaxed_composition_pilot_v1'):
        if output.exists():
            audit(output, fingerprint)
            return
        # Publish only a complete directory. Failed renders cannot leave a half-run.
        with tempfile.TemporaryDirectory(prefix='.relaxed_composition_', dir=output.parent) as temporary:
            staging = Path(temporary)/'result'
            for folder in ['images', 'labels_primary_only', 'masks', 'review_sheets']:
                (staging/folder).mkdir(parents=True, exist_ok=True)
            records = []
            for row, arm, image, mask, box, label in rendered:
                candidate = f"{row['pair_id']}_{arm}"
                paths = dict(image=f'images/{candidate}.png', mask=f'masks/{candidate}.png',
                             label=f'labels_primary_only/{candidate}.txt')
                image.save(staging/paths['image']); mask.save(staging/paths['mask'])
                (staging/paths['label']).write_text(label)
                records.append(dict(candidate_id=candidate, pair_id=row['pair_id'], arm=arm,
                                    class_id=row['class_id'], background_id=row['background_id'],
                                    foreground_id=row['foreground_id'], bbox_xyxy=list(box),
                                    background_sha256=row['background_id_sha256'],
                                    rgba_sha256=row['foreground_id_sha256'],
                                    support_xyxy=row['support_xyxy'], mode=row['mode'],
                                    extra_targets_status=next(b['extra_targets_status'] for b in plan['backgrounds']
                                                              if b['candidate_id']==row['background_id']),
                                    annotation_scope='inserted_primary_only_pending_full_scene_review',
                                    review_status='pending', training_use_forbidden=True, **paths))
            for row in plan['placements']:
                pair = [item for item in rendered if item[0]['pair_id']==row['pair_id']]
                bg = next(b for b in plan['backgrounds'] if b['candidate_id']==row['background_id'])
                with Image.open(fb.repo_path(bg['image_path'])) as source:
                    sheet = Image.new('RGB', (1536, 840), 'white')
                    draw = ImageDraw.Draw(sheet)
                    sheet.paste(source.convert('RGB').resize((512,512)), (0,28))
                    draw.text((5,8), row['pair_id']+' | source', fill='black')
                    for column, (_, arm, image, _, box, _) in enumerate(pair, 1):
                        sheet.paste(image.resize((512,512)), (column*512,28))
                        draw.text((column*512+5,8), arm, fill='black')
                        x1,y1,x2,y2=box
                        margin=24
                        crop=(max(0,x1-margin),max(0,y1-margin),min(image.width,x2+margin),min(image.height,y2+margin))
                        detail=image.crop(crop);detail.thumbnail((480,260))
                        sheet.paste(detail,(column*512+16,560))
                    draw.text((10,560), 'Native object/contact crops at right.\nFull-scene review and labels pending.\nPrimary-only labels; training forbidden.',fill='black')
                    sheet.save(staging/'review_sheets'/f"{row['pair_id']}.jpg", quality=94)
            with (staging/'review.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=REVIEW_FIELDS);writer.writeheader()
                writer.writerows({'candidate_id':r['candidate_id'],'review_status':'pending'} for r in records)
            artifacts={str(p.relative_to(staging)):fb.sha256(p) for p in staging.rglob('*') if p.is_file() and p.name!='review.csv'}
            fb.write_json(staging/'manifest.json', dict(
                status='generated_pending_visual_review', policy_id=plan['policy_id'],
                training_use_forbidden=True, target_test_used=False, fingerprint=fingerprint,
                plan_sha256=fb.sha256(plan_path), script_sha256=fb.sha256(Path(__file__)),
                core_sha256=fb.sha256(Path(fb.__file__)), git=fb.git_state(), arms=ARMS,
                source_guards=plan['guards'], artifacts=artifacts, records=records))
            audit(staging,fingerprint)
            staging.rename(output)
    print(json.dumps({'status':'generated_pending_visual_review','images':len(records),
                      'output':str(output),'review_sheets':str(output/'review_sheets')},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=DEFAULT_PLAN)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    compose(fb.repo_path(args.plan),args.preflight_only)


if __name__=='__main__':
    main()
