"""Plan or render a separate, before/after FB2048 composition repair pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw

from fb2048_release import compose, repair_compose, sources

fb = sources.fb
DEFAULT_CONFIG = Path('configs/generation/fb2048_composition_repair_pilot_v1.json')
READABILITY_CONTRAST = 24.0
CONTACT_CONTRAST = 16.0


def load_pilot(path):
    spec = json.loads(path.read_text())
    snapshot = fb.repo_path(spec['source_snapshot'])
    original = fb.repo_path(spec['original_run'])
    output = fb.repo_path(spec['output_root'])
    if (output.resolve().parent != snapshot.resolve().parent
            or output.name != 'composition_repair_pilot_v1' or output.is_symlink()):
        raise ValueError('The repair pilot requires its separate output directory')
    source = json.loads((snapshot / 'source_plan.json').read_text())
    manifest_path = original / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['composition_plan_sha256'] != fb.sha256(original / 'plan.json'):
        raise ValueError('Original composition plan differs from its manifest')
    if json.loads((original / 'plan.json').read_text())['source_plan_sha256'] != fb.generation_fingerprint(source):
        raise ValueError('Original composition was built from another source snapshot')

    review_path = fb.repo_path(spec['visual_review'])
    with review_path.open(encoding='utf-8-sig', newline='') as handle:
        flagged = {row['candidate_id'] for row in csv.DictReader(handle) if row['decision'] == 'duzeltme_gerekli'}
    cases = spec['cases']
    case_ids = {row['candidate_id'] for row in cases}
    if len(cases) != len(case_ids) or case_ids != flagged:
        raise ValueError('The pilot test list must match the visual review corrections')
    originals = {row['candidate_id']: row for row in manifest['records']}
    if not case_ids <= originals.keys():
        raise ValueError('The test list contains unknown original items')
    for candidate_id in case_ids:
        old = originals[candidate_id]
        if fb.sha256(fb.repo_path(old['image_path'])) != old['image_sha256']:
            raise ValueError(f'Original comparison image changed: {candidate_id}')
    fb_snapshot = snapshot / 'source_review.csv'
    if json.loads((original / 'plan.json').read_text())['source_review_sha256'] != fb.sha256(fb_snapshot):
        raise ValueError('Original source review changed')
    sources.prompt.completion.require_snapshot(fb, source['protected_files'])
    with fb_snapshot.open(newline='') as handle:
        reviewed = {row['candidate_id']: row for row in csv.DictReader(handle)}
    config = source['config']
    default_width = config['composition']['support_width_m_prior']
    backgrounds = {
        row['candidate_id']: dict(row, support_width_m=float(
            reviewed[row['candidate_id']]['support_width_m'] or default_width))
        for row in source['catalog']['backgrounds']
    }
    foregrounds = {row['candidate_id']: row for row in source['catalog']['foregrounds']}
    fingerprints = dict(config_sha256=fb.sha256(path), original_manifest_sha256=fb.sha256(manifest_path),
                        visual_review_sha256=fb.sha256(review_path), source_plan_sha256=fb.generation_fingerprint(source),
                        source_review_sha256=fb.sha256(fb_snapshot), runner_sha256=fb.sha256(Path(__file__)),
                        repair_composer_sha256=fb.sha256(Path(repair_compose.__file__)))
    return output, cases, originals, backgrounds, foregrounds, config, fingerprints


def choose_repair(case, old, backgrounds, foreground, config, bad_supports):
    issue = case['issue']
    if issue not in {'surface_contact', 'readability'}:
        raise ValueError(f'Unknown repair type: {issue}')
    candidates = []
    for bid, bg in sorted(backgrounds.items()):
        if bg['scene_name'] != old['scene_name'] or bid in bad_supports:
            continue
        try:
            placement = repair_compose.geometry(bg, foreground, config)
        except ValueError:
            continue
        left, top, right, bottom = placement['safe_support']
        # Prefer an ample usable support and readable projected thickness.
        usable_depth = bottom - top
        min_side = min(placement['width'], placement['height'])
        rank = (min(usable_depth, 110), min(min_side, 70), right - left)
        candidates.append((rank, bid, placement))

    threshold = READABILITY_CONTRAST if issue == 'readability' else CONTACT_CONTRAST
    qualified = []
    for _, bid, placement in sorted(candidates, reverse=True):
        background, cutout = repair_compose.prepared_layers(backgrounds[bid], foreground, config, placement)
        contrast = repair_compose.local_contrast(background, cutout, placement)
        if contrast >= threshold:
            qualified.append((contrast, bid, placement))
            if len(qualified) >= 8:
                break
    if not qualified:
        raise ValueError(f"No safe, readable pairing for {case['candidate_id']} in {old['scene_name']}")
    contrast, bid, placement = max(qualified)
    return dict(case, class_id=old['class_id'], scene_name=old['scene_name'],
                foreground_id=old['foreground_id'], original_background_id=old['background_id'],
                original_image_path=old['image_path'], original_bbox=old['bbox_xyxy'],
                original_image_sha256=old['image_sha256'], background_id=bid,
                local_rgb_contrast=round(contrast, 3), geometry=placement)


def make_plan(cases, originals, backgrounds, foregrounds, config, fingerprints):
    bad_supports = {originals[case['candidate_id']]['background_id'] for case in cases
                    if case['issue'] == 'surface_contact'}
    ledger = []
    for case in cases:
        old = originals[case['candidate_id']]
        foreground = foregrounds[old['foreground_id']]
        job = choose_repair(case, old, backgrounds, foreground, config, bad_supports)
        ledger.append(job)
        print(f"[plan {len(ledger)}/{len(cases)}] {job['candidate_id']} → {job['background_id']}", flush=True)
    return dict(fingerprints=fingerprints, ledger=ledger, training_use_forbidden=True, automatic_training=False)


def comparison(before, after, before_box, after_box):
    canvas = Image.new('RGB', (840, 615), '#f2f2f2')
    draw = ImageDraw.Draw(canvas)
    for offset, image, box, title in ((0, before, before_box, 'Once'),
                                      (420, after, after_box, 'Duzeltme')):
        draw.text((offset + 8, 8), title, fill='black')
        whole = image.resize((392, 392), Image.Resampling.LANCZOS)
        ImageDraw.Draw(whole).rectangle(tuple(round(value * 392 / 1024) for value in box),
                                        outline='#ffe734', width=2)
        canvas.paste(whole, (offset + 14, 30))
        x1, y1, x2, y2 = box
        pad = max(24, round(max(x2 - x1, y2 - y1) * .34))
        detail = image.crop((max(0, x1 - pad), max(0, y1 - pad), min(1024, x2 + pad), min(1024, y2 + pad)))
        detail.thumbnail((392, 174), Image.Resampling.LANCZOS)
        canvas.paste(detail, (offset + (420 - detail.width) // 2, 430 + (174 - detail.height) // 2))
    return canvas


def render_item(output, job, bg, fg, config, plan_sha):
    cid = job['candidate_id']
    destination = output / 'items' / cid
    names = ('image.png', 'mask.png', 'label.txt', 'comparison.jpg')
    if destination.exists():
        receipt = json.loads((destination / 'record.json').read_text())
        if (receipt['plan_sha256'] != plan_sha or receipt['candidate_id'] != cid
                or any(fb.sha256(destination / name) != receipt['files'][name] for name in names)):
            raise ValueError(f'Existing pilot output changed: {cid}')
        return
    geometry = repair_compose.geometry(bg, fg, config)
    if geometry != job['geometry']:
        raise ValueError(f'Placement changed since pilot planning: {cid}')
    image, mask, label, bbox = repair_compose.render(bg, fg, config, geometry)
    with Image.open(fb.repo_path(job['original_image_path'])) as original:
        sheet = comparison(original.convert('RGB'), image, job['original_bbox'], bbox)
    with tempfile.TemporaryDirectory(prefix='.repair_', dir=output) as temp:
        staging = Path(temp) / 'item'
        staging.mkdir()
        image.save(staging / 'image.png')
        mask.save(staging / 'mask.png')
        (staging / 'label.txt').write_text(label)
        sheet.save(staging / 'comparison.jpg', quality=94)
        receipt = dict(candidate_id=cid, plan_sha256=plan_sha, bbox_xyxy=list(bbox),
                       files={name: fb.sha256(staging / name) for name in names}, training_use_forbidden=True)
        fb.write_json(staging / 'record.json', receipt)
        destination.parent.mkdir(exist_ok=True)
        staging.rename(destination)


def write_comparison_index(output, jobs):
    path = output / 'comparison_index.csv'
    temp = output / '.comparison_index.csv.partial'
    fields = ('candidate_id', 'issue', 'scene_name', 'foreground_id', 'original_background_id',
              'background_id', 'original_image_path', 'repaired_image_path', 'comparison_path', 'notes_tr')
    with temp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for job in jobs:
            base = (output / 'items' / job['candidate_id']).relative_to(fb.REPO_ROOT)
            writer.writerow(dict(job, repaired_image_path=str(base / 'image.png'), comparison_path=str(base / 'comparison.jpg')))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--stage', choices=('plan', 'render'), required=True)
    args = parser.parse_args()
    output, cases, originals, backgrounds, foregrounds, config, fingerprints = load_pilot(fb.repo_path(args.config))
    plan_path = output / 'pilot_plan.json'
    with fb.stage_lock(output, 'composition_repair_pilot'):
        if not plan_path.exists():
            fb.write_json(plan_path, make_plan(cases, originals, backgrounds, foregrounds, config, fingerprints))
        plan = json.loads(plan_path.read_text())
        jobs = plan['ledger']
        if plan['fingerprints'] != fingerprints or [job['candidate_id'] for job in jobs] != [case['candidate_id'] for case in cases]:
            raise ValueError('Frozen repair pilot differs; version the test instead of replacing existing outputs')
        if args.stage == 'render':
            plan_sha = fb.sha256(plan_path)
            for i, job in enumerate(jobs, 1):
                render_item(output, job, backgrounds[job['background_id']], foregrounds[job['foreground_id']], config, plan_sha)
                print(f"[render {i}/{len(jobs)}] {job['candidate_id']}", flush=True)
            write_comparison_index(output, jobs)
    print(json.dumps(dict(stage=args.stage, cases=len(jobs), output=str(output), training_use_forbidden=True)))


if __name__ == '__main__':
    main()
