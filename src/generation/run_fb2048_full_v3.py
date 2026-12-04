"""Render all 2,048 FB2048 v3 compositions from approved backgrounds and cutouts."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from fb2048_release import compose, full_repair, repair_compose
import run_fb2048_full_repair_v2 as v2

fb = compose.fb
CONFIG = Path('configs/generation/fb2048_full_v3.json')
ASSETS = {'image': 'image.png', 'mask': 'mask.png', 'label': 'label.txt'}
REVIEW_RESULTS = {'v2_supheli', 'v2_duzeltme_gerekli', 'duzeltme_gerekli'}


def source_pair(row):
    return row['background_id'], row['foreground_id']


def new_matches(ledger, pending, surfaces, foregrounds, config, bg_overrides, fg_overrides):
    kept = [row for row in ledger if row['candidate_id'] not in pending]
    used = {source_pair(row) for row in kept}
    counts = Counter(row['background_id'] for row in kept)
    fg_counts = Counter(row['foreground_id'] for row in ledger)
    changes = [row for row in ledger if row['candidate_id'] in pending]
    # Allocate backgrounds that would otherwise drop out before ranking the other placements.
    missing = {row['background_id'] for row in changes} - counts.keys()
    reserved = {}
    for bid in sorted(missing):
        bg = surfaces[bid]
        options = [row for row in changes if row['scene_name'] == bg['scene_name']
                   and row['background_id'] != bid and row['candidate_id'] not in reserved
                   and row['candidate_id'] not in bg_overrides]
        if not options:
            raise ValueError(f'No eligible review slot can preserve background {bid}')
        reserved.update(reserve_background(bg, options, used, foregrounds, config))

    replacements = {}
    occurrences = Counter()
    for row in sorted(changes, key=lambda item: (item['candidate_id'] not in reserved, item['candidate_id'])):
        cid = row['candidate_id']
        old_bg, old_fg = source_pair(row)
        if cid in reserved:
            bid, geometry, contrast = reserved[cid]
            fid = old_fg
        else:
            fid = fg_overrides.get(cid, old_fg) if fg_counts[old_fg] > 1 else old_fg
            available = [bg_overrides[cid]] if cid in bg_overrides else surfaces
            options = []
            for bid in available:
                bg = surfaces[bid]
                if bid == old_bg or bg['scene_name'] != row['scene_name'] or (bid, fid) in used:
                    continue
                fit = score_placement(bg, foregrounds[fid], config)
                if fit is None:
                    continue
                geometry, contrast = fit
                score = placement_score(geometry, contrast) - 5 * occurrences[bid]
                options.append((score, bid, geometry, contrast))
            if not options:
                raise ValueError(f'No supported replacement for {cid}')
            _, bid, geometry, contrast = max(options, key=lambda option: option[:2])
        used.add((bid, fid))
        occurrences[bid] += 1
        fg_counts[old_fg] -= 1
        fg_counts[fid] += 1
        replacements[cid] = dict(background_id=bid, foreground_id=fid, geometry=geometry,
                                 estimated_rgb_contrast=round(contrast, 3))
    return replacements


def score_placement(bg, fg, config):
    try:
        geometry = full_repair.geometry(bg, fg, config)
    except ValueError:
        return None
    contrast = full_repair.estimate_contrast(bg, fg, geometry)
    if contrast < 24:
        return None
    return geometry, contrast


def placement_score(geometry, contrast):
    width, height = geometry['width'], geometry['height']
    return min(contrast, 100) + .30 * min(max(width, height), 160) + .20 * min(width, height)


def reserve_background(bg, options, used, foregrounds, config):
    bid = bg['candidate_id']
    placements = []
    for row in options:
        fid = row['foreground_id']
        if (bid, fid) in used:
            continue
        fit = score_placement(bg, foregrounds[fid], config)
        if fit is not None:
            geometry, contrast = fit
            placements.append((placement_score(geometry, contrast), row['candidate_id'], geometry, contrast))
    if not placements:
        raise ValueError(f'No supported placement can preserve background {bid}')
    _, cid, geometry, contrast = max(placements, key=lambda option: option[:2])
    return {cid: (bid, geometry, contrast)}


def load_plan():
    v2_root, baseline, backgrounds, foregrounds, config, _, fingerprints = v2.load_inputs(
        fb.repo_path(v2.DEFAULT_CONFIG))
    root = v2_root.parent
    pinned = root / 'final_reuse_v3_repaired_v2_pinned_review'
    pinned_path = pinned / 'plan.json'
    pinned_hash = fb.sha256(pinned_path)
    if json.loads((pinned / 'summary.json').read_text())['plan_sha256'] != pinned_hash:
        raise ValueError('The pinned plan has changed')
    source = json.loads(pinned_path.read_text())
    review_path = root / 'final_reuse_v3_repaired_v3' / 'v3_visual_followup.csv'
    with review_path.open(encoding='utf-8-sig', newline='') as handle:
        pending = {row['candidate_id']: row for row in csv.DictReader(handle) if row['result'] in REVIEW_RESULTS}
    manual_path = root / 'composition_repair_surface_validation_v2' / 'verification_manifest.json'
    manual = json.loads(manual_path.read_text())
    if source['source_plan_sha256'] != fingerprints['source_plan_sha256'] or (
            manual['source_plan_sha256'] != fingerprints['source_plan_sha256']):
        raise ValueError('The planned placements do not match the approved source snapshot')
    polygon_repairs = {row['candidate_id']: row for row in manual['records']}
    spec_path = fb.repo_path(CONFIG)
    spec = json.loads(spec_path.read_text())
    surfaces = {
        bid: dict(backgrounds[bid], support_xyxy=override['box'], support_width_m=override['width_m'],
                  support_type=override.get('type', backgrounds[bid]['support_type']))
        for bid, override in spec['surface_overrides'].items()
    }
    bg_overrides, fg_overrides = spec['background_overrides'], spec['foreground_overrides']
    if not (bg_overrides.keys() | fg_overrides.keys()) <= pending.keys():
        raise ValueError('Source replacements must belong to pending review slots')
    if not set(bg_overrides.values()) <= surfaces.keys() or not set(fg_overrides.values()) <= foregrounds.keys():
        raise ValueError('Source replacements must use marked backgrounds and approved cutouts')
    changes = new_matches(source['ledger'], pending, surfaces, foregrounds, config, bg_overrides, fg_overrides)
    ledger = []
    for original in source['ledger']:
        cid = original['candidate_id']
        row = dict(original)
        prior_action = row.pop('action')
        evidence = row.pop('verified_assets', None)
        row['action'] = 'render_from_sources'
        if cid in changes:
            bid, fid = source_pair(original)
            direction = pending[cid]
            row.update(changes[cid], action='render_replanned_from_sources',
                       prior_review=dict(result=direction['result'], notes_tr=direction['notes_tr'],
                                         background_id=bid, foreground_id=fid),
                       auto_flags=['replanned_requires_review'])
            row['reviewed_support'] = spec['surface_overrides'][row['background_id']]
        elif evidence:
            row.update(action='render_verified_from_sources',
                       expected=dict(pixel_sha256=evidence['pixel_sha256'], bbox_xyxy=evidence['bbox_xyxy'],
                                     mask_sha256=evidence['hashes']['mask'], label_sha256=evidence['hashes']['label']))
            if cid in polygon_repairs:
                verified = polygon_repairs[cid]
                if (source_pair(row) != source_pair(verified) or row['geometry'] != verified['geometry']
                        or row['expected']['bbox_xyxy'] != verified['visible_bbox']):
                    raise ValueError(f'Manual geometry differs from verified placement for {cid}')
                row['observed_surface_polygon'] = verified['observed_surface_polygon']
        elif prior_action == 'rerender_pair_collision':
            row['auto_flags'] = list(dict.fromkeys([*row['auto_flags'], 'new_placement_requires_review']))
        ledger.append(row)
    v2.verify_ledger(ledger, baseline, backgrounds, foregrounds)
    expected_counts = {'render_from_sources': 1963, 'render_replanned_from_sources': 60,
                       'render_verified_from_sources': 25}
    if Counter(row['action'] for row in ledger) != expected_counts or len(polygon_repairs) != 4:
        raise ValueError('The source-rendered full-v3 plan does not contain the expected review coverage')
    frozen = dict(
        ledger=ledger, source_fingerprints=fingerprints, pinned_plan_sha256=pinned_hash,
        visual_review_sha256=fb.sha256(review_path), polygon_manifest_sha256=fb.sha256(manual_path),
        placement_config_sha256=fb.sha256(spec_path), runner_sha256=fb.sha256(Path(__file__)),
        training_use_forbidden=True, automatic_training=False,
    )
    return root / 'final_reuse_v3_full_generation' / 'clean', frozen, backgrounds, foregrounds, config


def render_observed_surface(bg, fg, config, g, polygon):
    background, cutout = repair_compose.prepared_layers(bg, fg, config, g)
    alpha = cutout.getchannel('A')
    x, y = g['x'], g['y']
    shadow = Image.new('L', background.size)
    if g['mode'] == 'flat':
        shadow.paste(alpha, (x, y + 2))
    elif g['mode'] == 'seated':
        ImageDraw.Draw(shadow).polygon([tuple(point) for point in g['verified_footprint']], fill=255)
    else:
        ImageDraw.Draw(shadow).ellipse(g['verified_footprint'], fill=255)

    width, height = repair_compose.image_size(bg['image_path'])
    left, top, right, bottom = g['crop']
    sx, sy = 1024 / (right - left), 1024 / (bottom - top)
    points = [((px * width - left) * sx, (py * height - top) * sy) for px, py in polygon]
    support = Image.new('L', background.size)
    ImageDraw.Draw(support).polygon(points, fill=255)
    soft = np.asarray(shadow.filter(ImageFilter.GaussianBlur(2.4)), dtype=np.float32)
    soft *= np.asarray(support) > 0
    strength = .24 if fg['class_id'] == 15 else .19
    overlay = Image.new('RGBA', background.size)
    overlay.putalpha(Image.fromarray(np.round(soft * strength).astype('uint8')))
    image = Image.alpha_composite(background.convert('RGBA'), overlay)
    image.alpha_composite(cutout, (x, y))
    mask = Image.new('L', background.size)
    mask.paste(alpha, (x, y))
    l, t, r, b = mask.getbbox()
    label = f"{fg['class_id']} {(l+r)/2048:.8f} {(t+b)/2048:.8f} {(r-l)/1024:.8f} {(b-t)/1024:.8f}\n"
    return image.convert('RGB'), mask, label, [l, t, r, b]


def render_row(row, backgrounds, foregrounds, config):
    bid, fid = source_pair(row)
    bg, fg = backgrounds[bid], foregrounds[fid]
    geometry = row['geometry']
    if 'observed_surface_polygon' in row:
        result = render_observed_surface(bg, fg, config, geometry, row['observed_surface_polygon'])
    elif 'expected' in row:
        result = repair_compose.render(bg, fg, config, geometry)
    else:
        result = full_repair.render(bg, fg, config, geometry)
    image, mask, label, bbox = result
    pixels = compose.pixel_hash(image)
    if 'expected' in row:
        with BytesIO() as stream:
            mask.save(stream, format='PNG')
            mask_hash = sha256(stream.getvalue()).hexdigest()
        observed = dict(pixel_sha256=pixels, bbox_xyxy=list(bbox), mask_sha256=mask_hash,
                        label_sha256=sha256(label.encode()).hexdigest())
        if observed != row['expected']:
            raise ValueError(f"Regenerated approved placement differs for {row['candidate_id']}")
    return image, mask, label, list(bbox), pixels


def preflight(frozen, backgrounds, foregrounds, config):
    checked = Counter()
    seen = set()
    for row in frozen['ledger']:
        if row['action'] != 'render_from_sources':
            *_, pixels = render_row(row, backgrounds, foregrounds, config)
            if pixels in seen:
                raise ValueError(f"Duplicate checked output pixels for {row['candidate_id']}")
            seen.add(pixels)
            checked[row['action']] += 1
    print(json.dumps(dict(planned=len(frozen['ledger']), backgrounds=len(backgrounds),
                          foregrounds=len(foregrounds), in_memory_checks=checked, items_written=0)), flush=True)


def publish_item(output, row, plan_hash, rendered, seen):
    image, mask, label, bbox, pixels = rendered
    cid = row['candidate_id']
    if pixels in seen:
        raise ValueError(f'Duplicate output pixels for {cid}')
    final = output / 'items' / cid
    final.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.full_v3_', dir=output) as temp:
        staging = Path(temp) / 'item'
        staging.mkdir()
        image.save(staging / ASSETS['image'])
        mask.save(staging / ASSETS['mask'])
        (staging / ASSETS['label']).write_text(label, encoding='utf-8')
        receipt = dict(row, composition_plan_sha256=plan_hash, bbox_xyxy=bbox, pixel_sha256=pixels,
                       training_use_forbidden=True)
        for key, name in ASSETS.items():
            receipt[key + '_path'] = str((final / name).relative_to(fb.REPO_ROOT))
            receipt[key + '_sha256'] = fb.sha256(staging / name)
        fb.write_json(staging / 'record.json', receipt)
        staging.rename(final)
    seen.add(pixels)


def run(output, frozen, backgrounds, foregrounds, config):
    if output.is_symlink() or output.parent.is_symlink():
        raise ValueError('Full v3 requires its own output directory')
    with fb.stage_lock(output, 'fb2048_full_v3'):
        plan_path = output / 'plan.json'
        if not plan_path.exists():
            fb.write_json(plan_path, frozen)
        if json.loads(plan_path.read_text()) != frozen:
            raise ValueError('Full-v3 output contains another frozen plan')
        ledger = frozen['ledger']
        plan_hash = fb.sha256(plan_path)
        completed = compose.audit_clean(output, ledger)
        existing = {row['candidate_id'] for row in completed}
        seen = {row['pixel_sha256'] for row in completed}
        for index, row in enumerate(ledger, 1):
            if row['candidate_id'] not in existing:
                rendered = render_row(row, backgrounds, foregrounds, config)
                publish_item(output, row, plan_hash, rendered, seen)
            if index % 16 == 0:
                print(f"[full-v3 {index}/{len(ledger)}] {row['candidate_id']}", flush=True)

        print('[full-v3] Auditing committed images, masks and labels', flush=True)
        records = compose.audit_clean(output, ledger)
        if len(records) != len(ledger):
            raise ValueError('Incomplete full-v3 output')
        print('[full-v3] Writing YOLO exports and review sheets', flush=True)
        exported = compose.export_yolo(output, records)
        subsets = output / 'subsets'
        subsets.mkdir(exist_ok=True)
        for count in (128, 512, 1024, 1536, 2048):
            (subsets / f'FB{count:04d}.txt').write_text(
                ''.join(exported[row['candidate_id']] + '\n' for row in records[:count]), encoding='utf-8')
        extension = v2.sources.prompt.completion.load_extension()
        for start in range(0, len(records), 16):
            extension.save_retry_sheet(records[start:start + 16], output / 'review_sheets' / f'images_{start//16:03d}.jpg')
        pending = sum(bool(row['auto_flags']) for row in records)
        fb.write_json(output / 'manifest.json', dict(status='pending_final_review', records=records,
                      composition_plan_sha256=plan_hash, carried_review_flags=pending,
                      training_use_forbidden=True, automatic_training=False))
    print(json.dumps(dict(status='pending_final_review', images=len(records), flagged=pending, output=str(output))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('check', 'render'), required=True)
    args = parser.parse_args()
    print('[full-v3] Validating approved sources and planning placements', flush=True)
    output, frozen, backgrounds, foregrounds, config = load_plan()
    if args.stage == 'check':
        preflight(frozen, backgrounds, foregrounds, config)
    else:
        run(output, frozen, backgrounds, foregrounds, config)


if __name__ == '__main__':
    main()
