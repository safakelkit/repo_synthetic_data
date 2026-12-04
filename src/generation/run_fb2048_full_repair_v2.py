"""Plan the FB2048 v2 repair and render a resumable 128- or 2,048-image prefix."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import tempfile

from fb2048_release import compose, full_repair, repair_compose, sources

fb = sources.fb
DEFAULT_CONFIG = Path('configs/generation/fb2048_full_repair_v2.json')


def load_inputs(path):
    spec = json.loads(path.read_text())
    snapshot = fb.repo_path(spec['source_snapshot'])
    output = fb.repo_path(spec['output_root'])
    if output.resolve().parent != snapshot.resolve().parent or output.is_symlink() or output == snapshot:
        raise ValueError('V2 requires its own sibling output directory')
    source = json.loads((snapshot / 'source_plan.json').read_text())
    baseline_path = fb.repo_path(spec['baseline_plan'])
    baseline = json.loads(baseline_path.read_text())
    if (baseline['source_plan_sha256'] != fb.generation_fingerprint(source)
            or baseline['source_review_sha256'] != fb.sha256(snapshot / 'source_review.csv')):
        raise ValueError('The baseline does not belong to the frozen source snapshot')
    sources.prompt.completion.require_snapshot(fb, source['protected_files'])
    config = source['config']
    base = fb.load_yaml(fb.repo_path(config['base_config']))
    scenes = fb.load_yaml(fb.repo_path(base['scene_policy']))['class_to_scene_families']
    with (snapshot / 'source_review.csv').open(newline='') as handle:
        reviews = {row['candidate_id']: row for row in csv.DictReader(handle)}
    backgrounds = {
        row['candidate_id']: dict(row, support_width_m=float(
            reviews[row['candidate_id']]['support_width_m'] or config['composition']['support_width_m_prior']))
        for row in source['catalog']['backgrounds']
    }
    for bid, update in spec['surface_overrides'].items():
        bg = backgrounds[bid]
        bg.update(support_xyxy=update['box'], support_width_m=update['width_m'],
                  support_type=update.get('type', bg['support_type']))
    foregrounds = {row['candidate_id']: row for row in source['catalog']['foregrounds']}
    fingerprints = {
        'config_sha256': fb.sha256(path), 'baseline_sha256': fb.sha256(baseline_path),
        'source_plan_sha256': fb.generation_fingerprint(source),
        'source_review_sha256': baseline['source_review_sha256'],
        'renderer_sha256': fb.sha256(Path(full_repair.__file__)),
        'projection_sha256': fb.sha256(Path(repair_compose.__file__)),
        'runner_sha256': fb.sha256(Path(__file__)),
    }
    return output, baseline['ledger'], backgrounds, foregrounds, config, scenes, fingerprints


def plan_repairs(baseline, backgrounds, foregrounds, config, scenes):
    by_scene = defaultdict(list)
    by_class = defaultdict(list)
    for bid, bg in sorted(backgrounds.items()):
        by_scene[bg['scene_name']].append(bid)
    for fid, fg in sorted(foregrounds.items()):
        by_class[fg['class_id']].append(fid)

    @lru_cache(maxsize=16000)
    def fit(bid, fid):
        bg, fg = backgrounds[bid], foregrounds[fid]
        if bg['scene_name'] not in scenes[fg['class_id']]:
            return None
        try:
            geo = full_repair.geometry(bg, fg, config)
        except ValueError:
            return None
        contrast = full_repair.estimate_contrast(bg, fg, geo)
        minimum = 22 if fg['class_id'] in repair_compose.MIN_SHORT else 14
        if contrast < minimum:
            return None
        return geo, round(contrast, 3)

    records = []
    bg_usage, fg_usage, pair_usage = Counter(), Counter(), set()

    def assign(row, bid, fid, fitted):
        geometry, contrast = fitted
        row.update(background_id=bid, foreground_id=fid, geometry=geometry,
                   estimated_rgb_contrast=contrast, pair_use_index=1, auto_flags=[])
        bg_usage[bid] += 1
        fg_usage[fid] += 1
        pair_usage.add((bid, fid))

    def try_candidates(row, bg_ids, fg_ids):
        for fid in fg_ids:
            for bid in bg_ids:
                if (bid, fid) not in pair_usage:
                    matched = fit(bid, fid)
                    if matched:
                        assign(row, bid, fid, matched)
                        return True
        return False

    for old in baseline:
        row = dict(old)
        scene, cid = row['scene_name'], row['class_id']
        bid, fid = old['background_id'], old['foreground_id']
        bg_ids = sorted(by_scene[scene], key=lambda item: (bg_usage[item], item != bid, item))
        fallback = sorted(by_class[cid], key=lambda item: (fg_usage[item], item))
        if not try_candidates(row, bg_ids, [fid]) and not try_candidates(row, bg_ids, fallback):
            raise ValueError(f"No readable fit for slot {row['candidate_id']}")
        records.append(row)
        if len(records) % 512 == 0:
            print(f'[plan {len(records)}/{len(baseline)}]', flush=True)

    def replace(row, bid, fid, matched):
        old_bg, old_fg = row['background_id'], row['foreground_id']
        bg_usage[old_bg] -= 1
        fg_usage[old_fg] -= 1
        pair_usage.remove((old_bg, old_fg))
        assign(row, bid, fid, matched)

    for fid in foregrounds:
        if fg_usage[fid] > 0:
            continue
        choices = [r for r in records if r['class_id'] == foregrounds[fid]['class_id']
                   and fg_usage[r['foreground_id']] > 1]
        for row in choices:
            bid = row['background_id']
            if (bid, fid) not in pair_usage and (matched := fit(bid, fid)):
                replace(row, bid, fid, matched)
                break
        if fg_usage[fid] == 0:
            for row in choices:
                for bid in by_scene[row['scene_name']]:
                    if bg_usage[row['background_id']] > 1 and (bid, fid) not in pair_usage and (matched := fit(bid, fid)):
                        replace(row, bid, fid, matched)
                        break
                if fg_usage[fid] > 0:
                    break

    for bid in backgrounds:
        if bg_usage[bid] > 0:
            continue
        eligible = [r for r in records if r['scene_name'] == backgrounds[bid]['scene_name']
                    and bg_usage[r['background_id']] > 1]
        for row in eligible:
            fid = row['foreground_id']
            if (bid, fid) not in pair_usage and (matched := fit(bid, fid)):
                replace(row, bid, fid, matched)
                break
        if bg_usage[bid] == 0:
            for row in eligible:
                if fg_usage[row['foreground_id']] <= 1:
                    continue
                for fid in by_class[row['class_id']]:
                    if (bid, fid) not in pair_usage and (matched := fit(bid, fid)):
                        replace(row, bid, fid, matched)
                        break
                if bg_usage[bid] > 0:
                    break

    missing_bg = [bid for bid in backgrounds if bg_usage[bid] == 0]
    missing_fg = [fid for fid in foregrounds if fg_usage[fid] == 0]
    if missing_bg or missing_fg:
        raise ValueError(f'Full source coverage was not possible. BG: {missing_bg}; FG: {missing_fg}')
    print(f'[coverage] {len(backgrounds)} backgrounds, {len(foregrounds)} foregrounds, {len(pair_usage)} distinct pairs',
          flush=True)
    return records


def verify_ledger(ledger, baseline, backgrounds, foregrounds):
    pairs = {(r['background_id'], r['foreground_id']) for r in ledger}
    if len(ledger) != 2048 or len(pairs) != 2048:
        raise ValueError('Expected 2,048 unique source pairs')
    if {r['background_id'] for r in ledger} != backgrounds.keys() or {r['foreground_id'] for r in ledger} != foregrounds.keys():
        raise ValueError('Frozen v2 plan lacks complete source coverage')
    for row, original in zip(ledger, baseline):
        if any(row[key] != original[key] for key in ('candidate_id', 'class_id', 'scene_name', 'seed')):
            raise ValueError('The original balanced strata were changed')
        if (row['scene_name'] != backgrounds[row['background_id']]['scene_name']
                or row['class_id'] != foregrounds[row['foreground_id']]['class_id']):
            raise ValueError('A source does not match the slot scene or class')


def render_prefix(output, ledger, backgrounds, foregrounds, config, limit):
    completed = compose.audit_clean(output, ledger)
    known = {row['candidate_id'] for row in completed}
    seen = {row['pixel_sha256'] for row in completed}
    plan_hash = fb.sha256(output / 'plan.json')
    for index, row in enumerate(ledger[:limit], 1):
        cid = row['candidate_id']
        if cid in known:
            continue
        bg, fg = backgrounds[row['background_id']], foregrounds[row['foreground_id']]
        geo = full_repair.geometry(bg, fg, config)
        if geo != row['geometry']:
            raise ValueError(f'Placement changed for {cid}')
        image, mask, label, bbox = full_repair.render(bg, fg, config, geo)
        pixels = compose.pixel_hash(image)
        if pixels in seen:
            raise ValueError(f'Duplicate output pixels for {cid}')
        final = output / 'items' / cid
        final.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.v2_', dir=output) as temp:
            item = Path(temp) / 'item'
            item.mkdir()
            image.save(item / 'image.png')
            mask.save(item / 'mask.png')
            (item / 'label.txt').write_text(label)
            receipt = dict(row, composition_plan_sha256=plan_hash, bbox_xyxy=bbox,
                           pixel_sha256=pixels, training_use_forbidden=True)
            for key, name in (('image', 'image.png'), ('mask', 'mask.png'), ('label', 'label.txt')):
                receipt[key + '_path'] = str((final / name).relative_to(fb.REPO_ROOT))
                receipt[key + '_sha256'] = fb.sha256(item / name)
            fb.write_json(item / 'record.json', receipt)
            item.rename(final)
        seen.add(pixels)
        if index % 16 == 0 or index == limit:
            print(f'[render {index}/{limit}] {cid}', flush=True)
    completed = compose.audit_clean(output, ledger)
    exported = compose.export_yolo(output, completed)
    subsets = output / 'subsets'
    subsets.mkdir(exist_ok=True)
    for count in (128, 512, 1024, 1536, 2048):
        if len(completed) >= count:
            (subsets / f'FB{count:04d}.txt').write_text(''.join(exported[r['candidate_id']] + '\n' for r in completed[:count]))
    ext = sources.prompt.completion.load_extension()
    for start in range(0, len(completed), 16):
        ext.save_retry_sheet(completed[start:start+16], output / 'review_sheets' / f'images_{start//16:03d}.jpg')
    status = 'pending_final_review' if len(completed) == len(ledger) else 'preview_pending_visual_review'
    fb.write_json(output / 'manifest.json', dict(status=status, records=completed, composition_plan_sha256=plan_hash,
                                                training_use_forbidden=True))
    print(json.dumps(dict(status=status, images=len(completed), output=str(output)), ensure_ascii=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--stage', choices=('plan', 'render'), required=True)
    parser.add_argument('--limit', type=int, choices=(128, 2048), default=128)
    args = parser.parse_args()
    output, baseline, backgrounds, foregrounds, config, scenes, fingerprints = load_inputs(fb.repo_path(args.config))
    with fb.stage_lock(output, 'fb2048_full_repair_v2'):
        plan_path = output / 'clean' / 'plan.json'
        if not plan_path.exists():
            if args.stage != 'plan':
                raise ValueError('Run the planning stage before rendering')
            ledger = plan_repairs(baseline, backgrounds, foregrounds, config, scenes)
            verify_ledger(ledger, baseline, backgrounds, foregrounds)
            plan_path.parent.mkdir(exist_ok=True)
            fb.write_json(plan_path, dict(fingerprints=fingerprints, ledger=ledger, training_use_forbidden=True))
        plan = json.loads(plan_path.read_text())
        if plan['fingerprints'] != fingerprints:
            raise ValueError('Frozen v2 inputs changed; use a separate output version')
        verify_ledger(plan['ledger'], baseline, backgrounds, foregrounds)
        if args.stage == 'render':
            render_prefix(plan_path.parent, plan['ledger'], backgrounds, foregrounds, config, args.limit)
        else:
            print(json.dumps(dict(status='ready_to_render', backgrounds=len(backgrounds), foregrounds=len(foregrounds),
                                  pairs=len(plan['ledger']), output=str(output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
