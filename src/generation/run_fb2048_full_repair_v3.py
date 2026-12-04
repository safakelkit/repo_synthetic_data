"""Publish the pinned FB2048 repair plan in a separate, resumable v3 directory."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

from fb2048_release import compose, full_repair
import run_fb2048_full_repair_v2 as v2

fb = compose.fb
ASSETS = {'image': 'image.png', 'mask': 'mask.png', 'label': 'label.txt'}


def read_inputs():
    v2_root, baseline, backgrounds, foregrounds, config, _, fingerprints = v2.load_inputs(
        fb.repo_path(v2.DEFAULT_CONFIG))
    pinned = v2_root.parent / 'final_reuse_v3_repaired_v2_pinned_review'
    output = v2_root.parent / 'final_reuse_v3_repaired_v3' / 'clean'
    if output.parent.is_symlink() or output.is_symlink():
        raise ValueError('V3 output must be a separate directory')
    plan_source = pinned / 'plan.json'
    summary = json.loads((pinned / 'summary.json').read_text())
    if summary['plan_sha256'] != fb.sha256(plan_source):
        raise ValueError('The pinned plan has changed')
    plan = json.loads(plan_source.read_text())
    previous = v2_root / 'clean'
    old_plan, old_manifest = previous / 'plan.json', previous / 'manifest.json'
    if (plan['v2_plan_sha256'] != fb.sha256(old_plan)
            or plan['v2_manifest_sha256'] != fb.sha256(old_manifest)
            or plan['source_plan_sha256'] != fingerprints['source_plan_sha256']):
        raise ValueError('V2 or the source snapshot changed after the pinned repair plan')
    old = json.loads(old_plan.read_text())
    if old['fingerprints'] != fingerprints:
        raise ValueError('V2 code or source fingerprints changed')
    old_manifest_data = json.loads(old_manifest.read_text())
    if old_manifest_data['composition_plan_sha256'] != plan['v2_plan_sha256']:
        raise ValueError('V2 manifest describes a different plan')
    previous_records = {r['candidate_id']: r for r in old_manifest_data['records']}
    if len(previous_records) != 2048:
        raise ValueError('Complete V2 receipts are required')
    pending = set(summary['remaining_review_flag_ids'])
    ledger = []
    for original in plan['ledger']:
        flags = list(original['auto_flags'])
        if original['candidate_id'] in pending:
            flags.append('prior_visual_review_unresolved')
        if original['action'] == 'rerender_pair_collision':
            flags.append('new_placement_requires_review')
        ledger.append(dict(original, auto_flags=flags))
    v2.verify_ledger(ledger, baseline, backgrounds, foregrounds)
    expected = {'reuse_v2': 2021, 'reuse_visually_verified_repair': 25, 'rerender_pair_collision': 2}
    if Counter(row['action'] for row in ledger) != expected:
        raise ValueError('Unexpected mix of v3 source actions')
    frozen = dict(ledger=ledger, pinned_plan_sha256=summary['plan_sha256'],
                  v2_manifest_sha256=plan['v2_manifest_sha256'],
                  source_fingerprints=fingerprints, runner_sha256=fb.sha256(Path(__file__)),
                  training_use_forbidden=True, automatic_training=False)
    return output, frozen, previous_records, backgrounds, foregrounds, config


def reused_assets(row, previous_records):
    if row['action'] == 'reuse_v2':
        original = previous_records[row['candidate_id']]
        if any(original[key] != row[key] for key in ('background_id', 'foreground_id', 'geometry')):
            raise ValueError(f"V2 receipt disagrees with v3: {row['candidate_id']}")
        return original, {key: original[key + '_sha256'] for key in ASSETS}
    verified = row['verified_assets']
    return verified, verified['hashes']


def render_change(row, backgrounds, foregrounds, config):
    bg, fg = backgrounds[row['background_id']], foregrounds[row['foreground_id']]
    geometry = full_repair.geometry(bg, fg, config)
    if geometry != row['geometry']:
        raise ValueError(f"Frozen rerender placement changed for {row['candidate_id']}")
    return full_repair.render(bg, fg, config, geometry)


def preflight(frozen, previous_records, backgrounds, foregrounds, config):
    seen = set()
    for row in frozen['ledger']:
        if row['action'] == 'rerender_pair_collision':
            image, _, _, _ = render_change(row, backgrounds, foregrounds, config)
            pixels = compose.pixel_hash(image)
        else:
            original, hashes = reused_assets(row, previous_records)
            for key, sha in hashes.items():
                path = fb.repo_path(original[key + '_path'])
                if not path.is_file() or fb.sha256(path) != sha:
                    raise ValueError(f'Reused input unavailable or changed: {path}')
            pixels = original['pixel_sha256']
        if pixels in seen:
            raise ValueError(f"Duplicate pixels in v3: {row['candidate_id']}")
        seen.add(pixels)
    print(f'[check] {len(seen)} unique images, all reused assets verified, no output written', flush=True)


def publish_item(output, row, plan_hash, previous_records, backgrounds, foregrounds, config, seen):
    cid = row['candidate_id']
    destination = output / 'items' / cid
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.v3_', dir=output) as temp:
        staging = Path(temp) / 'item'
        staging.mkdir()
        if row['action'] == 'rerender_pair_collision':
            image, mask, label, bbox = render_change(row, backgrounds, foregrounds, config)
            image.save(staging / ASSETS['image'])
            mask.save(staging / ASSETS['mask'])
            (staging / ASSETS['label']).write_text(label)
            pixels = compose.pixel_hash(image)
        else:
            original, hashes = reused_assets(row, previous_records)
            for key, name in ASSETS.items():
                shutil.copyfile(fb.repo_path(original[key + '_path']), staging / name)
                if fb.sha256(staging / name) != hashes[key]:
                    raise ValueError(f'Reused {key} changed for {cid}')
            bbox, pixels = original['bbox_xyxy'], original['pixel_sha256']
        if pixels in seen:
            raise ValueError(f'Duplicate output pixels for {cid}')
        receipt = dict(row, composition_plan_sha256=plan_hash, bbox_xyxy=bbox, pixel_sha256=pixels,
                       training_use_forbidden=True)
        for key, name in ASSETS.items():
            receipt[key + '_path'] = str((destination / name).relative_to(fb.REPO_ROOT))
            receipt[key + '_sha256'] = fb.sha256(staging / name)
        fb.write_json(staging / 'record.json', receipt)
        staging.rename(destination)
    seen.add(pixels)


def run(output, frozen, previous_records, backgrounds, foregrounds, config):
    with fb.stage_lock(output, 'fb2048_full_repair_v3'):
        plan_path = output / 'plan.json'
        if not plan_path.exists():
            fb.write_json(plan_path, frozen)
        if json.loads(plan_path.read_text()) != frozen:
            raise ValueError('V3 output contains another frozen plan')
        ledger = frozen['ledger']
        plan_hash = fb.sha256(plan_path)
        existing = compose.audit_clean(output, ledger)
        known = {row['candidate_id'] for row in existing}
        seen = {row['pixel_sha256'] for row in existing}
        for index, row in enumerate(ledger, 1):
            if row['candidate_id'] not in known:
                publish_item(output, row, plan_hash, previous_records, backgrounds, foregrounds, config, seen)
            if index % 128 == 0:
                print(f'[v3 {index}/{len(ledger)}]', flush=True)
        records = compose.audit_clean(output, ledger)
        if len(records) != len(ledger):
            raise ValueError('Incomplete v3 output')
        exported = compose.export_yolo(output, records)
        subsets = output / 'subsets'
        subsets.mkdir(exist_ok=True)
        for count in (128, 512, 1024, 1536, 2048):
            (subsets / f'FB{count:04d}.txt').write_text(''.join(exported[r['candidate_id']] + '\n' for r in records[:count]))
        extension = v2.sources.prompt.completion.load_extension()
        for start in range(0, len(records), 16):
            extension.save_retry_sheet(records[start:start+16], output / 'review_sheets' / f'images_{start//16:03d}.jpg')
        pending = sum(bool(r['auto_flags']) for r in records)
        fb.write_json(output / 'manifest.json', dict(status='pending_final_review', records=records,
                  composition_plan_sha256=plan_hash, carried_review_flags=pending,
                  training_use_forbidden=True, automatic_training=False))
    print(json.dumps(dict(status='pending_final_review', images=len(records), flagged=pending, output=str(output))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('check', 'render'), required=True)
    args = parser.parse_args()
    output, frozen, previous_records, backgrounds, foregrounds, config = read_inputs()
    if args.stage == 'check':
        preflight(frozen, previous_records, backgrounds, foregrounds, config)
    else:
        run(output, frozen, previous_records, backgrounds, foregrounds, config)


if __name__ == '__main__':
    main()
