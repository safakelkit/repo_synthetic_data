"""Apply an exact, hash-checked cleanup plan; retain active sources and provenance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path('data/synthetic/sdxl_fb2048_v2')


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root, value):
    relative=Path(value)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe cleanup path: {value}')
    path=root/relative
    if path.resolve()!=path.absolute():
        raise ValueError(f'Symlink or non-canonical cleanup path: {value}')
    return path


def allowed_deletion(value):
    path=Path(value)
    sources=[BASE/'pilot/foregrounds/images',BASE/'pilot/backgrounds/images',BASE/'background_completion_v1/images',BASE/'background_completion_v2/images']
    obsolete=[BASE/'pilot'/name for name in ['final','final_placement_v3_preview','final_placement_v4_preview']]
    if any(path.is_relative_to(parent) for parent in sources):
        return path.suffix.lower() in {'.png','.jpg','.jpeg'}
    if any(path.is_relative_to(parent) for parent in obsolete):
        return path.suffix.lower() in {'.png','.jpg','.jpeg','.txt'}
    return path.is_relative_to('runs/train') and path.parent.name=='weights' and re.fullmatch(r'epoch\d+\.pt',path.name) is not None


def verify_plan(root, plan):
    for pool in plan.get('pools', []):
        directory=root/BASE/pool['pool']
        for name,key in [('manifest.json','manifest_sha256_before'),('review.csv','review_sha256_before')]:
            if sha256(directory/name)!=pool[key]:
                raise ValueError(f'Source metadata changed since cleanup planning: {directory/name}')
    paths=[item['path'] for item in plan['items']]
    if len(set(paths))!=len(paths) or set(paths)&set(plan['protected_files']):
        raise ValueError('Duplicate deletions or protected file in cleanup plan')
    for name,digest in plan['protected_files'].items():
        path=safe_path(root,name)
        if not path.is_file() or sha256(path)!=digest:
            raise ValueError(f'Protected file changed: {name}')
    for item in plan['items']:
        if not allowed_deletion(item['path']):
            raise ValueError(f'Path is outside the authorized cleanup scope: {item["path"]}')
        path=safe_path(root,item['path'])
        if not path.is_file() or path.stat().st_size!=item['bytes'] or sha256(path)!=item['sha256']:
            raise ValueError(f'Cleanup candidate changed: {item["path"]}')
        if path.suffix=='.pt':
            run=path.parent.parent
            for name in ['best.pt','last.pt','../args.yaml','../results.csv']:
                checkpoint=(run/'weights'/name).resolve()
                key=str(checkpoint.relative_to(root))
                if key not in plan['protected_files']:
                    raise ValueError(f'Checkpoint deletion lacks protected best/last/run metadata: {key}')
    return len(paths)


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.partial')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def read_rows(path):
    with path.open(newline='',encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_rows(path, fields, rows):
    temporary=path.with_name('.'+path.name+'.partial')
    with temporary.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def update_inventories(root, plan):
    for pool in plan['pools']:
        directory=root/BASE/pool['pool']
        manifest_path,review_path=directory/'manifest.json',directory/'review.csv'
        archive=directory/'.history/cleanup_20261125';archive.mkdir(parents=True,exist_ok=True)
        for path in [manifest_path,review_path]:
            backup=archive/path.name
            if not backup.exists():
                shutil.copy2(path,backup)
        manifest=json.loads((archive/'manifest.json').read_text());rows=read_rows(archive/'review.csv');by_id={r['candidate_id']:r for r in rows}
        retained=[];pruned=[];selection=[];quality=[]
        for record in manifest['records']:
            cid=record['candidate_id'];row=dict(by_id[cid])
            if cid not in pool['keep']:
                pruned.append(dict(record,pruned_review=row,pruned_at='2026-11-25',pruned_reason=plan['foreground_decisions'][cid]['reason'] if pool['pool']=='pilot/foregrounds' else row['review_reason']))
                continue
            retained.append(record)
            if pool['pool']=='pilot/foregrounds':
                quality_row=dict(row,review_status='accepted',review_reason='assistant_full_source_quality_review_2026-11-25_not_mask_or_pilot_selection_approval')
                for key in ['identity_correct','single_object','no_human','photorealistic']:quality_row[key]='yes'
                quality.append(quality_row)
                # Preserve the exact 16 pilot selections for mask-source alignment.
                if row['review_status']!='accepted':
                    row.update(review_status='pending',review_reason='quality_accepted_pending_new_batch_selection_not_unreviewed_quality')
            elif cid in plan['background_rescues']:
                row.update(review_status='accepted',review_reason='assistant_native_surface_recheck_2026-11-25_prior_support_box_corrected')
                for key in ['target_free','no_human','photorealistic','support_valid']:row[key]='yes'
                for key,value in zip(['support_x1','support_y1','support_x2','support_y2'],plan['background_rescues'][cid]):row[key]=str(value)
            selection.append(row)
        manifest['records']=retained
        manifest['pruned_records']=manifest.get('pruned_records',[])+pruned
        manifest['last_cleanup']={'date':'2026-11-25','ledger':'docs/reviews/artifact_cleanup_20261125.json','pruned_candidates':len(pruned),'original_metadata_archive':str(archive.relative_to(root))}
        write_json(manifest_path,manifest);write_rows(review_path,list(rows[0]),selection)
        if quality:write_rows(directory/'source_quality_review.csv',list(rows[0]),quality)
        if pool['pool'].startswith('background_completion'):
            write_json(directory/'retired_after_cleanup.json',{'status':'retired_after_authorized_cleanup','frozen_plan_resumable':False,'reason':'Failed diagnostic schedule is closed; rejected image bytes removed and immutable metadata archived. Use active source inventories for future plans.'})


def audit_result(root, plan):
    for name,digest in plan['protected_files'].items():
        if sha256(safe_path(root,name))!=digest:
            raise ValueError(f'Protected file changed after cleanup: {name}')
    present=[item['path'] for item in plan['items'] if safe_path(root,item['path']).exists()]
    if present:raise ValueError(f'Cleanup incomplete: {present[:5]}')
    counts={}
    for pool in plan['pools']:
        directory=root/BASE/pool['pool'];manifest=json.loads((directory/'manifest.json').read_text());rows=read_rows(directory/'review.csv')
        if {r['candidate_id'] for r in rows}!={r['candidate_id'] for r in manifest['records']}:
            raise ValueError('Active review/manifest ID mismatch')
        for row in manifest['records']:
            if sha256(safe_path(root,row['image_path']))!=row['sha256']:raise ValueError('Active source hash mismatch')
        counts[pool['pool']]={'retained':len(manifest['records']),'pruned':len(pool['prune'])}
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=REPO_ROOT/BASE/'cleanup_review_20261125/cleanup_plan.json')
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    if args.apply and args.audit_only:parser.error('Choose apply or audit-only')
    if args.audit_only:
        print(json.dumps(audit_result(REPO_ROOT,plan),indent=2));return
    print(f'Verifying {len(plan["items"])} exact deletions and {len(plan["protected_files"])} protected files...',flush=True)
    verify_plan(REPO_ROOT,plan)
    if not args.apply:
        print('Verified dry run; no files changed.');return
    # Metadata archives are complete before any source bytes are removed.
    update_inventories(REPO_ROOT,plan)
    journal=REPO_ROOT/BASE/'cleanup_review_20261125/deletion_receipts.jsonl'
    deleted=[]
    with journal.open('a',encoding='utf-8') as handle:
        for item in plan['items']:
            path=safe_path(REPO_ROOT,item['path'])
            # Repeat the digest check immediately before deleting each file.
            if sha256(path)!=item['sha256']:raise ValueError(f'Changed during cleanup: {path}')
            path.unlink();deleted.append(item);handle.write(json.dumps(item)+'\n');handle.flush()
    counts=audit_result(REPO_ROOT,plan)
    report={'date':'2026-11-25','status':'completed','deleted_files':len(deleted),'deleted_bytes':sum(i['bytes'] for i in deleted),'deletions':deleted,'active_pools':counts,'foreground_source_quality_accepted':sum(v['decision']=='accepted' for v in plan['foreground_decisions'].values()),'background_rescued':len(plan['background_rescues']),'background_rescue_reviews':plan['background_rescues'],'protected_file_count':len(plan['protected_files']),'protected_files_verified_unchanged':True,'cut_paste':plan['cut_paste'],'production_locked':True,'frozen_completion_plans_retired':True,'metadata_archives_retained':True}
    write_json(REPO_ROOT/'docs/reviews/artifact_cleanup_20261125.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='deletions'},indent=2))


if __name__=='__main__':main()
