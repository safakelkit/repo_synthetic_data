"""Verify a closed trial without requiring the live source registry to stay frozen."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def verify_closed(root,repo=ROOT):
    receipt=json.loads((root/'experiment_closed.json').read_text())
    for relative,digest in receipt['artifact_hashes'].items():
        path=repo/relative
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Closed evidence changed: {relative}')
    for live,archived in receipt.get('mutable_input_snapshots',{}).items():
        if archived not in receipt['artifact_hashes']:
            raise ValueError(f'Unverified archived input: {live}')
        if receipt['artifact_hashes'][archived]!=receipt['original_mutable_input_hashes'][live]:
            raise ValueError(f'Archived input differs from launch: {live}')
    return dict(status='closed_trial_integrity_verified',**receipt['summary'],source_counts_are_historical=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'data/synthetic/sdxl_fb2048_v2/background_prompt_stability_v1')
    args=parser.parse_args();root=args.root if args.root.is_absolute() else ROOT/args.root
    print(json.dumps(verify_closed(root),indent=2))


if __name__=='__main__':main()
