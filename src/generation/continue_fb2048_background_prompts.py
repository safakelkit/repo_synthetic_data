"""Continue frozen prompt trials across unordered Diffusers metadata serialization.

The original runner, inference code, plan and runtime.json remain unchanged.
Only scheduler_config._use_default_values order is ignored, after verifying the
same string members. Every actual setting retains the original strict equality
check. A separately frozen execution receipt records this compatibility adapter.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pilot_fb2048_background_prompts as original


def normalize_default_metadata(runtime, frozen):
    current=copy.deepcopy(runtime)
    left=current.get('scheduler_config', {}).get('_use_default_values')
    right=frozen.get('scheduler_config', {}).get('_use_default_values')
    if (isinstance(left,list) and isinstance(right,list)
            and all(isinstance(v,str) for v in left+right)
            and len(left)==len(set(left)) and len(right)==len(set(right))
            and set(left)==set(right)):
        current['scheduler_config']['_use_default_values']=list(right)
    return current


def main():
    # Reuse the original CLI and allow only continuation, preflight and audit.
    parser=original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=original.DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['preflight','compare','audit'],required=True)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args()
    fb=original.fb
    config_path=fb.repo_path(args.config);config=fb.load_yaml(config_path)
    output=fb.repo_path(config['output_root'])
    plan=json.loads((output/'plan.json').read_text())
    original.completion.require_snapshot(fb,plan['protected_files'])
    original.audit(plan,output)
    frozen=json.loads((output/'runtime.json').read_text())
    expected=dict(format_version=1,reason='Normalize unordered Diffusers _use_default_values metadata only; no inference change',
                  adapter_path=str(Path(__file__).relative_to(fb.REPO_ROOT)),adapter_sha256=fb.sha256(Path(__file__)),
                  original_runner_sha256=fb.sha256(Path(original.__file__)),
                  plan_sha256=fb.sha256(output/'plan.json'),runtime_sha256=fb.sha256(output/'runtime.json'),
                  permitted_normalization='scheduler_config._use_default_values: same unique string members, any order')
    receipt=output/'execution_compatibility.json'
    with fb.stage_lock(output,'prompt_execution_compatibility'):
        if receipt.exists():
            if json.loads(receipt.read_text())!=expected:
                raise ValueError('Compatibility adapter or its frozen inputs changed')
        else:
            fb.write_json(receipt,expected)
        guard=dict(plan,protected_files=dict(plan['protected_files'],**{expected['adapter_path']:expected['adapter_sha256']}))
        if args.stage=='compare':
            original.scoped.generation_context(fb,guard)
            original.require_replay_review(plan,output)
        strict_freeze=original.freeze_runtime
        def compatible_freeze(destination,runtime):
            return strict_freeze(destination,normalize_default_metadata(runtime,frozen))
        original.freeze_runtime=compatible_freeze
        try:
            original.main()
        finally:
            original.freeze_runtime=strict_freeze
        original.completion.require_snapshot(fb,guard['protected_files'])
        if fb.sha256(output/'runtime.json')!=expected['runtime_sha256']:
            raise ValueError('Frozen runtime was modified')
        if (output/'manifest.json').exists():
            manifest=json.loads((output/'manifest.json').read_text())
            manifest['execution_compatibility_sha256']=fb.sha256(receipt)
            fb.write_json(output/'manifest.json',manifest)


if __name__=='__main__':main()
