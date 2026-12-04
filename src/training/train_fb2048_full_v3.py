"""Train the four full-v3 mixed-degradation quantities in a single matrix."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import yaml
from ultralytics.data.utils import check_det_dataset

import train
from train import load_yaml, validate_training_dataset, validate_training_preflight, train_yolo

sys.path.insert(0, str(train.REPO_ROOT / 'src' / 'generation'))
sys.path.insert(0, str(train.REPO_ROOT / 'src'))
from derive_fb2048_full_v3_mixed import COUNTS, ROOT, audit, build_plan, fb
from evaluate_yolo import DATASETS, evaluate_model


OUTPUT = ROOT / 'mixed_cp_recipe'
TRAIN_CONFIG = train.REPO_ROOT / 'configs' / 'train_baseline.yaml'
REAL_CONFIG = train.REPO_ROOT / 'configs' / 'data_insp.yaml'
EVALUATION = train.REPO_ROOT / 'runs' / 'evaluation' / 'fb2048_full_v3'


def validated_mixture():
    plan_path, manifest_path = OUTPUT / 'plan.json', OUTPUT / 'manifest.json'
    if (OUTPUT / '.fb_full_v3_mixed.lock').exists():
        raise ValueError('The mixed dataset is still being generated')
    manifest = json.loads(manifest_path.read_text())
    plan = json.loads(plan_path.read_text())
    current_plan, _ = build_plan(ROOT)
    if plan != current_plan or manifest['plan_sha256'] != fb.sha256(plan_path):
        raise ValueError('The mixed dataset does not match the current accepted sources and recipe')
    if manifest['records'] != audit(OUTPUT, plan['jobs'], manifest['plan_sha256'], complete=True):
        raise ValueError('Mixed manifest differs from the committed items')
    for count in COUNTS:
        subset = OUTPUT / f'FBM{count:04d}.txt'
        expected = [f'./images/{cid}.png' for cid in plan['subsets'][str(count)]]
        if subset.read_text().splitlines() != expected or manifest['subsets'][str(count)] != fb.sha256(subset):
            raise ValueError(f'Mixed subset changed: {subset}')
    for row in manifest['records']:
        cid = row['candidate_id']
        for folder, suffix, key in (('images', 'png', 'image'), ('labels', 'txt', 'label')):
            export = OUTPUT / folder / f'{cid}.{suffix}'
            if export.is_symlink() or not export.samefile(fb.repo_path(row[f'{key}_path'])):
                raise ValueError(f'Unexpected YOLO export: {export}')
    return fb.sha256(manifest_path)


def dataset_configs():
    real = load_yaml(REAL_CONFIG)
    real_paths = {split: str((REAL_CONFIG.parent / real[split]).resolve()) for split in ('train', 'val', 'test')}
    experiments = {}
    for count in COUNTS:
        data = OUTPUT / f'data_FBM{count:04d}.yaml'
        config = dict(real_paths, train=[real_paths['train'], str(OUTPUT / f'FBM{count:04d}.txt')],
                      expected_train_images=real['expected_train_images'] + count, names=real['names'])
        yaml_text = yaml.safe_dump(config, sort_keys=False)
        if data.exists() and data.read_text() != yaml_text:
            raise ValueError(f'Existing training config has changed: {data}')
        if not data.exists():
            with NamedTemporaryFile('w', dir=data.parent, encoding='utf-8', delete=False) as handle:
                handle.write(yaml_text)
            Path(handle.name).replace(data)
        dataset = check_det_dataset(str(data), autodownload=False)
        report = validate_training_dataset(dataset)
        experiments[str(count)] = dict(data=str(data), run_name=f'FBM{count:04d}_full_v3_yolo11s_seed0',
                                       resolved_images=report['resolved_images'])
    return experiments


def train_matrix(experiments, manifest_hash):
    cfg = load_yaml(TRAIN_CONFIG)
    EVALUATION.mkdir(parents=True, exist_ok=True)
    state_path = EVALUATION / 'matrix_status.json'
    files = [Path(__file__), Path(train.__file__), train.REPO_ROOT / 'src' / 'evaluate_yolo.py',
             TRAIN_CONFIG, REAL_CONFIG, *(train.repo_path(config) for config, _ in DATASETS.values()),
             *(Path(row['data']) for row in experiments.values())]
    inputs = dict(mixed_manifest_sha256=manifest_hash,
                  code_revision=train.git_state()[0], weights_sha256=fb.sha256(train.repo_path(cfg['model'])),
                  file_sha256={str(path.relative_to(train.REPO_ROOT)): fb.sha256(path) for path in files})
    with fb.stage_lock(EVALUATION, 'fb_full_v3_training'):
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['inputs'] != inputs:
                raise ValueError('Existing training matrix uses different code or data')
        else:
            state = dict(inputs=inputs, experiments={count: dict(row) for count, row in experiments.items()})
        # Keep the preflight strict on dependencies, dataset and run paths.
        # This matrix records file hashes so unrelated workspace edits do not change its inputs.
        for count, experiment in state['experiments'].items():
            if 'best_model' not in experiment:
                experiment['preflight'] = validate_training_preflight(
                    cfg['model'], experiment['data'], str(TRAIN_CONFIG), experiment['run_name'],
                    require_clean_git=False)
        fb.write_json(state_path, state)
        for count, experiment in state['experiments'].items():
            if 'best_model' not in experiment:
                print(f'[train] {count} full-v3 synthetic images', flush=True)
                experiment.update(train_yolo(cfg['model'], experiment['data'], str(TRAIN_CONFIG),
                                             cfg['epochs'], experiment['run_name'], require_clean_git=False))
                experiment['best_model_sha256'] = fb.sha256(Path(experiment['best_model']))
                fb.write_json(state_path, state)
            checkpoint = Path(experiment['best_model'])
            if fb.sha256(checkpoint) != experiment['best_model_sha256']:
                raise ValueError(f'Checkpoint changed: {checkpoint}')
            if 'evaluation' not in experiment:
                print(f'[evaluate] {count} full-v3 synthetic images', flush=True)
                result = EVALUATION / f'{experiment["run_name"]}_results.json'
                evaluate_model(str(checkpoint), save_json_path=str(result),
                               eval_project=str(EVALUATION / experiment['run_name']))
                experiment['evaluation'] = str(result)
                fb.write_json(state_path, state)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true', help='Verify the dataset without training')
    mode.add_argument('--confirm-visibility-review', action='store_true',
                      help='Confirm the mixed images were reviewed for visibility and start the matrix')
    args = parser.parse_args()
    digest = validated_mixture()
    experiments = dataset_configs()
    if args.preflight_only:
        print(json.dumps(experiments, indent=2))
        return
    approval = OUTPUT / 'visibility_review.json'
    payload = dict(status='visibility_review_confirmed_by_operator', manifest_sha256=digest)
    if approval.exists() and json.loads(approval.read_text()) != payload:
        raise ValueError('The existing visibility review refers to another manifest')
    if not approval.exists():
        fb.write_json(approval, payload)
    train_matrix(experiments, digest)


if __name__ == '__main__':
    main()
