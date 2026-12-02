"""Generate paired SDXL foreground prompt comparisons and SAM3 previews."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

from fb2048_release import sources
from run_fb2048_foreground_diversity_pilot import SAM_REVISION, frozen_json

fb = sources.fb
ROOT = fb.repo_path('data/synthetic/sdxl_fb2048_v2')
CATALOG = ROOT/'final_reuse_v3_background128_review/reviewed_catalog.json'
OUTPUT = ROOT/'foreground_prompt_pairs_v1'
DESIGNS = {
    6: (('fg_c06_0008', 'One steel claw hammer, flat striking face and curved split claw on one metal head. One straight fiberglass handle. Whole tool centered with wide margins.'),
        ('fg_c06_0020', 'One compact steel claw hammer. One head with a flat face and split claw attached to one straight handle. Whole tool centered with wide margins.')),
    9: (('fg_c09_0018', 'One short manual flathead screwdriver. Thick molded grip, straight steel shaft and one flat tip. Entire tool centered horizontally with wide margins at both ends.'),
        ('fg_c09_0030', 'One manual Phillips screwdriver with a long thin steel shaft and blue grip. Visible crosshead tip. Entire tool centered diagonally with wide margins at both ends.')),
    10: (('fg_c10_0123', 'One forged single open-end wrench. A fixed U-shaped jaw and straight solid handle with a rounded blank end. One uninterrupted outline.'),
         ('fg_c10_0135', 'One forged single ring spanner. One circular box end and a straight solid handle with a rounded blank end. One uninterrupted outline.')),
}


def paired_jobs(catalog, output):
    sources_by_id = {r['candidate_id']: r for r in catalog['foregrounds']}
    jobs = []
    for class_id, designs in DESIGNS.items():
        for index, (parent, patch) in enumerate(designs):
            ref = sources_by_id[parent]
            recipe = ref['recipe']
            if ref['class_id'] != class_id or ref['review_status'] != 'accepted' or recipe.get('controlled_retry'):
                raise ValueError(f'Baseline must be an accepted SDXL base recipe: {parent}')
            for arm in ('baseline', 'revised'):
                cid = f'fgpair12_v1_c{class_id:02d}_{index}_{arm}'
                job = dict(candidate_id=cid, kind='foreground', class_id=class_id,
                    class_name=ref['class_name'], scene_name='', engine='base', recipe_parent_id=parent,
                    arm=arm, pair_id=f'c{class_id:02d}_{index}', seed=3024000 + 2*class_id + index,
                    prompt=recipe['prompt'], prompt_2=recipe.get('prompt_2', recipe['prompt']),
                    negative_prompt=recipe['negative_prompt'],
                    negative_prompt_2=recipe.get('negative_prompt_2', recipe['negative_prompt']),
                    guidance_scale=recipe['guidance_scale'],
                    image_path=str((output/'raw'/f'{cid}.png').relative_to(fb.REPO_ROOT)))
                if arm == 'revised':
                    job['prompt'] = f'Inventory photo on a seamless light gray background. {patch}'
                    job['prompt_2'] = job['prompt']
                jobs.append(job)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    base = fb.load_yaml(fb.DEFAULT_CONFIG)
    with fb.stage_lock(OUTPUT, 'foreground_prompt_pairs'):
        jobs = paired_jobs(json.loads(CATALOG.read_text()), OUTPUT)
        if {j['seed'] for j in jobs} & sources.stability.reserved_seeds(ROOT, OUTPUT):
            raise ValueError('Pair seeds overlap historical records')
        dependencies = [Path(__file__).resolve(), CATALOG, fb.DEFAULT_CONFIG,
            fb.repo_path(base['models_config']), Path(sources.__file__), Path(fb.__file__),
            Path(sources.prompt.__file__), Path(sources.prompt.completion.__file__),
            Path(sources.prompt.scoped.__file__), Path(sources.segmentation.__file__),
            fb.repo_path('src/generation/run_fb2048_foreground_diversity_pilot.py'),
            fb.repo_path('src/generation/extend_sdxl_fb2048_candidates.py')]
        protected = {str(p.relative_to(fb.REPO_ROOT)):fb.sha256(p) for p in dependencies}
        settings = json.loads(json.dumps(base['segmentation']))
        _, files = sources.segmentation.model_snapshot(settings, SAM_REVISION)
        versions = {k:importlib.metadata.version(k) for k in ('torch','diffusers','transformers','Pillow')}
        plan = dict(jobs=jobs,catalog=dict(backgrounds=[],foregrounds=[]),protected_files=protected,
                    output_size=base['output_size'],steps=base['inference_steps'],software_versions=versions,
                    sam_revision=SAM_REVISION,sam_model_files=files,training_use_forbidden=True,automatic_training=False)
        fb.validate_background_conditionings(sources.prompt.completion.tokenizers_only(fb,base),jobs)
        frozen_json(OUTPUT/'source_plan.json', plan)
        raw = sources.generate(plan,base,OUTPUT,args.gpu)
        if len(raw) != len(jobs):
            raise ValueError('Complete the paired source batch before masking')
        eligible = [{k:r[k] for k in ('candidate_id','class_id','class_name','image_path','sha256')}
                    for r in raw if not r['auto_person_detected']]
        mask_plan = dict(jobs=eligible,settings=settings,model_revision=SAM_REVISION,model_files=files,
                         software_versions=versions,training_use_forbidden=True,
                         protected_files={**protected, **{r['image_path']:r['sha256'] for r in eligible}})
        mask_root = OUTPUT/'masks'
        mask_root.mkdir(exist_ok=True)
        frozen_json(mask_root/'plan.json', mask_plan)
        masks = sources.segmentation.segment(mask_plan,mask_root,args.gpu)
        review = sources.write_reviews(plan,OUTPUT)
        fb.write_json(OUTPUT/'source_status.json',dict(status='pending_pair_review',generated=len(raw),
            masked=len(masks),review_counts=dict(Counter(r['review_status'] for r in review)),
            training_use_forbidden=True,automatic_training=False))


if __name__ == '__main__':
    main()
