import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
import pilot_fb2048_background_prompts as trial


class PromptPilotTests(unittest.TestCase):
    def plan(self):
        config=trial.fb.load_yaml(trial.DEFAULT_CONFIG)
        base=trial.fb.load_yaml(trial.fb.DEFAULT_CONFIG)
        refs=json.loads((ROOT/config['reference_recipes']).read_text())['records']
        with patch.object(trial.layout,'source_state',return_value=({'backgrounds':94,'foregrounds':75},{})), \
             patch.object(trial.fb,'accepted_records',return_value=refs), \
             patch.object(trial.fb,'verified_existing_image',return_value=True):
            return trial.build_plan(config,trial.DEFAULT_CONFIG,base)

    def test_eight_historical_recipes_and_only_one_conditioning_change_at_each_step(self):
        plan=self.plan()
        self.assertEqual(len(plan['jobs']),24)
        self.assertEqual(len({r['scene_name'] for r in plan['jobs']}),8)
        self.assertEqual(len({r['seed'] for r in plan['jobs']}),8)
        for i in range(0,24,3):
            a,b,c=plan['jobs'][i:i+3]
            self.assertEqual([k for k in trial.CONDITIONING if a[k]!=b[k]],['prompt'])
            self.assertEqual([k for k in trial.CONDITIONING if b[k]!=c[k]],['prompt_2'])
            self.assertEqual(a['seed'],b['seed']);self.assertEqual(b['seed'],c['seed'])
        self.assertTrue(plan['training_use_forbidden'])

    def test_unknown_reference_structure_stops_instead_of_silently_editing(self):
        with self.assertRaises(ValueError):trial.prompt_variants({'prompt':'unknown','prompt_2':'other'}, {})

    def test_changed_inference_steps_are_not_a_prompt_only_trial(self):
        config=trial.fb.load_yaml(trial.DEFAULT_CONFIG);base=trial.fb.load_yaml(trial.fb.DEFAULT_CONFIG)
        base['inference_steps']+=1
        with self.assertRaisesRegex(ValueError,'dimensions/steps'):
            trial.build_plan(config,trial.DEFAULT_CONFIG,base)

    def test_runtime_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d);trial.freeze_runtime(output,{'gpu':'A','scheduler':'fixed'})
            trial.freeze_runtime(output,{'gpu':'A','scheduler':'fixed'})
            with self.assertRaisesRegex(ValueError,'Runtime changed'):
                trial.freeze_runtime(output,{'gpu':'B','scheduler':'fixed'})

    def test_compare_is_blocked_before_loading_gpu_when_replay_is_missing(self):
        with tempfile.TemporaryDirectory() as d, \
             patch.object(trial.scoped,'generation_context'), \
             patch.object(trial.fb,'load_base_pipeline') as loader:
            with self.assertRaisesRegex(ValueError,'review all eight'):
                trial.generate({'jobs':[]},{},Path(d),0,'compare')
            loader.assert_not_called()

    def test_replay_resume_manual_gate_variants_and_tamper_audit(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'output';output.mkdir()
            source=Path(d)/'source.png';Image.new('RGB',(32,32),'gray').save(source)
            jobs=[]
            for arm in ['replay','surface','surface_camera']:
                jobs.append(dict(candidate_id=arm,arm=arm,pair_id='pair',scene_name='scene',
                                 class_id=0,class_name='Lighter',seed=42,prompt='A' if arm=='replay' else 'B',
                                 prompt_2='C' if arm=='surface_camera' else 'D',negative_prompt='',negative_prompt_2='',
                                 guidance_scale=4.6,source_candidate_id='original',source_image_path=str(source),
                                 source_sha256=trial.fb.sha256(source),image_path=str(output/'images'/f'{arm}.png')))
            plan=dict(jobs=jobs,protected_files={},output_size=[32,32],inference_steps=30,software_versions={})
            base=trial.fb.load_yaml(trial.fb.DEFAULT_CONFIG)
            class Pipe:
                scheduler=SimpleNamespace(config={'fixed':True})
                unet=SimpleNamespace(dtype='float16')
                def __init__(self):self.calls=0
                def __call__(self,**kwargs):
                    self.calls+=1
                    return SimpleNamespace(images=[Image.new('RGB',(32,32),'gray')])
            pipe=Pipe()
            def screen(base,rows,gpu):
                for row in rows:row.update(auto_person_detected=False,auto_person_confidence=0.0)
            with patch.object(trial.scoped,'generation_context'), \
                 patch.object(trial.torch.cuda,'is_available',return_value=True), \
                 patch.object(trial.torch.cuda,'device_count',return_value=1), \
                 patch.object(trial.torch.cuda,'get_device_name',return_value='GPU'), \
                 patch.object(trial.torch.cuda,'get_device_capability',return_value=(8,6)), \
                 patch.object(trial.fb,'load_base_pipeline',return_value=pipe), \
                 patch.object(trial.fb,'validate_background_conditionings'), \
                 patch.object(trial.fb,'apply_person_screen',side_effect=screen), \
                 patch.object(trial.fb,'release'), \
                 patch.object(trial.fb,'git_state',return_value={'revision':'test','dirty':False}), \
                 patch.object(trial.subprocess,'run',return_value=SimpleNamespace(stdout='driver\n')):
                trial.generate(plan,base,output,0,'replay')
                self.assertEqual(pipe.calls,1)
                self.assertTrue(trial.audit(plan,output)['replay_pixel_comparisons']['replay']['exact_pixels'])
                # A rerun regenerates missing sheets, while preserving the image/review.
                (output/'review_sheets'/'scene.jpg').unlink()
                trial.generate(plan,base,output,0,'replay')
                self.assertEqual(pipe.calls,1)
                self.assertTrue((output/'review_sheets'/'scene.jpg').exists())
                with self.assertRaises(ValueError):trial.generate(plan,base,output,0,'compare')
                rows=trial.completion.read_rows(output/'replay_review.csv')
                rows[0].update(review_status='accepted',reproduction_valid='yes')
                def write_review():
                    with (output/'replay_review.csv').open('w',newline='') as h:
                        w=csv.DictWriter(h,fieldnames=trial.REPLAY_FIELDS);w.writeheader();w.writerows(rows)
                rows[0]['replay_sha256']='tampered';write_review()
                with self.assertRaises(ValueError):trial.require_replay_review(plan,output)
                manifest=json.loads((output/'manifest.json').read_text())
                rows[0]['replay_sha256']=manifest['records'][0]['sha256'];write_review()
                trial.generate(plan,base,output,0,'compare')
                self.assertEqual(pipe.calls,3)
                self.assertEqual(trial.audit(plan,output)['generated'],3)
                Image.new('RGB',(32,32),'white').save(output/'images'/'surface.png')
                with self.assertRaisesRegex(ValueError,'checksum'):trial.audit(plan,output)


if __name__=='__main__':unittest.main()
