from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location('completion_test', ROOT/'src/generation/complete_fb2048_backgrounds.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load()
        cls.fb = cls.mod.load_core()
        cls.config_path = ROOT/'configs/generation/fb2048_background_completion_v1.yaml'
        cls.config = cls.fb.load_yaml(cls.config_path)
        cls.base = cls.fb.load_yaml(ROOT/cls.config['base_config'])

    def test_measured_plan_covers_only_deficits_without_prompt_or_seed_collisions(self):
        # This diagnostic schedule is historical after user-authorized source pruning.
        # Check its frozen specification rather than requiring deleted rejected images.
        frozen = ROOT/self.config['output_root']/'plan.json'
        if not frozen.exists():
            self.skipTest('Historical local completion plan is not installed')
        plan = json.loads(frozen.read_text())
        self.assertEqual((plan['missing_slots'],len(plan['pairs']),len(plan['jobs'])),(53,35,106))
        self.assertEqual(plan['legacy_support_excluded'],['bg_c08_0001'])
        self.assertEqual(len({j['seed'] for j in plan['jobs']}),106)
        self.assertEqual(len({(j['prompt'],j['prompt_2']) for j in plan['jobs']}),106)
        for pair in plan['pairs']:
            self.assertEqual(sum(j['class_id']==pair['class_id'] and j['scene_name']==pair['scene_name'] for j in plan['jobs']),2*pair['missing'])
        self.fb.validate_background_conditionings(self.mod.tokenizers_only(self.fb,self.base), plan['jobs'])

    def test_original_file_changes_stop_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'source';path.write_text('original')
            expected={str(path):self.fb.sha256(path)}
            self.mod.require_snapshot(self.fb,expected)
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Protected source changed'):
                self.mod.require_snapshot(self.fb,expected)

    def test_refuses_output_in_original_pilot(self):
        config=dict(self.config,output_root=str(ROOT/'data/synthetic/sdxl_fb2048_v2/pilot/new'))
        with self.assertRaisesRegex(ValueError,'outside the protected pilot'):
            self.mod.build_plan(self.fb,config,self.config_path,self.base)

    def test_interrupted_two_file_publication_recovers_without_losing_review(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            rows=[{key:'' for key in self.fb.REVIEW_FIELDS}]
            rows[0].update(candidate_id='new',review_status='pending')
            with patch.object(self.mod,'recover_publish',side_effect=[None,RuntimeError('power loss')]):
                with self.assertRaisesRegex(RuntimeError,'power loss'):
                    self.mod.publish(self.fb,output,{'records':[{'candidate_id':'new'}]},rows)
            # Simulate one file already published before the interruption.
            (output/'manifest.publish.json').replace(output/'manifest.json')
            self.mod.recover_publish(self.fb,output)
            self.assertEqual(self.mod.read_rows(output/'review.csv'),rows)
            self.assertFalse((output/'publish_transaction.json').exists())

    def test_recovery_refuses_to_overwrite_manual_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            with patch.object(self.mod,'recover_publish',side_effect=[None,RuntimeError('stop')]):
                with self.assertRaises(RuntimeError):
                    self.mod.publish(self.fb,output,{'records':[]},[])
            (output/'review.csv').write_text('manually edited review')
            with self.assertRaisesRegex(ValueError,'conflicts with manual edits'):
                self.mod.recover_publish(self.fb,output)
            self.assertEqual((output/'review.csv').read_text(),'manually edited review')

    def test_generation_resume_preserves_existing_review_and_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            base=dict(self.base,output_size=[32,32],inference_steps=1)
            plan={'completion_id':'test','protected_files':{},'jobs':[],'pairs':[]}
            for n in range(2):
                plan['jobs'].append(dict(candidate_id=f'test{n}',class_id=0,class_name='Lighter',scene_name='cell_desk_area',image_path=str(output/f'{n}.png'),seed=n,prompt='empty table',prompt_2='empty table',negative_prompt='person',negative_prompt_2='person',guidance_scale=4.2))
            calls=[]
            def pipe(**kwargs):
                calls.append(kwargs)
                return SimpleNamespace(images=[Image.new('RGB',(32,32),(len(calls)*80,20,40))])
            def screen(config,records,gpu):
                for r in records:r.update(auto_person_detected=False,auto_person_confidence=0.0)
            with patch.object(self.mod,'audit_outputs'),patch.object(self.fb,'git_state',return_value={'dirty':False}),patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch.object(self.fb,'release'),patch.object(self.fb,'load_base_pipeline',return_value=pipe),patch.object(self.fb,'validate_background_conditionings'),patch.object(self.fb,'apply_person_screen',side_effect=screen):
                self.mod.generate(self.fb,plan,base,output,0,1)
                first_hash=self.fb.sha256(output/'0.png')
                rows=self.mod.read_rows(output/'review.csv')
                rows[0].update(review_status='rejected',review_reason='manual decision preserved')
                self.mod.write_rows(self.fb,output/'review.csv',rows)
                self.mod.generate(self.fb,plan,base,output,0,None)
            self.assertEqual(len(calls),2)
            self.assertEqual(first_hash,self.fb.sha256(output/'0.png'))
            after=self.mod.read_rows(output/'review.csv')
            self.assertEqual(after[0],rows[0])
            self.assertEqual(after[1]['review_status'],'pending')
            self.assertEqual(len(json.loads((output/'manifest.json').read_text())['records']),2)

    def test_resumable_png_cannot_be_reused_under_different_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'candidate.png'
            self.fb.save_image_atomic(Image.new('RGB',(32,32)),path,{'plan':'original'})
            with self.assertRaisesRegex(ValueError,'provenance mismatch'):
                self.fb.verified_existing_image(path,(32,32),{'plan':'different'})


if __name__=='__main__':
    unittest.main()
