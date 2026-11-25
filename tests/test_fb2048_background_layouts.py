from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


class LayoutPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('layout_pilot_tests',ROOT/'src/generation/pilot_fb2048_background_layouts.py')
        cls.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.m)
        cls.completion,cls.fb,cls.controlled,cls.scoped=cls.m.helpers()
        cls.path=cls.m.DEFAULT_CONFIG;cls.config=cls.fb.load_yaml(cls.path);cls.base=cls.fb.load_yaml(ROOT/cls.config['base_config'])

    def plan(self):
        scenes=self.fb.load_yaml(ROOT/self.base['scene_policy'])
        pairs=[]
        for scene in self.config['scenes']:
            cid=next(int(c) for c,values in scenes['class_to_scene_families'].items() if scene in values)
            pairs.append(dict(class_id=cid,scene_name=scene,missing=1))
        with patch.object(self.m,'source_state',return_value=({'backgrounds':90,'foregrounds':75,'remaining_slots':46,'pairs':pairs},{})):
            return self.m.build_plan(self.fb,self.config,self.path,self.base)

    def test_planned_patch_is_inside_each_inset_plane_and_control_is_not_an_image_asset(self):
        for layout in self.config['layouts'].values():
            edges,mask,plate=self.m.render_layout(layout,[1024,1024],[80,160])
            self.assertEqual(edges.size,(1024,1024))
            self.assertGreater(np.count_nonzero(np.asarray(edges)),1000)
            self.assertLess(np.count_nonzero(np.asarray(edges)),100000)
            self.assertGreater(np.count_nonzero(np.asarray(mask)),150000)
        invalid=copy.deepcopy(self.config['layouts']['front']);invalid['proposed_support_xyxy']=[0.1,0.1,0.9,0.4]
        with self.assertRaisesRegex(ValueError,'outside the inset tabletop'):
            self.m.render_layout(invalid,[1024,1024],[80,160])

    def test_pairs_change_only_control_strength_and_all_prompts_fit_local_tokenizers(self):
        plan=self.plan();self.assertEqual(len(plan['jobs']),16)
        for left,right in zip(plan['jobs'][::2],plan['jobs'][1::2]):
            for key in ['seed','prompt','prompt_2','scene_name','layout_name','control_path','guidance_scale']:
                self.assertEqual(left[key],right[key])
            self.assertEqual(left['controlnet_conditioning_scale'],0)
            self.assertGreater(right['controlnet_conditioning_scale'],0)
        self.fb.validate_background_conditionings(self.completion.tokenizers_only(self.fb,self.base),plan['jobs'])

    def test_incomplete_reviews_or_failed_critical_scene_do_not_qualify_expansion(self):
        scenes=list(self.config['scenes']);pairs={str(i):dict(scene_name=s,uncontrolled='rejected',tabletop_canny='accepted') for i,s in enumerate(scenes)}
        self.assertTrue(self.m.review_gate(pairs,self.config['acceptance'])['qualified_for_larger_scene_specific_pilot'])
        pairs['0']['tabletop_canny']='pending'
        self.assertFalse(self.m.review_gate(pairs,self.config['acceptance'])['qualified_for_larger_scene_specific_pilot'])
        pairs['0']['tabletop_canny']='rejected'
        self.assertFalse(self.m.review_gate(pairs,self.config['acceptance'])['qualified_for_larger_scene_specific_pilot'])

    def test_generation_passes_control_to_runtime_and_resume_preserves_manual_decisions(self):
        plan=self.plan();plan['jobs']=plan['jobs'][:2];plan['protected_files']={};plan['output_size']=[32,32];plan['inference_steps']=1
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);guide=output/'guide.png';Image.new('RGB',(32,32)).save(guide)
            for i,j in enumerate(plan['jobs']):j.update(image_path=str(output/f'output{i}.png'),control_path=str(guide))
            calls=[]
            def pipe(**kwargs):
                calls.append(kwargs)
                return SimpleNamespace(images=[Image.new('RGB',(32,32),(len(calls)*60,30,90))])
            def screen(config,records,gpu):
                for r in records:r.update(auto_person_detected=False,auto_person_confidence=0.0)
            with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch.object(self.scoped,'generation_context'),patch.object(self.controlled,'load_control_pipeline',return_value=pipe),patch.object(self.fb,'release'),patch.object(self.fb,'validate_background_conditionings'),patch.object(self.fb,'apply_person_screen',side_effect=screen):
                self.m.generate(self.fb,self.completion,self.controlled,self.scoped,plan,output,self.base,0,2)
                rows=self.completion.read_rows(output/'review.csv');self.assertEqual(len(rows),2)
                self.assertEqual(rows[0]['scene_valid'],'')
                rows[0].update(review_status='rejected',review_reason='manual decision')
                context=SimpleNamespace(**vars(self.fb));context.REVIEW_FIELDS=self.fb.REVIEW_FIELDS+self.m.EXTRA_FIELDS
                self.completion.write_rows(context,output/'review.csv',rows)
                digest=self.fb.sha256(output/'output0.png')
                self.m.generate(self.fb,self.completion,self.controlled,self.scoped,plan,output,self.base,0,2)
                self.assertEqual(self.completion.read_rows(output/'review.csv'),rows)
                self.assertEqual(self.fb.sha256(output/'output0.png'),digest)
            self.assertEqual(len(calls),2)
            self.assertEqual([c['controlnet_conditioning_scale'] for c in calls],[0.0,0.65])
            self.assertEqual(calls[0]['generator'].initial_seed(),calls[1]['generator'].initial_seed())
            self.assertTrue(all('image' in c for c in calls))


if __name__=='__main__':unittest.main()
