import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
import pilot_fb2048_relaxed_compositions as trial


class RelaxedCompositionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.background=self.root/'background.png'
        Image.new('RGB',(128,128),(110,120,130)).save(self.background)
        rgba=Image.new('RGBA',(32,64),(0,0,0,0));rgba.paste((170,30,30,255),(8,4,24,60))
        rgba.save(self.root/'rgba.png');rgba.getchannel('A').save(self.root/'mask.png')
        self.segment=dict(candidate_id='fg',class_id=0,rgba_path=str(self.root/'rgba.png'),mask_path=str(self.root/'mask.png'))
        for key in ['rgba','mask']:
            self.segment[key+'_sha256']=trial.fb.sha256(Path(self.segment[key+'_path']))
        self.config=trial.fb.load_yaml(trial.fb.DEFAULT_CONFIG)
        self.config['output_size']=[128,128]
        self.config_path=self.root/'config.yaml';self.config_path.write_text(yaml.safe_dump(self.config))
        self.plan=dict(policy_id='fb2048_review_policy_v2',training_use_forbidden=True,
                       output_root=str(self.root/'output'),guards={str(self.config_path):trial.fb.sha256(self.config_path)},
                       backgrounds=[dict(candidate_id='bg',image_path=str(self.background),sha256=trial.fb.sha256(self.background),extra_targets_status='uncertain')],
                       placements=[dict(pair_id='thin_counter',class_id=0,background_id='bg',foreground_id='fg',support_xyxy=[.6,.70,.8,.71],mode='upright',width_fraction=.5,height_fraction=.2,rotation=0,projection=1)])
        self.plan_path=self.root/'plan.yaml';self.save_plan()
        for target,value in [('DEFAULT_CONFIG',self.config_path)]:
            p=patch.object(trial.fb,target,value);p.start();self.addCleanup(p.stop)
        for target in ['require_segmented_source_alignment']:
            p=patch.object(trial.fb,target);p.start();self.addCleanup(p.stop)
        p=patch.object(trial.fb,'accepted_records',return_value=[self.segment]);p.start();self.addCleanup(p.stop)

    def save_plan(self):
        self.plan_path.write_text(yaml.safe_dump(self.plan))

    def test_thin_support_allows_upright_body_and_pairs_share_mask(self):
        _,rendered,_=trial.prepare(self.plan_path)
        self.assertEqual(rendered[0][3].tobytes(),rendered[1][3].tobytes())
        self.assertLess(rendered[0][4][1],round(.70*128))
        self.assertGreater(rendered[0][4][2]-rendered[0][4][0],0)

    def test_source_hash_change_stops_before_output(self):
        Image.new('RGB',(128,128),'white').save(self.background)
        with self.assertRaises(ValueError):trial.compose(self.plan_path)
        self.assertFalse((self.root/'output').exists())

    def test_object_class_cannot_be_inherited_from_background(self):
        self.plan['placements'][0]['class_id']=8;self.save_plan()
        with self.assertRaisesRegex(ValueError,'Object class'):trial.prepare(self.plan_path)

    def test_complete_run_resume_and_tamper_rejection(self):
        trial.compose(self.plan_path)
        output=self.root/'output';manifest=json.loads((output/'manifest.json').read_text())
        self.assertTrue(manifest['training_use_forbidden'])
        self.assertEqual(len(manifest['records']),2)
        self.assertTrue(all(r['extra_targets_status']=='uncertain' for r in manifest['records']))
        original={p.name:trial.fb.sha256(p) for p in (output/'images').iterdir()}
        trial.compose(self.plan_path)
        self.assertEqual(original,{p.name:trial.fb.sha256(p) for p in (output/'images').iterdir()})
        label=output/manifest['records'][0]['label'];label.write_text('0 0 0 0 0\n')
        with self.assertRaisesRegex(ValueError,'modified'):trial.compose(self.plan_path)

    def test_failed_write_does_not_publish_partial_run(self):
        with patch.object(trial.fb,'write_json',side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):trial.compose(self.plan_path)
        self.assertFalse((self.root/'output').exists())
        self.assertEqual(list(self.root.glob('.relaxed_composition_*')),[])

    def test_mask_label_uses_visible_pixels_and_empty_mask_fails(self):
        mask=Image.new('L',(100,80));mask.paste(255,(10,20,40,60))
        box,label=trial.label_from_mask(mask,14)
        self.assertEqual(box,(10,20,40,60))
        self.assertEqual(label,'14 0.25000000 0.50000000 0.30000000 0.50000000\n')
        with self.assertRaises(ValueError):trial.label_from_mask(Image.new('L',(10,10)),0)


if __name__=='__main__':unittest.main()
