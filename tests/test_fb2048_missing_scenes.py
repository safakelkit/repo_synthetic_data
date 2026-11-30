import copy
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
import pilot_fb2048_missing_scenes as scene


class MissingSceneTests(unittest.TestCase):
    def setUp(self):
        self.config=scene.fb.load_yaml(scene.DEFAULT_CONFIG)
        self.refs={r['scene_name']:r for r in json.loads((ROOT/self.config['reference_recipes']).read_text())['records']}

    def test_two_scenes_two_matched_seeds_and_only_positive_bundle_changes(self):
        scene.validate_schedule(self.config['jobs'],self.refs)
        self.assertEqual(len(self.config['jobs']),8)
        self.assertEqual(len({j['seed'] for j in self.config['jobs']}),4)

    def test_negative_guidance_and_missing_arm_changes_are_rejected(self):
        jobs=copy.deepcopy(self.config['jobs']);jobs[1]['negative_prompt']='other'
        with self.assertRaisesRegex(ValueError,'Negative'):scene.validate_schedule(jobs,self.refs)
        jobs=copy.deepcopy(self.config['jobs']);jobs[1]['guidance_scale']=99
        with self.assertRaisesRegex(ValueError,'Negative'):scene.validate_schedule(jobs,self.refs)
        with self.assertRaises(ValueError):scene.validate_schedule(self.config['jobs'][:-1],self.refs)


if __name__=='__main__':unittest.main()
