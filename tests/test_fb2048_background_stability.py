import copy
import importlib.metadata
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
import pilot_fb2048_background_stability as stability


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'tests');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.config=stability.fb.load_yaml(stability.DEFAULT_CONFIG)
        self.base=stability.fb.load_yaml(stability.fb.DEFAULT_CONFIG)
        self.report=json.loads((ROOT/self.config['selection_evidence']).read_text())
        parent=self.root/'parent';parent.mkdir();self.config['parent_output']=str(parent)
        (parent/'manifest.json').write_text('{}')
        self.report['manifest_sha256']=stability.fb.sha256(parent/'manifest.json')
        report=self.root/'report.json';report.write_text(json.dumps(self.report));self.config['selection_evidence']=str(report)
        jobs=[]
        for i,r in enumerate(self.report['new_seed_recipe_candidates']):
            jobs.append(dict(candidate_id=r['selected_candidate_id'],class_id=i,class_name=str(i),scene_name=r['scene_name'],
                             arm=r['selected_arm'],**{k:r[k] for k in stability.prompt.CONDITIONING}))
        self.parent_plan=dict(protected_files={},jobs=jobs,output_size=self.base['output_size'],inference_steps=self.base['inference_steps'])
        (parent/'plan.json').write_text(json.dumps(self.parent_plan))
        versions={n:importlib.metadata.version(n) for n in ['diffusers','transformers','torch','Pillow']}
        (parent/'runtime.json').write_text(json.dumps(dict(software_versions=versions)))
        for obj,name,return_value in [(stability.prompt,'audit',{}),(stability.prompt,'require_replay_review',None),
                                      (stability.prompt.layout,'source_state',({'backgrounds':94,'foregrounds':75},{})),
                                      (stability,'reserved_seeds',set())]:
            p=patch.object(obj,name,return_value=return_value);p.start();self.addCleanup(p.stop)

    def plan(self):
        return stability.build_plan(self.config,stability.DEFAULT_CONFIG,self.base)

    def test_twelve_unused_seed_jobs_preserve_all_reviewed_text_and_guidance(self):
        plan=self.plan();self.assertEqual(len(plan['jobs']),12)
        self.assertEqual(len({r['seed'] for r in plan['jobs']}),12)
        for r in self.report['new_seed_recipe_candidates']:
            jobs=[j for j in plan['jobs'] if j['scene_name']==r['scene_name']]
            self.assertEqual(len(jobs),2)
            for j in jobs:
                self.assertTrue(all(j[k]==r[k] for k in stability.prompt.CONDITIONING))
        self.assertEqual(sum(j['recipe_arm']=='replay' for j in plan['jobs']),4)
        self.assertTrue(plan['training_use_forbidden'])

    def test_used_seed_and_text_edit_are_rejected(self):
        with patch.object(stability,'reserved_seeds',return_value={self.config['seed']}):
            with self.assertRaisesRegex(ValueError,'collides'):self.plan()
        self.report['new_seed_recipe_candidates'][0]['prompt']='unreviewed replacement'
        Path(self.config['selection_evidence']).write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError,'text or guidance'):self.plan()

    def test_steps_cannot_change_with_seed_trial(self):
        self.base['inference_steps']+=1
        with self.assertRaisesRegex(ValueError,'Size and steps'):self.plan()

    def test_reserved_seeds_include_pruned_records_but_not_this_output(self):
        root=self.root/'sources';root.mkdir();output=root/'own';output.mkdir()
        (root/'manifest.json').write_text(json.dumps(dict(records=[{'seed':1}],pruned_records=[{'seed':2},{'seed':None}])))
        (output/'manifest.json').write_text(json.dumps(dict(records=[{'seed':3}])))
        # Call the original function rather than the setup mock.
        with patch.object(stability,'reserved_seeds',self._real_reserved):
            self.assertEqual(stability.reserved_seeds(root,output),{1,2})

    def test_generation_resume_and_real_runtime_drift(self):
        output=self.root/'output';output.mkdir()
        job=dict(candidate_id='new',class_id=0,class_name='Lighter',scene_name='scene',seed=123,
                 prompt='fixed',prompt_2='fixed2',negative_prompt='',negative_prompt_2='',guidance_scale=4.6,
                 image_path=str(output/'images'/'new.png'))
        class Pipe:
            scheduler=SimpleNamespace(config={'fixed':True})
            unet=SimpleNamespace(dtype='float16')
            def __init__(self):self.calls=0
            def __call__(self,**kwargs):
                self.calls+=1;return SimpleNamespace(images=[Image.new('RGB',(32,32),'gray')])
        pipe=Pipe()
        runtime=dict(gpu_name='GPU',logical_gpu=0,cuda=stability.torch.version.cuda,gpu_capability=[8,6],
                     pipeline_class='Pipe',scheduler_class='SimpleNamespace',scheduler_config={'fixed':True},
                     torch_dtype='float16',cuda_visible_devices=stability.prompt.os.environ.get('CUDA_VISIBLE_DEVICES'),driver_versions=['driver'])
        plan=dict(jobs=[job],protected_files={},output_size=[32,32],inference_steps=30,frozen_runtime=runtime,source_state={})
        def screen(base,rows,gpu):
            for r in rows:r.update(auto_person_detected=False,auto_person_confidence=0.0)
        with patch.object(stability.prompt.scoped,'generation_context'), \
             patch.object(stability.torch.cuda,'is_available',return_value=True), \
             patch.object(stability.torch.cuda,'device_count',return_value=1), \
             patch.object(stability.torch.cuda,'get_device_name',return_value='GPU'), \
             patch.object(stability.torch.cuda,'get_device_capability',return_value=(8,6)), \
             patch.object(stability.fb,'load_base_pipeline',return_value=pipe), \
             patch.object(stability.fb,'validate_background_conditionings'), \
             patch.object(stability.fb,'apply_person_screen',side_effect=screen), \
             patch.object(stability.fb,'release'), \
             patch.object(stability.fb,'git_state',return_value={'revision':'test','dirty':False}), \
             patch.object(stability.subprocess,'run',return_value=SimpleNamespace(stdout='driver\n')):
            wrong=copy.deepcopy(plan);wrong['frozen_runtime']['scheduler_config']['fixed']=False
            with self.assertRaisesRegex(ValueError,'differs'):stability.generate(wrong,self.base,output,0)
            self.assertEqual(pipe.calls,0)
            stability.generate(plan,self.base,output,0)
            self.assertEqual(stability.audit(plan,output)['generated'],1)
            before=(output/'images'/'new.png').read_bytes()
            stability.generate(plan,self.base,output,0)
            self.assertEqual(pipe.calls,1)
            self.assertEqual(before,(output/'images'/'new.png').read_bytes())
            Image.new('RGB',(32,32),'white').save(output/'images'/'new.png')
            with self.assertRaisesRegex(ValueError,'Image or person'):stability.audit(plan,output)

    _real_reserved=staticmethod(stability.reserved_seeds)


if __name__=='__main__':unittest.main()
