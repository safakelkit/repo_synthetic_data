from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]


class SceneRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('scene_retry_test',ROOT/'src/generation/retry_fb2048_background_scenes.py')
        cls.mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.mod)
        cls.completion=cls.mod.load_completion();cls.fb=cls.completion.load_core()
        cls.path=cls.mod.DEFAULT_CONFIG;cls.config=cls.fb.load_yaml(cls.path);cls.base=cls.fb.load_yaml(ROOT/cls.config['base_config'])
        # Rejected source bytes may be pruned; retain historical schedule tests.
        frozen=ROOT/cls.config['output_root']/'plan.json'
        if not frozen.exists():
            raise unittest.SkipTest('Historical local scene-retry plan is not installed')
        cls.plan=json.loads(frozen.read_text())

    def test_previous_accepts_reduce_deficits_and_are_not_regenerated(self):
        self.assertEqual((self.plan['missing_slots'],self.plan['candidates']),(51,102))
        self.assertEqual(len(self.plan['previous_accepted_ids']),2)
        for pair in self.plan['pairs']:
            jobs=[j for j in self.plan['jobs'] if (j['class_id'],j['scene_name'])==(pair['class_id'],pair['scene_name'])]
            self.assertEqual(len(jobs),2*pair['missing'])
        self.assertEqual(len({j['candidate_id'] for j in self.plan['jobs']}),102)
        self.assertEqual(len({j['seed'] for j in self.plan['jobs']}),102)
        self.assertTrue(all(j['candidate_id'].startswith('bg_completion_v2_') for j in self.plan['jobs']))

    def test_first_eight_cover_all_scenes_and_scene_first_prompts_fit_both_encoders(self):
        self.assertEqual(len({j['scene_name'] for j in self.plan['jobs'][:8]}),8)
        for job in self.plan['jobs']:
            context=self.config['contexts'][job['scene_name']]
            self.assertLess(job['prompt'].index(context),job['prompt'].index('worktop'))
            self.assertLess(job['prompt_2'].index(context),job['prompt_2'].index('worktop'))
        self.fb.validate_background_conditionings(self.completion.tokenizers_only(self.fb,self.base),self.plan['jobs'])

    def test_unreviewed_previous_outputs_cannot_silently_enter_new_quotas(self):
        with patch.object(self.completion,'read_rows',return_value=[{'review_status':'pending'}]):
            with self.assertRaisesRegex(ValueError,'Finish previous diagnostic review'):
                self.mod.previous_sources(self.fb,self.completion,self.config,self.base)

    def test_previous_pool_cannot_be_the_new_output_directory(self):
        config=dict(self.config,output_root=self.config['previous_pool'])
        previous=self.fb.repo_path(self.config['previous_pool'])
        with patch.object(self.completion,'build_plan',return_value={}),patch.object(self.mod,'previous_sources',return_value=(previous,[])):
            with self.assertRaisesRegex(ValueError,'must not overwrite'):
                self.mod.build_plan(self.fb,self.completion,config,self.path,self.base)

    def test_concurrent_paper_edits_are_preserved_and_do_not_block_frozen_inputs(self):
        with patch.object(self.fb,'git_state',return_value={'dirty':True,'revision':'frozen'}),patch.object(self.mod.subprocess,'run',side_effect=[SimpleNamespace(stdout='docs/PAPER_OUTLINE.md\0'),SimpleNamespace(stdout='paper/draft.md\0')]):
            context=self.mod.generation_context(self.fb,{'protected_files':{'src/generation/input.py':'hash'}})
            self.assertFalse(context.git_state()['dirty'])
            self.assertEqual(context.git_state()['unrelated_dirty_paths'],['docs/PAPER_OUTLINE.md','paper/draft.md'])

    def test_dirty_generation_input_still_blocks_launch(self):
        with patch.object(self.fb,'git_state',return_value={'dirty':True}),patch.object(self.mod.subprocess,'run',side_effect=[SimpleNamespace(stdout='src/generation/input.py\0'),SimpleNamespace(stdout='')]):
            with self.assertRaisesRegex(RuntimeError,'Commit changed generation inputs'):
                self.mod.generation_context(self.fb,{'protected_files':{'src/generation/input.py':'hash'}})


if __name__=='__main__':
    unittest.main()
