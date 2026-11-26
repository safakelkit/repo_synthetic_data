import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
import continue_fb2048_background_prompts as continuation


class ContinuationTests(unittest.TestCase):
    def runtime(self):
        return dict(gpu_name='GPU',scheduler_config={'beta_start':0.01,'_use_default_values':['a','b']})

    def test_metadata_order_is_normalized_without_mutating_input(self):
        frozen=self.runtime();current=self.runtime()
        current['scheduler_config']['_use_default_values']=['b','a']
        before=copy.deepcopy(current)
        self.assertEqual(continuation.normalize_default_metadata(current,frozen),frozen)
        self.assertEqual(current,before)

    def test_real_sampler_and_gpu_changes_still_fail_strict_guard(self):
        frozen=self.runtime()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);continuation.original.freeze_runtime(out,frozen)
            for changed in [dict(frozen,gpu_name='other'),dict(frozen,scheduler_config=dict(frozen['scheduler_config'],beta_start=0.02))]:
                with self.assertRaisesRegex(ValueError,'Runtime changed'):
                    continuation.original.freeze_runtime(out,continuation.normalize_default_metadata(changed,frozen))

    def test_changed_members_duplicates_and_bad_types_are_not_hidden(self):
        frozen=self.runtime()
        for values in [['a','c'],['a','b','b'],[1,'b']]:
            current=self.runtime();current['scheduler_config']['_use_default_values']=values
            self.assertEqual(continuation.normalize_default_metadata(current,frozen),current)
            self.assertNotEqual(current,frozen)


if __name__=='__main__':unittest.main()
