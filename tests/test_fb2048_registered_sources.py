import importlib.util
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class RegisteredSourceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  spec=importlib.util.spec_from_file_location('registry_test',ROOT/'src/maintenance/audit_fb2048_sources.py');cls.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.m)
 def test_one_independent_source_per_pair_is_allowed(self):
  self.m.validate_lineage([{'candidate_id':'old'},{'candidate_id':'new','pair_id':'p','source_experiment_id':'trial'}])
 def test_correlated_members_cannot_both_enter_source_bank(self):
  with self.assertRaisesRegex(ValueError,'Both members'):
   self.m.validate_lineage([{'candidate_id':'a','pair_id':'p','source_experiment_id':'trial'},{'candidate_id':'b','pair_id':'p','source_experiment_id':'trial'}])
 def test_same_parent_crops_cannot_count_as_distinct_sources(self):
  with self.assertRaisesRegex(ValueError,'Same-parent'):
   self.m.validate_lineage([{'candidate_id':'crop1','source_parent_candidate_id':'parent'},{'candidate_id':'crop2','source_parent_candidate_id':'parent'}])

if __name__=='__main__':unittest.main()
