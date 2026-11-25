import importlib.util
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class ReviewPolicyTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  spec=importlib.util.spec_from_file_location('review_policy_test',ROOT/'src/generation/fb2048_review_policy.py');cls.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.m)
 def test_minor_imperfections_do_not_reject_an_usable_source(self):
  r=self.m.review_source(dict(human_present=False,scene_compatible=True,extra_targets_status='none',object_specific_support_verified=True,minor_imperfections=['weak contact shadow','small tabletop']))
  self.assertEqual(r['status'],'source_eligible')
 def test_small_support_defers_to_pairing_instead_of_rejecting_source(self):
  r=self.m.review_source(dict(human_present=False,scene_compatible=True,extra_targets_status='none',object_specific_support_verified=False))
  self.assertEqual(r['status'],'conditional')
 def test_uncertain_bottles_are_neither_confirmed_targets_nor_automatically_target_free(self):
  r=self.m.review_source(dict(human_present=False,scene_compatible=True,extra_targets_status='uncertain',object_specific_support_verified=True))
  self.assertEqual(r['status'],'conditional');self.assertIn('inspect_or_annotate_extra_targets',r['reasons'])
 def test_confirmed_human_remains_a_hard_failure(self):
  self.assertEqual(self.m.review_source({'human_present':True})['status'],'rejected')
 def test_final_composite_can_have_minor_perspective_and_shadow_artifacts(self):
  a=dict(target_recognizable=True,all_project_targets_annotated=True,visible_object_labels_valid=True,no_humans=True,no_severe_geometry_failure=True,minor_imperfections=['approximate perspective','missing subtle shadow'])
  self.assertEqual(self.m.review_composite(a)['status'],'accepted')
 def test_unannotated_extra_target_still_rejects_final_composite(self):
  a=dict(target_recognizable=True,all_project_targets_annotated=False,visible_object_labels_valid=True,no_humans=True,no_severe_geometry_failure=True)
  self.assertEqual(self.m.review_composite(a)['status'],'rejected')

if __name__=='__main__':unittest.main()
