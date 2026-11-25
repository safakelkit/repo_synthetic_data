import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class CleanupTests(unittest.TestCase):
 def setUp(self):self.m=load('review_cleanup_test','src/maintenance/prune_reviewed_artifacts.py')
 def test_only_reviewed_genai_and_periodic_checkpoints_can_be_deleted(self):
  for p in ['data/raw/train.jpg','data/synthetic/cp_v1_seed42/images/one.jpg','runs/train/run/weights/best.pt','runs/train/run/weights/last.pt','runs/evaluation/metrics.json']:
   self.assertFalse(self.m.allowed_deletion(p),p)
  self.assertTrue(self.m.allowed_deletion('runs/train/completed/weights/epoch55.pt'))
  self.assertTrue(self.m.allowed_deletion('data/synthetic/sdxl_fb2048_v2/pilot/foregrounds/images/rejected.png'))
 def test_changed_protected_file_blocks_cleanup_before_any_deletion(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);p=root/'protected';p.write_text('original');digest=self.m.sha256(p);p.write_text('changed')
   with self.assertRaisesRegex(ValueError,'Protected file changed'):
    self.m.verify_plan(root,{'items':[],'protected_files':{'protected':digest}})
   self.assertTrue(p.exists())
 def test_traversal_and_symlinks_are_rejected(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory)
   with self.assertRaises(ValueError):self.m.safe_path(root,'../outside')
   p=root/'real';p.write_text('keep');(root/'link').symlink_to(p)
   with self.assertRaises(ValueError):self.m.safe_path(root,'link')
 def test_pruned_ids_cannot_be_reused_by_candidate_extension(self):
  ext=load('review_cleanup_extension_test','src/generation/extend_sdxl_fb2048_candidates.py')
  manifest={'records':[{'candidate_id':'fg_c00_0000','class_id':0}], 'pruned_records':[{'candidate_id':'fg_c00_retry_0001','class_id':0}]}
  self.assertEqual(ext.next_manifest_attempts(manifest,0,2),[2,3])

if __name__=='__main__':unittest.main()
