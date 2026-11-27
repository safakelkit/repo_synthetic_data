import importlib.util
import json
import hashlib
import tempfile
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('closed_audit',Path(__file__).resolve().parents[1]/'src/maintenance/audit_closed_fb2048_trial.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ClosedTrialTests(unittest.TestCase):
    def test_archived_registry_allows_live_growth_but_evidence_tamper_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);trial=root/'trial';trial.mkdir()
            (root/'live.json').write_text('new bank')
            archived=trial/'launch.json';archived.write_text('old bank')
            digest=hashlib.sha256(archived.read_bytes()).hexdigest()
            receipt=dict(artifact_hashes={'trial/launch.json':digest},mutable_input_snapshots={'live.json':'trial/launch.json'},original_mutable_input_hashes={'live.json':digest},summary={'accepted':9})
            (trial/'experiment_closed.json').write_text(json.dumps(receipt))
            self.assertEqual(m.verify_closed(trial,root)['accepted'],9)
            archived.write_text('changed')
            with self.assertRaisesRegex(ValueError,'evidence changed'):m.verify_closed(trial,root)

    def test_unverified_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'experiment_closed.json').write_text(json.dumps(dict(artifact_hashes={},mutable_input_snapshots={'live':'missing'},summary={})))
            with self.assertRaisesRegex(ValueError,'Unverified archived'):m.verify_closed(root,root)

if __name__=='__main__':unittest.main()
