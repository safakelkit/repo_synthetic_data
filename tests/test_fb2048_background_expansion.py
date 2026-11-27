import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
import expand_fb2048_background_sources as expansion


class ExpansionTests(unittest.TestCase):
    def plan(self):
        return dict(jobs=[dict(candidate_id=f'{scene}_{n}',scene_name=scene,seed=1000+i*32+n,
                               phase='checkpoint' if n<8 else 'remainder')
                          for i,scene in enumerate(['desk','bed','common']) for n in range(32)])

    def test_first_stage_cannot_generate_remaining_seventy_two(self):
        p=self.plan();jobs=expansion.pending_jobs(p,[],'checkpoint',{'desk','bed','common'})
        self.assertEqual(len(jobs),24)
        self.assertEqual({s:sum(j['scene_name']==s for j in jobs) for s in ['desk','bed','common']},dict(desk=8,bed=8,common=8))
        self.assertEqual(len(expansion.pending_jobs(p,jobs,'checkpoint',set())),0)

    def test_continuation_uses_only_approved_scenes(self):
        p=self.plan()
        self.assertEqual(len(expansion.pending_jobs(p,[],'continue',{'desk'})),24)
        self.assertEqual(expansion.pending_jobs(p,[],'continue',set()),[])
        self.assertTrue(all(j['phase']=='remainder' for j in expansion.pending_jobs(p,[],'continue',{'bed'})))

    def test_missing_checkpoint_stops_before_gpu_loading(self):
        with tempfile.TemporaryDirectory() as d,patch.object(expansion.stable.prompt.scoped,'generation_context'),patch.object(expansion.fb,'load_base_pipeline') as loader:
            with self.assertRaisesRegex(ValueError,'review all 24'):
                expansion.generate(self.plan(),{},Path(d),0,'continue')
            loader.assert_not_called()

    def test_review_and_scene_approval_are_hash_bound(self):
        p=self.plan();records=[dict(j,sha256=f'hash_{j["candidate_id"]}',auto_person_detected=False) for j in p['jobs'] if j['phase']=='checkpoint']
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'manifest.json').write_text(json.dumps(dict(records=records)))
            expansion.checkpoint_sheet(out,[])  # Does not invent checkpoint records.
            fields=['candidate_id','scene_name','image_sha256','review_status','notes']
            rows=[dict(candidate_id=r['candidate_id'],scene_name=r['scene_name'],image_sha256=r['sha256'],review_status='accepted',notes='visual check') for r in records]
            def write_rows():
                with (out/'checkpoint_review.csv').open('w',newline='') as h:
                    w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
            write_rows()
            decision=dict(approved=True,approved_scenes=['desk'],plan_sha256=expansion.fb.generation_fingerprint(p),review_sha256=expansion.fb.sha256(out/'checkpoint_review.csv'),image_hashes={r['candidate_id']:r['sha256'] for r in records})
            (out/'checkpoint_decision.json').write_text(json.dumps(decision))
            self.assertEqual(expansion.require_checkpoint(p,out),{'desk'})
            rows[0]['notes']='edited';write_rows()
            with self.assertRaisesRegex(ValueError,'not bound'):expansion.require_checkpoint(p,out)
            decision['review_sha256']=expansion.fb.sha256(out/'checkpoint_review.csv');(out/'checkpoint_decision.json').write_text(json.dumps(decision))
            records[0]['auto_person_detected']=True;(out/'manifest.json').write_text(json.dumps(dict(records=records)))
            with self.assertRaisesRegex(ValueError,'person-screen'):expansion.require_checkpoint(p,out)

if __name__=='__main__':unittest.main()
