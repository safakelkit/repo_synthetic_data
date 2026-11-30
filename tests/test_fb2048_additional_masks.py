import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
import segment_fb2048_additional_foregrounds as masks


class AdditionalMaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'tests');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.out=self.root/'output';self.out.mkdir()
        self.rgb=Image.new('RGB',(64,64),(100,120,150));source=self.root/'source.png';self.rgb.save(source)
        self.job=dict(candidate_id='fg_test',class_id=0,class_name='Lighter',image_path=str(source),sha256=masks.fb.sha256(source))
        self.settings=dict(min_mask_area_ratio=.01,max_mask_area_ratio=.8,border_clearance_px=2,class_text_prompts={'0':'lighter'})
        self.plan=dict(jobs=[self.job],settings=self.settings,model_revision='pinned',protected_files={})
        self.mask=np.zeros((64,64),np.uint8);self.mask[10:40,20:40]=1

    def test_largest_component_and_border_checks(self):
        source=self.mask.copy();source[50:52,50:52]=1
        binary,meta=masks.mask_geometry(source,self.settings)
        self.assertEqual(int(binary.sum()),600)
        self.assertGreater(meta['discarded_component_fraction'],0)
        self.assertTrue(meta['automatic_geometry_valid'])
        edge=np.zeros((64,64),np.uint8);edge[:20,:20]=1
        self.assertFalse(masks.mask_geometry(edge,self.settings)[1]['automatic_geometry_valid'])

    def test_empty_mask_is_recorded_as_warning_not_accepted(self):
        r=masks.publish_item(self.out,self.plan,self.job,self.rgb,np.zeros((64,64),np.uint8),0)
        self.assertTrue(r['empty_mask']);self.assertFalse(r['automatic_geometry_valid'])
        self.assertEqual(r['review_status'],'pending')
        self.assertEqual(len(masks.read_items(self.plan,self.out)),1)

    def test_atomic_item_recovers_publication_and_preserves_manual_review(self):
        masks.publish_item(self.out,self.plan,self.job,self.rgb,self.mask,.9)
        self.assertFalse((self.out/'manifest.json').exists())
        with patch.object(masks.fb,'git_state',return_value={'revision':'test','dirty':False}):
            masks.sync_manifest(self.plan,self.out)
        rows=masks.prompt.completion.read_rows(self.out/'review.csv')
        self.assertEqual(rows[0]['review_status'],'pending')
        rows[0].update(review_status='accepted',review_reason='manual review')
        masks.prompt.completion.write_rows(masks.fb,self.out/'review.csv',rows)
        before=(self.out/'review.csv').read_bytes()
        masks.sync_manifest(self.plan,self.out)
        self.assertEqual(before,(self.out/'review.csv').read_bytes())
        with self.assertRaises(FileExistsError):masks.publish_item(self.out,self.plan,self.job,self.rgb,self.mask,.9)

    def test_partial_write_does_not_publish_item(self):
        with patch.object(masks.fb,'save_mask_review_preview',side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):masks.publish_item(self.out,self.plan,self.job,self.rgb,self.mask,.9)
        self.assertFalse((self.out/'items'/'fg_test').exists())
        self.assertEqual(list(self.out.glob('.mask_item_*')),[])
        self.assertTrue(Path(self.job['image_path']).is_file())

    def test_rgba_alpha_and_mask_must_match_even_if_hash_is_updated(self):
        r=masks.publish_item(self.out,self.plan,self.job,self.rgb,self.mask,.9)
        path=masks.fb.repo_path(r['rgba_path']);im=Image.open(path).copy();im.putalpha(0);im.save(path)
        item=self.out/'items'/'fg_test'/'record.json';record=json.loads(item.read_text())
        record['rgba_sha256']=masks.fb.sha256(path);item.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'alpha differs'):masks.read_items(self.plan,self.out)

    def test_unknown_item_and_missing_review_are_not_silently_replaced(self):
        (self.out/'items'/'unknown').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'Unexpected'):masks.read_items(self.plan,self.out)
        (self.out/'items'/'unknown').rmdir()
        (self.out/'manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Incomplete'):masks.sync_manifest(self.plan,self.out)


if __name__=='__main__':unittest.main()
