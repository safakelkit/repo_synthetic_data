from __future__ import annotations
import csv
import importlib.util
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
import repair_fb2048_pilot as repair


class RepairTests(unittest.TestCase):
    def test_no_diffusion_repair_preserves_twelve_files_and_review_boundary(self):
        fb=repair.fb
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            parent=root/'parent';parent.mkdir()
            (root/'config.yaml').write_text('config')
            (root/'models.yaml').write_text('models')
            rows=[];reviews={};rendered={}
            for c in range(16):
                image=Image.fromarray(np.random.default_rng(c).integers(0,256,(100,100,3),dtype=np.uint8))
                mask=Image.new('L',(100,100),0);mask.paste(255,(10,10,30,40))
                paths={}
                for key,suffix,item in [('image_path','image.png',image),('mask_path','mask.png',mask),('control_path','control.png',mask)]:
                    path=parent/f'{c}_{suffix}';item.save(path);paths[key]=str(path.relative_to(root))
                label=parent/f'{c}.txt';label.write_text(f'{c} .2 .25 .2 .3\n');paths['label_path']=str(label.relative_to(root))
                record=dict(paths,candidate_id=f'final_{c:05d}',class_id=c,class_name=f'class{c}',scene_name='scene',bbox_xyxy=[10,10,30,40])
                for key,hkey in [('image_path','image_sha256'),('mask_path','mask_sha256'),('control_path','control_sha256'),('label_path','label_sha256')]:
                    record[hkey]=fb.sha256(root/record[key])
                rows.append(record)
                review={key:'' for key in fb.REVIEW_FIELDS};review.update(candidate_id=record['candidate_id'],review_status='accepted',review_reason='parent_visual_screen',identity_correct='yes',single_object='yes',no_human='yes',photorealistic='yes',placement_valid='yes',annotation_valid='yes')
                reviews[record['candidate_id']]=review
                if c in repair.REPAIR_CLASSES:
                    edited=image.copy();edited.paste((c*10,25,90),(10,10,30,40))
                    rendered[c]=(edited,mask,Image.new('RGBA',(20,30)),10,10,(0,0,100,100))
            config={'_placement_plan':{'output_name':'final_test','parent_manifest_sha256':'parent','parent_review_sha256':'review'},'_placement_plan_sha256':'plan','models_config':'models.yaml','harmonization':{'mask_padding_px':2},'quality_gates':{'perceptual_hash':{'final_max_hamming_distance':3}}}
            with patch.object(fb,'REPO_ROOT',root),patch.object(fb,'DEFAULT_CONFIG',root/'config.yaml'),patch.object(fb,'git_state',return_value={'dirty':False,'revision':'test'}),patch.object(repair,'prepare',return_value=(config,root,{'records':rows},reviews,rendered)):
                repair.repair(root/'plan.yaml')
                manifest=json.loads((root/'final_test/manifest.json').read_text())
                self.assertEqual(16,len(manifest['records']))
                self.assertTrue(manifest['training_use_forbidden'])
                with (root/'final_test/review.csv').open() as h: result=list(csv.DictReader(h))
                for old,new,review in zip(rows,manifest['records'],result):
                    if old['class_id'] in repair.REPAIR_CLASSES:
                        self.assertEqual('pending',review['review_status'])
                        self.assertEqual('deterministic_color_match_contact_shadow_no_diffusion',new['composition_method'])
                    else:
                        self.assertEqual('accepted',review['review_status'])
                        self.assertEqual('parent_visual_screen',review['review_reason'])
                        for key in ['image_path','mask_path','control_path','label_path']:
                            self.assertEqual((root/old[key]).read_bytes(),(root/new[key]).read_bytes())
                bad=dict(manifest['records'][0],bbox_xyxy=[0,0,30,40])
                with self.assertRaisesRegex(ValueError,'recorded box'):repair.validate_geometry(bad)

    def test_crop_preserves_aspect_and_readability_floor_fails_closed(self):
        fb=repair.fb
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bgpath=root/'bg.png';fgpath=root/'fg.png'
            Image.new('RGB',(200,200),'gray').save(bgpath)
            Image.new('RGBA',(100,50),'red').save(fgpath)
            bg={'candidate_id':'bg','image_path':str(bgpath),'sha256':fb.sha256(bgpath)}
            fg={'candidate_id':'fg','class_id':5,'rgba_path':str(fgpath),'rgba_sha256':fb.sha256(fgpath)}
            row={'class_id':5,'background_id':'bg','background_id_sha256':bg['sha256'],'foreground_id':'fg','foreground_id_sha256':fg['rgba_sha256'],'support_xyxy':[.2,.5,.8,.8],'mode':'flat','width_fraction':.8,'height_fraction':.1,'rotation':0,'projection':1,'background_crop_xyxy':[10,10,110,110],'minimum_bbox_px':[30,10]}
            config=fb.load_yaml(fb.DEFAULT_CONFIG);config.update(output_size=[200,200],_placement_plan={'placements':[row]})
            initial,mask,*_=fb.planned_composite(config,bg,fg)
            self.assertEqual((200,200),initial.size)
            self.assertIsNotNone(mask.getbbox())
            row['background_crop_xyxy']=[10,10,150,110]
            with self.assertRaisesRegex(ValueError,'aspect distortion'):fb.planned_composite(config,bg,fg)
            row['background_crop_xyxy']=[10,10,110,110];row['minimum_bbox_px']=[1000,1000]
            with self.assertRaisesRegex(ValueError,'readability floor'):fb.planned_composite(config,bg,fg)


if __name__=='__main__':unittest.main()
