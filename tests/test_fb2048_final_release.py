"""CPU-only checks of the release boundaries, allocation and artifact integrity."""
import copy
import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/generation'))
from fb2048_release import sources,compose,degradation


class FinalReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'tests');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.path,self.config,self.base,_=sources.load(sources.DEFAULT_CONFIG)
        self.scenes=sources.fb.load_yaml(sources.fb.repo_path(self.base['scene_policy']))
        self.catalog=json.loads(sources.fb.repo_path(self.config['source_catalog']).read_text())

    def write_reviews(self,rows):
        with (self.root/'source_review.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=sources.FIELDS);w.writeheader();w.writerows(rows)

    def fixture(self):
        catalog=dict(backgrounds=[],foregrounds=[]);rows=[]
        for i,scene in enumerate(self.scenes['scene_families']):
            p=self.root/f'bg{i}.png';Image.new('RGB',(1024,1024),(i*25,100,150)).save(p)
            r=dict(candidate_id=f'bg{i}',scene_name=scene,image_path=str(p),sha256=sources.fb.sha256(p))
            catalog['backgrounds'].append(r)
            rows.append(dict(r,kind='background',review_status='accepted',no_human='yes',photorealistic='yes',target_free='yes',support_x1=.1,support_y1=.5,support_x2=.9,support_y2=.85,support_type='tabletop',support_width_m=.5))
        for cid in range(16):
            rgba=Image.new('RGBA',(100,120),(cid*10,50,100,0));alpha=Image.new('L',rgba.size);alpha.paste(255,(25,20,75,100));rgba.putalpha(alpha)
            rp=self.root/f'fg{cid}.png';mp=self.root/f'm{cid}.png';rgba.save(rp);alpha.save(mp)
            r=dict(candidate_id=f'fg{cid}',class_id=cid,class_name=f'Class {cid}',image_path=str(rp),sha256=sources.fb.sha256(rp),rgba_path=str(rp),rgba_sha256=sources.fb.sha256(rp),mask_path=str(mp),mask_sha256=sources.fb.sha256(mp))
            catalog['foregrounds'].append(r);rows.append(dict(r,kind='foreground',review_status='accepted',no_human='yes',photorealistic='yes',identity_correct='yes',mask_correct='yes'))
        self.write_reviews(rows)
        config=dict(self.config,minimum_backgrounds=8,minimum_backgrounds_per_scene=1,minimum_foregrounds_per_class=1,minimum_sleep_tabletop_backgrounds=1)
        return dict(catalog=catalog,jobs=[]),config,rows

    def test_batch_is_deterministic_and_preserves_successful_recipes(self):
        jobs,summary=sources.schedule(self.config,self.catalog,self.scenes)
        self.assertEqual(Counter(j['kind'] for j in jobs),Counter(background=32,foreground=118))
        self.assertEqual(len({j['seed'] for j in jobs}),150)
        self.assertEqual((jobs,summary),sources.schedule(self.config,self.catalog,self.scenes))
        for j in jobs:
            if j['kind']=='foreground':
                parent=next(r for r in self.catalog['foregrounds'] if r['candidate_id']==j['recipe_parent_id'])
                self.assertEqual(j['prompt'],parent['recipe']['prompt'])
                if j['class_id'] in [2,3,8,12]:self.assertEqual(j['engine'],'control')
        self.assertTrue(all(j['requested_support_type']=='tabletop' for j in jobs if j['kind']=='background'))

    def test_v3_explicit_32_backgrounds_preserve_recipe_and_foreground_counts(self):
        _,c,base,_=sources.load('configs/generation/fb2048_final_reuse_v3.yaml')
        catalog=json.loads(sources.fb.repo_path(c['source_catalog']).read_text())
        jobs,summary=sources.schedule(c,catalog,self.scenes)
        backgrounds=[j for j in jobs if j['kind']=='background']
        self.assertEqual(Counter(j['scene_name'] for j in backgrounds),Counter(c['background_candidate_counts']))
        self.assertEqual(Counter(j['kind'] for j in jobs),Counter(background=32,foreground=118))
        self.assertEqual(len({j['seed'] for j in jobs}),150)
        self.assertEqual(summary,json.loads(json.dumps(summary)))
        self.assertEqual(jobs,sources.schedule(c,catalog,self.scenes)[0])
        for j in backgrounds:
            profile=catalog['background_profiles'][j['scene_name']]
            for k in sources.prompt.CONDITIONING:self.assertEqual(j[k],profile[k])
        for invalid in [{'unknown_scene':32},{'cell_wash_area':-1},{'cell_wash_area':1},{'cell_wash_area':2.5}]:
            with self.assertRaises(ValueError):sources.schedule(dict(c,background_candidate_counts=invalid),catalog,self.scenes)

    def test_training_policy_cannot_be_enabled_by_config(self):
        c=copy.deepcopy(self.config);c['release']['automatic_training']=True
        with patch.object(sources.fb,'load_yaml',side_effect=[c,self.base]):
            with self.assertRaisesRegex(ValueError,'protocol'):sources.load(self.path)

    def test_source_geometry_and_quotas_are_real_gates(self):
        plan,c,rows=self.fixture();b,f=compose.validate_sources(plan,self.root,c,self.scenes)
        self.assertEqual((len(b),len(f)),(8,16))
        rows[0]['support_x1']='nan';self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'finite'):compose.validate_sources(plan,self.root,c,self.scenes)
        rows[0]['support_x1']=.1;rows[-1]['review_status']='pending';self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'quota incomplete'):compose.validate_sources(plan,self.root,c,self.scenes)

    def test_review_cannot_substitute_label_or_mask(self):
        plan,c,rows=self.fixture();rows[-1]['class_id']=0;self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'class/mask'):compose.validate_sources(plan,self.root,c,self.scenes)
        rows[-1]['class_id']=15;rows[-1]['mask_path']=rows[-2]['mask_path'];self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'substitution'):compose.validate_sources(plan,self.root,c,self.scenes)

    def test_person_flag_cannot_be_manually_overridden(self):
        plan,c,rows=self.fixture();plan['catalog']['backgrounds'][0]['auto_person_detected']=True
        with self.assertRaisesRegex(ValueError,'human/style'):compose.validate_sources(plan,self.root,c,self.scenes)

    def test_duplicate_pixels_cannot_inflate_background_count(self):
        plan,c,rows=self.fixture()
        p=Path(rows[1]['image_path']);Image.open(rows[0]['image_path']).save(p)
        rows[1]['sha256']=sources.fb.sha256(p);plan['catalog']['backgrounds'][1]['sha256']=rows[1]['sha256'];self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'Pixel-identical'):compose.validate_sources(plan,self.root,c,self.scenes)

    def test_mask_alpha_mismatch_is_rejected(self):
        plan,c,rows=self.fixture();p=Path(rows[-1]['mask_path']);Image.new('L',(100,120)).save(p)
        rows[-1]['mask_sha256']=sources.fb.sha256(p);plan['catalog']['foregrounds'][-1]['mask_sha256']=rows[-1]['mask_sha256'];self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'RGBA/mask'):compose.validate_sources(plan,self.root,c,self.scenes)

    def test_rendered_box_follows_transformed_alpha_and_stays_on_support(self):
        plan,c,_=self.fixture();b,f=compose.validate_sources(plan,self.root,c,self.scenes)
        image,mask,label,g=compose.render(b[0],f[8],c,self.base,42)
        self.assertEqual(image.size,(1024,1024));self.assertEqual(mask.size,image.size)
        box=mask.getbbox();self.assertIsNotNone(box)
        x1,y1,x2,y2=box;values=list(map(float,label.split()))
        self.assertTrue(np.allclose(values,[8,(x1+x2)/2048,(y1+y2)/2048,(x2-x1)/1024,(y2-y1)/1024]))
        sx1,sy1,sx2,sy2=g['support'];self.assertTrue(sx1<=x1<x2<=sx2 and sy1<=y1<y2<=sy2)
        with self.assertRaisesRegex(ValueError,'soft bedding'):compose.geometry(dict(b[0],support_type='bed_top'),f[13],c,42)

    def test_all_prefixes_class_scene_balance_and_pair_reuse_bound(self):
        bg=[dict(candidate_id=f'{s}_{i}',scene_name=s) for s in self.scenes['scene_families'] for i in range(8)]
        fg=[dict(candidate_id=f'fg_{c}_{i}',class_id=c) for c in range(16) for i in range(8)]
        with patch.object(compose,'geometry',return_value={'checked':True}):
            ledger=compose.schedule(bg,fg,self.config,self.scenes)
            self.assertEqual(ledger,compose.schedule(bg,fg,self.config,self.scenes))
        for n in [128,512,1024,1536,2048]:
            self.assertEqual(Counter(r['class_id'] for r in ledger[:n]),Counter({c:n//16 for c in range(16)}))
            self.assertEqual(set(Counter((r['class_id'],r['scene_name']) for r in ledger[:n]).values()),{n//64})
        self.assertLessEqual(max(Counter((r['background_id'],r['foreground_id']) for r in ledger).values()),2)
        self.assertEqual(len({r['seed'] for r in ledger}),2048)

    def test_review_sync_preserves_decisions_and_rejects_provenance_edits(self):
        plan,c,rows=self.fixture();catalog=plan['catalog']
        for r in catalog['backgrounds']:r.update(review_status='accepted',support_type='tabletop',support_xyxy=[.1,.5,.9,.85],notes='fixture')
        for r in catalog['foregrounds']:r['notes']='fixture'
        rows[0]['notes']='researcher note';self.write_reviews(rows)
        sources.write_reviews(plan,self.root)
        self.assertEqual(sources.prompt.completion.read_rows(self.root/'source_review.csv')[0]['notes'],'researcher note')
        rows[-1]['class_id']=2;self.write_reviews(rows)
        with self.assertRaisesRegex(ValueError,'provenance'):sources.write_reviews(plan,self.root)

    def test_raw_receipt_requires_person_screen_result(self):
        j=dict(candidate_id='x');plan=dict(jobs=[j])
        sources.fb.write_json(self.root/'raw_manifest.json',dict(plan_sha256=sources.fb.generation_fingerprint(plan),records=[dict(j)]))
        with self.assertRaisesRegex(ValueError,'person-screen'):sources.raw_records(plan,self.root)

    def test_light_allocation_preserves_per_class_and_prefix_balance(self):
        rows=[]
        for i in range(128):
            for cid in range(16):rows.append(dict(candidate_id=f'{cid}_{i}',class_id=cid,image_path='x',image_sha256='h',label_path='y',label_sha256='l'))
        jobs=degradation.allocation(rows,{'seed':1})
        for n in [128,512,1024,1536,2048]:
            self.assertEqual(Counter(j['severity'] for j in jobs[:n]),Counter(clean=n*3//4,light=n//4))
            for cid in range(16):self.assertEqual(Counter(j['severity'] for j in jobs[:n] if j['class_id']==cid),Counter(clean=n//16*3//4,light=n//16//4))

    def test_derivative_items_preserve_labels_and_detect_corruption(self):
        p=self.root/'source.png';rng=np.random.default_rng(42);Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8)).save(p)
        label=self.root/'source.txt';label.write_text('0 0.5 0.5 0.4 0.5\n')
        sources.fb.write_json(self.root/'plan.json',{'test':True})
        policy=sources.fb.load_yaml(sources.fb.repo_path(self.config['light_degradation_policy']))
        jobs=[dict(candidate_id=s,class_id=0,severity=s,seed=10,clean_source_path=str(p),clean_source_sha256=sources.fb.sha256(p),clean_label_path=str(label),clean_label_sha256=sources.fb.sha256(label)) for s in ['clean','light']]
        for job in jobs:degradation.publish_item(self.root,job,policy)
        self.assertEqual(len(degradation.audit(self.root,jobs)),2)
        self.assertEqual(sources.fb.sha256(self.root/'items/clean/image.png'),sources.fb.sha256(p))
        (self.root/'items/light/label.txt').write_text('wrong')
        with self.assertRaisesRegex(ValueError,'bytes changed'):degradation.audit(self.root,jobs)

    def test_atomic_derivative_failure_is_resumable(self):
        p=self.root/'s.png';Image.new('RGB',(10,10)).save(p);label=self.root/'s.txt';label.write_text('a')
        job=dict(candidate_id='x',severity='clean',clean_source_path=str(p),clean_label_path=str(label))
        sources.fb.write_json(self.root/'plan.json',{})
        with patch.object(degradation.shutil,'copy2',side_effect=OSError('disk full')):
            with self.assertRaises(OSError):degradation.publish_item(self.root,job,{})
        self.assertFalse((self.root/'items/x').exists());self.assertEqual(list(self.root.glob('.light_*')),[])

    def test_yolo_export_uses_matching_unique_image_and_label_names(self):
        image=self.root/'source.png';Image.new('RGB',(16,16)).save(image)
        label=self.root/'source.txt';label.write_text('0 0.5 0.5 0.5 0.5')
        rows=[dict(candidate_id='fb_00000',image_path=str(image),image_sha256=sources.fb.sha256(image),label_path=str(label),label_sha256=sources.fb.sha256(label))]
        exported=compose.export_yolo(self.root,rows)
        self.assertEqual(exported['fb_00000'],str(self.root/'images/fb_00000.png'))
        self.assertEqual((self.root/'labels/fb_00000.txt').read_bytes(),label.read_bytes())
        self.assertEqual(exported,compose.export_yolo(self.root,rows))
        (self.root/'labels/fb_00000.txt').unlink();(self.root/'labels/fb_00000.txt').write_text('wrong')
        with self.assertRaisesRegex(ValueError,'export changed'):compose.export_yolo(self.root,rows)

    def test_unknown_composition_item_is_not_ignored(self):
        (self.root/'items/unknown').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'Unexpected'):compose.audit_clean(self.root,[])

    def test_finalize_requires_review_and_keeps_training_locked_after_acceptance(self):
        plan={'config':self.config};out=self.root/'clean';out.mkdir()
        (self.root/'source_review.csv').write_text('review')
        frozen=dict(source_plan_sha256=sources.fb.generation_fingerprint(plan),source_review_sha256=sources.fb.sha256(self.root/'source_review.csv'),composer_sha256=sources.fb.sha256(Path(compose.__file__)),config=self.config,ledger=[])
        sources.fb.write_json(out/'plan.json',frozen)
        rows=[dict(candidate_id=f'x{i}',class_id=i%16,auto_flags=[],foreground_id=f'fg{i%128}',background_id=f'bg{i%128}') for i in range(2048)]
        review=dict(approved=False,reviewer='tester',composition_plan_sha256=sources.fb.sha256(out/'plan.json'),reviewed_candidate_ids=[r['candidate_id'] for r in rows[:128]],all_auto_flags_resolved=True)
        sources.fb.write_json(out/'final_review.json',review)
        with patch.object(compose,'validate_sources',return_value=([],[])),patch.object(compose,'audit_clean',return_value=rows),patch.object(compose,'export_yolo',return_value={}):
            with self.assertRaisesRegex(ValueError,'Final visual review'):compose.finalize(self.root,plan)
            review['approved']=True;sources.fb.write_json(out/'final_review.json',review)
            release=compose.finalize(self.root,plan)
            self.assertTrue(release['training_use_forbidden'])
            self.assertTrue(release['training_requires_explicit_user_approval'])
            self.assertFalse(release['automatic_training'])
            self.assertEqual(release['status'],'production_accepted')
            rows[-1]['auto_flags']=['reused_pair']
            with self.assertRaisesRegex(ValueError,'Final visual review'):compose.finalize(self.root,plan)

    def test_clean_audit_detects_changed_labels_and_wrong_plan_receipts(self):
        out=self.root/'clean';out.mkdir();sources.fb.write_json(out/'plan.json',{'frozen':True})
        j=dict(candidate_id='x',class_id=0);directory=out/'items/x';directory.mkdir(parents=True)
        image=Image.new('RGB',(1024,1024),(80,90,100));mask=Image.new('L',image.size);mask.paste(255,(100,200,300,400))
        image.save(directory/'image.png');mask.save(directory/'mask.png')
        (directory/'label.txt').write_text('0 0.19531250 0.29296875 0.19531250 0.19531250\n')
        r=dict(j,bbox_xyxy=list(mask.getbbox()),pixel_sha256=compose.pixel_hash(image),composition_plan_sha256=sources.fb.sha256(out/'plan.json'))
        for key in ['image','mask','label']:
            path=directory/('label.txt' if key=='label' else key+'.png');r[key+'_path']=str(path);r[key+'_sha256']=sources.fb.sha256(path)
        sources.fb.write_json(directory/'record.json',r)
        self.assertEqual(len(compose.audit_clean(out,[j])),1)
        (directory/'label.txt').write_text('0 0.5 0.5 0.5 0.5')
        r['label_sha256']=sources.fb.sha256(directory/'label.txt');sources.fb.write_json(directory/'record.json',r)
        with self.assertRaisesRegex(ValueError,'Label differs'):compose.audit_clean(out,[j])
        r['composition_plan_sha256']='wrong';sources.fb.write_json(directory/'record.json',r)
        with self.assertRaisesRegex(ValueError,'Receipt plan'):compose.audit_clean(out,[j])


if __name__=='__main__':unittest.main()
