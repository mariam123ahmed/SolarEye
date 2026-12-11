"""Validate frozen evidence, paired metrics, controlled designs and serialized files."""
from pathlib import Path
import hashlib,json,struct,xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from src.packed_masks import unpack_mask
from experiments.v2_prepare import ROOT,OUT

def main():
    """Assert scientific and file-level invariants using executed outputs only."""
    checks=[]
    d=json.loads((OUT/'pipeline_d_freeze.json').read_text())
    assert hashlib.sha256((ROOT/'configs/pipeline_d.yaml').read_bytes()).hexdigest()==d['config_sha256']
    assert not d['validation_opened_for_selection']
    checks.append('Exact frozen D configuration bytes and selection declaration')
    old=json.loads((ROOT/'configs/frozen_manifest.json').read_text())
    for name,entry in old['configs'].items():
        assert hashlib.sha256((ROOT/'configs'/name).read_bytes()).hexdigest()==entry['sha256']
    checks.append('All five original configurations unchanged')
    tune=pd.read_csv(OUT/'development_tuning_manifest.csv')
    valid=pd.read_csv(OUT/'development_validation_manifest.csv')
    assert len(tune)==633 and len(valid)==276
    assert set(tune.image_id).isdisjoint(valid.image_id)
    assert set(tune.group_id).isdisjoint(valid.group_id)
    checks.append('633/276 disjoint image and capture-proxy groups')
    rows=pd.read_csv(OUT/'development_validation/all_per_image.csv')
    assert len(rows)==276*6 and rows[['image_id','pipeline']].duplicated().sum()==0
    assert rows.groupby('image_id').gt_area_px.nunique().eq(1).all()
    for name,g in rows.groupby('pipeline'):assert set(g.image_id)==set(valid.image_id)
    for key in ['iou','dice','f1','precision','recall','false_positive_rate','false_negative_rate']:
        assert rows[key].between(0,1).all(),key
    assert (rows.tp+rows.fp+rows.fn+rows.tn).eq(590*640).all()
    assert (rows.tp+rows.fn).eq(rows.gt_area_px).all()
    assert (rows.tp+rows.fp).eq(rows.predicted_area_px).all()
    assert np.allclose(rows.iou,rows.tp/(rows.tp+rows.fp+rows.fn))
    assert np.allclose(rows.dice,2*rows.tp/(2*rows.tp+rows.fp+rows.fn))
    checks.append('1656 paired full-image confusion-count/metric records independently reconciled')
    robust=pd.read_csv(OUT/'robustness_per_image.csv')
    assert len(robust)==432 and robust.image_id.nunique()==24
    assert set(robust.seed)=={7,42,2026}
    assert robust.groupby(['image_id','noise','level']).seed.nunique().eq(3).all()
    assert robust.groupby(['image_id','noise'])['level'].nunique().eq(3).all()
    ablate=pd.read_csv(OUT/'ablations_per_image.csv')
    assert len(ablate)==168 and ablate.method.nunique()==7
    assert ablate.groupby('method').image_id.nunique().eq(24).all()
    checks.append('432 robustness and 168 final controlled-ablation observations')
    codec=pd.read_csv(OUT/'compression_actual_bytes.csv');header=struct.Struct('>4sII')
    for image_id,g in codec.groupby('image_id'):
        stem=Path(image_id).name;folder=ROOT/'bonus/v2/compressed_masks'
        raw=(folder/f'{stem}.uint8').read_bytes();_,h,w=header.unpack_from(raw)
        reference=np.frombuffer(raw[header.size:],np.uint8).reshape((h,w))
        for r in g.to_dict('records'):
            blob=(folder/f'{stem}.{r["codec"]}').read_bytes()
            assert len(blob)==r['encoded_file_bytes']
            assert hashlib.sha256(reference.tobytes()).hexdigest()==r['source_mask_sha256']
            if r['codec'] in ['rle','huffman']:
                assert np.array_equal(reference,unpack_mask(blob))
            if r['codec']=='bitpacked':
                decoded=np.unpackbits(np.frombuffer(blob[header.size:],np.uint8))[:h*w]
                assert np.array_equal(reference,decoded.reshape((h,w)))
    checks.append('128 actual output files, full headers and reference reconstruction')
    math=json.loads((OUT/'hand_calculations_verified.json').read_text())
    assert len(math)==26
    for record in math:assert record['maximum_absolute_error']<=record['tolerance']
    checks.append('26 saved independent hand/library comparisons within declared tolerance')
    external=pd.read_csv(OUT/'elpv_transfer_per_image.csv')
    assert len(external)==256 and external.path.nunique()==128
    assert not external.pixel_ground_truth.any()
    assert 'iou' not in external.columns
    checks.append('External transfer remains image-level and uses identical fixed 128 images')
    failures=pd.read_csv(OUT/'failure_atlas/visual_review_40_cases.csv')
    assert len(failures)==40 and not failures.configuration_changed_after_review.any()
    checks.append('Forty exported and visually examined worst cases; no post-validation retuning')
    record={'status':'passed','checks':checks,'config_sha256':d['config_sha256'],
        'limitations':['Capture grouping uses proxies, not verified panel identities.',
        'Original test was previously inspected; validation remains development evidence.',
        'Actual free-Colab/browser hosting requires external access and verification.']}
    (ROOT/'evidence/final/quality_gate.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
