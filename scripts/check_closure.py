"""Recompute stored metrics without selection or refitting."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]
m=r/'experiments/m04_improve'
e=r/'experiments/m04/evaluation'
def load(p):
    return pd.read_csv(m/p)
def verify(a):
    for key,up,down in [('iou',a.tp,a.tp+a.fp+a.fn),('dice',2*a.tp,2*a.tp+a.fp+a.fn),
                        ('precision',a.tp,a.tp+a.fp),('recall',a.tp,a.tp+a.fn)]:
        calc=(up/down).fillna(0)
        np.testing.assert_allclose(a[key],calc,atol=1e-10)
for split,folders,count in [('development_validation',['validation_e','validation_f'],276),
                            ('official_test',['official_test_ce','official_test_rest','official_test_f'],503)]:
    rows=pd.concat([load(name+'/all_per_image.csv') for name in folders])
    if count==276:
        rows=pd.concat([rows,pd.read_csv(e/'msps_candidate_per_image.csv'),
                        pd.read_csv(r/'experiments/v2/development_validation/all_per_image.csv')])
    verify(rows)
    tab=rows.pivot(index='image_id',columns='pipeline',values='iou')
    assert len(tab)==count and not tab.isna().any().any()
    assert rows.groupby('image_id').gt_area_px.nunique().max()==1
    means=rows.groupby('pipeline')[['iou','dice','precision','recall']].mean()
    print(split,means.to_string(),sep='\n')
    summary=load('comparison_'+split+'.csv').set_index('pipeline')
    np.testing.assert_allclose(means.loc[summary.index,'iou'],summary.mean_iou)
    if count==276:
        diff=tab.pipeline_f-tab.E13
        print('F wins / E13 wins / ties',sum(diff>0),sum(diff<0),sum(diff==0))
        print('Zero IoU', (tab==0).sum().to_dict())
        assert (sum(diff>0),sum(diff<0),sum(diff==0))==(151,100,25)
        assert (sum(tab.pipeline_f==0),sum(tab.E13==0))==(44,40)
a=load('elpv/per_image.csv')
ref=load('elpv/summary.csv')
assert a.groupby('path').pipeline.nunique().eq(4).all()
for method,g in a.groupby('pipeline'):
    assert g.path.nunique()==len(g)==2223
    pos=g.probability==1
    auc=(g.area_fraction.rank()[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum())
    np.testing.assert_allclose(auc,ref[(ref.pipeline==method)&(ref.cells=='all')].roc_auc.iloc[0])
    print('ELPV',method,auc)
for method in ['d','f']:
    t=load('robustness/pipeline_'+method+'_trials.csv')
    ref=load('robustness/pipeline_'+method+'_summary.csv')
    for row in ref.itertuples():
        v=t[(t.noise==row.noise)&(t.level==row.level)].mean_iou
        np.testing.assert_allclose([v.mean(),v.std(ddof=0),len(v)],[row.mean,row.std,row.seeds])
b=json.loads((m/'benchmark/benchmark.json').read_text())
s=b['per_image_s']
ratio=np.median(s['off']['passes'])/np.median(s['exact']['passes'])
np.testing.assert_allclose(ratio,b['speedup_median']['exact'])
print('F exact historical speed ratio',ratio)
v=load('compression/per_mask_sizes.csv')
print('Huffman ratio',v.uint8_bytes.sum()/v.huffman_bytes.sum())
print('E CV',load('results/grouped_cv.csv').outer_iou.mean())
print('Seam CV',np.mean([x['outer_iou'] for x in json.loads((m/'results/seam_study_report.json').read_text())['folds']]))

