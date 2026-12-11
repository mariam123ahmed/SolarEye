"""Verify stored rows without running selection or consuming the test set."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
study = root / 'experiments/m04'
ev = study / 'evaluation'
v2 = root / 'experiments/v2'
frozen = json.loads((study/'candidate_freeze.json').read_text())
for path, key in [(study/'candidate.py','source_sha256'),
                  (root/'configs/pipeline_d.yaml','canonical_D_sha256')]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen[key]
summary = pd.read_csv(ev/'final_summary.csv')
for name, dataset, count in [('msps_paired','MSPS-development-validation',276),
                             ('pvel_screened','PVEL-S-screened',215)]:
    df = pd.read_csv(ev/(name+'_per_image.csv'))
    cols = ['iou','dice','precision','recall']
    assert len(df)==count*3
    assert not df.duplicated(['pipeline','image_id']).any()
    panel = df.pivot(index='image_id', columns='pipeline',values='iou')
    assert panel.shape==(count,3) and panel.notna().all().all()
    assert (df.groupby('image_id').gt_area_px.nunique()==1).all()
    np.testing.assert_allclose(df.iou,df.tp/(df.tp+df.fp+df.fn),atol=1e-10)
    means = df.groupby('pipeline')[cols].mean()
    ref=summary[summary.dataset==dataset].set_index('pipeline')
    np.testing.assert_allclose(means,ref.loc[means.index,['mean_'+c for c in cols]])
    print(dataset, count, means.to_string(),sep='\n')
    print('Relative vs C and D (%)',100*(means.loc['E13','iou'] /
          means.loc[['pipeline_c','pipeline_d'],'iou']-1).to_numpy())
    if name=='msps_paired':
        masks=np.load(ev/'msps_candidate_packed_predictions.npz')
        actual=np.unpackbits(masks['masks'],axis=1).sum(axis=1)
        rows=df[df.pipeline=='E13'].set_index('image_id').loc[masks['image_ids']]
        assert len(set(masks['image_ids']))==count
        np.testing.assert_array_equal(actual,rows.predicted_area_px)
        for method in ['pipeline_c','pipeline_d']:
            hist=pd.read_csv(v2/'development_validation'/f'{method}_per_image.csv')
            np.testing.assert_allclose(panel[method],hist.set_index('image_id').loc[panel.index,'iou'])
        print('276 packed foreground counts and historical C/D IoUs match')
for name,group in pd.read_csv(v2/'elpv_transfer_per_image.csv').groupby('pipeline'):
    p=group.probability.to_numpy()
    print(name,np.unique(p),len(p))
    scores=group.score_area_fraction.to_numpy()
    delta=scores[p==1,None]-scores[p==0]
    auc=(np.sum(delta>0)+.5*np.sum(delta==0))/delta.size
    print('ELPV AUC',auc)
    assert round(auc,5)=={'improved_d':.61792,'original_c':.58557}[name]
speed=pd.read_csv(v2/'speed_per_image.csv')
np.testing.assert_allclose(speed.pipeline_numpy/speed.pipeline_opencv,speed.full_pipeline_speedup)
print('D median speedup',speed.full_pipeline_speedup.median())
assert round(speed.full_pipeline_speedup.median(),3)==1.166
print('Same host median seconds',pd.read_csv(ev/'msps_same_host_timing16.csv').groupby('pipeline').runtime_s.median())

