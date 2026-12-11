"""Summarize completed measurements only; never run segmentation or retune."""
from pathlib import Path
import json,sys,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'evaluation'

def summaries(f,label):
    rows=[]
    for name,g in f.groupby('pipeline'):
        r=dict(dataset=label,pipeline=name,n=len(g),groups=g.group_id.nunique())
        for c in ['iou','dice','precision','recall','runtime_s']:
            r['mean_'+c]=float(g[c].mean());r['median_'+c]=float(g[c].median());r['std_'+c]=float(g[c].std(ddof=0))
        for c in ['tp','fp','fn','tn']:r[c]=int(g[c].sum())
        r['pooled_foreground_iou']=r['tp']/(r['tp']+r['fp']+r['fn'])
        r['empty_predictions']=int((g.predicted_area_px==0).sum());r['zero_iou']=int((g.iou==0).sum())
        r['runtime_note']='C/D historical; E13 current. Use timing16 for between-method MSPS comparisons.' if label=='MSPS-development-validation' else 'All methods current same-host native-image inference'
        rows.append(r)
    return rows

def paired(f,label):
    w=f.pivot(index='image_id',columns='pipeline',values='iou').sort_index()
    assert w.notna().all().all()
    groups=f[f.pipeline=='E13'].set_index('image_id').group_id.reindex(w.index)
    clusters=[np.flatnonzero((groups==k).to_numpy()) for k in sorted(groups.unique())]
    d=w.E13-w.pipeline_d; rng=np.random.default_rng(20261210)
    b=np.array([d.iloc[np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))])].mean() for _ in range(2000)])
    return dict(dataset=label,n=len(w),proxy_groups=len(clusters),mean_delta=float(d.mean()),median_delta=float(d.median()),
        ci95_cluster_bootstrap=np.quantile(b,[.025,.975]).tolist(),replicates=2000,seed=20261210,
        improved=int((d>0).sum()),degraded=int((d<0).sum()),tied=int((d==0).sum()),
        interpretation='Descriptive development/transfer uncertainty; unknown module identities and prior exposure limit inferential independence.')

def main():
    assert (OUT/'execution.json').exists(),'Evaluation must finish before summarizing'
    msps=pd.read_csv(OUT/'msps_paired_per_image.csv');pvel=pd.read_csv(OUT/'pvel_all240_per_image.csv')
    clean=pvel[pvel.evaluation_eligible]
    assert len(msps)==828 and len(pvel)==720 and len(clean)==645
    for f in [msps,pvel]:
        assert not f.duplicated(['image_id','pipeline']).any()
        for r in f.itertuples():
            assert abs(r.iou-r.tp/(r.tp+r.fp+r.fn))<1e-12
            assert r.tp+r.fn==r.gt_area_px and r.tp+r.fp==r.predicted_area_px
    stats=summaries(msps,'MSPS-development-validation')+summaries(clean,'PVEL-S-screened')+summaries(pvel,'PVEL-S-official-all240')
    pd.DataFrame(stats).to_csv(OUT/'final_summary.csv',index=False)
    comparisons=[paired(msps,'MSPS-development-validation'),paired(clean,'PVEL-S-screened'),paired(pvel,'PVEL-S-official-all240')]
    timing=pd.read_csv(OUT/'msps_same_host_timing16.csv');tm=timing.groupby('pipeline').runtime_s.agg(['mean','median','min','max']).to_dict('index')
    # Descriptive area bins are not selection strata and no thresholds are fitted.
    meta=pd.read_csv(ROOT/'audit/pvel_s_manifest.csv').set_index('image_id')
    pvel['gt_area_pct']=pvel.image_id.map(meta.gt_area_pct)
    pvel['area_bin']=pd.cut(pvel.gt_area_pct,bins=[0,1,10,100],labels=['<1%','1%-10%','>10%'],include_lowest=True)
    strata=pvel[pvel.evaluation_eligible].groupby(['area_bin','pipeline'],observed=True).agg(n=('iou','size'),mean_iou=('iou','mean'),mean_precision=('precision','mean'),mean_recall=('recall','mean')).reset_index()
    strata.to_csv(OUT/'pvel_descriptive_area_strata.csv',index=False)
    # Deterministic failure IDs: two largest decreases, two lowest new scores,
    # two largest gains. Only metrics are redistributed for external sources.
    w=clean.pivot(index='image_id',columns='pipeline',values='iou');delta=w.E13-w.pipeline_d
    ids=[]
    for idx in [delta.sort_values().head(2).index,w.E13.sort_values().head(2).index,delta.sort_values(ascending=False).head(2).index]:
        for k in idx:
            if k not in ids:ids.append(k)
    cases=clean[clean.image_id.isin(ids)].merge(meta[['gt_area_pct','local_contrast','opening3_gt_retained']],left_on='image_id',right_index=True)
    cases.to_csv(OUT/'pvel_selected_failure_metrics.csv',index=False)
    summary={'measurements':stats,'paired_comparisons':comparisons,'same_host_msps_timing16':tm,
        'candidate':json.loads((ROOT/'candidate_freeze.json').read_text()),'tests':{'focused_new_tests':11,'passed':11},
        'preservation':json.loads((ROOT/'canonical_post_study_verification.json').read_text()),
        'study_budget_actual':{'screen':18*96,'confirmation':2*633,'new_msps_validation':276,'external':3*240,'timing_calibration':3*16,
            'note':'One CLI smoke check plus focused synthetic tests; no old complete optimization sweeps rerun.'}}
    (OUT/'FINAL_RESULTS.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['pipeline_c','pipeline_d','E13'];cols=['#8CA6B0','#31727C','#DCA33B'];fig,axs=plt.subplots(1,2,figsize=(9.5,3.6))
    for ax,label,title in zip(axs,['MSPS-development-validation','PVEL-S-screened'],['MSPS: same 276 validation images','PVEL-S: same 215 screened images']):
        values=[next(s['mean_iou']*100 for s in stats if s['dataset']==label and s['pipeline']==name) for name in names]
        bars=ax.bar(['Frozen C','Frozen D','E13'],values,color=cols)
        for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.7,f'{v:.3f}%',ha='center',fontsize=9)
        ax.set_ylim(0,50);ax.set_ylabel('Mean foreground IoU (%)');ax.set_title(title,fontsize=10);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Paired evaluation; datasets reported separately',fontsize=12);fig.tight_layout();fig.savefig(OUT/'paired_performance.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(stats)[['dataset','pipeline','n','mean_iou','mean_dice','mean_precision','mean_recall','mean_runtime_s','pooled_foreground_iou']].to_string(index=False))
    print(json.dumps(comparisons,indent=2));print(strata.to_string(index=False));print(cases[['image_id','pipeline','iou','roi_gt_recall','gt_area_pct']].to_string(index=False))

if __name__=='__main__':main()
