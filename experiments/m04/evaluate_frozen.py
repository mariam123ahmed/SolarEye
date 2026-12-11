"""One evaluation of frozen E13; reuse historical MSPS C/D evidence unchanged."""
from pathlib import Path
import sys,json,hashlib,time,platform,csv
ROOT=Path(__file__).resolve().parent;CAN=ROOT.parents[1]
sys.path.insert(0,str(CAN))
import cv2,numpy as np,pandas as pd
from src.config import load_config
from src.pipeline import run_single_image
from src.metrics import segmentation_metrics
from experiments.v2_prepare import read_pairs
from candidate import run
cv2.setNumThreads(1)
OUT=ROOT/'evaluation';OUT.mkdir(exist_ok=True)
FREEZE=json.loads((ROOT/'candidate_freeze.json').read_text());C=FREEZE['study_candidate']
assert hashlib.sha256((ROOT/'candidate.py').read_bytes()).hexdigest()==FREEZE['source_sha256']
BASE=load_config(CAN/'configs/pipeline_d.yaml')['v2']

def metric_record(row,name,a,g,out,source):
    return dict(image_id=row['image_id'],group_id=row.get('group_id',row.get('screen_group',row['image_id'])),
        pipeline=name,score_source=source,runtime_s=out['runtime_s'],**segmentation_metrics(out['mask'],g),
        roi_gt_recall=float(((out.get('cell_roi',np.ones_like(a))>0)&(g>0)).sum()/g.sum()) if g.any() else None,
        roi_area_px=int(out.get('cell_roi',np.ones_like(a)).sum()))

def msps():
    frame=pd.read_csv(CAN/'experiments/v2/development_validation_manifest.csv')
    prior=[]
    for name in ['pipeline_c','pipeline_d']:
        p=CAN/f'experiments/v2/development_validation/{name}_per_image.csv'
        f=pd.read_csv(p);assert set(f.image_id)==set(frame.image_id)
        f['score_source']='reused canonical saved evaluation; no rerun'
        f['group_id']=f.image_id.map(dict(zip(frame.image_id,frame.group_id)))
        prior.append(f.drop(columns=['components_json'],errors='ignore'))
    rows=[];t0=time.perf_counter();packed=[]
    for i,(row,a,g) in enumerate(read_pairs(frame,ROOT/'data/msps')):
        out=run(a,BASE,C);rows.append(metric_record(row,C['candidate'],a,g,out,'new one-time evaluation'))
        packed.append(np.packbits(out['mask'].ravel()))
        if (i+1)%48==0:print('MSPS E13',i+1,round(time.perf_counter()-t0,1),flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'msps_candidate_per_image.csv',index=False)
    pd.concat(prior+[f],ignore_index=True).to_csv(OUT/'msps_paired_per_image.csv',index=False)
    np.savez_compressed(OUT/'msps_candidate_packed_predictions.npz',masks=np.stack(packed),image_ids=frame.image_id.to_numpy(dtype='U'),shape=np.array([590,640]))
    # New, small same-host timing calibration: first 16 fixed validation IDs,
    # one measured call/method. Not used for selection and not a repeat sweep.
    timings=[]
    for row,a,g in read_pairs(frame.sort_values('image_id').head(16),ROOT/'data/msps'):
        for name in ['pipeline_c','pipeline_d',C['candidate']]:
            out=run(a,BASE,C) if name==C['candidate'] else run_single_image(a,load_config(CAN/f'configs/{name}.yaml'))
            timings.append(dict(image_id=row['image_id'],pipeline=name,runtime_s=out['runtime_s']))
            if name!=C['candidate']:
                old=prior[['pipeline_c','pipeline_d'].index(name)];record=old[old.image_id==row['image_id']].iloc[0]
                now=segmentation_metrics(out['mask'],g)
                assert all(int(now[k])==int(record[k]) for k in ['tp','fp','fn','tn'])
    pd.DataFrame(timings).to_csv(OUT/'msps_same_host_timing16.csv',index=False)
    print('COMPLETED MSPS',float(f.iou.mean()),'wall',time.perf_counter()-t0,flush=True)

def pvel():
    frame=pd.read_csv(ROOT/'audit/pvel_s_manifest.csv');frame=frame[frame.split=='test'].sort_values('image_id')
    assert len(frame)==240
    configs={n:load_config(CAN/f'configs/{n}.yaml') for n in ['pipeline_c','pipeline_d']}
    rows=[];t0=time.perf_counter()
    # All 240 scored once. Eligibility flag defines pre-screened primary subset.
    for i,row in enumerate(frame.to_dict('records')):
        p=ROOT/row['image_path'];q=ROOT/row['mask_path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['image_sha256']
        assert hashlib.sha256(q.read_bytes()).hexdigest()==row['mask_sha256']
        a=cv2.imread(str(p),0);g=(cv2.imread(str(q),0)>=128).astype(np.uint8);assert a.shape==g.shape
        for name in ['pipeline_c','pipeline_d',C['candidate']]:
            out=run(a,BASE,C) if name==C['candidate'] else run_single_image(a,configs[name])
            r=metric_record(row,name,a,g,out,'new external evaluation');r['evaluation_eligible']=row['evaluation_eligible'];rows.append(r)
            # Binary predictions, not source/annotation images. Safe reproducible evidence.
            np.savez_compressed(OUT/f'pvel_predictions/{Path(row["image_id"]).stem}_{name}.npz',
                packed_mask=np.packbits(out['mask'].ravel()),shape=np.array(a.shape))
        if (i+1)%24==0:
            pd.DataFrame(rows).to_csv(OUT/'pvel_all240_per_image.csv',index=False)
            print('PVEL all3',i+1,round(time.perf_counter()-t0,1),flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'pvel_all240_per_image.csv',index=False)
    f[f.evaluation_eligible].to_csv(OUT/'pvel_screened_per_image.csv',index=False)
    print('COMPLETED PVEL',f.groupby('pipeline').iou.mean().to_dict(),'wall',time.perf_counter()-t0,flush=True)

if __name__=='__main__':
    (OUT/'pvel_predictions').mkdir(exist_ok=True)
    t=time.perf_counter();msps();pvel()
    (OUT/'execution.json').write_text(json.dumps({'wall_s':time.perf_counter()-t,'python':sys.version,
        'platform':platform.platform(),'opencv':cv2.__version__,'numpy':np.__version__,'opencv_threads':cv2.getNumThreads(),
        'cpu':Path('/proc/cpuinfo').read_text().split('model name')[1].splitlines()[0] if Path('/proc/cpuinfo').exists() else platform.processor(),
        'selection_frozen_before_evaluation':FREEZE,'protocol':'native-image full-field macro foreground IoU, mask JPEG>=128, no external tuning'},indent=2))
