"""Bounded selection using only the existing MSPS tuning partition."""
from pathlib import Path
import sys,json,hashlib,time
ROOT=Path(__file__).resolve().parent
CAN=ROOT.parents[1]
sys.path.insert(0,str(CAN))
import cv2,numpy as np,pandas as pd
from src.config import load_config
from src.metrics import segmentation_metrics
from experiments.v2_prepare import read_pairs
from candidate import candidates,prepare,refine
cv2.setNumThreads(1)
BASE=load_config(CAN/'configs/pipeline_d.yaml')['v2']

def score(frame,cs,tag):
    rows=[];t0=time.perf_counter()
    for i,(row,a,g) in enumerate(read_pairs(frame,ROOT/'data/msps')):
        features=prepare(a,BASE)
        for c in cs:
            t=time.perf_counter();pred,roi=refine(a,features[-2],features[-1],BASE,c)
            rows.append(dict(image_id=row['image_id'],group_id=row['group_id'],candidate=c['candidate'],
                refinement_s=time.perf_counter()-t,**segmentation_metrics(pred,g)))
        if (i+1)%24==0:print(tag,i+1,'wall',round(time.perf_counter()-t0,2),flush=True)
    f=pd.DataFrame(rows);f.to_csv(ROOT/f'{tag}_per_image.csv',index=False)
    s=f.groupby('candidate').agg(n=('iou','size'),mean_iou=('iou','mean'),median_iou=('iou','median'),mean_dice=('dice','mean'),precision=('precision','mean'),recall=('recall','mean')).reset_index().sort_values(['mean_iou','candidate'],ascending=[False,True])
    s.to_csv(ROOT/f'{tag}_summary.csv',index=False)
    print(s.to_string(index=False),flush=True)
    return s

def main():
    cs=candidates();(ROOT/'candidate_grid.json').write_text(json.dumps(cs,indent=2))
    f=pd.read_csv(ROOT/'screen_manifest.csv');screen=score(f,cs,'screen')
    top=[next(c for c in cs if c['candidate']==n) for n in screen.head(2).candidate]
    full=pd.read_csv(CAN/'experiments/v2/development_tuning_manifest.csv')
    confirm=score(full,top,'confirmation')
    old=pd.read_csv(CAN/'experiments/v2/final_full_tuning_per_image.csv')
    old=old[old.candidate==2];assert len(old)==633 and set(old.image_id)==set(full.image_id)
    assert all(json.loads(p)==BASE for p in old.parameters.unique())
    baseline=float(old.iou.mean());best=confirm.iloc[0];adopt=bool(best.mean_iou>=baseline+.01)
    selected=next(c for c in top if c['candidate']==best.candidate)
    freeze={'study_candidate':selected,'eligible_for_adoption_on_tuning':adopt,'frozen_D_tuning_iou':baseline,
        'candidate_tuning_iou':float(best.mean_iou),'tuning_delta':float(best.mean_iou-baseline),
        'selection':'Best of predeclared 18 on 96; top two confirmed on 633; no evaluation opened.',
        'confirm_top':top,'source_sha256':hashlib.sha256((ROOT/'candidate.py').read_bytes()).hexdigest(),
        'canonical_D_sha256':hashlib.sha256((CAN/'configs/pipeline_d.yaml').read_bytes()).hexdigest(),
        'frozen_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
    (ROOT/'candidate_freeze.json').write_text(json.dumps(freeze,indent=2));print('FROZEN',freeze,flush=True)

if __name__=='__main__':main()
