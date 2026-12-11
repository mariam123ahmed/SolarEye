"""Recompute frozen baseline/A/B IoU, without tuning or modifying archived evidence."""
import concurrent.futures
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from src.config import load_config
from src.data import load_image_mask_pair
from src.metrics import compute_iou
from src.pipeline import run_single_image
from experiments.complete_spec_evidence import verify_frozen
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/supplementary'
NAMES=['baseline_0','baseline_1','pipeline_a','pipeline_b']

def evaluate(name):
    cv2.setNumThreads(1)
    cfg=load_config(ROOT/'configs'/f'{name}.yaml')
    df=pd.read_csv(ROOT/'data/splits/test_manifest.csv')
    old=pd.read_csv(ROOT/f'experiments/results/{name}_test_per_image.csv').set_index('image_id')
    rows=[]
    for row in df.itertuples(index=False):
        img,gt=load_image_mask_pair(ROOT/row.image_path,ROOT/row.mask_path)
        result=run_single_image(img,cfg)
        score=compute_iou(gt,result['mask']); previous=old.loc[row.image_id,'iou']
        rows.append({'pipeline':name,'image_id':row.image_id,'iou':score,
                     'archived_iou':previous,'absolute_delta':abs(score-previous),
                     'runtime_s':result['runtime_s']})
    pd.DataFrame(rows).to_csv(OUT/f'{name}_reproduced.csv',index=False)
    print(name,len(rows),max(r['absolute_delta'] for r in rows),flush=True)
    return rows

def main():
    verify_frozen()
    OUT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(evaluate,NAMES))
    df=pd.DataFrame([r for rows in result for r in rows]); df.to_csv(OUT/'other_test_reproduction.csv',index=False)
    assert len(df)==2012 and df.absolute_delta.max()<=1e-9
    verify_frozen()
if __name__=='__main__':main()
