"""Diagnostic measurement of archived worst 20; never use to select configuration."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from src.config import load_config
from src.data import load_image_mask_pair
from src.pipeline import run_single_image
from experiments.complete_spec_evidence import verify_frozen
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/supplementary'
# Observations from the 20 generated montages, reviewed with AI assistance.
NOTES={1:'Small upper-right target; final mask empty.',2:'Small lower-right target; residual edge and scattered spots elsewhere.',3:'Upper horizontal target missed; only isolated spots elsewhere.',4:'Tiny upper-right target; repeated grid-like spots remain.',5:'Central vertical seam and repeated grid spots dominate the prediction.',6:'Small upper-left target; final mask empty.',7:'Lower-right target missed; central vertical seam retained.',8:'Small upper target missed; repeated grid spots and central seam retained.',9:'Two small targets missed; grid spots concentrate on left cell.',10:'Targets near bottom/right edge; no overlap with residual edge predictions.',11:'Upper-right line missed; very small residual prediction near left edge.',12:'Lower target missed; central seam artifact dominates.',13:'Upper-right target; final mask empty.',14:'Small lower target; final mask empty.',15:'Lower target missed; scattered spots elsewhere.',16:'Lower target missed; central vertical seam and grid spots retained.',17:'Lower target missed; upper boundary artifact retained.',18:'Small upper and lower targets; final mask empty.',19:'Lower target missed; seam-like artifact and isolated spots elsewhere.',20:'Multiple small targets missed; sparse unrelated detections remain.'}
def main():
    cv2.setNumThreads(1);verify_frozen()
    review=pd.read_csv(OUT/'failure_visual_review.csv').fillna('')
    manifest=pd.read_csv(ROOT/'data/splits/test_manifest.csv').set_index('image_id')
    cfg=load_config(ROOT/'configs/pipeline_c.yaml');rows=[]
    for r in review.to_dict('records'):
        m=manifest.loc[r['image_id']];im,gt=load_image_mask_pair(ROOT/m.image_path,ROOT/m.mask_path)
        result=run_single_image(im,cfg); truth=gt>0
        roi=result['cell_roi']>0; pre=result['stages']['06_raw_seg']>0; final=result['mask']>0
        n=int(truth.sum());roi_tp=int((roi&truth).sum());pre_tp=int((pre&truth).sum());final_tp=int((final&truth).sum())
        if roi_tp==0:
            category='ROI exclusion';stage='ROI';fix='Evaluate a smaller/adaptive border margin on development data.'
        elif pre_tp==0:
            category='No target pixels after segmentation/ROI suppression';stage='Segmentation / ROI / busbar suppression';fix='On Dev, compare locally normalized dual-polarity thresholding and less aggressive suppression.'
        else:
            category='Target pixels removed by refinement';stage='Morphology';fix='On Dev, test crack-preserving opening or lower component-area cutoff.'
        r.update(review_status='AI-assisted visual inspection; team verification required', observed_cause=NOTES[int(r['rank'])], responsible_stage=stage, proposed_fix=fix, diagnostic_category=category, gt_pixels=n, gt_pixels_in_roi=roi_tp, gt_pixels_pre_morph=pre_tp, gt_pixels_final=final_tp, pre_mask_pixels=int(pre.sum()),final_mask_pixels=int(final.sum()))
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'failure_diagnostics_reviewed.csv',index=False)
    print(pd.DataFrame(rows).diagnostic_category.value_counts().to_string(),flush=True)
    verify_frozen()
if __name__=='__main__':main()
