"""Frozen-D resolution/gray-level study, with a declared task-retention criterion."""
import argparse,json
import cv2,numpy as np,pandas as pd
from src.config import load_config
from src.pipeline import run_single_image
from src.metrics import segmentation_metrics
from src.enhancement import quantize_gray_levels,downsample_and_restore
from experiments.v2_prepare import ROOT,OUT,read_pairs
from experiments.v2_studies import save


def main():
    """Reconstruct downsampled inputs, keeping ground truth at native resolution."""
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);a=p.parse_args()
    criterion={'native_iou_retention':.8,'definition':'Lowest tested setting retaining at '
        'least 80% of native mean IoU, using the same frozen D parameters. This is a '
        'course demonstration threshold, not an industrial acceptance criterion.'}
    (OUT/'resolution_retention_criterion.json').write_text(json.dumps(criterion,indent=2))
    frame=pd.read_csv(OUT/'development_tuning_manifest.csv').sample(24,random_state=61)
    cfg=load_config(ROOT/'configs/pipeline_d.yaml');rows=[]
    for row,image,gt in read_pairs(frame,a.data_root):
        variants=[]
        for scale in [1.,.75,.5,.25,.125]:
            size=(round(image.shape[1]*scale),round(image.shape[0]*scale))
            small=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
            reconstructed=cv2.resize(small,(image.shape[1],image.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
            variants.append(('resolution',scale,reconstructed))
        for levels in [256,128,64,32,16,8,4]:
            quant=np.rint(np.rint(image.astype(float)*(levels-1)/255)*255/(levels-1))
            variants.append(('gray_levels',levels,quant.astype(np.uint8)))
        for study,parameter,value in variants:
            result=run_single_image(value,cfg)
            rows.append({'image_id':row['image_id'],'study':study,'parameter':parameter,
                         'method':'frozen_pipeline_d',**segmentation_metrics(result['mask'],gt),
                         'runtime_s':result['runtime_s']})
    save(rows,'final_resolution_quantization')


if __name__=='__main__':main()
