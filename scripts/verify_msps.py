"""Check stored validation masks against local MSPS labels and replay a fixed subset."""
import hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from experiments.v2_prepare import read_pairs
from src.config import load_config
from src.pipeline import run_single_image
from src.metrics import segmentation_metrics
from src.demo_io import overlay
from PIL import Image

ev=root/'experiments/m04/evaluation'
z=np.load(ev/'msps_candidate_packed_predictions.npz')
manifest=pd.read_csv(root/'experiments/v2/development_validation_manifest.csv')
rows=pd.read_csv(ev/'msps_candidate_per_image.csv').set_index('image_id')
cfg=load_config(root/'configs/pipeline_e13.yaml')
order={k:i for i,k in enumerate(z['image_ids'])}
replayed=[]
for i,(row,image,gt) in enumerate(read_pairs(manifest,Path(sys.argv[1]))):
    key=row['image_id']
    mask=np.unpackbits(z['masks'][order[key]]).reshape(tuple(z['shape']))
    actual=segmentation_metrics(mask,gt)
    for k in ['tp','fp','fn','tn','iou','dice','precision','recall']:
        np.testing.assert_allclose(actual[k],rows.loc[key,k],atol=1e-12)
    if i%17==0:
        out=run_single_image(image,cfg)
        np.testing.assert_array_equal(out['mask'],mask)
        replayed.append(key)
        if i==0 and len(sys.argv)>2:
            Image.fromarray(overlay(image,mask,out['stats']['components'])).save(sys.argv[2])
assert i+1==276
print('276 stored masks matched MSPS references and recorded metrics.')
print(len(replayed),'integrated outputs matched frozen bits. Stride 17 in manifest order.')
print(*replayed,sep='\n')
