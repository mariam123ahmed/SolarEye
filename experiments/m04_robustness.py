"""Fixed E13 stress check. No parameter selection or test images."""
import sys
from pathlib import Path
import cv2
import pandas as pd
import numpy as np
from experiments.v2_prepare import read_pairs
from src.metrics import segmentation_metrics
from src.pipeline import run_single_image
from src.config import load_config
from src.packed_masks import pack_mask, unpack_mask

cv2.setNumThreads(1)
dest=Path('experiments/m04/evaluation')
cfg=load_config('configs/pipeline_e13.yaml')
design=pd.read_csv('experiments/v2/robustness_per_image.csv')
tuning=pd.read_csv('experiments/v2/development_tuning_manifest.csv')
images=tuning[tuning.image_id.isin(design.image_id)]
assert len(images)==24
rows=[]
for i,(row,a,g) in enumerate(read_pairs(images,sys.argv[1])):
    for trial in design[design.image_id==row['image_id']].itertuples():
        rng=np.random.default_rng([trial.seed,i])
        if trial.noise=='gaussian':
            noisy=np.clip(a.astype(float)+rng.normal(0,trial.level,a.shape),0,255).round().astype('uint8')
        else:
            assert trial.noise=='salt_pepper'
            u=rng.random(a.shape)
            noisy=a.copy()
            noisy[u<trial.level/2]=0
            noisy[u>1-trial.level/2]=255
        result=run_single_image(noisy,cfg)
        rows.append(dict(image_id=row['image_id'],noise=trial.noise,level=trial.level,
                         seed=trial.seed,runtime_s=result['runtime_s'],
                         **segmentation_metrics(result['mask'],g)))
df=pd.DataFrame(rows)
assert len(df)==432
df.to_csv(dest/'robustness_e13.csv',index=False)
agg=df.groupby(['noise','level','seed']).iou.mean().groupby(level=[0,1]).agg(['mean','std'])
print(agg,flush=True)
agg.to_csv(dest/'robustness_e13_summary.csv')
z=np.load(dest/'msps_candidate_packed_predictions.npz')
rows=[]
for key,bits in zip(z['image_ids'],z['masks']):
    mask=np.unpackbits(bits).reshape(tuple(z['shape']))
    for codec in ['rle','huffman']:
        blob=pack_mask(mask,codec)
        assert np.array_equal(mask,unpack_mask(blob))
        rows.append(dict(image_id=key,codec=codec,raw_bytes=mask.nbytes,file_bytes=len(blob),exact=True))
df=pd.DataFrame(rows)
df.to_csv(dest/'e13_codec_bytes.csv',index=False)
for name,g in df.groupby('codec'):print(name,g.raw_bytes.sum()/g.file_bytes.sum())
