"""Build only completed Milestone 3 evidence plots, independent of final validation."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.v2_prepare import OUT


def main():
    """Read completed CSVs and create clearly labelled measured-result charts."""
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    for name,x,y in [('segmentation','method','iou'),('ablations','method','iou')]:
        path=OUT/f'{name}_per_image.csv'
        if path.exists():
            s=pd.read_csv(path).groupby(x)[y].mean().sort_values()
            fig,ax=plt.subplots(figsize=(9,3.7))
            ax.barh(s.index,s.values*100,color='#078789')
            ax.set(xlabel='Mean per-image IoU (%)',title=f'{name.title()} on development tuning')
            fig.tight_layout();fig.savefig(folder/f'{name}_m03.png',dpi=160);plt.close(fig)
    path=OUT/'robustness_per_image.csv'
    if path.exists():
        frame=pd.read_csv(path);fig,axes=plt.subplots(1,2,figsize=(10,3.6))
        for ax,noise in zip(axes,['gaussian','salt_pepper']):
            s=frame[frame.noise==noise].groupby(['level','seed']).iou.mean()
            s=s.groupby('level').agg(['mean','std'])
            ax.errorbar(s.index,s['mean']*100,s['std']*100,fmt='o-',capsize=4)
            ax.set(title=noise.replace('_',' '),xlabel='Noise level',ylabel='Mean IoU (%)')
        fig.suptitle('24 tuning images, three levels and three seeds per noise model')
        fig.tight_layout();fig.savefig(folder/'robustness_m03.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
