"""Publication figures from actual executed arrays; no synthesized inspection evidence."""
from pathlib import Path
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'solareye_mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'experiments/v2'
fig,axes=plt.subplots(2,4,figsize=(11,5.8))
for row,rank in enumerate([5,16]):
    with np.load(O/f'failure_atlas/development_validation/case_{rank:02}_arrays.npz') as z:
        image=z['image'];gt=z['gt'];pred=z['pred']
    yy,xx=np.nonzero(gt);y0=max(0,yy.min()-24);y1=min(image.shape[0],yy.max()+25)
    x0=max(0,xx.min()-24);x1=min(image.shape[1],xx.max()+25)
    error=np.zeros((*gt.shape,3),np.uint8)
    error[(pred>0)&(gt>0)]=[30,170,90]
    error[(pred>0)&(gt==0)]=[235,75,65]
    error[(pred==0)&(gt>0)]=[235,190,40]
    for col,(name,a) in enumerate([('Input',image),('Reference',gt*255),
                                  ('Prediction',pred*255),('TP green / FP red / FN gold',error)]):
        axes[row,col].imshow(a[y0:y1,x0:x1],cmap='gray',vmin=0,vmax=255,
                              interpolation='nearest')
        axes[row,col].set_title(f'Rank {rank}: {name}',fontsize=9);axes[row,col].axis('off')
fig.tight_layout();fig.savefig(O/'figures/failure_comparison.png',dpi=180);plt.close(fig)
print('Wrote exact-array failure figure.')
