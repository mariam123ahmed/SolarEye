"""Inspect real training images; never use test images for design."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import data as D, config as C, frequency as F, metrics as Q, segmentation as S


def main():
    C.FIGURES_DIR.mkdir(parents=True,exist_ok=True); C.LOGS_DIR.mkdir(parents=True,exist_ok=True)
    split=D.make_dev_test_split();samples=list(D.iter_pairs(split.train_files[:200],
        split.train_dir,split.train_mask_dir))
    stats=[]
    for im,gt,f in samples:
        stats.append(dict(filename=f,width=im.shape[1],height=im.shape[0],dtype=str(im.dtype),
            minimum=int(im.min()),maximum=int(im.max()),mean=float(im.mean()),std=float(im.std()),
            defect_ratio_pct=100*gt.mean(),defect_mean=float(im[gt>0].mean()) if gt.any() else np.nan,
            background_mean=float(im[gt==0].mean()) if (gt==0).any() else np.nan))
    df=pd.DataFrame(stats);df.to_csv(C.LOGS_DIR/'image_analysis.csv',index=False)
    ids=list(dict.fromkeys([*df['std'].nlargest(3).index,*df['std'].nsmallest(3).index]))
    fig,ax=plt.subplots(2,len(ids),figsize=(3*len(ids),6),squeeze=False)
    for i,j in enumerate(ids):
        im,gt,f=samples[j];ax[0,i].imshow(im,cmap='gray',vmin=0,vmax=255);ax[0,i].axis('off')
        ax[0,i].set_title(f[:20]);ax[1,i].hist(im.ravel(),bins=64,range=(0,255))
    fig.tight_layout();fig.savefig(C.FIGURES_DIR/'image_analysis_histograms.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(1,len(ids),figsize=(3*len(ids),3),squeeze=False)
    for a,j in zip(ax.flat,ids):
        a.imshow(F.centered_spectrum(samples[j][0]),cmap='gray');a.axis('off')
    fig.tight_layout();fig.savefig(C.FIGURES_DIR/'image_analysis_fourier.png',dpi=130);plt.close(fig)
    im,gt,f=next((x for x in samples if x[1].any()),samples[0]);h,w=im.shape
    for name,values in [('resolution',[1,2,4,8,16]),('graylevel',[256,128,64,32,16,8,4,2])]:
        rows=[];fig,axes=plt.subplots(2,len(values),figsize=(2.7*len(values),5),squeeze=False)
        for i,v in enumerate(values):
            if name=='resolution':
                small=cv2.resize(im,(max(1,w//v),max(1,h//v)),interpolation=cv2.INTER_AREA)
                out=cv2.resize(small,(w,h),interpolation=cv2.INTER_NEAREST)
            else:
                out=np.rint(np.floor(im.astype(float)*v/256)*255/(v-1)).astype(np.uint8)
            mask=S.otsu_cv(255-out);iou=Q.iou(mask,gt)
            rows.append(dict(filename=f,setting=v,iou=iou,overlap=int((mask&gt).sum())))
            for a,x,lim in [(axes[0,i],out,255),(axes[1,i],mask,1)]:
                a.imshow(x,cmap='gray',vmin=0,vmax=lim);a.axis('off')
            axes[0,i].set_title(str(v));axes[1,i].set_title(f'IoU {iou:.5f}')
        fig.tight_layout();fig.savefig(C.FIGURES_DIR/f'{name}_study.png',dpi=120);plt.close(fig)
        pd.DataFrame(rows).to_csv(C.LOGS_DIR/f'{name}_study.csv',index=False)
    print(df.describe(include='all').to_string())

if __name__=='__main__':main()
