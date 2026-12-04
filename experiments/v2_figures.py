"""Generate traceable figures and complete failure atlases from executed CSVs."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy import ndimage
from experiments.v2_prepare import ROOT,OUT,read_pairs,resolve_path
from src.config import load_config
from src.pipeline import run_single_image
from src.metrics import segmentation_metrics
from src.frequency import compute_fft_spectrum,apply_frequency_mask
from src.frequency_masks import vertical_axis_notch_mask
from src.demo_io import overlay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":130,"savefig.dpi":170})
FIG=OUT/"figures";FIG.mkdir(exist_ok=True)
COLORS=["#8b9aa7","#596f88","#c08f4a","#855c8c","#224c6a","#078789"]

def save(fig,name):
    """Export a plot with a stable filename and clear canvas."""
    fig.tight_layout();fig.savefig(FIG/f"{name}.png",bbox_inches="tight");plt.close(fig)

def course_figures(data_root):
    """Render findings directly from all recorded controlled course studies."""
    frame=pd.read_csv(OUT/"candidate_screening_manifest.csv").iloc[[0]]
    row,image,gt=next(read_pairs(frame,data_root))
    _,spectrum=compute_fft_spectrum(image)
    filtered=apply_frequency_mask(image,vertical_axis_notch_mask(image.shape))
    _,after=compute_fft_spectrum(filtered)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    axes[0,0].imshow(image,cmap="gray");axes[0,0].contour(gt,[.5],colors="red",linewidths=.6)
    axes[0,0].set_title("EL input and reference contour")
    axes[0,1].hist(image.ravel(),bins=128,color=COLORS[4],density=True)
    axes[0,1].set(title="Raw intensity distribution",xlabel="Intensity",ylabel="Density")
    axes[0,2].plot(image.mean(0),color=COLORS[4]);axes[0,2].set(
        title="Column illumination profile",xlabel="Column",ylabel="Mean intensity")
    axes[1,0].imshow(spectrum,cmap="magma");axes[1,0].set_title("Centered log Fourier spectrum")
    axes[1,1].imshow(after,cmap="magma");axes[1,1].set_title("After horizontal-line notch")
    axes[1,2].imshow(np.abs(image.astype(float)-filtered),cmap="inferno")
    axes[1,2].set_title("Absolute change caused by notch")
    for ax in [axes[0,0],*axes[1]]:ax.axis("off")
    save(fig,"image_analysis")
    r=pd.read_csv(OUT/"restoration_per_image.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,3.6))
    for ax,noise,level in zip(axes,["gaussian","salt_pepper"],[15.,.03]):
        s=r[(r.noise==noise)&np.isclose(r.level,level)].groupby("method").psnr.mean().sort_values()
        ax.barh(s.index,s.values,color=COLORS[5])
        ax.set(title=f"{noise.replace('_',' ')} at {level:g}",xlabel="Mean PSNR (dB)")
    save(fig,"restoration_comparison")
    f=pd.read_csv(OUT/"frequency_per_image.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,3.3))
    for ax,noise in zip(axes,["gaussian","salt_pepper"]):
        for color,(method,g) in zip(COLORS[2:],f[f.noise==noise].groupby("method")):
            s=g.groupby("cutoff").psnr.mean()
            ax.plot(s.index,s.values,"o-",label=method,color=color)
        ax.set(title=noise.replace("_"," "),xlabel="Cutoff D0 (DFT bins)",ylabel="Mean PSNR (dB)")
        ax.legend(fontsize=8)
    save(fig,"frequency_cutoffs")
    e=pd.read_csv(OUT/"enhancement_per_image.csv").groupby("method").iou.mean().sort_values()
    fig,ax=plt.subplots(figsize=(9,3.8));ax.barh(e.index,e.values*100,color=COLORS[4])
    ax.set(xlabel="Mean IoU (%)",title="Enhancement with a fixed local threshold and raw ROI")
    save(fig,"enhancement_comparison")
    m=pd.read_csv(OUT/"morphology_per_image.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,3.3))
    for ax,method in zip(axes,["opening","closing"]):
        for color,(shape,g) in zip(COLORS[2:],m[m.method==method].groupby("shape")):
            s=g.groupby("size").iou.mean();ax.plot(s.index,s.values*100,"o-",label=shape,color=color)
        ax.set(title=method,xlabel="Structuring-element size",ylabel="Mean IoU (%)");ax.legend()
    save(fig,"morphology_shapes")
    # A representative complete stage view is regenerated from the frozen extension later.
    (FIG/"sources.json").write_text(json.dumps({"all_figures":"Generated from experiments/v2 CSVs",
        "analysis_image_id":row["image_id"],"operator":"AI-assisted plotting"},indent=2))

def final_figures():
    """Plot only the final untouched-for-selection development validation results."""
    folder=OUT/"development_validation"
    all_rows=pd.read_csv(folder/"all_per_image.csv")
    summary=all_rows.groupby("pipeline")[["iou","dice"]].mean()
    order=["baseline_0","baseline_1","pipeline_a","pipeline_b","pipeline_c","pipeline_d"]
    fig,ax=plt.subplots(figsize=(10,3.8));x=np.arange(6);w=.35
    ax.bar(x-w/2,summary.loc[order,"iou"]*100,w,label="IoU",color=COLORS[4])
    ax.bar(x+w/2,summary.loc[order,"dice"]*100,w,label="Dice / F1",color=COLORS[5])
    ax.set(xticks=x,xticklabels=["B0","B1","A","B","C","D"],
           ylabel="Mean per-image score (%)",title="Grouped development validation, N=276")
    ax.legend();save(fig,"validation_comparison")
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for name,color in [("pipeline_c",COLORS[4]),("pipeline_d",COLORS[5])]:
        g=all_rows[all_rows.pipeline==name];x=np.sort(g.iou.to_numpy())
        axes[0].plot(x,np.arange(1,len(x)+1)/len(x),label=name[-1].upper(),color=color)
        axes[1].hist(x,bins=np.linspace(0,1,11),histtype="step",linewidth=2,
                     label=name[-1].upper(),color=color)
    axes[0].set(xlabel="Per-image IoU",ylabel="Cumulative proportion")
    axes[1].set(xlabel="Per-image IoU",ylabel="Images");axes[0].legend();axes[1].legend()
    save(fig,"iou_distribution")
    if (OUT/"ablations_per_image.csv").exists():
        a=pd.read_csv(OUT/"ablations_per_image.csv").groupby("method").iou.mean().sort_values()
        fig,ax=plt.subplots(figsize=(9,3.5));ax.barh(a.index,a.values*100,color=COLORS[5])
        ax.set(xlabel="Mean IoU (%)",title="Controlled D ablations on development tuning")
        save(fig,"ablation_comparison")
    if (OUT/"robustness_per_image.csv").exists():
        r=pd.read_csv(OUT/"robustness_per_image.csv")
        fig,axes=plt.subplots(1,2,figsize=(10,3.4))
        for ax,noise in zip(axes,["gaussian","salt_pepper"]):
            s=r[r.noise==noise].groupby(["level","seed"]).iou.mean().groupby("level").agg(["mean","std"])
            ax.errorbar(s.index,s["mean"]*100,s["std"]*100,fmt="o-",capsize=4,color=COLORS[5])
            ax.set(title=noise.replace("_"," "),xlabel="Noise level",ylabel="Mean IoU (%)")
        save(fig,"robustness")
    if (OUT/"compression_summary.csv").exists():
        c=pd.read_csv(OUT/"compression_summary.csv")
        fig,ax=plt.subplots(figsize=(8,3));ax.bar(c.codec,c.pooled_ratio,color=COLORS[:4])
        ax.set(ylabel="Raw uint8 bytes / actual encoded bytes",yscale="log",
               title="Final predicted masks, including headers and code tables")
        save(fig,"compression")
    if (OUT/"speed_trials.csv").exists():
        s=pd.read_csv(OUT/"speed_trials.csv")
        means=s.groupby("method").runtime_s.median()*1000
        fig,ax=plt.subplots(figsize=(9,3.3))
        order=["median_numpy","median_opencv","pipeline_numpy","pipeline_opencv"]
        ax.bar(range(4),means[order],color=[COLORS[4],COLORS[5]]*2)
        ax.set(xticks=range(4),xticklabels=["Median NumPy","Median OpenCV","D NumPy","D OpenCV"],
               ylabel="Median wall time (ms)",title="Equivalent operations and full-pipeline timings")
        save(fig,"speed")
    if (OUT/"elpv_transfer_summary.csv").exists():
        e=pd.read_csv(OUT/"elpv_transfer_summary.csv")
        fig,ax=plt.subplots(figsize=(8,3.2))
        for offset,(name,g) in zip([-.12,.12],e.groupby("pipeline")):
            x=np.arange(len(g))+offset
            ax.errorbar(x,g.roc_auc,yerr=[g.roc_auc-g.ci95_low,g.ci95_high-g.roc_auc],
                        fmt="o",capsize=4,label=name)
        ax.axhline(.5,color="gray",linestyle=":")
        ax.set(xticks=[0,1,2],xticklabels=["All","Mono","Poly"],ylim=(0,1),
               ylabel="Image-level ROC AUC",title="ELPV transfer, no pixel-mask evaluation")
        ax.legend();save(fig,"elpv_transfer")

def failure_atlas(data_root,kind):
    """Export every stage and defect-centered zoom for exactly twenty worst cases."""
    if kind=="legacy_test":
        frame=pd.read_csv(ROOT/"data/splits/test_manifest.csv")
        scores=pd.read_csv(OUT/"original_test_reproduction/pipeline_c_per_image.csv")
        config=load_config(ROOT/"configs/pipeline_c.yaml")
    else:
        frame=pd.read_csv(OUT/"development_validation_manifest.csv")
        scores=pd.read_csv(OUT/"development_validation/pipeline_d_per_image.csv")
        config=load_config(ROOT/"configs/pipeline_d.yaml")
    worst=scores.sort_values(["iou","image_id"]).head(20)
    frame=frame.set_index("image_id").loc[worst.image_id].reset_index()
    folder=OUT/f"failure_atlas/{kind}";folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for rank,(row,image,gt) in enumerate(read_pairs(frame,data_root),1):
        result=run_single_image(image,config);pred=result["mask"]
        metrics=segmentation_metrics(pred,gt)
        roi=result.get("cell_roi",np.ones_like(image));raw=result["stages"]["06_raw_seg"]>0
        retained_roi=float(gt[roi>0].sum()/gt.sum()) if gt.any() else 1.
        raw_tp=int((raw&(gt>0)).sum())
        if retained_roi<.9:category="ROI excluded annotated defect"
        elif raw_tp>0 and metrics["tp"]==0:category="Morphology removed true response"
        elif raw_tp==0:category="Threshold or restoration missed defect"
        elif metrics["fp"]>metrics["fn"]:category="Grid or texture false positives"
        else:category="Incomplete defect coverage"
        record={"rank":rank,"image_id":row["image_id"],"protocol":kind,
                "failure_category":category,"gt_retained_by_roi":retained_roi,
                "raw_seg_true_pixels":raw_tp,"final_true_pixels":metrics["tp"],**metrics,
                "interpretation":"Stage diagnostics; visual review recorded separately"}
        records.append(record)
        ys,xs=np.nonzero(gt)
        if len(ys):
            y0=max(0,ys.min()-18);y1=min(image.shape[0],ys.max()+19)
            x0=max(0,xs.min()-18);x1=min(image.shape[1],xs.max()+19)
        else:y0,x0,y1,x1=0,0,*image.shape
        stages=list(result["stages"].items())
        fig,axes=plt.subplots(3,4,figsize=(12,9))
        panels=[("Full input",image),("Ground truth",gt*255),
                ("Prediction",pred*255),("Full overlay",overlay(image,pred,result["stats"]["components"]))]
        panels += [(name+" (defect zoom)",stage[y0:y1,x0:x1]) for name,stage in stages]
        err=np.zeros((*gt.shape,3),np.uint8)
        err[(pred>0)&(gt>0)]=[40,180,100];err[(pred>0)&(gt==0)]=[240,80,70]
        err[(pred==0)&(gt>0)]=[235,190,40]
        panels.append(("Zoom error: TP green, FP red, FN yellow",err[y0:y1,x0:x1]))
        for ax,(title,array) in zip(axes.flat,panels):
            ax.imshow(array,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.set_title(title,fontsize=8);ax.axis("off")
        fig.suptitle(f"{kind} rank {rank:02}: {row['image_id']}\n"
                     f"IoU {metrics['iou']:.4f} | {category}",fontsize=10)
        fig.tight_layout();fig.savefig(folder/f"case_{rank:02}.png",dpi=140);plt.close(fig)
        np.savez_compressed(folder/f"case_{rank:02}_arrays.npz",image=image,gt=gt,pred=pred,roi=roi)
    pd.DataFrame(records).to_csv(folder/"failure_diagnostics.csv",index=False)
    # Contact sheets support navigation. Full-resolution individual cases remain available.
    from PIL import Image,ImageOps,ImageDraw
    for start in [0,10]:
        canvas=Image.new("RGB",(1500,5*285),"white")
        for j in range(10):
            im=Image.open(folder/f"case_{start+j+1:02}.png")
            im.thumbnail((750,280))
            canvas.paste(im,((j%2)*750,(j//2)*285))
        canvas.save(folder/f"contact_{start+1:02}_{start+10:02}.jpg",quality=90)
    print("FAILURE ATLAS",kind,len(records),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True)
    p.add_argument("--mode",choices=["course","final","failures","all"],default="all")
    args=p.parse_args()
    if args.mode in ("course","all"):course_figures(args.data_root)
    if args.mode in ("final","all"):final_figures()
    if args.mode in ("failures","all"):
        failure_atlas(args.data_root,"legacy_test")
        failure_atlas(args.data_root,"development_validation")
if __name__=="__main__":main()

