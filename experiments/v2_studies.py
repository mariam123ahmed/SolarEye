"""Actual controlled course studies on the grouped development-tuning subset."""
from __future__ import annotations
import argparse,copy,json,time
from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy import ndimage
from src.config import load_config
from src.data import add_gaussian_noise,add_salt_pepper_noise,add_speckle_noise
from src.metrics import compute_mse,compute_psnr
from src.pipeline import run_single_image
from src.enhancement import (apply_negative,apply_log_transform,apply_gamma_correction,
    apply_contrast_stretching,histogram_equalization_numpy,apply_clahe,
    apply_laplacian_sharpening,apply_gradient_sharpening,flatten_illumination)
from src.restoration import (mean_filter_spatial,median_filter_numpy,
    gaussian_filter_spatial,max_filter_spatial,min_filter_spatial,midpoint_filter_spatial,
    alpha_trimmed_mean_filter_numpy)
from src.frequency import apply_frequency_mask
from src.frequency_masks import (ideal_frequency_mask,butterworth_frequency_mask,
                                gaussian_frequency_mask)
from src.segmentation import (roberts_edges,prewitt_edges,sobel_gradients_numpy,
    laplacian_edges,log_edges,global_threshold,otsu_threshold_numpy,adaptive_threshold_dark,
    sauvola_threshold_numpy,line_point_response,detect_lines_hough)
from src.classical_v2 import convex_cell_roi,dark_response,hysteresis_components
from experiments.v2_prepare import ROOT,OUT,read_pairs
from experiments.v2_evaluate import pixel_metrics

def save(rows,name):
    """Write per-image rows and grouped descriptive summaries."""
    frame=pd.DataFrame(rows);frame.to_csv(OUT/f"{name}_per_image.csv",index=False)
    groups=[c for c in ["study","method","noise","level","seed","size","shape","cutoff",
                         "parameter"] if c in frame]
    nums=[c for c in ["iou","dice","precision","recall","mse","psnr","runtime_s"] if c in frame]
    summary=frame.groupby(groups,dropna=False)[nums].agg(["mean","std","median","min","max"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(OUT/f"{name}_summary.csv",index=False)
    print("SAVED",name,len(frame),flush=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--data-root",required=True)
    parser.add_argument("--n",type=int,default=24)
    parser.add_argument("--stage",choices=["course","final"],default="course")
    args=parser.parse_args()
    frame=pd.read_csv(OUT/"development_tuning_manifest.csv").sample(args.n,random_state=61)
    frame.to_csv(OUT/f"study_{args.stage}_manifest.csv",index=False)
    samples=list(read_pairs(frame,args.data_root))
    if args.stage=="course":
        restoration=[];frequency=[];enhancement=[];segmentation=[];morphology=[]
        resolutions=[];kernels=[];degradation=[]
        for i,(row,image,gt) in enumerate(samples):
            identity={"image_id":row["image_id"],"protocol":"development_tuning"}
            roi=convex_cell_roi(image,3)
            for noise,levels in [("gaussian",[5,15,30]),("salt_pepper",[.01,.03,.08])]:
                for level in levels:
                    for seed in [7,42,2026]:
                        noisy=add_gaussian_noise(image,sigma=level,seed=seed) if (
                            noise=="gaussian") else add_salt_pepper_noise(
                                image,density=level,seed=seed)
                        options={"unprocessed":lambda a:a,"mean":mean_filter_spatial,
                            "gaussian":lambda a:gaussian_filter_spatial(a,3,1.),
                            "median":median_filter_numpy,"max":max_filter_spatial,
                            "min":min_filter_spatial,"midpoint":midpoint_filter_spatial,
                            "alpha_trimmed":alpha_trimmed_mean_filter_numpy}
                        for name,fn in options.items():
                            t=time.perf_counter();output=fn(noisy)
                            restoration.append({**identity,"method":name,"noise":noise,
                                "level":level,"seed":seed,"size":3,"mse":compute_mse(image,output),
                                "psnr":compute_psnr(image,output),
                                "runtime_s":time.perf_counter()-t})
                        if seed==42 and level==levels[1]:
                            for size in [3,5,7]:
                                for name,fn in [("mean",mean_filter_spatial),
                                                ("gaussian",gaussian_filter_spatial),
                                                ("median",median_filter_numpy)]:
                                    t=time.perf_counter();o=fn(noisy,ksize=size)
                                    kernels.append({**identity,"method":name,"noise":noise,
                                        "size":size,"seed":seed,"level":level,
                                        "mse":compute_mse(image,o),"psnr":compute_psnr(image,o),
                                        "runtime_s":time.perf_counter()-t})
                            for name,mask_fn in [("ideal",ideal_frequency_mask),
                                ("butterworth",butterworth_frequency_mask),
                                ("gaussian",gaussian_frequency_mask)]:
                                for cutoff in [15,35,70]:
                                    t=time.perf_counter()
                                    output=apply_frequency_mask(noisy,mask_fn(image.shape,cutoff))
                                    frequency.append({**identity,"method":name,"cutoff":cutoff,
                                        "noise":noise,"level":level,"seed":seed,
                                        "mse":compute_mse(image,output),
                                        "psnr":compute_psnr(image,output),
                                        "runtime_s":time.perf_counter()-t})
            enh={"raw":lambda a:a,"negative":apply_negative,"log":apply_log_transform,
                 "gamma_0.6":lambda a:apply_gamma_correction(a,.6),
                 "gamma_1.4":lambda a:apply_gamma_correction(a,1.4),
                 "contrast_stretch":apply_contrast_stretching,
                 "histogram_equalization":histogram_equalization_numpy,"clahe":apply_clahe,
                 "flatten":flatten_illumination,"laplacian_sharpen":apply_laplacian_sharpening,
                 "gradient_sharpen":apply_gradient_sharpening}
            for name,fn in enh.items():
                t=time.perf_counter();o=fn(image)
                # Contrast comparison keeps local threshold fixed and ROI from raw image.
                mask=sauvola_threshold_numpy(o,25,.2,128.)
                if name=="negative":
                    mask=(1-mask).astype(np.uint8)
                mask&=roi
                enhancement.append({**identity,"method":name,**pixel_metrics(mask,gt),
                                     "runtime_s":time.perf_counter()-t})
            methods={"fixed_127":lambda:global_threshold(image),
                "otsu":lambda:otsu_threshold_numpy(image)[1],
                "adaptive_mean":lambda:adaptive_threshold_dark(image,31,8,"mean"),
                "adaptive_gaussian":lambda:adaptive_threshold_dark(image,31,8,"gaussian"),
                "sauvola":lambda:sauvola_threshold_numpy(image),
                "roberts":lambda:roberts_edges(image),
                "prewitt":lambda:prewitt_edges(image),
                "sobel":lambda:sobel_gradients_numpy(image)[2],
                "laplacian":lambda:laplacian_edges(image),
                "log":lambda:log_edges(image),
                "point":lambda:line_point_response(image,"point")}
            masks={}
            for name,fn in methods.items():
                t=time.perf_counter();response=fn()
                if name in ("fixed_127","otsu","adaptive_mean","adaptive_gaussian","sauvola"):
                    mask=response
                else:
                    # Predeclared robust response threshold. Raw edges are boundary evidence,
                    # not filled defect segments, and scores are labelled accordingly.
                    threshold=np.percentile(response[roi>0],99.)
                    mask=(response>threshold).astype(np.uint8)
                mask=mask&roi;masks[name]=mask
                segmentation.append({**identity,"method":name,**pixel_metrics(mask,gt),
                    "runtime_s":time.perf_counter()-t,"representation":
                    "region" if name in ("fixed_127","otsu","adaptive_mean",
                    "adaptive_gaussian","sauvola") else "edge_boundary",
                    "hough_lines":len(detect_lines_hough(mask)) if name=="sobel" else np.nan})
            base=masks["sauvola"]
            for shape,se_type in [("rect",cv2.MORPH_RECT),("ellipse",cv2.MORPH_ELLIPSE),
                                  ("cross",cv2.MORPH_CROSS)]:
                for size in [3,5,7]:
                    se=cv2.getStructuringElement(se_type,(size,size))
                    for method,op in [("erosion",cv2.MORPH_ERODE),
                        ("dilation",cv2.MORPH_DILATE),("opening",cv2.MORPH_OPEN),
                        ("closing",cv2.MORPH_CLOSE)]:
                        t=time.perf_counter()
                        output=cv2.morphologyEx(base,op,se,borderType=cv2.BORDER_CONSTANT)
                        morphology.append({**identity,"method":method,"size":size,"shape":shape,
                            **pixel_metrics(output,gt),"runtime_s":time.perf_counter()-t})
            for scale in [1.,.75,.5,.25]:
                size=(max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale)))
                small=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
                restored=cv2.resize(small,(image.shape[1],image.shape[0]),
                                     interpolation=cv2.INTER_LINEAR)
                r,_=dark_response(restored)
                m=hysteresis_components(r,roi)
                resolutions.append({**identity,"study":"resolution","parameter":scale,
                                     "method":"directional_fixed",**pixel_metrics(m,gt)})
            for levels in [256,64,16,8,4]:
                quant=np.rint(np.rint(image.astype(float)*(levels-1)/255)*255/(levels-1))
                r,_=dark_response(quant.astype(np.uint8));m=hysteresis_components(r,roi)
                resolutions.append({**identity,"study":"gray_levels","parameter":levels,
                                     "method":"directional_fixed",**pixel_metrics(m,gt)})
            print("COURSE STUDIES",i+1,args.n,flush=True)
        for name,rows in [("restoration",restoration),("frequency",frequency),
            ("enhancement",enhancement),("segmentation",segmentation),
            ("morphology",morphology),("resolution_quantization",resolutions),
            ("kernel_size",kernels)]:save(rows,name)
    else:
        cfg=load_config(ROOT/"configs/pipeline_d.yaml")
        rows=[];robust=[]
        changes={"no_roi":{"roi":False},"no_smoothing":{"sigma":0.},
                 "no_hysteresis":{"low_ratio":1.},"no_area_filter":{"min_area":1,
                 "max_area":image_max_area(samples)},"no_relative_normalization":{"relative":False,
                 "high":cfg["v2"]["high"]*200.},
                 "isotropic_background":{"method":"blackhat"}}
        if cfg["v2"].get("engine")=="refined_c":
            changes={"no_restoration":{"restoration":"none"},
                "no_frequency":{"notch":False},"no_enhancement":{"enhancement":"none"},
                "no_roi":{"roi_method":"none"},"opening_3":{"open_size":3},
                "no_hole_fill":{"fill_holes":False},"no_area_filter":{"min_area":1},
                "no_closing":{"close_size":0},"no_hysteresis":{"low_ratio":1.}}
            changes={name:values for name,values in changes.items()
                     if any(cfg["v2"].get(k)!=v for k,v in values.items())}
        for row,image,gt in samples:
            identity={"image_id":row["image_id"],"protocol":"development_tuning"}
            for name,change in {"reference":{},**changes}.items():
                candidate=copy.deepcopy(cfg);candidate["v2"].update(change)
                t=time.perf_counter();o=run_single_image(image,candidate)
                rows.append({**identity,"method":name,"parameters":json.dumps(change),
                             **pixel_metrics(o["mask"],gt),"runtime_s":time.perf_counter()-t})
            for noise,levels in [("gaussian",[5.,15.,30.]),("salt_pepper",[.01,.03,.08])]:
                for level in levels:
                    for seed in [7,42,2026]:
                        noisy=add_gaussian_noise(image,sigma=level,seed=seed) if (
                            noise=="gaussian") else add_salt_pepper_noise(
                                image,density=level,seed=seed)
                        t=time.perf_counter();o=run_single_image(noisy,cfg)
                        robust.append({**identity,"method":"pipeline_d","noise":noise,"level":level,
                            "seed":seed,**pixel_metrics(o["mask"],gt),
                            "runtime_s":time.perf_counter()-t})
        save(rows,"ablations");save(robust,"robustness")
def image_max_area(samples):
    """Return full image area to disable the upper component-size filter."""
    return max(image.size for _,image,_ in samples)
if __name__=="__main__":main()

