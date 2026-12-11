"""AI-assisted classical DIP extension for review by the existing package owners.

Integration: Mariam. Enhancement: Fatima. ROI/segmentation/refinement: Habiba.
Restoration parity and reproducible data experiments: Fatma. No learned operators.
"""
from __future__ import annotations
import time
from typing import Any
import cv2
import numpy as np
from scipy import ndimage
from src.morphology import quantify_defects

BORDER=cv2.BORDER_REFLECT_101

def median_reflect_library(image: np.ndarray, ksize: int=3) -> np.ndarray:
    """OpenCV median with explicit reflect-101 padding, matching the NumPy reference."""
    if image.dtype!=np.uint8 or image.ndim!=2 or image.size==0:
        raise ValueError("Expected nonempty 2D uint8 image.")
    if ksize<3 or ksize%2==0:
        raise ValueError("ksize must be odd >=3.")
    p=ksize//2
    padded=cv2.copyMakeBorder(image,p,p,p,p,BORDER)
    return cv2.medianBlur(padded,ksize)[p:-p,p:-p].copy()

def convex_cell_roi(image: np.ndarray, margin: int=3) -> np.ndarray:
    """Find up to two large bright cell regions, fill convex outlines, erode slightly.

    Components are separated before convexification so the central gap stays excluded.
    A uniform image returns its full field (or an empty field when uniformly black).
    """
    if margin<0:
        raise ValueError("margin must be nonnegative.")
    if image.max()==image.min():
        return np.full_like(image,int(image.flat[0]>0))
    smooth=cv2.GaussianBlur(image,(5,5),1.,borderType=BORDER)
    _,bright=cv2.threshold(smooth,0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    count,labels,stats,_=cv2.connectedComponentsWithStats(bright,8)
    indices=sorted(range(1,count),key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)
    roi=np.zeros_like(image)
    for i in indices[:2]:
        if stats[i,cv2.CC_STAT_AREA]<image.size*.05:
            continue
        contours,_=cv2.findContours((labels==i).astype(np.uint8),
                                    cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            cv2.fillConvexPoly(roi,cv2.convexHull(contour),1)
    if margin:
        roi=cv2.erode(roi,np.ones((2*margin+1,2*margin+1),np.uint8),
                      borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return roi

def dark_response(image: np.ndarray, method: str="directional", size: int=31,
                  sigma: float=.6, relative: bool=True) -> tuple[np.ndarray,np.ndarray]:
    """Compute unlearned dark residual with grid-preserving background estimates.

    Horizontal closing fills short anomalies but retains long horizontal cell lines.
    A disk black-hat and a Gaussian residual provide controlled alternatives.
    Responses are float32, nonnegative. Relative response is fraction of background.
    """
    if image.dtype!=np.uint8 or image.ndim!=2 or image.size==0:
        raise ValueError("Expected nonempty 2D uint8 image.")
    if size<3 or size%2==0 or sigma<0:
        raise ValueError("size must be odd >=3 and sigma nonnegative.")
    work=image.astype(np.float32)
    if sigma:
        work=cv2.GaussianBlur(work,(0,0),sigma,borderType=BORDER)
    horizontal=cv2.morphologyEx(work,cv2.MORPH_CLOSE,np.ones((1,size),np.uint8),
                                borderType=BORDER)
    if method=="directional":
        background=horizontal
    elif method=="blackhat":
        se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        background=cv2.morphologyEx(work,cv2.MORPH_CLOSE,se,borderType=BORDER)
    elif method=="combined":
        se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        circular=cv2.morphologyEx(work,cv2.MORPH_CLOSE,se,borderType=BORDER)
        background=np.minimum(horizontal,circular)
    elif method=="gaussian":
        background=cv2.GaussianBlur(work,(0,0),size/3,borderType=BORDER)
    elif method=="tophat":
        inverse=255.-work
        se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        response=cv2.morphologyEx(inverse,cv2.MORPH_TOPHAT,se,borderType=BORDER)
        background=work+response
    else:
        raise ValueError("Unknown residual method.")
    response=np.maximum(background-work,0)
    if relative:
        response=response/np.maximum(background,16.)
    return response.astype(np.float32),np.clip(np.rint(background),0,255).astype(np.uint8)

def reconstruction_numpy(marker: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Eight-neighbor geodesic dilation written in NumPy until a fixed point.

    The outside value is zero and marker must be contained in support.
    A library equivalent is scipy.ndimage.binary_propagation(structure=ones(3,3)).
    """
    mark=np.asarray(marker,dtype=bool);mask=np.asarray(support,dtype=bool)
    if mark.ndim!=2 or mark.shape!=mask.shape or not mark.size:
        raise ValueError("Marker/support must have equal nonempty 2D shapes.")
    if np.any(mark&~mask):
        raise ValueError("Marker must be a subset of support.")
    state=mark.copy()
    while True:
        padded=np.pad(state,1,mode="constant")
        grown=np.logical_or.reduce([padded[y:y+state.shape[0],x:x+state.shape[1]]
                                   for y in range(3) for x in range(3)])&mask
        if np.array_equal(grown,state):
            return grown.astype(np.uint8)
        state=grown

def hysteresis_components(response: np.ndarray, roi: np.ndarray, high: float=.08,
                           low_ratio: float=.55,min_area: int=6,
                           max_area: int=6000,backend: str="opencv") -> np.ndarray:
    """Retain low-threshold connected components containing a high-threshold seed.

    Area filtering preserves thin cracks. No opening is applied in this extension.
    Large saturated regions are excluded as unexplained background artifacts.
    """
    if not 0<low_ratio<=1 or high<=0 or min_area<1 or max_area<min_area:
        raise ValueError("Invalid hysteresis or area thresholds.")
    support=((response>high*low_ratio)&(roi>0)).astype(np.uint8)
    seed=((response>high)&(roi>0))
    if backend=="numpy":
        grown=reconstruction_numpy(seed,support)
        n,lab,stats,_=cv2.connectedComponentsWithStats(grown,8)
        keep=(stats[:,cv2.CC_STAT_AREA]>=min_area)&(stats[:,cv2.CC_STAT_AREA]<=max_area)
    elif backend in ("opencv","scipy"):
        if backend=="scipy":
            grown=ndimage.binary_propagation(seed,mask=support,structure=np.ones((3,3)))
            n,lab,stats,_=cv2.connectedComponentsWithStats(grown.astype(np.uint8),8)
            keep=(stats[:,cv2.CC_STAT_AREA]>=min_area)&(stats[:,cv2.CC_STAT_AREA]<=max_area)
        else:
            n,lab,stats,_=cv2.connectedComponentsWithStats(support,8)
            seed_count=np.bincount(lab[seed],minlength=n)
            keep=(seed_count>0)&(stats[:,cv2.CC_STAT_AREA]>=min_area)
            keep&=stats[:,cv2.CC_STAT_AREA]<=max_area
    else:
        raise ValueError("backend must be opencv, numpy or scipy.")
    keep[0]=False
    return keep[lab].astype(np.uint8)

def run_pipeline_d(image: np.ndarray,config: dict[str,Any]) -> dict[str,Any]:
    """Run frozen classical extension and return the existing pipeline contract."""
    if config.get("v2",{}).get("engine")=="refined_c":
        return run_refined_c(image,config)
    if image.dtype!=np.uint8 or image.ndim!=2 or not image.size:
        raise ValueError("Expected nonempty 2D uint8 image.")
    start=time.perf_counter();timings={};c=config.get("v2",config)
    t=time.perf_counter()
    method=c.get("restoration","none")
    restored=median_reflect_library(image,3) if method=="median" else image.copy()
    if method not in ("none","median"):
        raise ValueError("Unknown restoration setting.")
    timings["restoration"]=time.perf_counter()-t;t=time.perf_counter()
    response,background=dark_response(restored,method=c.get("method","directional"),
        size=int(c.get("size",31)),sigma=float(c.get("sigma",.6)),
        relative=bool(c.get("relative",True)))
    timings["enhancement"]=time.perf_counter()-t;t=time.perf_counter()
    roi=convex_cell_roi(restored,int(c.get("margin",3))) if c.get("roi",True) else (
        np.ones_like(image))
    timings["roi"]=time.perf_counter()-t;t=time.perf_counter()
    high=float(c.get("high",.08));low=float(c.get("low_ratio",.55))
    raw=((response>high*low)&(roi>0)).astype(np.uint8)
    final=hysteresis_components(response,roi,high=high,low_ratio=low,
        min_area=int(c.get("min_area",6)),max_area=int(c.get("max_area",6000)),
        backend=c.get("backend","opencv"))
    if c.get("fill_holes",False):
        final=ndimage.binary_fill_holes(final).astype(np.uint8)
    timings["segmentation_and_morphology"]=time.perf_counter()-t;t=time.perf_counter()
    stats=quantify_defects(final,cell_area_px=int(roi.sum()))
    timings["quantification"]=time.perf_counter()-t
    response_display=np.clip(response*(255. if c.get("relative",True) else 1.),0,255)
    return {"mask":final,"cell_roi":roi,"response":response,
        "stages":{"01_raw_gray":image,"02_restored":restored,"03_background":background,
                  "04_enhanced_response":response_display.astype(np.uint8),
                  "05_cell_roi":roi*255,"06_raw_seg":raw*255,"07_final_refined":final*255},
        "stage_timings_s":timings,"runtime_s":time.perf_counter()-start,"stats":stats,
        "metadata":{"pipeline":"pipeline_d",
                    "protocol":"development-selected classical extension",
                    "ai_assisted":True}}


def sauvola_response_library(image: np.ndarray, window: int=25) -> np.ndarray:
    """Return the critical Sauvola k map with reflect-101 local statistics.

    A dark pixel passes Sauvola(k) iff (mu-I)/(mu*(1-sigma/128)) > k.
    Float64 box filters match the integral-image NumPy reference up to roundoff.
    """
    a=image.astype(np.float64)
    mu=cv2.boxFilter(a,-1,(window,window),borderType=BORDER)
    second=cv2.boxFilter(a*a,-1,(window,window),borderType=BORDER)
    sigma=np.sqrt(np.maximum(second-mu*mu,0))
    denominator=np.maximum(mu*(1-sigma/128.),1e-8)
    return ((mu-a)/denominator).astype(np.float32)


def sauvola_response_numpy(image: np.ndarray, window: int=25) -> np.ndarray:
    """Pure NumPy integral-image reference for the same critical k response."""
    a=image.astype(np.float64);p=window//2
    padded=np.pad(a,p,mode="reflect")
    sums=[]
    for values in [padded,padded*padded]:
        integral=np.pad(values.cumsum(0).cumsum(1),((1,0),(1,0)))
        sums.append((integral[window:,window:]-integral[:-window,window:]
                    -integral[window:,:-window]+integral[:-window,:-window])/(window**2))
    mu,second=sums;sigma=np.sqrt(np.maximum(second-mu*mu,0))
    return ((mu-a)/np.maximum(mu*(1-sigma/128.),1e-8)).astype(np.float32)


def refined_features(image: np.ndarray,c: dict,timings: dict|None=None) -> tuple:
    """Prepare restoration, frequency and enhancement without reference masks."""
    from src.pipeline import _apply_frequency_stage,_apply_enhancement_stage
    from src.segmentation import extract_active_cell_roi
    times={} if timings is None else timings
    t=time.perf_counter();method=c.get("restoration","median")
    if method=="median":
        if c.get("backend","opencv")=="numpy":
            from src.restoration import median_filter_numpy
            restored=median_filter_numpy(image,3)
        else:restored=median_reflect_library(image,3)
    elif method=="gaussian":
        restored=cv2.GaussianBlur(image,(3,3),.6,borderType=BORDER)
    elif method=="none":restored=image.copy()
    else:raise ValueError("Unknown restoration method.")
    times["restoration"]=time.perf_counter()-t;t=time.perf_counter()
    fast=c.get("fast_frontend","off")
    if fast not in ("off","exact","f32"):raise ValueError("Unknown fast_frontend mode.")
    if fast!="off" and c.get("notch",True):
        from src.fast_frontend import notch_filter_rfft
        frequency=notch_filter_rfft(restored,c.get("dc_radius",8.),c.get("half_width",2.5))
    else:
        frequency=_apply_frequency_stage(restored,{"enabled":c.get("notch",True),
            "method":"busbar_notch","dc_radius":c.get("dc_radius",8.),
            "half_width":c.get("half_width",2.5)})
    times["frequency"]=time.perf_counter()-t;t=time.perf_counter()
    if fast=="f32" and c.get("enhancement","flatten_clahe")=="flatten_clahe":
        from src.enhancement import apply_clahe
        from src.fast_frontend import flatten_illumination_f32
        enhanced=apply_clahe(flatten_illumination_f32(frequency,c.get("illum_sigma",35.)),
                             clip_limit=c.get("clip_limit",2.),tile_grid_size=(8,8))
    else:
        enhanced=_apply_enhancement_stage(frequency,{
            "method":c.get("enhancement","flatten_clahe"),
            "illum_sigma":c.get("illum_sigma",35.),"clip_limit":c.get("clip_limit",2.),
            "tile_grid_size":[8,8]})
    times["enhancement"]=time.perf_counter()-t;t=time.perf_counter()
    if c.get("roi_method","original")=="original":
        roi=extract_active_cell_roi(restored,c.get("border_kernel",13),2)
    elif c.get("roi_method")=="convex":roi=convex_cell_roi(restored,c.get("margin",3))
    elif c.get("roi_method")=="none":roi=np.ones_like(image)
    else:raise ValueError("Unknown ROI method.")
    times["roi"]=time.perf_counter()-t;t=time.perf_counter()
    fn=sauvola_response_numpy if c.get("backend")=="numpy" else sauvola_response_library
    response=fn(enhanced,int(c.get("window",25)))
    times["local_statistics"]=time.perf_counter()-t
    return restored,frequency,enhanced,roi,response


def refine_c_mask(response: np.ndarray,roi: np.ndarray,c: dict) -> np.ndarray:
    """Threshold and refine with thin-preserving geodesic growth or optional opening."""
    high=float(c.get("high",.2));low=float(c.get("low_ratio",1.))
    # Suppress horizontal artifacts in the low-threshold support before growth.
    support=((response>high*low)&(roi>0)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(support,8)
    remove=(stats[:,cv2.CC_STAT_WIDTH]>=c.get("busbar_length",40))
    remove&=stats[:,cv2.CC_STAT_HEIGHT]<=c.get("busbar_height",6)
    aspect=stats[:,cv2.CC_STAT_WIDTH]/np.maximum(stats[:,cv2.CC_STAT_HEIGHT],1)
    remove&=aspect>=8
    remove[0]=False
    support[remove[labels]]=0
    seed=(response>high)&(support>0)
    if c.get("hysteresis",True):
        if c.get("backend","opencv")=="numpy":
            support=reconstruction_numpy(seed,support)
        else:
            _,lab,_,_=cv2.connectedComponentsWithStats(support,8)
            valid=np.bincount(lab[seed],minlength=int(lab.max())+1)>0
            valid[0]=False;support=valid[lab].astype(np.uint8)
    shape=cv2.MORPH_CROSS if c.get("shape","rect")=="cross" else cv2.MORPH_RECT
    for key,op in [("open_size",cv2.MORPH_OPEN),("close_size",cv2.MORPH_CLOSE)]:
        size=int(c.get(key,3))
        if size>=3:
            kernel=cv2.getStructuringElement(shape,(size,size))
            support=cv2.morphologyEx(support,op,kernel,borderType=cv2.BORDER_CONSTANT)
    if c.get("fill_holes",True):support=ndimage.binary_fill_holes(support).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(support,8)
    keep=(stats[:,cv2.CC_STAT_AREA]>=c.get("min_area",40))
    keep&=stats[:,cv2.CC_STAT_AREA]<=c.get("max_area",image_area(roi))
    keep[0]=False
    return keep[labels].astype(np.uint8)


def image_area(image: np.ndarray) -> int:
    """Return full field area for optional component bounds."""
    return int(image.size)


def run_refined_c(image: np.ndarray,config: dict) -> dict:
    """Faster C-family extension selected exclusively on development tuning."""
    c=config["v2"];start=time.perf_counter();t=start;timings={}
    restored,freq,enhanced,roi,response=refined_features(image,c,timings)
    t=time.perf_counter();mask=refine_c_mask(response,roi,c)
    timings["segmentation_morphology"]=time.perf_counter()-t;t=time.perf_counter()
    stats=quantify_defects(mask,cell_area_px=int(roi.sum()))
    timings["quantification"]=time.perf_counter()-t
    low=c["high"]*c.get("low_ratio",1.)
    return {"mask":mask,"cell_roi":roi,"response":response,"stats":stats,
        "runtime_s":time.perf_counter()-start,"stage_timings_s":timings,
        "stages":{"01_raw_gray":image,"02_restored":restored,"03_frequency":freq,
        "04_enhanced":enhanced,"05_cell_roi":roi*255,
        "06_raw_seg":((response>low)&(roi>0)).astype(np.uint8)*255,
        "07_final_refined":mask*255},"metadata":{"pipeline":"pipeline_d",
        "engine":"refined_c","ai_assisted":True}}

