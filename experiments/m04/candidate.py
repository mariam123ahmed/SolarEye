"""Additive M4 study operator. Canonical SolarEye files are never edited.

Image-only long dark line exclusion, opening by reconstruction and optional
contrast-qualified thin components. No learned weights or reference masks.
"""
import time
import cv2
import numpy as np
from scipy import ndimage
from src.classical_v2 import refined_features, refine_c_mask, convex_cell_roi
from src.morphology import quantify_defects


def long_dark_lines(image, fraction=.35, dark_ratio=.65, dilation=3):
    """Find continuous dark seams/borders using long axial opening.

    A real long axial crack can also be removed: this is a measured tradeoff.
    Kernel lengths scale with image size, unlike the inherited D parameters.
    """
    smooth=cv2.GaussianBlur(image,(5,5),1.,borderType=cv2.BORDER_REFLECT_101)
    otsu,_=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    dark=(smooth<float(otsu)*dark_ratio).astype(np.uint8)
    h,w=image.shape
    vertical=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((max(15,int(h*fraction)),1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    horizontal=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((1,max(15,int(w*fraction))),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    lines=vertical|horizontal
    if dilation>1:lines=cv2.dilate(lines,np.ones((dilation,dilation),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return lines


def prepare(image,base):
    return refined_features(image,base)


def refine(image,roi,response,base,c):
    """Pure image/response refinement; reference masks never enter this API."""
    roi=roi.copy()
    if c.get('expanded_roi'):
        roi=convex_cell_roi(image,1)
    if c.get('gap_guard'):
        roi&=1-long_dark_lines(image,dark_ratio=c.get('dark_ratio',.65),dilation=c.get('gap_dilation',3))
    if c['mode']=='guard_d':
        return refine_c_mask(response,roi,base),roi
    high=c.get('high',.22)
    support=((response>high)&(roi>0)).astype(np.uint8)
    # Same inherited thin horizontal artifact rule as frozen D.
    n,lab,st,_=cv2.connectedComponentsWithStats(support,8)
    bus=(st[:,cv2.CC_STAT_WIDTH]>=40)&(st[:,cv2.CC_STAT_HEIGHT]<=6)&(st[:,cv2.CC_STAT_WIDTH]/np.maximum(st[:,cv2.CC_STAT_HEIGHT],1)>=8)
    bus[0]=False;support[bus[lab]]=0
    if c['mode']=='reconstruct':
        eroded=cv2.erode(support,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        n,lab,st,_=cv2.connectedComponentsWithStats(support,8)
        has_seed=np.bincount(lab[eroded>0],minlength=n)>0
        keep=has_seed.copy()
        if c.get('thin',True):
            # Confidence and covariance elongation reject isolated texture specks.
            for k in range(1,n):
                if st[k,cv2.CC_STAT_AREA]<12 or st[k,cv2.CC_STAT_AREA]>3000:continue
                x,y,w,h,area=st[k];part=(lab[y:y+h,x:x+w]==k)
                yy,xx=np.nonzero(part)
                cov=np.cov(np.stack([xx,yy]),bias=True)
                eig=np.linalg.eigvalsh(cov)
                elong=np.sqrt((eig[1]+.25)/(eig[0]+.25))
                conf=float(response[y:y+h,x:x+w][part].mean())
                if max(w,h)>=8 and elong>=3 and conf>=high+.06:keep[k]=True
        keep&=st[:,cv2.CC_STAT_AREA]>=c.get('min_area',12);keep[0]=False
        result=keep[lab].astype(np.uint8)
    elif c['mode']=='confidence':
        result=refine_c_mask(response,roi,base)
        n,lab,st,_=cv2.connectedComponentsWithStats(result,8)
        keep=np.ones(n,dtype=bool);keep[0]=False
        for k in range(1,n):
            x,y,w,h,area=st[k];part=lab[y:y+h,x:x+w]==k
            values=response[y:y+h,x:x+w][part]
            if np.quantile(values,.75)<c.get('confidence',.3):keep[k]=False
            # Exclude field-scale thin seam components, not arbitrary large areas.
            if c.get('seam_shape') and (h>image.shape[0]*.35 or w>image.shape[1]*.35) and area/max(w,h)<12:keep[k]=False
        result=keep[lab].astype(np.uint8)
    else:raise ValueError('Unknown study mode')
    if c.get('close',True):result=cv2.morphologyEx(result,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    result=ndimage.binary_fill_holes(result).astype(np.uint8)
    result&=roi
    return result,roi


def candidates():
    rows=[]
    for high in [.20,.24,.28]:
        for guard in [False,True]:rows.append(dict(mode='reconstruct',high=high,gap_guard=guard,thin=True,min_area=12))
    for ratio in [.50,.65,.80]:
        for dilation in [1,5]:rows.append(dict(mode='guard_d',gap_guard=True,dark_ratio=ratio,gap_dilation=dilation))
    for conf in [.27,.33]:
        for variant in ['shape','guard','expanded']:
            rows.append(dict(mode='confidence',confidence=conf,seam_shape=True,gap_guard=variant!='shape',expanded_roi=variant=='expanded'))
    assert len(rows)==18
    return [{'candidate':f'E{i+1:02}',**c} for i,c in enumerate(rows)]


def run(image,base,c):
    if image.dtype!=np.uint8 or image.ndim!=2 or not image.size:raise ValueError('Expected nonempty 2D uint8 image')
    t=time.perf_counter();features=prepare(image,base);pred,roi=refine(image,features[-2],features[-1],base,c)
    stats=quantify_defects(pred,cell_area_px=int(roi.sum()))
    return {'mask':pred,'cell_roi':roi,'response':features[-1],'stats':stats,'runtime_s':time.perf_counter()-t,
        'metadata':{'pipeline':'m4_study_candidate','classical_only':True}}
