"""Byte/pixel audit only. No pipeline evaluation or parameter selection."""
from pathlib import Path
import json, hashlib, csv, time
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parent
cv2.setNumThreads(1)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fingerprint(a):
    small=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    variants=[]; hashes=[]
    for k in range(4):
        v=np.rot90(small,k)
        for w in (v,np.fliplr(v)):
            w=np.ascontiguousarray(w)
            n=(w-w.mean())/max(float(w.std()),1.)
            d=cv2.dct(w)[:8,:8].ravel()[1:]
            variants.append(n.ravel());hashes.append(d>np.median(d))
    return np.asarray(variants),np.asarray(hashes)

def audit_pair(dataset,split,p,q,mask_mode):
    a=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    m=cv2.imread(str(q),cv2.IMREAD_UNCHANGED)
    if a is None or m is None: raise ValueError(f'Unreadable pair {p}')
    if m.ndim==3:
        if not np.array_equal(m[...,0],m[...,1]) or not np.array_equal(m[...,0],m[...,2]):
            raise ValueError(f'Unexpected non-gray mask {q}')
        m=m[...,0]
    if a.shape!=m.shape:raise ValueError(f'Misaligned {p}')
    g=m>=128 if mask_mode=='jpeg128' else (m>0 if mask_mode=='binary' else np.isin(m,[10,11,12,13,14,15,16,17,18,19,20,23,25,26,27,28]))
    local=cv2.dilate(g.astype(np.uint8),np.ones((11,11),np.uint8)).astype(bool)&~g
    opened=cv2.morphologyEx(g.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    dist=cv2.distanceTransform(g.astype(np.uint8),cv2.DIST_L2,5)
    row=dict(dataset=dataset,split=split,image_id=p.relative_to(ROOT/'data').as_posix(),
        image_path=p.relative_to(ROOT).as_posix(),mask_path=q.relative_to(ROOT).as_posix(),
        image_sha256=sha(p),mask_sha256=sha(q),decoded_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
        height=a.shape[0],width=a.shape[1],gt_pixels=int(g.sum()),gt_area_pct=100*float(g.mean()),
        image_mean=float(a.mean()),image_std=float(a.std()),
        defect_mean=float(a[g].mean()) if g.any() else None,
        background_mean=float(a[~g].mean()) if (~g).any() else None,
        local_contrast=float(a[local].mean()-a[g].mean()) if local.any() and g.any() else None,
        opening3_gt_retained=float(opened.sum()/g.sum()) if g.any() else None,
        mean_interior_distance=float(dist[g].mean()) if g.any() else None,
        non_binary_mask_fraction=float(((m!=0)&(m!=255)).mean()) if mask_mode=='jpeg128' else None,
        mask_midgray_fraction=float(((m>32)&(m<224)).mean()) if mask_mode=='jpeg128' else None,
        mask_values=json.dumps(np.unique(m).tolist()),mask_mode=mask_mode)
    return row,a

def near_matches(rows,fs,hs):
    # Compare original against all D4 transforms; accepted only with both tests.
    base=np.asarray(fs)[:,0]; dh=np.asarray(hs)[:,0]
    found={}
    for v in range(8):
        H=cdist(dh,np.asarray(hs)[:,v],metric='hamming')*63
        pairs=np.argwhere(np.triu(H<=4,1))
        for i,j in pairs:
            rmse=float(np.sqrt(np.mean((base[i]-fs[j][v])**2)))
            if rmse<=.12:
                key=(int(i),int(j));value=(float(H[i,j]),rmse,v)
                if key not in found or rmse<found[key][1]:found[key]=value
    return [dict(id_a=rows[i]['image_id'],id_b=rows[j]['image_id'],dataset_a=rows[i]['dataset'],
        dataset_b=rows[j]['dataset'],split_a=rows[i]['split'],split_b=rows[j]['split'],
        phash_distance=h,normalized_rmse=e,transform=v) for (i,j),(h,e,v) in found.items()]

def main():
    out=ROOT/'audit';out.mkdir(exist_ok=True)
    rows=[];fs=[];hs=[]
    for dataset,folder in [('PVEL-S','PVEL_S/PVEL_S'),('SolarCells','SolarCells/SolarCells'),('SolarCells-S','SolarCells_S/SolarCells_S')]:
        for split in ['train','test']:
            d=ROOT/'data/pvel'/folder/split
            ims=sorted((d/'defect').glob('*.jpg')); masks={p.stem.removesuffix('_mask'):p for p in (d/'label').glob('*.jpg')}
            assert len(ims)==len(masks)
            for p in ims:
                r,a=audit_pair(dataset,split,p,masks[p.stem],'jpeg128');rows.append(r)
                f,h=fingerprint(a);fs.append(f);hs.append(h)
            print('audited',dataset,split,len(ims),flush=True)
    # Benchmark audit: all latest-version official test pairs; no training/inference.
    d=ROOT/'data/benchmark/dataset_20221008'
    if (d/'el_images_test').exists():
        for p in sorted((d/'el_images_test').glob('*.png')):
            q=d/'el_masks_test'/p.name
            if q.exists():
                r,a=audit_pair('BenchmarkELimages','test',p,q,'indexed29');rows.append(r)
                f,h=fingerprint(a);fs.append(f);hs.append(h)
    # Recover original MSPS frames solely for new cross-dataset overlap screening.
    old=pd.read_csv(ROOT.parents[1]/'experiments/v2/dataset_audit.csv')
    for r in old.to_dict('records'):
        p=ROOT/'data/msps'/r['image_path'].split('data/raw/msps/')[-1]
        a=cv2.imread(str(p),0);assert a is not None
        rows.append(dict(dataset='MSPS',split=r['split'],image_id=r['image_id'],
            image_sha256=r['image_sha256'],decoded_sha256=r['decoded_sha256'],height=a.shape[0],width=a.shape[1]))
        f,h=fingerprint(a);fs.append(f);hs.append(h)
    for p in sorted((ROOT/'data/benchmark/elpv/images').glob('*.png')):
        a=cv2.imread(str(p),0);rows.append(dict(dataset='ELPV-existing-128',split='previous_bonus',image_id='elpv/'+p.name,
            image_sha256=sha(p),decoded_sha256=hashlib.sha256(a.tobytes()).hexdigest(),height=a.shape[0],width=a.shape[1]))
        f,h=fingerprint(a);fs.append(f);hs.append(h)
    frame=pd.DataFrame(rows);frame.to_csv(out/'dataset_manifest.csv',index=False)
    matches=near_matches(rows,fs,hs)
    pd.DataFrame(matches,columns=['id_a','id_b','dataset_a','dataset_b','split_a','split_b','phash_distance','normalized_rmse','transform']).to_csv(out/'near_duplicates.csv',index=False)
    exact=[]
    for typ in ['image_sha256','decoded_sha256']:
        for value,g in frame.groupby(typ):
            if len(g)>1:exact.append(dict(type=typ,sha256=value,images=g.image_id.tolist(),datasets=g.dataset.tolist(),splits=g.split.tolist()))
    (out/'exact_duplicates.json').write_text(json.dumps(exact,indent=2))
    ext=frame[frame.dataset=='PVEL-S'].copy()
    # Union all image-related candidates. No tuning/external overlap allowed.
    parent={r['image_id']:r['image_id'] for r in rows}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for m in matches:union(m['id_a'],m['id_b'])
    for e in exact:
        for b in e['images'][1:]:union(e['images'][0],b)
    frame['screen_group']=frame.image_id.map(find)
    # Exclude test groups touching any PVEL train or previously seen MSPS/ELPV.
    blocked=set(frame[((frame.dataset=='PVEL-S')&(frame.split=='train'))|frame.dataset.isin(['MSPS','ELPV-existing-128'])].screen_group)
    ext=frame[frame.dataset=='PVEL-S'].copy();ext['evaluation_eligible']=(ext.split=='test')&~ext.screen_group.isin(blocked)
    ext.to_csv(out/'pvel_s_manifest.csv',index=False)
    ext[ext.evaluation_eligible].to_csv(out/'pvel_s_evaluation_manifest.csv',index=False)
    summary={}
    def number(x):
        return float(x) if pd.notna(x) else None
    for (name,split),g in frame[frame.dataset.isin(['PVEL-S','SolarCells','SolarCells-S','BenchmarkELimages'])].groupby(['dataset','split']):
        summary[name+'/'+split]={'n':len(g),'shapes':g.groupby(['height','width']).size().to_dict().__str__(),
            **{c:{'mean':number(g[c].mean()),'median':number(g[c].dropna().median()) if g[c].notna().any() else None,'min':number(g[c].min()),'max':number(g[c].max())} for c in ['gt_pixels','gt_area_pct','local_contrast','opening3_gt_retained','mean_interior_distance','non_binary_mask_fraction','mask_midgray_fraction']},
            'empty_gt':int((g.gt_pixels==0).sum()),'dark_local_fraction':float((g.local_contrast>0).mean())}
    summary['overlap']={'exact_groups':len(exact),'near_pairs':len(matches),'pvel_test_eligible':int(ext.evaluation_eligible.sum()),
        'pvel_test_excluded':int(((ext.split=='test')&~ext.evaluation_eligible).sum()),
        'cross_dataset_near_pairs':[m for m in matches if m['dataset_a']!=m['dataset_b']],
        'decoded_counts':frame.groupby('dataset').size().to_dict(),
        'limitation':'D4 exact/near screening cannot prove module independence; PVEL names are renumbered. Benchmark comparison covers 72 latest official test images and ELPV comparison covers the existing 128-name bonus subset at the pinned current source revision, not their full source collections.'}
    summary['archives']={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in (ROOT/'data').glob('*.zip')}
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    np.savez_compressed(out/'overlap_fingerprints_private.npz',normalized_thumbnails=np.asarray(fs),phashes=np.asarray(hs))
    print(json.dumps(summary['overlap']),flush=True)

if __name__=='__main__':main()
