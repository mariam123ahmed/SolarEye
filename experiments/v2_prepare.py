"""Audit original pairs and create grouped development subsets without changing old splits."""
from __future__ import annotations
import argparse,hashlib,json,re,platform,sys,time,os,tempfile
from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy.spatial.distance import pdist,squareform
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"solareye_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_image_mask_pair

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/v2"
def resolve_path(path, data_root):
    """Map archived relative path to the explicit MSPS extraction root."""
    part=str(path).replace("\\","/").split("data/raw/msps/")[-1]
    return Path(data_root)/part
def read_pairs(frame,data_root):
    """Load aligned pairs only through the project's shared loading function."""
    for row in frame.to_dict("records"):
        image,gt=load_image_mask_pair(resolve_path(row["image_path"],data_root),
                                      resolve_path(row["mask_path"],data_root))
        yield row,image,gt
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",required=True)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]; thumbnails=[]; dhashes=[]
    manifests={k:pd.read_csv(ROOT/f"data/splits/{k}_manifest.csv") for k in ["dev","test"]}
    for split,df in manifests.items():
        for i,(row,image,gt) in enumerate(read_pairs(df,args.data_root)):
            p=resolve_path(row["image_path"],args.data_root)
            digest=hashlib.file_digest(p.open("rb"),"sha256").hexdigest()
            assert digest==row["image_sha256"]
            assert image.shape==gt.shape and set(np.unique(gt))<={0,1}
            stem=p.stem
            group=re.sub(r"_[0-9]+$","",stem)
            small=cv2.resize(image,(32,32),interpolation=cv2.INTER_AREA).astype(float)
            centered=small-small.mean()
            normalized=centered/max(centered.std(),1)
            thumbnails.append(normalized.ravel().astype(np.float32))
            dct=cv2.dct(small.astype(np.float32))[:8,:8].ravel()[1:]
            dhashes.append(dct>np.median(dct))
            rows.append({**row,"split":split,"group":group,"height":image.shape[0],
                         "width":image.shape[1],"gt_pixels":int(gt.sum()),
                         "gt_area_pct":100*gt.mean(),"min":int(image.min()),
                         "max":int(image.max()),"mean":image.mean(),"std":image.std(),
                         "defect_mean":image[gt>0].mean() if gt.any() else np.nan,
                         "background_mean":image[gt==0].mean(),
                         "decoded_sha256":hashlib.sha256(image.tobytes()).hexdigest()})
        print("AUDITED",split,len(df),flush=True)
    audit=pd.DataFrame(rows); audit.to_csv(OUT/"dataset_audit.csv",index=False)
    # Conservative screening: hash similarity AND normalized intensity similarity.
    hamming=squareform(pdist(np.array(dhashes),metric="hamming"))*63
    rms=squareform(pdist(np.array(thumbnails),metric="euclidean"))/32
    a,b=np.where(np.triu((hamming<=4)&(rms<=0.12),1))
    near=[{"id_a":audit.iloc[x].image_id,"id_b":audit.iloc[y].image_id,
           "split_a":audit.iloc[x].split,"split_b":audit.iloc[y].split,
           "phash_distance":hamming[x,y],"normalized_rmse":rms[x,y]} for x,y in zip(a,b)]
    pd.DataFrame(near,columns=["id_a","id_b","split_a","split_b",
                              "phash_distance","normalized_rmse"]).to_csv(
                                  OUT/"near_duplicate_candidates.csv",index=False)
    # Union related filename groups and conservative near-duplicate candidates.
    parent=list(range(len(audit)))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y: parent[max(x,y)]=min(x,y)
    for _,grp in audit.groupby("group"):
        ids=grp.index.tolist()
        for j in ids[1:]: union(ids[0],j)
    for x,y in zip(a,b): union(int(x),int(y))
    for _,grp in audit.groupby("decoded_sha256"):
        ids=grp.index.tolist()
        for j in ids[1:]: union(ids[0],j)
    audit["group_id"]=[f"G{find(i):04}" for i in range(len(audit))]
    cross=set(audit[audit.split=="dev"].group_id)&set(audit[audit.split=="test"].group_id)
    eligible=audit[(audit.split=="dev")&~audit.group_id.isin(cross)].copy()
    groups=np.array(sorted(eligible.group_id.unique()))
    rng=np.random.default_rng(20261204); rng.shuffle(groups)
    validation_groups=set(groups[:max(1,round(0.3*len(groups)))])
    eligible["protocol_subset"]=np.where(eligible.group_id.isin(validation_groups),
                                        "development_validation","development_tuning")
    for tag,df in eligible.groupby("protocol_subset"):
        df.to_csv(OUT/f"{tag}_manifest.csv",index=False)
    audit.to_csv(OUT/"dataset_audit.csv",index=False)
    summary={"images":len(audit),"dev":len(manifests["dev"]),
             "legacy_test":len(manifests["test"]),
             "exact_duplicate_files":int(audit.image_sha256.duplicated().sum()),
             "decoded_duplicates":int(audit.decoded_sha256.duplicated().sum()),
             "related_groups_across_original_splits":len(cross),
             "excluded_dev_images_due_to_related_test_groups":int(
                 ((audit.split=="dev")&audit.group_id.isin(cross)).sum()),
             "near_duplicate_screening_pairs":len(near),
             "tuning":int((eligible.protocol_subset=="development_tuning").sum()),
             "validation":int((eligible.protocol_subset=="development_validation").sum()),
             "grouping_rule":"same capture stem before final crop index, exact decoded "
             "duplicate, or pHash<=4 and normalized thumbnail RMSE<=0.12",
             "limitation":"Filename groups are proxies. Original panel IDs are unavailable. "
             "All new validation remains development evidence, not untouched testing.",
             "seed":20261204}
    (OUT/"dataset_protocol.json").write_text(json.dumps(summary,indent=2))
    sample=eligible[eligible.protocol_subset=="development_tuning"].sample(
        min(16,int((eligible.protocol_subset=="development_tuning").sum())),random_state=42)
    fig,axes=plt.subplots(4,4,figsize=(14,14))
    for ax,(row,image,gt) in zip(axes.flat,read_pairs(sample,args.data_root)):
        ax.imshow(image,cmap="gray",vmin=0,vmax=255)
        ax.contour(gt,levels=[.5],colors=["red"],linewidths=.6)
        ax.set_title(Path(row["image_path"]).stem,fontsize=7); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT/"development_samples.png",dpi=150);plt.close(fig)
    (OUT/"environment.json").write_text(json.dumps({
        "python":sys.version,"platform":platform.platform(),"cpu":platform.processor(),
        "numpy":np.__version__,"opencv":cv2.__version__},indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__": main()

