"""Measured lossless byte codecs, equivalent-backend speed, and external image-level transfer."""
from __future__ import annotations
import argparse,copy,io,json,struct,time,hashlib,platform
from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy.stats import rankdata
from src.config import load_config
from src.data import load_image
from src.pipeline import run_single_image
from src.packed_masks import pack_mask,unpack_mask
from src.restoration import median_filter_numpy
from src.classical_v2 import median_reflect_library
from experiments.v2_prepare import ROOT,OUT,read_pairs
HEADER=struct.Struct(">4sII")

def auc(labels,scores):
    """Mann-Whitney ROC AUC with average ranks for tied continuous area scores."""
    labels=np.asarray(labels,dtype=int);scores=np.asarray(scores,float)
    n1=int(labels.sum());n0=len(labels)-n1
    if not n1 or not n0:return float("nan")
    ranks=rankdata(scores,method="average")
    return float((ranks[labels==1].sum()-n1*(n1+1)/2)/(n1*n0))

def compression(args,cfg):
    """Measure actual on-disk payload and metadata, including zero-mask outputs."""
    frame=pd.read_csv(OUT/"development_tuning_manifest.csv").sample(32,random_state=42)
    folder=ROOT/"bonus/v2/compressed_masks";folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for row,image,gt in read_pairs(frame,args.data_root):
        result=run_single_image(image,cfg);mask=result["mask"]
        name=Path(row["image_path"]).stem
        for codec in ["uint8","bitpacked","rle","huffman"]:
            enc=[];dec=[];blob=None;decoded=None
            for _ in range(5):
                start=time.perf_counter()
                if codec=="uint8":
                    blob=HEADER.pack(b"SEU1",*mask.shape)+mask.tobytes()
                elif codec=="bitpacked":
                    blob=HEADER.pack(b"SEB1",*mask.shape)+np.packbits(mask.ravel()).tobytes()
                else:blob=pack_mask(mask,codec)
                enc.append(time.perf_counter()-start);start=time.perf_counter()
                if codec=="uint8":
                    decoded=np.frombuffer(blob[HEADER.size:],np.uint8).reshape(mask.shape)
                elif codec=="bitpacked":
                    decoded=np.unpackbits(np.frombuffer(blob[HEADER.size:],np.uint8))[
                        :mask.size].reshape(mask.shape)
                else:decoded=unpack_mask(blob)
                dec.append(time.perf_counter()-start)
                assert np.array_equal(mask,decoded)
            path=folder/f"{name}.{codec}";path.write_bytes(blob)
            assert path.stat().st_size==len(blob)
            payload_bytes=(mask.size if codec=="uint8" else (mask.size+7)//8
                           if codec=="bitpacked" else len(blob)-17 if codec=="rle" else None)
            if codec=="huffman":
                # Header(17), table count(4), payload bits(4), and full variable code table.
                nbits=struct.unpack_from(">I",blob,21)[0]
                payload_bytes=(nbits+7)//8
            records.append({"image_id":row["image_id"],"codec":codec,"pixels":mask.size,
                "foreground_px":int(mask.sum()),"raw_uint8_bytes":mask.nbytes,
                "encoded_file_bytes":len(blob),"payload_bytes":payload_bytes,
                "metadata_header_bytes":len(blob)-payload_bytes,
                "ratio_raw_uint8_over_encoded":mask.nbytes/len(blob),
                "encode_median_s":np.median(enc),"decode_median_s":np.median(dec),
                "exact_roundtrip":True,"trials":5,
                "source_mask_sha256":hashlib.sha256(mask.tobytes()).hexdigest()})
    df=pd.DataFrame(records);df.to_csv(OUT/"compression_actual_bytes.csv",index=False)
    summary=df.groupby("codec").agg(images=("image_id","size"),raw_bytes=("raw_uint8_bytes","sum"),
        file_bytes=("encoded_file_bytes","sum"),header_bytes=("metadata_header_bytes","sum"),
        encode_median_s=("encode_median_s","median"),decode_median_s=("decode_median_s","median"))
    summary["pooled_ratio"]=summary.raw_bytes/summary.file_bytes
    summary.to_csv(OUT/"compression_summary.csv")
    print("COMPRESSION",summary.to_dict("index"),flush=True)

def speed(args,cfg):
    """Randomized paired repeated trials after warmup; exactly equal outputs required."""
    cv2.setNumThreads(1)
    frame=pd.read_csv(OUT/"development_tuning_manifest.csv").sample(16,random_state=2026)
    records=[]
    rng=np.random.default_rng(2026)
    for row,image,_ in read_pairs(frame,args.data_root):
        ref=copy.deepcopy(cfg);ref["v2"]["backend"]="numpy"
        fast=copy.deepcopy(cfg);fast["v2"]["backend"]="opencv"
        a=run_single_image(image,ref);b=run_single_image(image,fast)
        assert np.array_equal(a["mask"],b["mask"]),row["image_id"]
        assert np.array_equal(median_filter_numpy(image),median_reflect_library(image))
        for trial in range(9):
            methods=[("median_numpy",lambda:median_filter_numpy(image)),
                     ("median_opencv",lambda:median_reflect_library(image)),
                     ("pipeline_numpy",lambda:run_single_image(image,ref)["mask"]),
                     ("pipeline_opencv",lambda:run_single_image(image,fast)["mask"])]
            for j in rng.permutation(len(methods)):
                name,fn=methods[j];t=time.perf_counter();value=fn();elapsed=time.perf_counter()-t
                records.append({"image_id":row["image_id"],"method":name,"trial":trial,
                    "runtime_s":elapsed,"output_sha256":hashlib.sha256(value.tobytes()).hexdigest(),
                    "pixel_equivalent":True})
    df=pd.DataFrame(records);df.to_csv(OUT/"speed_trials.csv",index=False)
    paired=df.groupby(["image_id","method"]).runtime_s.median().unstack()
    paired["operation_speedup"]=paired.median_numpy/paired.median_opencv
    paired["full_pipeline_speedup"]=paired.pipeline_numpy/paired.pipeline_opencv
    paired.to_csv(OUT/"speed_per_image.csv")
    summary={key:float(paired[key].median()) for key in paired}
    summary.update({"images":16,"trials_per_image_per_method":9,
        "opencv_threads":1,"equivalence":"np.array_equal on all 16 reference/optimized pairs",
        "final_D_restoration":cfg["v2"].get("restoration"),
        "comparison":"Standalone 3x3 median timing is separate: final D omits median. "
        "Full D compares NumPy statistics/reconstruction with the equivalent OpenCV "
        "backend using identical frozen parameters, not a C-to-D accuracy comparison."})
    (OUT/"speed_summary.json").write_text(json.dumps(summary,indent=2))
    print("SPEED",summary,flush=True)

def external(args,cfg):
    """Evaluate a fixed source-verified ELPV subset without pixel segmentation metrics."""
    manifest=pd.read_csv(OUT/"elpv_sampling_manifest.csv")
    records=[]
    configs={"original_c":load_config(ROOT/"configs/pipeline_c.yaml"),"improved_d":cfg}
    for row in manifest.to_dict("records"):
        image=load_image(Path(args.elpv_root)/Path(row["path"]).name)
        for name,c in configs.items():
            out=run_single_image(image,c)
            records.append({**row,"pipeline":name,"score_area_fraction":out["mask"].mean(),
                "runtime_s":out["runtime_s"],"predicted_pixels":int(out["mask"].sum()),
                "protocol":"external_image_level_transfer","pixel_ground_truth":False})
    df=pd.DataFrame(records);df.to_csv(OUT/"elpv_transfer_per_image.csv",index=False)
    summaries=[]
    for name,g in df.groupby("pipeline"):
        for cell_type,sub in [("all",g),("mono",g[g.type=="mono"]),("poly",g[g.type=="poly"])]:
            target=sub.probability.to_numpy(int);scores=sub.score_area_fraction.to_numpy(float)
            score=auc(target,scores);samples=[]
            rng=np.random.default_rng(42)
            pos=np.flatnonzero(target==1);neg=np.flatnonzero(target==0)
            for _ in range(1000):
                ids=np.r_[rng.choice(pos,len(pos),True),rng.choice(neg,len(neg),True)]
                samples.append(auc(target[ids],scores[ids]))
            summaries.append({"pipeline":name,"type":cell_type,"n":len(sub),
                "positives":int(target.sum()),"roc_auc":score,"ci95_low":np.quantile(samples,.025),
                "ci95_high":np.quantile(samples,.975),"bootstrap_seed":42,
                "pixel_iou":"not defined - no pixel masks",
                "limitation":"No module IDs for clustered uncertainty; stratified subset, "
                "prior archived ELPV evaluation exists; no claim of untouched segmentation testing."})
    pd.DataFrame(summaries).to_csv(OUT/"elpv_transfer_summary.csv",index=False)
    print("ELPV",summaries,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True)
    p.add_argument("--elpv-root",default="../external/elpv")
    p.add_argument("--mode",choices=["compression","speed","external","all"],default="all")
    args=p.parse_args();cfg=load_config(ROOT/"configs/pipeline_d.yaml")
    for name,fn in [("compression",compression),("external",external),("speed",speed)]:
        if args.mode in (name,"all"):fn(args,cfg)
if __name__=="__main__":main()

