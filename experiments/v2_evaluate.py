"""Recompute frozen configurations with per-image evidence and explicit protocol labels."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from src.config import load_config
from src.metrics import segmentation_metrics
from src.pipeline import run_single_image
from experiments.v2_prepare import ROOT,OUT,read_pairs

def pixel_metrics(pred,gt):
    """Return official macro-image metrics and confusion counts, never instance counts."""
    return segmentation_metrics(pred,gt)
def summarize(frame):
    """Compute population SD and distribution statistics separately for each metric."""
    rows=[]
    for (pipeline,protocol),group in frame.groupby(["pipeline","protocol"]):
        for metric in ["iou","dice","precision","recall","f1","false_positive_rate",
                       "false_negative_rate","area_error_px","runtime_s"]:
            x=group[metric].to_numpy(float)
            rows.append({"pipeline":pipeline,"protocol":protocol,"metric":metric,
                         "n":len(x),"mean":x.mean(),"std":x.std(ddof=0),
                         "median":np.median(x),"min":x.min(),"max":x.max(),
                         "q05":np.quantile(x,.05),"q25":np.quantile(x,.25),
                         "q75":np.quantile(x,.75),"q95":np.quantile(x,.95),
                         "zero_count":int((x==0).sum())})
    return pd.DataFrame(rows)
def evaluate(frame,data_root,configs,protocol,dest):
    """Run actual images and write incremental evidence for every frozen configuration."""
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    records=[];timings=[];wall0=time.perf_counter()
    for name,cfg in configs.items():
        rows=[];start=time.perf_counter()
        for i,(row,image,gt) in enumerate(read_pairs(frame,data_root)):
            out=run_single_image(image,cfg)
            record={"image_id":row["image_id"],"pipeline":name,"protocol":protocol,
                    "runtime_s":out["runtime_s"],**pixel_metrics(out["mask"],gt),
                    "predicted_components":out["stats"]["defect_count"],
                    "components_json":json.dumps(out["stats"]["components"])}
            records.append(record);rows.append(record)
            timings.append({"image_id":row["image_id"],"pipeline":name,
                            "protocol":protocol,**out["stage_timings_s"]})
            if (i+1)%100==0: print(name,i+1,round(time.perf_counter()-start,1),flush=True)
        pd.DataFrame(rows).to_csv(dest/f"{name}_per_image.csv",index=False)
        print("COMPLETED",name,len(rows),"IoU",np.mean([r["iou"] for r in rows]),
              "wall_s",time.perf_counter()-start,flush=True)
    result=pd.DataFrame(records);result.to_csv(dest/"all_per_image.csv",index=False)
    summarize(result).to_csv(dest/"summary.csv",index=False)
    pd.DataFrame(timings).to_csv(dest/"stage_timings.csv",index=False)
    (dest/"execution.json").write_text(json.dumps({"protocol":protocol,
        "wall_s":time.perf_counter()-wall0,"images":len(frame),
        "operator":"AI-assisted execution for team review","count_error":
        "not reported: MSPS supplies semantic masks, not validated instance counts"},indent=2))
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--manifest",default="data/splits/test_manifest.csv")
    parser.add_argument("--protocol",default="legacy_test_reproduction")
    parser.add_argument("--pipelines",nargs="+",default=[
        "baseline_0","baseline_1","pipeline_a","pipeline_b","pipeline_c"])
    parser.add_argument("--out",default="experiments/v2/original_test_reproduction")
    args=parser.parse_args()
    configs={name:load_config(ROOT/f"configs/{name}.yaml") for name in args.pipelines}
    evaluate(pd.read_csv(ROOT/args.manifest),args.data_root,configs,args.protocol,ROOT/args.out)
if __name__=="__main__":main()

