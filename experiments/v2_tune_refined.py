"""Refine the C family after directional residual candidates failed on tuning data."""
import argparse,json,time,hashlib
from datetime import datetime,timezone
import numpy as np,pandas as pd
from src.classical_v2 import refined_features,refine_c_mask
from src.metrics import segmentation_metrics
from experiments.v2_prepare import ROOT,OUT,read_pairs
BASE={"engine":"refined_c","restoration":"median","notch":True,"dc_radius":8.,
      "half_width":2.5,"enhancement":"flatten_clahe","illum_sigma":35.,"clip_limit":2.,
      "roi_method":"original","border_kernel":13,"margin":3,"window":25,"high":.2,
      "low_ratio":1.,"hysteresis":True,"open_size":3,"close_size":3,"shape":"rect",
      "fill_holes":True,"min_area":40,"max_area":377600,"backend":"opencv"}
FEATURE_KEYS=["restoration","notch","dc_radius","half_width","enhancement","illum_sigma",
              "clip_limit","roi_method","border_kernel","margin","window"]
def score(samples,candidates,name):
    """Score actual tuning images with identical cached upstream features."""
    rows=[];start=time.perf_counter()
    for i,(row,image,gt) in enumerate(samples):
        cache={}
        for j,c in enumerate(candidates):
            key=tuple(c[k] for k in FEATURE_KEYS)
            if key not in cache:cache[key]=refined_features(image,c)[-2:]
            roi,response=cache[key];t=time.perf_counter()
            pred=refine_c_mask(response,roi,c)
            rows.append({"image_id":row["image_id"],"candidate":j,
                "parameters":json.dumps(c,sort_keys=True),**segmentation_metrics(pred,gt),
                "refinement_s":time.perf_counter()-t})
        if (i+1)%24==0:print(name,i+1,len(candidates),round(time.perf_counter()-start,1),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/f"{name}_per_image.csv",index=False)
    summary=frame.groupby(["candidate","parameters"]).agg(mean_iou=("iou","mean"),
        std_iou=("iou","std"),median_iou=("iou","median"),mean_dice=("dice","mean"),
        precision=("precision","mean"),recall=("recall","mean"),n=("iou","size")).reset_index()
    summary=summary.sort_values("mean_iou",ascending=False)
    summary.to_csv(OUT/f"{name}_summary.csv",index=False)
    print("BEST",name,summary.iloc[0].to_dict(),flush=True)
    return summary
def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True);a=p.parse_args()
    frame=pd.read_csv(OUT/"development_tuning_manifest.csv")
    small=pd.read_csv(OUT/"candidate_screening_manifest.csv")
    samples=list(read_pairs(small,a.data_root))
    candidates=[BASE]
    factors={"restoration":["none","gaussian"],"notch":[False],
        "enhancement":["none","flatten_clahe","clahe","contrast_stretch"],
        "roi_method":["convex","none"],"border_kernel":[3,7,19],
        "window":[15,41,61],"high":[.1,.15,.25,.3,.4],
        "open_size":[0],"close_size":[0,5],"shape":["cross"],
        "min_area":[3,10,20,80],"low_ratio":[.5,.75],"fill_holes":[False],
        "half_width":[1.,4.]}
    for key,values in factors.items():candidates.extend([{**BASE,key:v} for v in values])
    s=score(samples,candidates,"refined_c_ofat")
    # Jointly test opening/area/growth/threshold around strongest OFAT feature setting.
    base=json.loads(s.iloc[0].parameters)
    joint=[]
    for opening in [0,3]:
        for area in [3,12,40]:
            for high in [.15,.25,.35]:
                for ratio in [.65,1.]:
                    joint.append({**base,"open_size":opening,"min_area":area,
                                  "high":high,"low_ratio":ratio})
    j=score(samples,joint,"refined_c_joint")
    top=[json.loads(x) for x in j.head(3).parameters]
    top+=[json.loads(x) for x in s.head(2).parameters]
    full=score(list(read_pairs(frame,a.data_root)),top,"refined_c_full_tuning")
    selected=json.loads(full.iloc[0].parameters)
    cfg={"run_id":"V2-DEV-FROZEN","milestone":"M3","pipeline":"pipeline_d","random_seed":42,
         "dark_defects":True,"mask_values":[0,1],"border_mode":"reflect","v2":selected}
    target=ROOT/"configs/pipeline_d.yaml"
    if target.exists():
        (OUT/"rejected_directional_config.json").write_text(target.read_text())
    text=json.dumps(cfg,indent=2)+"\n";target.write_text(text)
    freeze={"frozen_at_utc":datetime.now(timezone.utc).isoformat(),
        "config_sha256":hashlib.sha256(text.encode()).hexdigest(),
        "selection_protocol":"Grouped tuning: OFAT and controlled interactions on 96 images, "
        "top five on all 633 tuning images. Directional-only family rejected.",
        "selected":selected,"validation_opened_for_selection":False,
        "original_test_previously_inspected":True,"operator":"AI-assisted execution"}
    (OUT/"pipeline_d_freeze.json").write_text(json.dumps(freeze,indent=2))
    print("FINAL FROZEN",json.dumps(freeze),flush=True)
if __name__=="__main__":main()

