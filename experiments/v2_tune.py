"""Select the classical extension only on grouped development-tuning images."""
from __future__ import annotations
import argparse,copy,json,time,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd,cv2
from src.classical_v2 import dark_response,convex_cell_roi,hysteresis_components
from experiments.v2_prepare import ROOT,OUT,read_pairs
from experiments.v2_evaluate import pixel_metrics

BASE={"method":"directional","size":31,"sigma":.6,"relative":True,"high":.08,
      "low_ratio":.55,"min_area":6,"max_area":6000,"margin":3,
      "roi":True,"restoration":"none","fill_holes":False,"backend":"opencv"}
def score_candidates(samples,candidates,label):
    """Cache image-derived responses within each image; masks never use labels."""
    records=[];start=time.perf_counter()
    for i,(row,image,gt) in enumerate(samples):
        responses={};rois={};restored={"none":image}
        for cid,c in enumerate(candidates):
            key=(c["method"],c["size"],c["sigma"],c["relative"],c["restoration"])
            if c["restoration"] not in restored:
                from src.classical_v2 import median_reflect_library
                restored["median"]=median_reflect_library(image,3)
            work=restored[c["restoration"]]
            if key not in responses:
                responses[key]=dark_response(work,*key[:3],relative=key[3])[0]
            rk=(c["margin"],c["restoration"],c["roi"])
            if rk not in rois:
                rois[rk]=convex_cell_roi(work,c["margin"]) if c["roi"] else np.ones_like(image)
            t=time.perf_counter()
            pred=hysteresis_components(responses[key],rois[rk],high=c["high"],
                low_ratio=c["low_ratio"],min_area=c["min_area"],max_area=c["max_area"])
            if c["fill_holes"]:
                from scipy import ndimage
                pred=ndimage.binary_fill_holes(pred).astype(np.uint8)
            measures=pixel_metrics(pred,gt)
            records.append({"image_id":row["image_id"],"candidate":cid,"study":label,
                            "parameters":json.dumps(c,sort_keys=True),
                            "segmentation_s":time.perf_counter()-t,**measures})
        if (i+1)%40==0:print(label,i+1,len(candidates),"seconds",round(
            time.perf_counter()-start,1),flush=True)
    frame=pd.DataFrame(records);frame.to_csv(OUT/f"{label}_per_image.csv",index=False)
    summary=frame.groupby(["candidate","parameters"]).agg(
        mean_iou=("iou","mean"),std_iou=("iou","std"),median_iou=("iou","median"),
        mean_dice=("dice","mean"),precision=("precision","mean"),recall=("recall","mean"),
        n=("iou","size")).reset_index().sort_values(["mean_iou","candidate"],ascending=[False,True])
    summary.to_csv(OUT/f"{label}_summary.csv",index=False)
    print("BEST",label,summary.iloc[0].to_dict(),flush=True)
    return summary
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--data-root",required=True)
    args=parser.parse_args()
    frame=pd.read_csv(OUT/"development_tuning_manifest.csv")
    subset=frame.sample(min(96,len(frame)),random_state=42)
    subset.to_csv(OUT/"candidate_screening_manifest.csv",index=False)
    samples=list(read_pairs(subset,args.data_root))
    candidates=[]
    # Explicit factorial method screen. Following refinements are OFAT.
    for method in ["directional","blackhat","combined","gaussian"]:
        for size in [17,31,61]:
            for high in [.04,.07,.10,.14,.20]:
                candidates.append({**BASE,"method":method,"size":size,"high":high})
    screen=score_candidates(samples,candidates,"candidate_screen")
    base=json.loads(screen.iloc[0]["parameters"])
    refinements=[base]
    factors={"sigma":[0.,.4,.8,1.2],"margin":[0,1,5,8],
             "min_area":[1,3,12,25,40],"low_ratio":[.35,.55,.75,1.],
             "restoration":["none","median"],"roi":[False,True],
             "fill_holes":[False,True],"max_area":[300,1000,12000]}
    for factor,values in factors.items():
        refinements.extend([{**base,factor:value} for value in values])
    unique=list({json.dumps(c,sort_keys=True):c for c in refinements}.values())
    refine=score_candidates(samples,unique,"ofat_refinement")
    # Re-evaluate top five distinct candidates on every eligible tuning image.
    top=refine.head(5)
    all_samples=list(read_pairs(frame,args.data_root))
    full=score_candidates(all_samples,[json.loads(p) for p in top.parameters],"full_tuning")
    selected=json.loads(full.iloc[0].parameters)
    config={"run_id":"V2-DEV-FROZEN","milestone":"M3","pipeline":"pipeline_d",
            "random_seed":42,"dark_defects":True,"mask_values":[0,1],
            "border_mode":"reflect","v2":selected}
    text=json.dumps(config,indent=2)+"\n"
    (ROOT/"configs/pipeline_d.yaml").write_text(text)
    freeze={"frozen_at_utc":datetime.now(timezone.utc).isoformat(),
            "config_sha256":hashlib.sha256(text.encode()).hexdigest(),
            "selection_protocol":"96-image grouped tuning screen, OFAT refinements, "
            "top 5 on full development tuning; no validation/test selection",
            "selected":selected,"validation_opened_for_selection":False,
            "original_test_previously_inspected":True,"operator":"AI-assisted for team review"}
    (OUT/"pipeline_d_freeze.json").write_text(json.dumps(freeze,indent=2))
    print("FROZEN",json.dumps(freeze),flush=True)
if __name__=="__main__":main()

