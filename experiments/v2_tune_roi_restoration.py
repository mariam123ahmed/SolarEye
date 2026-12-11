"""Final prespecified tuning interactions: ROI margin with restoration and threshold."""
import argparse,json,time,hashlib
from datetime import datetime,timezone
import pandas as pd
from experiments.v2_tune_refined import BASE,score
from experiments.v2_prepare import ROOT,OUT,read_pairs
def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True);args=p.parse_args()
    frame=pd.read_csv(OUT/"development_tuning_manifest.csv")
    small=pd.read_csv(OUT/"candidate_screening_manifest.csv")
    candidates=[]
    for rest in ["none","median"]:
        for margin in [1,3,5]:
            for high in [.18,.20,.22]:
                for area in [20,40]:
                    candidates.append({**BASE,"restoration":rest,"roi_method":"convex",
                                       "margin":margin,"high":high,"min_area":area})
    saved=OUT/"roi_rest_interactions_per_image.csv"
    summary=OUT/"roi_rest_interactions_summary.csv"
    if saved.exists() and summary.exists():
        previous=pd.read_csv(saved)
        assert len(previous)==len(small)*len(candidates), "Incomplete saved screen"
        assert set(previous.image_id)==set(small.image_id), "Screen manifest differs"
        expected={json.dumps(c,sort_keys=True) for c in candidates}
        assert set(previous.parameters)==expected, "Screen configurations differ"
        assert previous.iou.between(0,1).all(), "Invalid saved metrics"
        screened=pd.read_csv(summary)
        print("REUSED verified completed 96-image interaction screen",flush=True)
    else:
        screened=score(list(read_pairs(small,args.data_root)),candidates,"roi_rest_interactions")
    prior=pd.read_csv(OUT/"refined_c_full_tuning_summary.csv")
    top=[json.loads(x) for x in screened.head(3).parameters]+[json.loads(prior.iloc[0].parameters)]
    full=score(list(read_pairs(frame,args.data_root)),top,"final_full_tuning")
    selected=json.loads(full.iloc[0].parameters)
    cfg={"run_id":"V2-FINAL-FROZEN","milestone":"M4","pipeline":"pipeline_d","random_seed":42,
         "dark_defects":True,"mask_values":[0,1],"border_mode":"reflect","v2":selected}
    target=ROOT/"configs/pipeline_d.yaml"
    old=OUT/"pipeline_d_m03_freeze.json"
    if not old.exists():
        old.write_bytes((OUT/"pipeline_d_freeze.json").read_bytes())
    text=json.dumps(cfg,indent=2)+"\n";target.write_text(text,newline="\n")
    freeze={"frozen_at_utc":datetime.now(timezone.utc).isoformat(),
        "config_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
        "hash_encoding":"SHA256 of exact UTF-8 LF file bytes",
        "selection_protocol":"Grouped tuning only. Initial method screen, C OFAT, "
            "controlled morphology/threshold interactions and ROI/restoration interactions "
            "on 96 images. Final four candidates on all 633 tuning images.",
        "selected":selected,"validation_opened_for_selection":False,
        "original_test_previously_inspected":True,"operator":"AI-assisted execution for team review"}
    (OUT/"pipeline_d_freeze.json").write_text(json.dumps(freeze,indent=2))
    print("FINAL FROZEN",json.dumps(freeze),flush=True)
if __name__=="__main__":main()

