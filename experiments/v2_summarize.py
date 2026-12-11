"""Validate actual evidence and compute every report and presentation number."""
from __future__ import annotations
import json,hashlib,sys,platform
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
from experiments.v2_prepare import ROOT,OUT

def main():
    """Build shared factual data and traceability, without manually typed result values."""
    data={"generated_at_utc":datetime.now(timezone.utc).isoformat(),"sources":{}}
    protocol=json.loads((OUT/"dataset_protocol.json").read_text());data["dataset"]=protocol
    audit=pd.read_csv(OUT/"dataset_audit.csv")
    data["dataset"]["mean_defect_area_pct"]=float(audit.gt_area_pct.mean())
    data["dataset"]["median_defect_pixels"]=float(audit.gt_pixels.median())
    data["dataset"]["min_defect_pixels"]=int(audit.gt_pixels.min())
    data["dataset"]["max_defect_pixels"]=int(audit.gt_pixels.max())
    data["dataset"]["mean_defect_pixels"]=float(audit.gt_pixels.mean())
    data["dataset"]["polarity_fraction"]=float(
        (audit.defect_mean<audit.background_mean).mean())
    data["dataset"]["all_shapes"]=audit[["height","width"]].drop_duplicates().values.tolist()
    rows=pd.read_csv(OUT/"development_validation/all_per_image.csv")
    assert rows.image_id.nunique()==protocol["validation"]
    expected=set(rows.pipeline.unique())
    assert expected=={"baseline_0","baseline_1","pipeline_a","pipeline_b","pipeline_c","pipeline_d"}
    assert rows[["pipeline","image_id"]].duplicated().sum()==0
    for key in ["iou","dice","precision","recall","f1","false_positive_rate","false_negative_rate"]:
        assert rows[key].between(0,1).all() and rows[key].notna().all(),key
    assert (rows.tp+rows.fp+rows.fn+rows.tn).eq(590*640).all()
    assert np.allclose(rows.dice,rows.f1)
    summary=pd.read_csv(OUT/"development_validation/summary.csv")
    data["validation"]={}
    for name,g in rows.groupby("pipeline"):
        item={"n":len(g),"runtime_sum_s":float(g.runtime_s.sum()),
              "zero_iou_cases":int(g.iou.eq(0).sum()),
              "best_image":g.loc[g.iou.idxmax(),"image_id"],
              "worst_image":g.loc[g.iou.idxmin(),"image_id"]}
        for metric in ["iou","dice","precision","recall","f1",
                       "false_positive_rate","false_negative_rate","runtime_s"]:
            s=summary[(summary.pipeline==name)&(summary.metric==metric)].iloc[0]
            item[metric]={k:float(s[k]) for k in ["mean","std","median","min","max","q05","q95"]}
        data["validation"][name]=item
    joined=rows.pivot(index="image_id",columns="pipeline",values="iou")
    delta=joined.pipeline_d-joined.pipeline_c
    manifest=pd.read_csv(OUT/"development_validation_manifest.csv").set_index("image_id")
    grouped={k:delta.loc[g.index].to_numpy() for k,g in manifest.groupby("group_id")}
    keys=list(grouped);rng=np.random.default_rng(42);boot=[]
    for _ in range(2000):
        chosen=rng.choice(keys,len(keys),replace=True)
        boot.append(np.concatenate([grouped[k] for k in chosen]).mean())
    data["paired_change"]={"mean_iou_delta":float(delta.mean()),
        "median_iou_delta":float(delta.median()),"ci95_low":float(np.quantile(boot,.025)),
        "ci95_high":float(np.quantile(boot,.975)),"cluster_bootstrap_groups":len(keys),
        "replicates":2000,"seed":42,"improved":int((delta>1e-12).sum()),
        "degraded":int((delta< -1e-12).sum()),"tied":int((delta.abs()<=1e-12).sum())}
    legacy=pd.read_csv(OUT/"original_test_reproduction/summary.csv")
    data["legacy_test"]={}
    archived=pd.read_csv(ROOT/"experiments/results/frozen_test_summary.csv")
    for name,g in legacy.groupby("pipeline"):
        iou=g[g.metric=="iou"].iloc[0]
        assert abs(iou["mean"]-archived.set_index("pipeline").loc[name,"mean_iou"])<1e-12
        data["legacy_test"][name]={k:float(iou[k]) for k in ["mean","std","median","min","max"]}
        data["legacy_test"][name]["zero_iou_cases"]=int(iou.zero_count)
    studies={}
    for name in ["restoration","frequency","enhancement","segmentation","morphology",
                 "resolution_quantization","kernel_size","ablations","robustness",
                 "final_resolution_quantization","candidate_screen","ofat_refinement",
                 "full_tuning","refined_c_ofat","refined_c_joint","refined_c_full_tuning",
                 "roi_rest_interactions","final_full_tuning"]:
        p=OUT/f"{name}_per_image.csv"
        if p.exists():studies[name]={"rows":len(pd.read_csv(p)),"source":p.relative_to(ROOT).as_posix()}
    data["studies"]=studies
    for name in ["compression_summary","elpv_transfer_summary"]:
        p=OUT/f"{name}.csv"
        if p.exists():data[name]=pd.read_csv(p).to_dict("records")
    for name in ["speed_summary","pipeline_d_freeze"]:
        p=OUT/f"{name}.json"
        if p.exists():data[name]=json.loads(p.read_text())
    for name in ["legacy_test","development_validation"]:
        p=OUT/f"failure_atlas/{name}/failure_diagnostics.csv"
        if p.exists():
            d=pd.read_csv(p);data[f"failures_{name}"]=d.failure_category.value_counts().to_dict()
    robustness=pd.read_csv(OUT/"robustness_per_image.csv")
    r=robustness.groupby(["noise","level","seed"]).iou.mean().reset_index()
    r=r.groupby(["noise","level"]).iou.agg(["mean","std"]).reset_index()
    data["robustness"]=r.to_dict("records")
    a=pd.read_csv(OUT/"ablations_per_image.csv")
    data["ablations"]=a.groupby("method").iou.agg(["mean","std"]).reset_index().to_dict("records")
    f=pd.read_csv(OUT/"final_resolution_quantization_per_image.csv")
    res=f.groupby(["study","parameter"]).iou.mean().reset_index()
    data["resolution"]=res.to_dict("records")
    data["sources"]={"validation":"experiments/v2/development_validation/all_per_image.csv",
        "legacy":"experiments/v2/original_test_reproduction/summary.csv",
        "paired_change":"Calculated from paired validation rows, grouped by manifest group_id",
        "dataset":"experiments/v2/dataset_audit.csv","bonus":"experiments/v2/*summary*",
        "contributions":"evidence/original_reference/github_commits.json; "
            "evidence/original_reference/live_repository/docs/team_milestones; "
            "evidence/legacy_documentation/TEAM_CONTRIBUTIONS.md"}
    data["evidence_sha256"]={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in OUT.rglob("*") if p.is_file() and p.suffix in (".csv",".json")
        and p.name!="report_data.json"}
    (OUT/"report_data.json").write_text(json.dumps(data,indent=2))
    print(json.dumps({"validation_iou":{k:v["iou"]["mean"] for k,v in data["validation"].items()},
                      "paired_change":data["paired_change"],
                      "evidence_tables":len(data["evidence_sha256"])},indent=2))
if __name__=="__main__":main()

