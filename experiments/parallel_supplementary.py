import os,sys,concurrent.futures,time,json
from pathlib import Path
import numpy as np,pandas as pd,cv2
sys.path.insert(0,os.getcwd())
import experiments.complete_spec_evidence as e
from src.config import load_config
cv2.setNumThreads(1)
root=e.ROOT; out=e.OUT; fig=e.FIG
import tempfile
base=Path(tempfile.mkdtemp(prefix='solar_chunks_'))

def work(task):
    kind,i,rows=task
    cv2.setNumThreads(1)
    e.OUT=base/f'{kind}{i}'/'results';e.FIG=base/f'{kind}{i}'/'figures'
    e.OUT.mkdir(parents=True,exist_ok=True);e.FIG.mkdir(parents=True,exist_ok=True)
    e.load_rows=lambda split: rows
    cfg=load_config(root/'configs/pipeline_c.yaml')
    if kind=='dev':e.dev_studies(cfg,len(rows))
    else:e.test_measurements(cfg)
    print('CHUNK DONE',kind,i,flush=True)
    return kind,i

if __name__=='__main__':
    e.verify_frozen();out.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
    dev=e.load_rows('dev').sample(n=40,random_state=42).sort_values('image_id'); test=e.load_rows('test')
    tasks=[(kind,i,df.iloc[i::4].copy()) for kind,df in [('test',test),('dev',dev)] for i in range(4)]
    from shutil import copy2
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(work,t):t[:2] for t in tasks}
        done={}
        for f in concurrent.futures.as_completed(futures):
            kind,i=f.result();done.setdefault(kind,[]).append(i)
            if len(done[kind])!=4:continue
            dirs=[base/f'{kind}{j}'/'results' for j in range(4)]
            if kind=='test':
                for file in ['test_measurements.csv','test_components.csv','failure_visual_review.csv']:
                    pd.concat([pd.read_csv(d/file) for d in dirs],ignore_index=True).sort_values('rank' if file.startswith('failure') else 'image_id').to_csv(out/file,index=False)
                for j in range(4):
                    for p in (base/f'test{j}'/'figures').glob('*.png'):copy2(p,fig/p.name)
            else:
                dev.to_csv(out/'dev_sample.csv',index=False);copy2(dirs[0]/'ablation_configs.json',out/'ablation_configs.json')
                for name in ['ablations','morphology','resolution_quantization','edges']:
                    frame=pd.concat([pd.read_csv(d/f'{name}_per_image.csv') for d in dirs],ignore_index=True)
                    frame.to_csv(out/f'{name}_per_image.csv',index=False)
                    s=frame.groupby('method').agg(n=('iou','size'),mean_iou=('iou','mean'),std_iou=('iou','std'),runtime_s=('runtime_s','sum')).reset_index()
                    if name=='resolution_quantization':s['retains_90pct_native']=s.mean_iou>=.9*float(s.loc[s.method=='scale_1.0','mean_iou'].iloc[0])
                    s.to_csv(out/f'{name}_summary.csv',index=False)
                for p in (base/'dev0'/'figures').glob('*.png'):copy2(p,fig/p.name)
            print('MERGED',kind,flush=True)
