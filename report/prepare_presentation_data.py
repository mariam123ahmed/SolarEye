"""Derive editable slide values and genuine demo panels from executed project code."""
from pathlib import Path
import json,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,pandas as pd
from src.config import load_config
from src.pipeline import run_single_image
from src.data import load_image,load_mask
from src.metrics import segmentation_metrics
from src.demo_io import overlay,png_bytes,output_archive
from src.frequency import compute_fft_spectrum
OUT=ROOT/'experiments/v2';E=ROOT/'evidence/final';E.mkdir(exist_ok=True)
data={};a=load_image(ROOT/'app/examples/example_4_image.png')
hist,bins=np.histogram(a,bins=32,range=(0,256))
data['histogram']={'categories':[str(int(x)) for x in bins[:-1]],
                   'values':(hist/a.size*100).tolist(),'unit':'percent of image pixels'}
(E/'presentation_raw.png').write_bytes(png_bytes(a))
(E/'presentation_fft.png').write_bytes(png_bytes(compute_fft_spectrum(a)[1]))
r=pd.read_csv(OUT/'restoration_per_image.csv');methods=['unprocessed','mean','gaussian','median']
series=[]
for noise,level,color,label in [('gaussian',15,'#117e86','Gaussian sigma15'),
                               ('salt_pepper',.03,'#e9ad38','Salt and pepper0.03')]:
    sub=r[(r.noise==noise)&np.isclose(r.level,level)].groupby('method').psnr.mean()
    series.append({'name':label,'values':[float(sub[m]) for m in methods],'fill':color})
data['restoration']={'categories':['Noisy input','Mean','Gaussian','Median'],'series':series}
e=pd.read_csv(OUT/'enhancement_per_image.csv').groupby('method').iou.mean()
methods=['raw','histogram_equalization','clahe','flatten','laplacian_sharpen']
data['enhancement']={'categories':['Raw','Histogram EQ','CLAHE','Flatten','Laplacian'],
                      'values':[100*float(e[m]) for m in methods]}
xml=ET.parse(ROOT/'evidence/v2/final_integration_tests.xml').getroot()
data['local_tests']=sum(int(x.attrib.get('tests',0)) for x in xml.iter('testsuite'))
records=[]
for i in range(1,5):
    image=load_image(ROOT/f'app/examples/example_{i}_image.png')
    gt=load_mask(ROOT/f'app/examples/example_{i}_mask.png')
    for name in ['pipeline_c','pipeline_d']:
        result=run_single_image(image,load_config(ROOT/f'configs/{name}.yaml'))
        metric=segmentation_metrics(result['mask'],gt)
        records.append({'example':i,'pipeline':name,**metric,'runtime_s':result['runtime_s'],
            'predicted_regions':result['stats']['defect_count'],
            'protocol':'Previously inspected fixed tuning examples; integration verification'})
        if name=='pipeline_d':
            raw=overlay(image,result['mask'],result['stats']['components'])
            (E/f'demo_example_{i}_overlay.png').write_bytes(png_bytes(raw,True))
            (E/f'demo_example_{i}_outputs.zip').write_bytes(output_archive(image,result,metric))
pd.DataFrame(records).to_csv(E/'demo_examples.csv',index=False)
(ROOT/'report/presentation_data.json').write_text(json.dumps(data,indent=2))
print(json.dumps({'local_tests':data['local_tests'],'real_demo_comparisons':len(records)}))
