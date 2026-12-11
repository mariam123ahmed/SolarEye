"""Verification only. Compare frozen variants and round-trip actual serialized files."""
from pathlib import Path
import sys,struct,tempfile,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,cv2
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.pipeline import run_single_image
from src.config import load_config
from src.data import load_image_mask_pair
from src.metrics import segmentation_metrics
from experiments.v2_prepare import resolve_path
from experiments.m04_improve.compress_final import encode_all,decode
cv2.setNumThreads(1)
cfg=[load_config(root/f'configs/pipeline_{k}.yaml') for k in ['f','f_fast']]
m=root/'experiments/m04_improve'
sizes=pd.read_csv(m/'compression/per_mask_sizes.csv').set_index('image_id')
target=Path(sys.argv[2])
target.mkdir(exist_ok=True,parents=True)
def check(row):
 key=row['image_id']
 a,g=load_image_mask_pair(resolve_path(row['image_path'],sys.argv[1]),resolve_path(row['mask_path'],sys.argv[1]))
 ref,fast=[run_single_image(a,c)['mask'] for c in cfg]
 v=segmentation_metrics(ref,g)
 result=dict(image_id=key,mask_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),different_pixels=np.count_nonzero(ref!=fast),count_mismatch=sum(v[k]!=row[k] for k in ['tp','fp','fn','tn']))
 if key in sizes.index:
  with tempfile.TemporaryDirectory() as d:
   for fmt,buf in encode_all(ref).items():
    path=Path(d)/fmt;path.write_bytes(buf);b=path.read_bytes()
    assert np.array_equal(decode(fmt,b,ref.shape),ref)
    if fmt in ['uint8','bitpacked']:
     assert struct.unpack_from('>4sII',b)==(b'SEU1' if fmt=='uint8' else b'SEB1',*ref.shape)
    if fmt in ['rle','huffman']:
     magic,h,w,first,n=struct.unpack_from('>4sIIBI',b)
     assert (h,w)==ref.shape and first in [0,1]
     if fmt=='rle':assert magic==b'SER1' and len(b)==17+4*n
     else:
      assert magic==b'SEH1'
      entries,bits=struct.unpack_from('>II',b,17);pos=25
      for _ in range(entries):
       _,width=struct.unpack_from('>IH',b,pos);pos+=6+(width+7)//8
      assert len(b)==pos+(bits+7)//8
      result['huffman_header']=pos
    result[fmt+'_bytes']=path.stat().st_size
    result[fmt+'_diff']=len(b)-int(sizes.loc[key,fmt+'_bytes'])
 return result
for tag,manifest in [('validation_f','experiments/v2/development_validation_manifest.csv'),('official_test_f','data/splits/test_manifest.csv')]:
 frame=pd.read_csv(root/manifest).merge(pd.read_csv(m/tag/'all_per_image.csv'),on='image_id',validate='1:1')
 assert len(frame)==(276 if tag=='validation_f' else 503)
 with ThreadPoolExecutor(max_workers=3) as pool:
  rows=[]
  for res in pool.map(check,frame.to_dict('records')):
   rows.append(res)
   if len(rows)%50==0:print(tag,len(rows),flush=True)
 df=pd.DataFrame(rows);df.to_csv(target/(tag+'.csv'),index=False)
 print(df.sum(numeric_only=True),flush=True)

