"""Run the frozen M4 research candidate without changing the canonical project."""
from pathlib import Path
import argparse,sys,json,hashlib

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canonical',type=Path,required=True,help='Extracted SolarEye_FINAL directory')
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='Output PNG mask, 0/255')
    a=p.parse_args();root=Path(__file__).resolve().parent
    freeze=json.loads((root/'candidate_freeze.json').read_text())
    assert hashlib.sha256((root/'candidate.py').read_bytes()).hexdigest()==freeze['source_sha256'],'Candidate source changed since freeze'
    cfg=a.canonical/'configs/pipeline_d.yaml'
    assert hashlib.sha256(cfg.read_bytes()).hexdigest()==freeze['canonical_D_sha256'],'Wrong canonical D configuration'
    sys.path.insert(0,str(a.canonical.resolve()))
    import cv2
    from src.config import load_config
    from candidate import run
    cv2.setNumThreads(1);image=cv2.imread(str(a.image),cv2.IMREAD_GRAYSCALE)
    if image is None:raise ValueError('Cannot decode input image')
    out=run(image,load_config(cfg)['v2'],freeze['study_candidate'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    assert cv2.imwrite(str(a.output),out['mask']*255)
    print(json.dumps({'output':str(a.output),'shape':list(out['mask'].shape),'candidate':freeze['study_candidate'],
        'runtime_s':out['runtime_s'],'stats':out['stats']},indent=2))

if __name__=='__main__':main()
