"""Verify a checked-out repository against the canonical file manifest."""
from pathlib import Path
import argparse,csv,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--repo',default='.');a=p.parse_args();r=Path(a.repo).resolve()
rows=list(csv.DictReader((r/'FILE_MANIFEST_SHA256.csv').open(newline='',encoding='utf-8')))
bad=[]
for row in rows:
 f=r/row['path']
 if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=row['sha256']:bad.append(row['path'])
allowed={row['path'] for row in rows}|{'FILE_MANIFEST_SHA256.csv'}
extra=[p.relative_to(r).as_posix() for p in r.rglob('*') if p.is_file()
 and not {'.git','__pycache__','.pytest_cache'}.intersection(p.relative_to(r).parts)
 and p.suffix!='.pyc' and p.relative_to(r).as_posix() not in allowed]
assert not bad and not extra,{'hash_mismatch_or_missing':bad,'unexpected_files':extra}
print(json.dumps({'status':'passed','hashed_files':len(rows),'unexpected_files':0}))
