"""Apply exactly one reviewed member delta and its documented removals."""
from pathlib import Path,PurePosixPath
import argparse,csv,hashlib,io,json,zipfile
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--package',required=True)
p.add_argument('--member',choices=['Fatma','Fatima','Habiba','Mariam'],required=True)
a=p.parse_args();root=Path(a.repo).resolve();control=Path(__file__).resolve().parents[1]
contract=json.loads((control/'docs/github_uploads/CORRECTED_PACKAGE_CONTRACT.json').read_text())
rows=list(csv.DictReader((control/'docs/github_uploads/FINAL_OWNERSHIP.csv').open(newline='',encoding='utf-8')))
allowed={r['path']:r for r in rows if r['owner']==a.member and r['action'] in ['ADD','UPDATE']}
def sha(data):return hashlib.sha256(data).hexdigest()
def safe(name):
 rel=PurePosixPath(name)
 if rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name:raise ValueError(name)
 q=root.joinpath(*rel.parts);q.resolve().relative_to(root);return q
archive=Path(a.package)
if a.member!='Mariam':assert sha(archive.read_bytes())==contract['unchanged_member_archives'][a.member]['sha256']
with zipfile.ZipFile(archive) as z:
 payload={i.filename:z.read(i) for i in z.infolist() if not i.is_dir()}
assert set(payload)==set(allowed),'Package file set differs from the authoritative ownership manifest'
for name,data in payload.items():
 q=safe(name);row=allowed[name]
 if q.exists():assert sha(q.read_bytes()) in {row['base_sha256'],sha(data)},'Unreviewed existing change: '+name
removals=[r for r in contract['exact_removals'] if r['owner']==a.member]
for r in removals:
 q=safe(r['path'])
 if q.exists():assert sha(q.read_bytes()) in r['allowed_old_sha256'],'Unreviewed removal: '+r['path']
for name,data in payload.items():
 q=safe(name);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(data)
for r in removals:
 q=safe(r['path'])
 if q.exists():q.unlink()
print(json.dumps({'member':a.member,'files_applied':len(payload),'documented_removals':len(removals)}))
