import json
from pathlib import Path
from problem3.continuous.src.common import BASE,CACHE,dump
from problem3.src.io import sha256
P=BASE/'phase3'
def run():
    records=[]
    for folder in json.loads((P/'audit/cpu_completion.json').read_text())['paths']:
        r=json.loads((Path(folder)/'meta.json').read_text());p=Path(r['checkpoint']);records.append(dict(kind='cpu',**r,sha256=sha256(p),bytes=p.stat().st_size))
    for f in (P/'audit').glob('*_jobs.json'):
        for r in json.loads(f.read_text()):
            p=Path(r['checkpoint']);records.append(dict(kind='nn',family=f.name.removesuffix('_jobs.json'),**r,sha256=sha256(p),bytes=p.stat().st_size))
    for r in json.loads((P/'audit/compiled_legacy.json').read_text()):records.append(dict(kind='legacy',**r,bytes=Path(r['path']).stat().st_size))
    dump(P/'audit/checkpoint_manifest.json',records);dump(BASE/'final/audit/derived_data_manifest.json',json.loads((CACHE/'data_current.json').read_text()))
if __name__=='__main__':run()
