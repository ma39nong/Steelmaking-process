"""Shared frozen inputs and atomic experiment bookkeeping (no original data writes)."""
from pathlib import Path
import hashlib,json,os,time,tempfile
import numpy as np
from problem3.src.io import ROOT,sha256
BASE=ROOT/'problem3';CACHE=BASE/'research/cache/continuous';CACHE.mkdir(parents=True,exist_ok=True)
HORIZONS=[0,15,30];GASES=['co','co2']

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
def key(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()[:24]
def state(name,status,**details):dump(CACHE/'jobs'/f'{name}.json',dict(status=status,updated_unix=time.time(),**details))
def scope_signature(train):return '-'.join(sorted(train))
def fingerprint_sources():
    records=json.loads((BASE/'audit/source_audit.json').read_text())['records'];out=[]
    for r in records:
        for p,k in [(ROOT/r['raw_path'],'raw_sha256'),(ROOT/f"problem1/final/data/{r['heat_id']}_interface.npz",'q1_sha256'),(ROOT/f"problem2/final/data/{r['heat_id']}_q2_processed.npz",'q2_sha256')]:
            value=sha256(p)
            if value!=r[k]:raise ValueError('frozen input changed: '+str(p))
            out.append(dict(path=str(p.relative_to(ROOT)),sha256=value))
    return out
