"""Isolated output paths, fingerprints, and frozen-source guards."""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[4]
P=ROOT/'problem3/research/reference_supplement'
CACHE=ROOT/'problem3/research/cache/reference_supplement'
BASE='0aa440b883ee87a67dfd907769c2a03d106bdab8'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def baseline():
    files=subprocess.check_output(['git','ls-tree','-r','--name-only','-z',BASE],cwd=ROOT).decode().split('\0')
    existing={s:sha(ROOT/s) for s in files if s and (ROOT/s).is_file()}
    dump(P/'audit/frozen_before.json',{'base':BASE,'files':existing})
    return existing
def verify_frozen():
    a=json.loads((P/'audit/frozen_before.json').read_text())['files']
    changed=[s for s,v in a.items() if not (ROOT/s).exists() or sha(ROOT/s)!=v]
    if changed:raise AssertionError('Frozen files changed: '+repr(changed))
    return len(a)
