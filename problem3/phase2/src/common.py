from pathlib import Path
import json,csv
from problem3.src.io import ROOT,sha256
P2=ROOT/'problem3/phase2'
CACHE=ROOT/'problem3/research/cache/phase2'
CFG=json.loads((P2/'configs/protocol.json').read_text())

def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write_csv(path,rows):
    if not rows:raise ValueError('empty table '+str(path))
    with path.open('w') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n',extrasaction='raise');w.writeheader();w.writerows(rows)
def read_csv(path):return list(csv.DictReader(path.open()))
