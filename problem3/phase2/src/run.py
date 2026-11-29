"""Reproduce only Phase 2. Frozen Phase 1 artifacts are never rewritten."""
import json,subprocess,sys,time,platform,importlib.metadata
from .common import P2,ROOT,dump,sha256
from .data import prepare
from .experiment import run as experiment
from .summarize import aggregate
from .figures import run as figures
from .report import run as report
from .validate import validate

def run(resume=False):
    start=time.perf_counter();prepare();experiment(resume);aggregate();figures();report()
    p=subprocess.run([sys.executable,'-m','pytest','-q','problem3/tests','problem3/phase2/tests'],cwd=ROOT,text=True,capture_output=True)
    (P2/'audit/tests.txt').write_text(p.stdout+p.stderr)
    if p.returncode:raise RuntimeError('tests failed; see audit/tests.txt')
    dump(P2/'audit/environment.json',dict(python=platform.python_version(),platform=platform.platform(),packages={s:importlib.metadata.version(s) for s in ['numpy','scipy','pandas','matplotlib','scikit-learn','pytest','Pillow']},seconds=time.perf_counter()-start,resumed=resume,entry='python -m problem3.phase2.src.run'))
    manifest()
    validate()
    manifest()
    print(p.stdout.strip());print('Phase 2 complete; no push or Phase 3 started',flush=True)

def manifest():
    files=[dict(path=str(p.relative_to(P2)),sha256=sha256(p)) for p in sorted(P2.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='output_manifest.json']
    dump(P2/'audit/output_manifest.json',dict(files=files,raw_data_or_fonts_included=False,scope='Phase 2 only'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.resume)
