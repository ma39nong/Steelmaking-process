"""One-command local reproduction from read-only authoritative inputs."""
import json,subprocess
from pathlib import Path
from .io import ROOT,sha256
from .prepare import run as prepare
from .io import audit_sources
from .explore import run as explore
from .figures import run as figures
from .report import run as report
from .validate import run as validate

def main():
    prepare()
    before=audit_sources()
    explore();figures();report()
    count=validate()
    run=subprocess.run([str(Path(__import__('sys').executable)),'-m','pytest','-q','problem3/tests'],cwd=ROOT,text=True,capture_output=True)
    (ROOT/'problem3/audit/test_results.txt').write_text(run.stdout+run.stderr)
    if run.returncode:raise RuntimeError('Phase 1 tests failed; inspect audit/test_results.txt')
    # Detect input mutation without repeating slow XLSB parsing.
    for row in before['records']:
        for path,key in [(ROOT/row['raw_path'],'raw_sha256'),(ROOT/f"problem1/final/data/{row['heat_id']}_interface.npz",'q1_sha256'),(ROOT/f"problem2/final/data/{row['heat_id']}_q2_processed.npz",'q2_sha256')]:
            if sha256(path)!=row[key]:raise AssertionError('frozen input mutated '+str(path))
    generated=[p for d in ['results','figures','reports','configs','src','tests','references'] for p in (ROOT/'problem3'/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    (ROOT/'problem3/audit/output_manifest.json').write_text(json.dumps([dict(path=str(p.relative_to(ROOT)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(generated)],indent=2)+'\n')
    print('Phase 1 complete; numeric checks:',count,'; tests passed; no prediction training; no push')

if __name__=='__main__':main()
