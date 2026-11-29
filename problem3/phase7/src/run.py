"""Resume this finite study or independently verify its retained artifacts."""
import argparse, os, re, subprocess, sys, time
from pathlib import Path
from .data import P, LOCAL
from problem3.continuous.src.common import dump
from problem3.src.io import sha256

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='verify saved predictions/checkpoints and run tests without fitting')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')
    modules=['validate'] if args.verify else ['experiment_a','matched_transfer','experiment_b','analysis','diagnostics','validate','figures','audit','reports']
    for module in modules:
        start=time.perf_counter()
        subprocess.run([sys.executable,'-m','problem3.phase7.src.'+module],cwd=root,env=env,check=True)
        print(module,'completed',round(time.perf_counter()-start,2),'seconds',flush=True)
    log=LOCAL/'logs/full_tests.log';log.parent.mkdir(exist_ok=True)
    with log.open('w') as output:
        result=subprocess.run([sys.executable,'-m','pytest','problem3','-q'],cwd=root,env=env,stdout=output,stderr=subprocess.STDOUT)
    content=log.read_text();print(content,flush=True)
    found=re.search(r'(\d+) passed',content)
    dump(P/'audit/tests.json',dict(command=[sys.executable,'-m','pytest','problem3','-q'],exit_code=result.returncode,passed=int(found.group(1)) if found else None,log=str(log),log_sha256=sha256(log)))
    result.check_returncode()

if __name__=='__main__':run()
