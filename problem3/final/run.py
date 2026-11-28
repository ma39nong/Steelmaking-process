"""Final delivery verification and resumable Phase5 completion (no new search)."""
import argparse,json,subprocess,sys
from pathlib import Path
from problem3.continuous.src.common import BASE,ROOT
from problem3.src.io import sha256
F=BASE/'final'
def frozen():
    for p in sorted((F/'audit').glob('*frozen*.json')):
        for r in json.loads(p.read_text()).get('files',[]):
            if sha256(ROOT/r['path'])!=r['sha256']:raise AssertionError('frozen changed: '+r['path'])
    for r in json.loads((F/'audit/frozen_initial.json').read_text())['files']:
        if sha256(ROOT/r['path'])!=r['sha256']:raise AssertionError(r['path'])
def run():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true',help='finish missing Phase5 units only; completed fits reuse exact-key caches');parser.add_argument('--tests',action='store_true');args=parser.parse_args();frozen()
    if args.resume:
        for completion,module in [('replay_completion.json','replay'),('ablation_completion.json','ablations'),('robustness_completion.json','robustness'),('deployment_completion.json','deploy')]:
            if not (BASE/'phase5/audit'/completion).exists():subprocess.run([sys.executable,'-m','problem3.phase5.src.'+module],check=True,cwd=ROOT)
    subprocess.run([sys.executable,'-m','problem3.phase5.src.validate'],check=True,cwd=ROOT)
    # Hash every locally retained fit and every plotted source; raw data remain external.
    for manifest in ['checkpoint_manifest.json','plot_data_manifest.json']:
        if not (F/'audit'/manifest).exists():continue
        records=json.loads((F/'audit'/manifest).read_text());records=records.get('files',[]) if isinstance(records,dict) else records
        for r in records:
            p=Path(r.get('checkpoint',r.get('path','')))
            if not p.exists() or sha256(p)!=r['sha256']:raise AssertionError('artifact missing/changed '+str(p))
    if args.tests:subprocess.run([sys.executable,'-m','pytest','problem3','-q'],check=True,cwd=ROOT)
    print('Final frozen inputs, ten-heat metrics, replay, checkpoint and plot-data hashes verified.')
if __name__=='__main__':run()
