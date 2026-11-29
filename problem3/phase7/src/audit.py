"""Index retained checkpoints, completed tasks, environment and resource evidence."""
import collections, datetime, json, platform, shutil, subprocess, sys
from pathlib import Path
import joblib
import pandas as pd
from .data import Inputs, P, LOCAL
from problem3.continuous.src.common import dump
from problem3.src.io import sha256

def run():
    rows=[]
    for folder in sorted((LOCAL/'linear').iterdir()):
        m=json.loads((folder/'meta.json').read_text())
        rows.append(dict(id=m['id'],status=m['status'],origin=m['origin'],role=m['role'],train_heats=';'.join(m['train']),train_count=len(m['train']),config=json.dumps(m['config'],sort_keys=True),data_fingerprint=m['data'],label_sha256=m['label_sha256'],engine=m['engine'],input_dim=m['model_input_dim'],seconds=m['seconds'],checkpoint=m['checkpoint'],checkpoint_sha256=m['checkpoint_sha256']))
    pd.DataFrame(rows).to_csv(P/'audit/fit_registry.csv',index=False)
    corrections=[];contexts=[]
    for phase in ['A','B']:
        for m in json.loads((P/f'audit/{phase}_context_manifest.json').read_text()):
            folder=Path(m['path']);pred=folder/'predictions.npz'
            contexts.append(dict(phase=phase,path=str(folder),status=m['status'],train_heats=';'.join(m['train']),heldout_heats=';'.join(m['heldout']),seconds=m['seconds'],prediction_sha256=sha256(pred)))
            if phase!='B':continue
            models=joblib.load(m['checkpoint'])
            for j,model in enumerate(models['state_models']):corrections.append(dict(context=str(folder),role=m['role'],family='state',column=j,status='completed',train_heats=';'.join(m['train']),checkpoint=m['checkpoint'],checkpoint_sha256=sha256(m['checkpoint'])))
            for name,values in models['models'].items():
                for j,model in enumerate(values):corrections.append(dict(context=str(folder),role=m['role'],family=name,column=j,status='completed' if model is not None else 'skipped',train_heats=';'.join(m['train']),checkpoint=m['checkpoint'],checkpoint_sha256=sha256(m['checkpoint'])))
    pd.DataFrame(corrections).to_csv(P/'audit/B_correction_registry.csv',index=False)
    pd.DataFrame(contexts).to_csv(P/'audit/task_registry.csv',index=False)
    # Preserve actual logs locally; checkpoints, environment and caches stay out of Git.
    logdir=LOCAL/'logs';logdir.mkdir(exist_ok=True)
    for path in sorted(Path('/tmp').glob('q3_phase7*.log')):
        if path.stat().st_size:shutil.copyfile(path,logdir/path.name)
    logs=[dict(path=str(p),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(logdir.glob('*.log'))]
    d=Inputs();summary=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.version,executable=sys.executable,platform=platform.platform(),cpu_workers=4,blas_threads_per_worker=2,gpu_training=False,linear_units=len(rows),linear_origins=dict(collections.Counter(r['origin'] for r in rows)),linear_status=dict(collections.Counter(r['status'] for r in rows)),linear_fit_seconds_sum=sum(r['seconds'] for r in rows),A_contexts=sum(r['phase']=='A' for r in contexts),B_contexts=sum(r['phase']=='B' for r in contexts),A_context_seconds_sum=sum(r['seconds'] for r in contexts if r['phase']=='A'),B_context_seconds_sum=sum(r['seconds'] for r in contexts if r['phase']=='B'),B_state_correction_instances=sum(r['family']=='state' and r['status']=='completed' for r in corrections),B_optical_correction_instances=sum(r['family']!='state' and r['status']=='completed' for r in corrections),B_outer_optical_correction_instances=sum(r['family']!='state' and r['role']=='outer' and r['status']=='completed' for r in corrections),common_source_samples=sum(len(d.z[h]['idx']) for h in d.heats),wavelength_metadata=d.grid_metadata,logs=logs,cache_bytes=sum(p.stat().st_size for p in LOCAL.rglob('*') if p.is_file()),resource_note='CPU only, 4 workers x 2 BLAS threads. Context times are retained build times; summed fits include overlapping work and frozen checkpoint lookup. No GPU allocation or new architecture training. Hardware peak RSS was not sampled during the short fits; no peak-memory estimate is substituted.')
    dump(P/'audit/execution.json',summary)
    packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (P/'configs/environment.txt').write_text(packages)
    print('Phase7 indexed',len(rows),'linear units and',len(corrections),'correction task slots')

if __name__=='__main__':run()
