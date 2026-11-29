"""Retain exact fit registry, resource observations and local log fingerprints."""
import json,time,shutil,subprocess,collections
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,ROOT,dump
from problem3.src.io import sha256
F=BASE/'final'
def run():
    # Stop only this task's observational monitor; no user process is terminated.
    (CACHE/'stop_monitor').touch();files=[];summary=[];flat=[]
    for kind in ['cpu','nn']:
        records=[]
        for p in sorted((CACHE/kind).glob('*/meta.json')):
            r=json.loads(p.read_text());assert r['status']=='completed';cp=Path(r['checkpoint']);assert cp.exists();records.append(r);files.append(dict(kind=kind,checkpoint=str(cp),sha256=sha256(cp),bytes=cp.stat().st_size,metadata=str(p),metadata_sha256=sha256(p)));flat.append(dict(kind=kind,job_id=r.get('job_id'),train=';'.join(r['train']),validation=r.get('validation'),seed=r.get('seed'),config=json.dumps(r['config'],sort_keys=True),status=r['status'],seconds=r['seconds'],parameters=r.get('parameters'),peak_allocated_bytes=r.get('peak_allocated_bytes'),data_tag=r['data_tag'],checkpoint=str(cp)))
        summary.append(dict(kind=kind,unique_completed_fits=len(records),summed_fit_seconds=sum(r['seconds'] for r in records),max_peak_allocated_bytes=max((r.get('peak_allocated_bytes',0) for r in records),default=0),max_peak_reserved_bytes=max((r.get('peak_reserved_bytes',0) for r in records),default=0),train_counts=dict(collections.Counter(len(r['train']) for r in records))))
    # Archived legacy coefficients are necessary retained inference models, not new fits.
    for p in sorted((CACHE/'compiled_legacy').glob('*.npz')):files.append(dict(kind='inherited_linear',checkpoint=str(p),sha256=sha256(p),bytes=p.stat().st_size))
    dump(F/'audit/checkpoint_manifest.json',dict(files=files,summary=summary,all_status='completed',large_files_git_ignored=True));pd.DataFrame(flat).to_csv(F/'tables/fit_registry.csv',index=False)
    timeline=[json.loads(s) for s in (CACHE/'resource_timeline.jsonl').read_text().splitlines()];gpu=np.array([[float(v) for v in r['gpu'].split(',')] for r in timeline]);budget=json.loads((BASE/'continuous/budget.json').read_text());resource=dict(completion_unix=time.time(),elapsed_since_first_audit_s=time.time()-budget['start_unix'],six_hour_budget_s=21600,monitor_samples=len(timeline),monitor_first_unix=timeline[0]['unix'],monitor_last_unix=timeline[-1]['unix'],peak_system_used_gib=max(r['system_used_bytes'] for r in timeline)/2**30,min_system_available_gib=min(r['system_available_bytes'] for r in timeline)/2**30,gpu_util_mean_percent=float(gpu[:,0].mean()),gpu_util_p95_percent=float(np.quantile(gpu[:,0],.95)),gpu_util_max_percent=float(gpu[:,0].max()),device_peak_memory_mib=float(gpu[:,1].max()),gpu_peak_temperature_c=float(gpu[:,2].max()),gpu_peak_power_w=float(gpu[:,3].max()),device_scope='5-second samples, includes desktop/display and other existing applications; not isolated training-kernel utilization',monitor_covers='Phase3 monitor start through final audit; earlier environment preparation not sampled',training_summary=summary)
    dump(F/'audit/resource_summary.json',resource);dump(F/'audit/hardware_final.json',{c:subprocess.check_output(c.split(),text=True) for c in ['nvidia-smi','free -h','df -h']})
    logdir=CACHE/'logs';logdir.mkdir(exist_ok=True);logs=[]
    for p in sorted(Path('/tmp').glob('q3_*.log')):
        q=logdir/p.name;shutil.copyfile(p,q);logs.append(dict(path=str(q),sha256=sha256(q),bytes=q.stat().st_size))
    q=logdir/'resource_timeline.jsonl';shutil.copyfile(CACHE/'resource_timeline.jsonl',q);logs.append(dict(path=str(q),sha256=sha256(q),bytes=q.stat().st_size));dump(F/'audit/local_log_manifest.json',logs)
    print(json.dumps(resource,indent=2))
if __name__=='__main__':run()
