"""Fixed supplementary reference-plan audit. Run from repository root."""
import csv,hashlib,json,platform,subprocess
from pathlib import Path
import numpy as np
from .statistics import bootstrap,coefficients,increments,aligned_points,overlap_groups,trend
from ..signal_fidelity.run import load_heats

ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent;OUT=HERE/'results'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator="\n");w.writeheader()
        for r in rows:w.writerow({k:('' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in r.items()})


def read_csv(path):return list(csv.DictReader(path.open()))


def protected():
    files=subprocess.check_output(['git','ls-files','-z','problem1','problem2'],text=True).split('\0')
    return {p:sha(ROOT/p) for p in files if p and (ROOT/p).is_file() and not p.startswith('problem2/research/reference_relations/')}


def main():
    OUT.mkdir(exist_ok=True);cfg=json.loads((HERE/'config.json').read_text())
    lock=OUT/'protocol_lock.json'
    if lock.exists():assert json.loads(lock.read_text())==cfg,'protocol changed; stop rather than tune silently'
    else:write_json(lock,cfg)
    before=protected();heats,manifest=load_heats();write_json(OUT/'input_manifest.json',manifest)
    write_json(OUT/'effective_config.json',cfg)
    for f in ['problem2/src/q2_pipeline.py','problem2/src/q2_pipeline_v2.py','problem2/src/delay_v2.py','problem2/final/reports/问题二_中文论文_正式章节版.md']:
        assert subprocess.check_output(['git','show',cfg['baseline_commit']+':'+f])==(ROOT/f).read_bytes(),f
    header_path=ROOT/'problem2/research/measurement_chain/results/raw_headers.json'
    headers=json.loads(header_path.read_text())
    assert len(headers)==10 and all(not h['independent_time_or_operation_columns'] for h in headers)
    data=[];stats=[];reuse=[];alignment=[];points=[];support=[];rng=np.random.default_rng(cfg['seed'])
    historical=read_csv(ROOT/'problem2/final/relationships/increment_correlations.csv')
    window_review=read_csv(ROOT/'problem2/research/real_event_validation/results/baseline_24_window_review.csv')
    assert len(window_review)==24 and all(r['physical_event_identity']=='uncertain' for r in window_review)
    for d in heats:
        heat=d['heat_id'];t=d['time'];o=d['oxygen_cumulative_clean'];q=d['oxygen_flow'];dt=np.diff(t)
        assert np.all(dt>0) and np.array_equal(t,(d['sequence']-1)*.5)
        data.append(dict(heat_id=heat,family=heat[:2],samples=len(t),duration_s=float(t[-1]-t[0]),dt_min_s=float(dt.min()),dt_max_s=float(dt.max()),time_basis='sequence times stated 0.5 s; no independent device timestamps',raw_oxygen_negative_increments=int(np.sum(np.diff(d['oxygen_cumulative_raw'])<0)),clean_oxygen_negative_increments=int(np.sum(np.diff(o)<0)),stage_labels_available=False))
        for gas in ['co','co2']:
            for kind in ['instantaneous','cumulative']:
                relation=gas+'_'+kind;y=d[gas+'_clean'] if kind=='instantaneous' else d['total_'+gas+'_emission']
                series=[('levels',0,t,o,y)]
                if kind=='cumulative':
                    series += [('increments',h,*increments(t,o,y,h)) for h in cfg['increment_intervals_s']]
                else:
                    series += [('rates',0,t,q,y)]
                for expression,h,tt,x,yy in series:
                    for block in cfg['bootstrap_block_seconds']:
                        values,meta=bootstrap(tt,x,yy,block,cfg,rng)
                        for transform,v in values.items():
                            stats.append(dict(heat_id=heat,family=heat[:2],relation=relation,expression=expression,interval_s=h,transform=transform,n=len(tt),**meta,**v))
                    if expression=='increments' and h in [.5,5,15]:
                        old=next(r for r in historical if r['heat_id']==heat and r['relation']==relation and float(r['interval_s'])==h)
                        p,s=coefficients(x,yy)
                        assert np.isclose(p,float(old['pearson_r']),atol=1e-10) and np.isclose(s,float(old['spearman_r']),atol=1e-10)
                        reuse.append(dict(heat_id=heat,relation=relation,interval_s=h,pearson_abs_difference=abs(p-float(old['pearson_r'])),spearman_abs_difference=abs(s-float(old['spearman_r'])),passed=True))
            c,delays,gt=aligned_points(d,gas)
            previous=[r for r in window_review if r['heat_id']==heat and r['gas']==gas]
            assert set(zip(c.tolist(),delays.tolist()))=={(int(r['center_index']),float(r['delay_s'])) for r in previous}
            for i,tau,target in zip(c,delays,gt):
                points.append(dict(heat_id=heat,family=heat[:2],gas=gas,center_index=int(i),source_time_s=float(t[i]),delay_s=float(tau),target_time_s=float(target),flow_m3_s=float(q[i]),physical_event_confirmed=False))
            groups=overlap_groups(c)
            for offset in cfg['lag_sensitivity_offsets_s']:
                cc,dd,target=aligned_points(d,gas,offset)
                for kind in ['instantaneous','cumulative']:
                    y=d[gas+'_clean'] if kind=='instantaneous' else d['total_'+gas+'_emission']
                    for aligned in [False,True]:
                        xx=o[cc];yy=np.interp(target if aligned else t[cc],t,y)
                        for transform in ['level','detrended']:
                            if transform=='detrended' and len(cc)>=3:xx1=xx-trend(t[cc],xx);yy1=yy-trend(t[cc],yy)
                            else:xx1=xx;yy1=yy
                            p,s=coefficients(xx1,yy1) if len(cc)>=3 else (None,None)
                            alignment.append(dict(heat_id=heat,family=heat[:2],relation=gas+'_'+kind,lag_offset_s=offset,aligned=aligned,transform=transform,accepted_centers=len(cc),source_overlap_groups=groups,pearson=p,spearman=s,ci_status='not_estimated: selected sparse overlapping centers; no independent event labels',interpretation='within-selected-centers descriptive sensitivity; offsets are not confidence bounds'))
            raw_rate=np.diff(d['oxygen_cumulative_raw'])/dt
            support.append(dict(heat_id=heat,family=heat[:2],gas=gas,accepted_windows=len(c),source_overlap_groups=groups,confirmed_independent_events=0,flow_q10=float(np.quantile(q,.1)),flow_q50=float(np.median(q)),flow_q90=float(np.quantile(q,.9)),flow_min=float(q.min()),flow_max=float(q.max()),flow_cv=float(np.std(q)/np.mean(q)),raw_difference_rate_max=float(raw_rate.max()),accepted_flow_min=float(q[c].min()) if len(c) else None,accepted_flow_max=float(q[c].max()) if len(c) else None,excitation_status='source variability describes reconstructed flow, not confirmed operating plateaus'))
        print('completed heat',heat,flush=True)
    for name,rows in [('data_audit',data),('correlations',stats),('historical_increment_replay',reuse),('aligned_correlations',alignment),('accepted_center_audit',points),('flow_support',support)]:write_csv(OUT/(name+'.csv'),rows)
    event_path=ROOT/'problem2/research/real_event_validation/results/candidate_edges.csv'
    events=read_csv(event_path);confirmed=[e for e in events if e['physical_match_confirmed']=='True']
    assert not confirmed,'new labels require explicit independent-identity audit before this frozen gate can change'
    models=[dict(family=family,gas=gas,model=model,formula=formula,confirmed_independent_events=0,status='not_fitted_insufficient_independent_events',rmse=None,mae=None,parameters=None,loho_error=None) for family in ['6B','6C','all'] for gas in ['co','co2'] for model,formula in cfg['model_candidates'].items()]
    write_csv(OUT/'model_comparison_status.csv',models)
    write_json(OUT/'event_gate.json',dict(candidate_edges=len(events),confirmed_edges=0,confirmed_independent_events=0,models_fitted=0,evidence_path=str(event_path.relative_to(ROOT)),evidence_sha256=sha(event_path),reason='All existing accepted windows and candidate edges lack independently confirmed physical response identities.'))
    write_json(OUT/'data_evidence.json',dict(attachment1_status='same original file renamed; hash matched',headers_path=str(header_path.relative_to(ROOT)),headers_sha256=sha(header_path),reliable_stage_labels=False,recording_time_basis='sequence * 0.5 s',gas_unit='instantaneous volume flow m3/s, not concentration fraction'))
    from .report import report
    from .figures import render
    report(OUT,cfg,stats,alignment,support);render(OUT,cfg,stats,heats,support)
    after=protected();assert before==after,'existing tracked evidence changed'
    for row in manifest:assert sha(ROOT/row['path'])==row['sha256']
    write_json(OUT/'protection_check.json',dict(checked_files=len(before),unchanged=True,baseline=cfg['baseline_commit'],baseline_core_and_manuscript_identical=True))
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix in ['.py','.md'])}|{str((HERE/'config.json').relative_to(ROOT)):sha(HERE/'config.json')}
    outputs=[dict(path=str(p.relative_to(OUT)),sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='provenance.json']
    write_json(OUT/'provenance.json',dict(execution_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),new_source_files_committed_at_execution=False,python=platform.python_version(),source_hashes=sources,outputs=outputs,configuration_sha256=sha(HERE/'config.json')))

if __name__=='__main__':main()
