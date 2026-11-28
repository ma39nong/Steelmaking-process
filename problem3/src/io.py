"""Read and verify frozen sources. Never silently align or overwrite inputs."""
from pathlib import Path
import csv, hashlib, json, subprocess, zipfile, io
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
CACHE = Path.home()/'.cache/apmcm-b'
CONFIG = json.loads((ROOT/'problem3/configs/phase1.json').read_text())

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def frozen_path(which, relative):
    return CACHE/'frozen'/which/relative

def source_rows():
    return list(csv.DictReader(frozen_path('q1','data_manifest.csv').open()))

def load_heat(heat):
    with np.load(ROOT/f'problem1/final/data/{heat}_interface.npz',allow_pickle=False) as z:
        q1={k:z[k] for k in z.files}
    with np.load(ROOT/f'problem2/final/data/{heat}_q2_processed.npz',allow_pickle=False) as z:
        q2={k:z[k] for k in z.files}
    if str(q2['heat_id'])!=heat: raise ValueError('heat identity mismatch')
    validate_axes(q1,q2)
    return q1,q2

def validate_axes(q1,q2):
    t,w=q1['time'],q1['wavelength']
    if not np.array_equal(t,q2['time']): raise ValueError('time axes differ; truncation forbidden')
    if not np.array_equal(t,.5*(q2['sequence']-q2['sequence'][0])): raise ValueError('Sequence/time mismatch')
    if not np.all(np.diff(t)==.5): raise ValueError('nonuniform or duplicate time')
    if not np.all(np.diff(w)>0): raise ValueError('wavelength not increasing')
    if q1['raw'].shape!=(len(t),len(w)): raise ValueError('spectral dimensions')
    for k in ['raw','reconstructed','invalid','valid','quality','quality_grade','statistical_repair','suspected_saturation']:
        if q1[k].shape!=q1['raw'].shape: raise ValueError('mask/array dimension: '+k)
    for k in ['oxygen_cumulative_raw','oxygen_cumulative_clean','oxygen_flow']:
        if q2[k].shape!=t.shape or not np.isfinite(q2[k]).all():raise ValueError('oxygen dimension/finiteness: '+k)
    if np.any(np.diff(q2['oxygen_cumulative_clean'])<0):raise ValueError('oxygen cumulative decrease')
    if np.any(q1['statistical_repair'] != (q1['raw']!=q1['reconstructed'])):raise ValueError('Q1 repair locations differ')
    if not np.array_equal(q1['suspected_saturation'],q1['raw']==65535):raise ValueError('Q1 saturation mask differs')
    metadata=json.loads(str(q2['metadata']))
    for gas in ['co','co2']:
        for k in [gas+'_raw',gas+'_clean','delay_'+gas+'_observed_mask','alignment_valid_mask_'+gas]:
            if q2[k].shape!=t.shape: raise ValueError('gas time dimension: '+k)
        observed=q2[f'delay_{gas}_observed'];valid=q2[f'delay_{gas}_valid_mask']
        if not np.array_equal(np.isfinite(observed),valid):raise ValueError('observed NaN/valid semantics')
        centers=q2[f'delay_{gas}_center_index'];mask=q2[f'delay_{gas}_observed_mask']
        expected=np.zeros(len(t),dtype=bool);expected[centers[valid]]=True
        if not np.array_equal(mask,expected):raise ValueError('window/time mask mapping')
        mapping=q2[f'time_mapping_{gas}'];a=q2[f'alignment_valid_mask_{gas}']
        if np.any(a & ~mask) or np.any(~np.isfinite(mapping[a])): raise ValueError('alignment unsupported')
        if np.any(np.diff(mapping[a])<=0):raise ValueError('alignment not monotonic')
        if metadata[gas+'_coverage']['reliable_window_count']!=int(valid.sum()):raise ValueError('Q2 metadata accepted count')
        if not np.allclose(mapping[mask],t[centers[valid]]+observed[valid],rtol=0,atol=1e-10):raise ValueError('Q2 time mapping inconsistent')
        clean=q2[gas+'_clean'];total=q2['total_'+gas+'_emission']
        expected=np.r_[0,np.cumsum((clean[1:]+clean[:-1])*.5*np.diff(t))]
        if not np.allclose(total,expected,rtol=1e-10,atol=1e-8):raise ValueError('Q2 emission integral inconsistent')
    return True

def metadata_compare(a,b,path=''):
    """Frozen Q2 compare_tree numeric tolerance, preserving keys and strings."""
    diffs=[]
    if isinstance(b,dict):
        if not isinstance(a,dict) or set(a)!=set(b):raise ValueError('metadata keys '+path)
        for k in b:diffs+=metadata_compare(a[k],b[k],path+'/'+k)
    elif isinstance(b,(int,float)) and not isinstance(b,bool):
        if not np.isclose(a,b,rtol=1e-7,atol=1e-8,equal_nan=True):raise ValueError('metadata numeric '+path)
        if a!=b:diffs.append(dict(path=path,local=a,release=b,max_abs_diff=abs(a-b)))
    elif a!=b:raise ValueError('metadata string/boolean '+path)
    return diffs

def raw_xlsb(path):
    from pyxlsb import open_workbook
    with open_workbook(str(path)) as book:
        with book.get_sheet(1) as sheet:
            rows=iter(sheet.rows());headers=[c.v for c in next(rows)]
            arr=np.array([[c.v for c in row] for row in rows],dtype=float)
    return headers,arr

def audit_q1_manifest_aliases():
    """Separate document filename corrections from immutable data identity."""
    archive=ROOT/'problem1/final/delivery/problem1-final-data.zip'
    with zipfile.ZipFile(archive) as z:
        old_bytes=z.read('data_manifest.csv')
    previous=list(csv.DictReader(io.StringIO(old_bytes.decode())))
    current=source_rows()
    old_by={r['heat_id']:r for r in previous};now_by={r['heat_id']:r for r in current}
    if set(old_by)!=set(now_by):raise ValueError('Q1 manifest heat set differs')
    changes=[]
    for heat in old_by:
        a,b=old_by[heat],now_by[heat]
        if set(a)!=set(b):raise ValueError('Q1 manifest schema differs')
        for key in a:
            if a[key]!=b[key]:
                if key!='source_file':raise ValueError('Q1 manifest non-alias change '+heat+' '+key)
                if a['sha256']!=b['sha256']:raise ValueError('Q1 alias has different data identity')
                changes.append(dict(heat_id=heat,field=key,release=a[key],current=b[key],same_raw_sha256=a['sha256']))
    result=dict(current_manifest_sha256=sha256(frozen_path('q1','data_manifest.csv')),release_member_sha256=hashlib.sha256(old_bytes).hexdigest(),heats=10,only_filename_aliases_differ=True,changes=changes)
    (ROOT/'problem3/audit/q1_manifest_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def audit_sources():
    """Byte identity + independent XLSB/NPZ numerical equality + release validation."""
    out=ROOT/'problem3/audit';out.mkdir(exist_ok=True)
    audit_q1_manifest_aliases()
    rel=CACHE/'releases/problem1-final-data-v1'
    mpath=rel/'data_package_manifest.json';manifest=json.loads(mpath.read_text())
    if mpath.read_bytes()!=frozen_path('q1','problem1/final/delivery/data_package_manifest.json').read_bytes():raise ValueError('Q1 release manifest not anchored in frozen Git')
    if (rel/'SHA256SUMS').read_bytes()!=frozen_path('q1','problem1/final/delivery/SHA256SUMS').read_bytes():raise ValueError('Q1 release checksums not anchored in frozen Git')
    expected={r['path']:r['sha256'] for r in manifest['files']}
    sums={s.split()[1]:s.split()[0] for s in (rel/'SHA256SUMS').read_text().splitlines()}
    if sha256(mpath)!=sums[mpath.name]:raise ValueError('Q1 release manifest hash')
    archive=ROOT/'problem1/final/delivery/problem1-final-data.zip'
    if sha256(archive)!=sums[archive.name]:raise ValueError('Q1 release ZIP hash')
    with zipfile.ZipFile(archive) as z:
        internal=json.loads(z.read('problem1/final/delivery/data_package_manifest.json'))
        if internal!=manifest:raise ValueError('Q1 internal/external manifest differs')
        for r in manifest['files']:
            if hashlib.sha256(z.read(r['path'])).hexdigest()!=r['sha256']:raise ValueError('Q1 ZIP payload differs: '+r['path'])
    q2zip=CACHE/'releases/problem2-final-data/Steelmaking-process-q2-final-data.zip'
    expected_q2=(q2zip.with_suffix('.SHA256')).read_text().split()[0]
    if sha256(q2zip)!=expected_q2: raise ValueError('Q2 release archive hash')
    records=[];issues=[];field_checks=[];metadata_diffs=[]
    frozen_inputs=json.loads(frozen_path('q2','problem2/final/relationships/input_manifest.json').read_text())
    frozen_hashes={r['path']:r['sha256'] for r in frozen_inputs}
    historical_sha=next(r['sha256'] for r in frozen_inputs if r['role']=='historical_q2_release')
    if sha256(q2zip)!=historical_sha:raise ValueError('Q2 release not anchored in frozen Git input manifest')
    with zipfile.ZipFile(q2zip) as z:
        for row in source_rows():
            heat=row['heat_id'];print('audit',heat,flush=True)
            matches=list((ROOT/'Data').glob('*'+heat+'*.xlsb'))
            if len(matches)!=1:raise ValueError('ambiguous/missing raw file: '+heat)
            raw=matches[0];raw_hash=sha256(raw)
            if raw_hash!=row['sha256']:raise ValueError('authoritative raw hash differs: '+heat)
            a,b=load_heat(heat);header,x=raw_xlsb(raw)
            checks=dict(raw_sequence=np.array_equal(x[:,0],b['sequence']),raw_wavelength=np.array_equal(np.array(header[1:2048],dtype=float),a['wavelength']),raw_spectra=np.array_equal(x[:,1:2048],a['raw']),raw_oxygen=np.array_equal(x[:,-3],b['oxygen_cumulative_raw']),raw_co2=np.array_equal(x[:,-2],b['co2_raw']),raw_co=np.array_equal(x[:,-1],b['co_raw']))
            if not all(checks.values()):raise ValueError('raw/interface numeric mismatch: '+str(checks))
            q1=ROOT/f'problem1/final/data/{heat}_interface.npz';q2=ROOT/f'problem2/final/data/{heat}_q2_processed.npz'
            baseline=ROOT/f'problem2/final/delay_audit/baseline/data/{heat}_q2_processed.npz'
            if sha256(baseline)!=frozen_hashes[str(baseline.relative_to(ROOT))]:raise ValueError('Q2 frozen baseline fingerprint')
            if sha256(q2)!=sha256(baseline):raise ValueError('current Q2 not byte-identical to audited frozen baseline')
            if sha256(q1)!=expected[str(q1.relative_to(ROOT))]:raise ValueError('Q1 NPZ hash mismatch')
            names=[n for n in z.namelist() if n.endswith(heat+'_q2_processed.npz')]
            if len(names)!=1:raise ValueError('Q2 release member missing')
            with np.load(io.BytesIO(z.read(names[0])),allow_pickle=False) as old:
                if set(old.files)!=set(b):raise ValueError('Q2 release field set')
                for k in old.files:
                    if old[k].shape!=b[k].shape or old[k].dtype.kind!=b[k].dtype.kind:raise ValueError('Q2 release shape/dtype differs: '+heat+' '+k)
                    if old[k].dtype.kind in 'fc':equal=np.allclose(old[k],b[k],rtol=0,atol=1e-10,equal_nan=True)
                    elif k=='metadata':
                        md=metadata_compare(json.loads(str(b[k])),json.loads(str(old[k])))
                        metadata_diffs.extend(dict(heat_id=heat,**d) for d in md);equal=True
                    else:equal=np.array_equal(old[k],b[k])
                    if not equal:raise ValueError('Q2 field differs beyond frozen 1e-10 tolerance: '+heat+' '+k)
                    exact=np.array_equal(old[k],b[k],equal_nan=True) if old[k].dtype.kind in 'fc' else bool(np.array_equal(old[k],b[k]))
                    finite=np.isfinite(old[k]) & np.isfinite(b[k]) if old[k].dtype.kind in 'fc' else None
                    delta=float(np.max(np.abs(old[k][finite]-b[k][finite]))) if finite is not None and finite.any() else 0.
                    field_checks.append(dict(heat_id=heat,field=k,local_dtype=str(b[k].dtype),release_dtype=str(old[k].dtype),shape=str(b[k].shape),exact=bool(exact),within_tolerance=bool(equal),max_abs_diff=delta))
            records.append(dict(heat_id=heat,raw_path=str(raw.relative_to(ROOT)),raw_sha256=raw_hash,manifest_source_file=row['source_file'],filename_alias_only=raw.name!=Path(row['source_file']).name,q1_sha256=sha256(q1),q2_sha256=sha256(q2),q2_release_member_sha256=hashlib.sha256(z.read(names[0])).hexdigest(),q2_fields=len(b),raw_checks=checks,sequence_start=float(b['sequence'][0]),sequence_end=float(b['sequence'][-1]),n=len(b['time']),channels=len(a['wavelength']),wavelength_min=float(a['wavelength'][0]),wavelength_max=float(a['wavelength'][-1]),duration=float(b['time'][-1]),process_headers=header[-3:]))
    result=dict(base_commit=subprocess.check_output(['git','rev-parse','origin/main'],text=True).strip(),q1_commit=subprocess.check_output(['git','rev-parse',CONFIG['q1_commit']],text=True).strip(),q2_commit=subprocess.check_output(['git','rev-parse',CONFIG['q2_commit']],text=True).strip(),q1_release_manifest_sha256=sha256(mpath),q1_release_zip_sha256=sha256(archive),q1_payload_files_verified=len(manifest['files']),q2_release_zip_sha256=sha256(q2zip),q1_data_source_commit=manifest['data_source_commit'],q1_packaging_base_commit=manifest['packaging_base_commit'],records=records,issues=issues)
    with (out/'q2_release_field_checks.csv').open('w') as f:
        w=csv.DictWriter(f,field_checks[0].keys(),lineterminator='\n');w.writeheader();w.writerows(field_checks)
    (out/'q2_metadata_differences.json').write_text(json.dumps(metadata_diffs,indent=2)+'\n')
    result['q2_comparison_atol']=1e-10
    result['q2_metadata_tolerance']={'rtol':1e-7,'atol':1e-8,'source':'frozen Q2 delay_audit.compare_tree'}
    result['q2_metadata_max_abs_diff']=max((r['max_abs_diff'] for r in metadata_diffs),default=0)
    result['q2_release_max_abs_diff']=max(r['max_abs_diff'] for r in field_checks)
    (out/'source_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    with (out/'identity.csv').open('w') as f:
        keys=[k for k in records[0] if k not in ['raw_checks','process_headers']];w=csv.DictWriter(f,keys,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(records)
    return result
