"""Independent checks of saved summaries, plotted values, and deliverable links."""
import csv,json,re
from pathlib import Path
from collections import defaultdict
import numpy as np
from .io import ROOT,sha256
from .association import peak_diagnostics
from .io import CONFIG

def run():
    p=ROOT/'problem3';res=p/'results';checks=[]
    def check(name,yes):
        checks.append(dict(check=name,passed=bool(yes)))
        if not yes:raise AssertionError(name)
    def read(name):return list(csv.DictReader((res/(name+'.csv')).open()))
    s=read('heat_statistics');g=read('gas_statistics');peaks=read('association_peaks');curves=read('association_curves')
    check('ten heats / 13589 frames / 1043 repairs / 14805 top codes',len(s)==10 and sum(int(r['n']) for r in s)==13589 and sum(int(r['repairs']) for r in s)==1043 and sum(int(r['saturation']) for r in s)==14805)
    check('4482 gas-windows / 24 accepted, coverage not probability',sum(int(r['q2_windows']) for r in g)==4482 and sum(int(r['q2_accepted']) for r in g)==24)
    curves_by=defaultdict(list)
    for r in curves:curves_by[tuple(r[k] for k in ['heat_id','gas','mode','feature'])].append(r)
    for r in peaks:
        key=tuple(r[k] for k in ['heat_id','gas','mode','feature']);c=curves_by[key];lags=np.array([float(x['lag_s']) for x in c]);values=np.array([float(x['r']) for x in c]);d=peak_diagnostics(values,lags,CONFIG)
        if abs(d['lag_s']-float(r['lag_s']))>1e-12 or abs(d['r']-float(r['r']))>1e-12 or d['status']!=r['status']:raise AssertionError('peak/curve disagreement '+str(key))
    check('540 band/brightness/channel-average peaks match full saved curves',len(peaks)==540)
    with np.load(res/'wavelength_lag_summary.npz') as z:
        check('ten-heat signed median preserved',np.allclose(z['median_r'],np.median(z['heat_r'],axis=0),atol=1e-7,rtol=0))
        check('signed agreement fraction preserved',np.allclose(z['positive_fraction'],(z['heat_r']>0).mean(axis=0),atol=1e-7,rtol=0))
        check('common wavelengths inside both native grids',z['wavelength'].min()>=340.535 and z['wavelength'].max()<=1023.303)
    manifests=json.loads((p/'figures/index.json').read_text())
    check('six figure groups',len(manifests)==6)
    for r in manifests:
        for ext in ['png','svg','pdf']:check(r['id']+'.'+ext,(p/'figures'/(r['id']+'.'+ext)).is_file())
        svg=(p/'figures'/(r['id']+'.svg')).read_text();check(r['id']+' SVG Times New Roman editable text','Times New Roman' in svg and '<text' in svg)
        check(r['id']+' editable vector marks without embedded raster','<image' not in svg)
    for doc in [p/'README.md',*(p/'reports').glob('*.md'),*(p/'references').glob('*.md')]:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if '://' in target or target.startswith('#'):continue
            check(str(doc.relative_to(p))+' -> '+target,(doc.parent/target.split('#')[0]).exists())
    (p/'audit/numeric_acceptance.json').write_text(json.dumps(dict(checks=checks,all_passed=True,training_performed=False),indent=2,ensure_ascii=False)+'\n')
    return len(checks)

if __name__=='__main__':print(run(),'checks passed')
