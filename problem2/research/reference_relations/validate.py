"""Read and verify research artifacts; refresh only this directory's manifest."""
import csv,json,subprocess
from pathlib import Path
import numpy as np
from .run import OUT,ROOT,HERE,sha,write_json


def main():
    p=json.loads((OUT/'provenance.json').read_text())
    for f,h in p['source_hashes'].items():assert sha(ROOT/f)==h,f
    for r in p['outputs']:assert sha(OUT/r['path'])==r['sha256'],r['path']
    rows=list(csv.DictReader((OUT/'correlations.csv').open()))
    assert len(rows)==960
    for r in rows:
        for key in ['pearson','spearman']:
            assert -1.000000001<=float(r[key])<=1.000000001
            if r[key+'_low']:
                assert float(r['record_block_equivalents'])>=8
                assert float(r[key+'_low'])<=float(r[key+'_high'])
    reuse=list(csv.DictReader((OUT/'historical_increment_replay.csv').open()))
    assert len(reuse)==60 and all(r['passed']=='True' for r in reuse)
    points=list(csv.DictReader((OUT/'accepted_center_audit.csv').open()))
    assert len(points)==24 and all(r['physical_event_confirmed']=='False' for r in points)
    models=list(csv.DictReader((OUT/'model_comparison_status.csv').open()))
    assert len(models)==18 and all(r['status']=='not_fitted_insufficient_independent_events' and r['rmse']=='' for r in models)
    captions=list(csv.DictReader((OUT/'figure_captions.csv').open()))
    assert len(captions)==4 and len(list((OUT/'figures').iterdir()))==12
    for row in json.loads((OUT/'input_manifest.json').read_text()):assert sha(ROOT/row['path'])==row['sha256']
    reference='problem2/final/reports/问题二_中文论文_正式章节版.md'
    assert subprocess.check_output(['git','show','96aaec9:'+reference])==(ROOT/reference).read_bytes()
    with np.load(ROOT/'problem2/final/delay_audit/baseline/data/6B03205_q2_processed.npz') as z:
        nonzero={gas:int(np.count_nonzero(z[gas+'_raw'])) for gas in ['co','co2']}
        assert all(v>0 for v in nonzero.values())
    check=dict(correlation_rows=len(rows),historical_increment_checks=len(reuse),matched_baseline_centers=len(points),unfitted_model_status_rows=len(models),figure_groups=len(captions),attachment1_raw_gas_nonzero_samples=nonzero,formal_manuscript_identical_to_96aaec9=True,all_checks_pass=True)
    write_json(OUT/'validation.json',check)
    p['post_run_validation_source_sha256']=sha(HERE/'validate.py')
    p['outputs']=[dict(path=str(f.relative_to(OUT)),sha256=sha(f)) for f in sorted(OUT.rglob('*')) if f.is_file() and f.name!='provenance.json']
    write_json(OUT/'provenance.json',p)
    print(json.dumps(check,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
