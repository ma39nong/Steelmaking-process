"""Independent artifact, fold-selection, prediction and frozen-file checks."""
import json,re,subprocess
import numpy as np
import pandas as pd
from .common import ROOT,P2,CFG,dump,sha256
from .data import Data
from .experiment import Experiment,FAMILIES,GASES
from .metrics import measure,train_rapid_threshold
from .probes import fit_time
from problem3.src.io import load_heat


def validate():
    checks=[]
    def check(name,ok):
        if not bool(ok):raise AssertionError(name)
        checks.append(name)
    frozen=json.loads((P2/'audit/frozen_phase1.json').read_text())
    for item in frozen['files']:check('frozen:'+item['path'],sha256(ROOT/item['path'])==item['sha256'])
    check('registered protocol unchanged',sha256(P2/'configs/protocol.json')==frozen['protocol_sha256'])
    completion=json.loads((P2/'audit/experiment_completion.json').read_text());d=Data()
    cv=pd.read_csv(P2/'results/inner_validation.csv');metrics=pd.read_csv(P2/'results/outer_metrics.csv');selection=pd.read_csv(P2/'results/selected_policy.csv')
    check('ten complete folds',completion['outer_folds']==10 and set(metrics.outer_test)==set(d.heats) and len(selection)==20)
    check('completion row counts',len(cv)==completion['inner_rows'] and len(metrics)==completion['metric_rows'])
    check('no outer used as inner validation',not (cv.outer_test==cv.validation).any())
    check('each inner candidate has nine whole heats',cv.groupby(['stage','outer_test','gas','family','horizon_s','history','dim','alpha']).validation.nunique().eq(9).all())
    scopes=json.loads((P2/'audit/fit_scope.json').read_text())['fit_sets']
    check('only eight/nine-heat fit sets',all(len(t) in (8,9) and len(set(t))==len(t) for t in scopes))
    count=0
    for h in d.heats:
        train=[x for x in d.heats if x!=h];z=np.load(P2/'results'/f'{h}_predictions.npz');sel=json.loads((P2/'results'/f'{h}_selection.json').read_text());n=len(d.targets[h]['time'])
        check(h+':outer exclusion',sel['training_heats']==train)
        _,original=load_heat(h)
        for k,tau in enumerate(CFG['horizons_s']):
            target_idx=z['source_idx']+int(tau/.5)
            for g,gas in enumerate(GASES):
                for label in ['raw','clean']:check(h+gas+':original target alignment '+str(tau)+label,np.array_equal(d.targets[h]['y_'+label][:,k,g],original[gas+'_'+label][target_idx]))
                check(h+gas+':original outlier mask '+str(tau),np.array_equal(d.targets[h]['outlier'][:,k,g],original['outlier_'+gas][target_idx]))
        check(h+':common source range',np.array_equal(z['source_idx'],np.arange(59,n-120)))
        check(h+':no observed signal copies in prediction artifact',not {'raw_target','clean_target'} & set(z.files))
        for g,gas in enumerate(GASES):
            sub=cv[(cv.outer_test==h)&(cv.gas==gas)]
            A={fam:Experiment.choose(sub[(sub.stage=='A')&(sub.family==fam)].to_dict('records')) for fam in FAMILIES[1:]}
            low=min(FAMILIES[2:],key=lambda f:(A[f]['inner_score'],FAMILIES.index(f)))
            for fam in FAMILIES[1:]:check(h+gas+fam+':A selection',sel['A'][fam+'_'+gas]==A[fam])
            check(h+gas+':training-only low family',sel['policy'][gas]['family']==low)
            choice=Experiment.choose(sub[sub.stage=='C'].to_dict('records'),'ratio')
            for k,v in choice.items():check(h+gas+':policy '+k,np.isclose(sel['policy'][gas][k],v))
            observed=np.concatenate([d.targets[t]['delay_'+gas] for t in train]);prior=sel['q2_reference'][gas]
            check(h+gas+':Q2 training reference',prior['training_windows']==len(observed) and (prior['median_observed_s'] is None if len(observed)<3 else np.isclose(prior['median_observed_s'],np.median(observed))))
        for _,row in metrics[metrics.outer_test==h].iterrows():
            g=GASES.index(row.gas);k=CFG['horizons_s'].index(int(row.horizon_s));L=int(row.history)
            if row.stage=='B':p=z['fixed_prediction'][FAMILIES.index(row.family),k,:,g]
            elif row.stage=='C':p=z['history_prediction'][g,CFG['history_horizons_s'].index(int(row.horizon_s)),CFG['history_frames'].index(L)]
            elif row.stage=='D':p=z[row.gas+'_'+row.family]
            elif row.stage=='Q2_prior':p=z['fixed_prediction'][FAMILIES.index(row.family),k,:,g]
            else:raise AssertionError('unknown stage')
            y=d.y(h,k,row.evaluation_label)[:,g]
            check(h+':finite nonnegative prediction',np.isfinite(p).all() and (p>=0).all())
            scale=np.sqrt(np.mean([np.mean(d.y(t,k,row.evaluation_label)[:,g]**2) for t in train])-np.mean([np.mean(d.y(t,k,row.evaluation_label)[:,g]) for t in train])**2)
            check(h+':train-only target scale',np.isclose(scale,row.training_scale,rtol=1e-10))
            threshold=train_rapid_threshold(d,train,k,g);check(h+':train-only rapid threshold',np.isclose(threshold,row.rapid_threshold));rapid=(d.targets[h]['rapid'][:,k,g]>=threshold)&(d.targets[h]['rapid'][:,k,g]>0)
            vals=measure(y,p,scale,rapid=rapid,bad=d.targets[h]['outlier'][:,k,g])
            for key,value in vals.items():check(h+':recomputed '+key,np.isclose(value,row[key],rtol=3e-6,atol=3e-6,equal_nan=True))
            if row.stage in ['B','C']:
                stage='time' if row.family=='T' else row.stage
                rr=cv[(cv.stage==stage)&(cv.outer_test==h)&(cv.gas==row.gas)&(cv.family==row.family)&(cv.horizon_s==row.horizon_s)&(cv.history==row.history)]
                chosen=Experiment.choose(rr.to_dict('records'))
                check(h+':B/C training-selected hyperparameters',chosen['dim']==row.dim and chosen['alpha']==row.alpha)
            if row.evaluation_label=='raw':base=z['fixed_prediction'][0,k,:,g]
            else:
                c=sel['time'][str(int(row.horizon_s))+'_'+row.gas];bt=fit_time(d,train,k,c['dim'],'clean');base=bt.predict(h,c['alpha'])[:,g]
            gain=100*(1-np.sqrt(np.mean((p-y)**2))/np.sqrt(np.mean((base-y)**2)))
            check(h+':matched-time baseline gain',np.isclose(gain,row.gain_percent,rtol=2e-5,atol=3e-5))
            count+=1
    macro=pd.read_csv(P2/'results/macro_metrics.csv');check('every aggregate uses ten heats',macro.heats.eq(10).all())
    font=json.loads((P2/'figures/font_audit.json').read_text());check('true TNR four font faces',len(font['fonts'])==4 and all(r['family']=='Times New Roman' for r in font['fonts']));check('all six figure exports',len(list((P2/'figures').glob('P*.pdf')))==6)
    for svg in (P2/'figures').glob('P*.svg'):
        s=svg.read_text();check(svg.name+':editable vector', '<image' not in s and '<text' in s)
    for pdf in (P2/'figures').glob('P*.pdf'):
        lines=subprocess.check_output(['pdffonts',str(pdf)],text=True).splitlines()[2:]
        check(pdf.name+':TNR embedded',bool(lines) and all('TimesNewRoman' in x and x.split()[-5]=='yes' for x in lines))
    for doc in [P2/'README.md',*list((P2/'reports').glob('*.md'))]:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if not target.startswith(('https://','http://','#')):check(str(doc.relative_to(P2))+':link '+target,(doc.parent/target).exists())
    dump(P2/'audit/artifact_validation.json',dict(passed=True,checks=len(checks),prediction_metric_rows_recomputed=count,frozen_files=len(frozen['files']),common_source_samples=sum(len(d.targets[h]['idx']) for h in d.heats),details=sorted(set(checks))))
    print(json.dumps(dict(passed=True,checks=len(checks),metric_rows=count)))

if __name__=='__main__':validate()
