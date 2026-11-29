"""Bind presentation-only evidence to existing predictions and saved selections. No fits."""
import json
import re
import numpy as np
import pandas as pd
from .collect import ROOT, BASE, P, dump, sha
from .paper_tables import markdown

SUP = BASE/'research/reference_supplement'


def history_dimensions():
    cfg=json.loads((BASE/'phase2/configs/protocol.json').read_text())
    rows=[]
    for path in sorted((BASE/'phase3/results').glob('*_legacy_configs.json')):
        for v in json.loads(path.read_text())['Phase2_H60']:
            # Phase2 band_statistics = mean/std/slope/relative mean for each band.
            projected=4*(len(cfg['prior_band_edges_nm'])-1) if v['family']=='F1_prior' else v['dim']
            rows.append(dict(outer=path.name.split('_')[0],gas=['co','co2'][v['column']%2],
                horizon_s=[0,15,30][v['column']//2],family=v['family'],latent_dim=v['dim'],
                frame_dim=projected,history_frames=v['history'],span_s=.5*(v['history']-1),
                history_feature_dim=4*projected,source=str(path.relative_to(BASE))))
    dims=pd.DataFrame(rows)
    assert len(dims)==60 and dims.history_feature_dim.value_counts().to_dict()=={112:33,32:24,64:3}
    c=pd.read_csv(BASE/'phase3/results/choices.csv')
    counts=c[c.chosen.eq('Phase2_H60')].groupby('group').size().to_dict()
    assert counts=={'traditional':27},counts
    dims.to_csv(P/'tables/review_history_dimensions.csv',index=False)
    return dims,counts


def run():
    paper=P/'paper/第三问论文正文.md';text=paper.read_text();bindings=[]
    def slot(name, headers, rows, source):
        nonlocal text
        start=f'<!-- {name} -->';end=f'<!-- END_{name} -->'
        block=start+'\n'+markdown(headers,rows)+'\n'+end
        pattern=re.escape(start)+r'(?:.*?'+re.escape(end)+r')?'
        text,n=re.subn(pattern,lambda m:block,text,flags=re.S)
        assert n==1,(name,n)
        bindings.append(dict(slot=name,headers=headers,rows=rows,source=source))
    per=pd.read_csv(BASE/'final/results/comparison_per_heat.csv')
    z=per.query('candidate == "final" and horizon_s == 0 and evaluation_label == "y"')
    rows=[]
    for heat in z.outer.drop_duplicates():
        rows.append([heat]+[f'{z[(z.outer==heat)&(z.gas==gas)][metric].iloc[0]:.4f}' for gas in ['co','co2'] for metric in ['rmse','mae']])
    slot('TEN_HEAT_TABLE',['Heat','CO RMSE','CO MAE','CO₂ RMSE','CO₂ MAE'],rows,'final/results/comparison_per_heat.csv')
    macro=pd.read_csv(BASE/'final/tables/comparison_macro.csv')
    pairs=pd.read_csv(BASE/'final/tables/paired_comparisons.csv');rows=[]
    for gas in ['co','co2']:
        for h in [0,15,30]:
            q=macro.query('gas == @gas and horizon_s == @h and evaluation_label == "y"').set_index('candidate')
            v=pairs.query('gas == @gas and horizon_s == @h and candidate == "final" and baseline == "time"').iloc[0]
            rows.append(['CO' if gas=='co' else 'CO₂',str(h),f'{q.loc["time","macro_rmse"]:.4f}',f'{q.loc["final","macro_rmse"]:.4f}',f'{v.mean_paired_gain_percent:.2f}'])
    slot('LEAD_TABLE',['Gas','Lead (s)','Time RMSE','Final RMSE','Paired gain (%)'],rows,'final/tables/comparison_macro.csv; final/tables/paired_comparisons.csv')
    rows=[]
    context_names=[('global_best','G: global best'),('fusion_global_compatible','Compatible global'),('fusion_group','Grouped context'),('fusion_adaptive','Adaptive context'),('fusion_ensemble_selected','E: context-selected'),('final','Final rule')]
    for key,label in context_names:
        q=macro.query('candidate == @key and horizon_s == 0 and evaluation_label == "y"').set_index('gas')
        rows.append([label]+[f'{q.loc[gas,"macro_rmse"]:.4f}' for gas in ['co','co2']])
    slot('CONTEXT_TABLE',['Policy','CO','CO₂'],rows,'final/tables/comparison_macro.csv')
    h=pd.read_csv(SUP/'tables/history_macro.csv');rows=[]
    for gas in ['co','co2']:
        for horizon in [0,15,30]:
            q=h.query('gas == @gas and horizon_s == @horizon').set_index('model')
            rows.append(['CO' if gas=='co' else 'CO₂',str(horizon)]+[f'{q.loc[model,"rmse"]:.4f}' for model in ['H0','H1','H2','H3']])
    slot('HISTORY_TABLE',['Gas','Lead (s)','H0','H1','H2','H3'],rows,'research/reference_supplement/tables/history_macro.csv')
    pairs_h=pd.read_csv(SUP/'tables/history_paired_gains.csv');rows=[]
    for r in pairs_h.itertuples():
        rows.append(['CO' if r.gas=='co' else 'CO₂',str(r.horizon_s),r.comparison,f'{r.paired_mean_gain_percent:.2f}',f'[{r.ci_low:.2f}, {r.ci_high:.2f}]',f'{r.positive_heats}/10'])
    slot('HISTORY_PAIR_TABLE',['Gas','Lead (s)','Comparison','Mean gain (%)','Descriptive 95% interval (%)','Improved heats'],rows,'research/reference_supplement/tables/history_paired_gains.csv')
    paper.write_text(text)
    dims,counts=history_dimensions()
    dump(P/'audit/supplement_table_bindings.json',bindings)
    refs=['continuous/src/data.py','phase2/configs/protocol.json','phase2/src/features.py','phase2/src/experiment.py','phase3/src/legacy.py','phase3/results/choices.csv','phase3/configs/policy_groups.json','phase3/configs/cpu_candidates.json','phase4/src/ensembles.py','phase4/src/run.py','phase5/src/select.py','phase5/src/runtime.py','research/reference_supplement/audit/vip_result.json','research/reference_supplement/tables/history_macro.csv','research/reference_supplement/tables/history_paired_gains.csv']
    refs+=dims.source.unique().tolist()
    dump(P/'audit/revision_model_bindings.json',dict(new_fits=0,
        time=dict(dt_s=.5,grid=[340.535,1023.303,2047],hist5_dim=264,hist5_span_s=2,hist20_dim=264,hist20_span_s=9.5,
                  H60_dimensions={str(k):int(v) for k,v in dims.history_feature_dim.value_counts().items()},H60_selections=counts,
                  source_start_index=59,source_end='N-121 inclusive',horizons_s=[0,15,30],q2_label_shift=False),
        E_display_name='Phase 4 Fusion-Context Selected Candidate',
        main_solver_steps=['nine training heats and G/E candidates', 'inner selection and nine-heat refit', 'selected configuration transferred to predictor', 'current/past observations to selected predictor to gas outputs'],
        candidate_routing_input_edges=['expert predictions','state distances'],
        dynamic_weight_edges=['state distances -> weights','training reliability -> weights','weights -> selected E','expert predictions -> selected E'],
        test_label_edges=['test evaluation only'],
        sources=[dict(path=str((BASE/r).relative_to(ROOT)),sha256=sha(BASE/r)) for r in refs]))
    print('Bound 10 heat rows, 6 lead rows, 6 H-control rows, 24 paired comparisons and 60 H60 identities; no fits')


if __name__=='__main__': run()
