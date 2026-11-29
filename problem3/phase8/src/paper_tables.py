"""Populate manuscript numerical tables from immutable source rows."""
import re
import pandas as pd
from .collect import BASE,P,dump

def markdown(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)

def run():
    paper=P/'paper/第三问论文正文.md';text=paper.read_text();checks=[]
    def write(number,headers,rows,provenance):
        nonlocal text
        block=markdown(headers,rows)
        pattern=rf'(\*\*Table {number}\. [^\n]+\*\*\n\n)(?:\|[^\n]*\n)+'
        text,n=re.subn(pattern,lambda m:m[1]+block+'\n',text)
        assert n==1,(number,n)
        checks.append(dict(table=number,headers=headers,rows=rows,source=provenance))
    primary=pd.read_csv(BASE/'final/tables/comparison_macro.csv').query('horizon_s == 0 and evaluation_label == "y"')
    ablation=pd.read_csv(P/'tables/02_fixed_ablations.csv')
    domain=pd.concat([pd.read_csv(P/'tables/03_domain_mapping.csv'),pd.read_csv(P/'tables/04_matched_process_addition.csv')]).drop_duplicates(['candidate','gas'])
    def values(df,names):
        rows=[]
        for key,label in names:
            q=df[df.candidate.eq(key)];rows.append([label]+[f'{float(q[q.gas.eq(g)].macro_rmse.iloc[0]):.4f}' for g in ['co','co2']])
        return rows
    write(1,['Policy','CO','CO₂'],values(primary,[('time','Time trend'),('pure','Optical policy'),('process','Process-only selected policy'),('global_best','G: global best'),('global_fusion','Global Fusion policy'),('fusion_ensemble_selected','E: fusion-context selected'),('final','Final training-selected policy')]),'final/tables/comparison_macro.csv')
    write(3,['Configuration','CO','CO₂'],values(ablation,[('pure_history_removed42','Optical model without history'),('pure_history_full42','Optical model with history'),('process_lgbm_full','Process LightGBM with differences'),('process_lgbm_no_flow','Process LightGBM without differences')]),'final/tables/ablation_macro.csv')
    write(4,['Mapping or input','CO','CO₂'],values(domain,[('policy_A0','A0 Global optical'),('policy_A1','A1 KMeans grouped optical'),('policy_A2','A2 Hard grid-domain optical'),('policy_A3','A3 Partial-sharing optical'),('policy_C_process_TO','Time and oxygen only'),('policy_C_optical_TO','Fixed hist5 plus time and oxygen')]),'phase7/results/A_macro_metrics.csv')
    paired=pd.read_csv(BASE/'final/tables/paired_comparisons.csv');rows=[]
    for scenario in ['spectral','fusion']:
        for gas in ['co','co2']:
            r=paired[paired.candidate.eq(scenario+'_ensemble_selected')&paired.horizon_s.eq(0)&paired.gas.eq(gas)].iloc[0]
            rows.append(['Optical' if scenario=='spectral' else 'Fusion','CO' if gas=='co' else 'CO₂',f'{r.mean_paired_gain_percent:.2f}',f'[{r.ci_low:.2f}, {r.ci_high:.2f}]',f'{int(r.positive_heats)}/10'])
    write(2,['Input','Gas','Mean gain (%)','Descriptive 95% interval (%)','Improved heats'],rows,'final/tables/paired_comparisons.csv')
    paper.write_text(text);dump(P/'audit/manuscript_table_bindings.json',checks)
    print('Four numerical manuscript tables bound to source rows')

if __name__=='__main__':run()
