"""Explain correction behavior by exact quadratic error decomposition, no new search."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import Inputs,P
from .inference import load_linear

def run():
    d=Inputs();contexts=json.loads((P/'audit/A_context_manifest.json').read_text());choices=pd.read_csv(P/'results/A_choices.csv');cv=pd.read_csv(P/'results/A_inner_metrics.csv');rows=[]
    for outer in d.heats:
        for feature in ['hist5','shape_bright']:
            meta=next(m for m in contexts if m['feature']==feature and len(m['train'])==9 and outer not in m['train']);a=np.load(P/'results'/f'{outer}_{feature}_A_predictions.npz');paths=[(p,json.loads((Path(p)/'meta.json').read_text())) for p in meta['model_folders']];members=meta['domain_members'].get(d.grid_hash[outer],[])
            for r in choices[(choices.outer==outer)&choices.feature.eq(feature)&choices.group.eq('A3')].itertuples():
                _,alpha,gamma=r.chosen.split('|');alpha=float(alpha);gamma=float(gamma);j=int(r.column);cfg=dict(algorithm='ridge',feature=feature,alpha=alpha);entry=next((p for p,m in paths if sorted(m['train'])==sorted(members) and m['config']==cfg and m['role']=='domain_oof_residual'),None);delta=load_linear(entry).predict(d,outer)[:,j] if entry else np.zeros(len(d.y(outer)));base=a[f'A0|{alpha}'][:,j];truth=d.y(outer)[:,j];e=truth-base;cross=float(np.mean(e*delta));energy=float(np.mean(delta*delta));linear=-2*gamma*cross;square=gamma*gamma*energy;unclipped=np.mean((e-gamma*delta)**2);actual=np.mean((truth-a[r.chosen][:,j])**2);den=np.sqrt(np.mean(e*e)*energy);q=cv[(cv.outer==outer)&cv.feature.eq(feature)&cv.column.eq(j)];p=q[q.candidate.eq(r.chosen)].set_index('validation').rmse;b=q[q.candidate.eq(f'A0|{alpha}')].set_index('validation').rmse;rows.append(dict(outer=outer,feature=feature,column=j,gas=['co','co2'][j%2],horizon_s=[0,15,30][j//2],ridge_alpha=alpha,gamma=gamma,base_mse=np.mean(e*e),correction_cross_moment=cross,correction_energy=energy,alignment_cosine=cross/den if den>0 else 0,linear_mse_change=linear,squared_mse_change=square,unclipped_mse_change=unclipped-np.mean(e*e),actual_mse_change=actual-np.mean(e*e),clip_mse_change=actual-unclipped,inner_gain_same_alpha_percent=float(np.mean(100*(1-p/b))),outer_gain_same_alpha_percent=100*(1-np.sqrt(actual/np.mean(e*e)))))
    pd.DataFrame(rows).to_csv(P/'results/A3_correction_geometry.csv',index=False)
if __name__=='__main__':run()
