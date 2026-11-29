"""Read-only inheritance of frozen Phase2 predictions and train-only CV choices."""
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,HORIZONS,GASES
ROOT=BASE/'phase2';FAMILIES=['F0','F1_prior','F2','F3_single','F3_joint'];NAMES=['Phase2_'+s for s in FAMILIES]+['Phase2_H'+str(L) for L in [5,20,60]]

def controls(outer,oldcv=None):
    a=np.load(ROOT/'results'/f'{outer}_predictions.npz');cv=pd.read_csv(ROOT/'results/inner_validation.csv') if oldcv is None else oldcv;z=cv[cv.outer_test==outer];pred={};rows=[];meta={}
    for family in FAMILIES+['H5','H20','H60']:
        name='Phase2_'+family;parts=[];meta[name]=[]
        for tau in HORIZONS:
            k=list(a['horizons_s']).index(tau)
            if family in FAMILIES:p=a['fixed_prediction'][list(a['families']).index(family),k]
            else:
                L=int(family[1:]);hidx=list(a['history_horizons_s']).index(tau);lidx=list(a['history_frames']).index(L);p=np.column_stack([a['history_prediction'][g,hidx,lidx] for g in range(2)])
            parts.append(p)
            for g,gas in enumerate(GASES):
                sub=z[(z.gas==gas)&(z.horizon_s==tau)&(z.stage==('B' if family in FAMILIES else 'C'))]
                sub=sub[sub.family==family] if family in FAMILIES else sub[sub.history==int(family[1:])]
                best=sub.groupby(['dim','alpha']).nrmse.mean().sort_values().index[0];selected=sub[(sub.dim==best[0])&(sub.alpha==best[1])];j=2*HORIZONS.index(tau)+g;meta[name].append(dict(column=j,dim=int(best[0]),alpha=float(best[1]),history=1 if family in FAMILIES else int(family[1:]),family=str(selected.family.iloc[0])))
                for _,r in selected.iterrows():rows.append(dict(outer=outer,validation=r.validation,candidate=name,gas=gas,horizon_s=tau,column=j,rmse=r.rmse,nrmse=r.nrmse))
        pred[name]=np.column_stack(parts)
    return pred,rows,meta
