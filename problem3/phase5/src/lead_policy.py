"""Optional lead policy chooses matched-time relative loss, never cross-target RMSE."""
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.continuous.src.evaluate import metric,aggregate
P=BASE/'phase5';F=BASE/'final'
def run():
    d=Data();decisions=pd.read_csv(P/'results/choices.csv');c3=pd.read_csv(BASE/'phase3/results/choices.csv');i3=pd.read_csv(BASE/'phase3/results/inner_metrics.csv');i4=pd.read_csv(BASE/'phase4/results/inner_metrics.csv');out=[];rows=[]
    for outer in d.heats:
        a=np.load(F/'predictions'/f'{outer}_loho_predictions.npz');tr=[h for h in d.heats if h!=outer];_,scale=d.train_moments(tr);pred={}
        for task in ['pure','final']:
            py=np.empty((len(d.y(outer)),2))
            for g,gas in enumerate(GASES):
                ratios={}
                for k,tau in enumerate(HORIZONS):
                    j=2*k+g;choice=decisions[(decisions.outer==outer)&(decisions.task==task)&(decisions.column==j)].iloc[0];t=c3[(c3.outer==outer)&(c3.group=='time')&(c3.column==j)].iloc[0].chosen;b=i3[(i3.outer==outer)&(i3.candidate==t)&(i3.column==j)].set_index('validation').rmse
                    if choice.uses_ensemble:
                        scenario='spectral' if task=='pure' else 'fusion';name=choice.chosen.split(':',1)[1];p=i4[(i4.outer==outer)&(i4.scenario==scenario)&(i4.candidate==name)&(i4.column==j)].set_index('validation').rmse
                    else:
                        name=choice.chosen.split(':',1)[1];p=i3[(i3.outer==outer)&(i3.candidate==name)&(i3.column==j)].set_index('validation').rmse
                    ratios[tau]=float(np.mean(p.loc[b.index].to_numpy()/b.to_numpy()))
                viable=[h for h in HORIZONS if ratios[h]<1];tau=min(viable,key=lambda h:(ratios[h],h)) if viable else 0;j=2*HORIZONS.index(tau)+g;py[:,g]=a[task][:,j];out.append(dict(outer=outer,task=task,gas=gas,horizon_s=tau,inner_relative_time=ratios[tau],positive_inner_evidence=bool(viable)))
                rv=np.concatenate([d.z[h]['rapid'][:,j] for h in tr]);w=np.concatenate([np.full(len(d.z[h]['idx']),1/len(d.z[h]['idx'])) for h in tr]);o=np.argsort(rv);th=rv[o][np.searchsorted(np.cumsum(w[o])/w.sum(),.9)];rapid=(d.z[outer]['rapid'][:,j]>=th)&(d.z[outer]['rapid'][:,j]>0);r=metric(d.y(outer)[:,j],py[:,g],scale[j],a['time'][:,j],rapid,d.z[outer]['bad'][:,j]);rows.append(dict(outer=outer,candidate=task+'_lead_policy',gas=gas,horizon_s=tau,evaluation_label='y',**r))
            pred[task]=py
        np.savez_compressed(F/'predictions'/f'{outer}_adaptive_lead.npz',source_idx=d.z[outer]['idx'],**pred)
    pd.DataFrame(out).to_csv(F/'tables/adaptive_lead_choices.csv',index=False);df=pd.DataFrame(rows);df.to_csv(F/'tables/adaptive_lead_per_heat.csv',index=False);df['horizon_s']='training-selected';aggregate(df).to_csv(F/'tables/adaptive_lead_macro.csv',index=False)
if __name__=='__main__':run()
