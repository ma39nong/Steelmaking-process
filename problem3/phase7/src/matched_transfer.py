"""Addition-only single-source transfer control: same hist5 and Ridge alpha0.1."""
import numpy as np
import pandas as pd
from .data import Inputs,P
from .models import Store
from problem3.continuous.src.common import dump

def run():
    d=Inputs();s=Store(d);rows=[]
    variants=dict(spectral='hist5',spectral_TO='matched_|hist5|time_oxygen',spectral_flow='matched_|hist5|process',process_TO='time_oxygen',process_flow='process')
    for source in d.heats:
        models={name:s.get([source],dict(algorithm='ridge',feature=feature,alpha=.1),role='ordinary')[0] for name,feature in variants.items()};_,scale=d.train_moments([source])
        for target in d.heats:
            if target==source:continue
            pred={n:np.maximum(0,m.predict(d,target)) for n,m in models.items()};truth=d.y(target)
            for j in range(6):
                e={n:float(np.sqrt(np.mean((p[:,j]-truth[:,j])**2))) for n,p in pred.items()}
                for n,rmse in e.items():rows.append(dict(source=source,target=target,gas=['co','co2'][j%2],horizon_s=[0,15,30][j//2],variant=n,feature=variants[n],alpha=.1,n=len(truth),rmse=rmse,source_nrmse=rmse/scale[j],gain_over_spectral_percent=100*(1-rmse/e['spectral']),gain_over_process_TO_percent=100*(1-rmse/e['process_TO']),gain_over_process_flow_percent=100*(1-rmse/e['process_flow'])))
    z=pd.DataFrame(rows);z.to_csv(P/'results/matched_single_source_transfer.csv',index=False);summary=[]
    for key,q in z.groupby(['variant','gas','horizon_s']):summary.append(dict(zip(['variant','gas','horizon_s'],key),pairs=len(q),better_than_same_spectrum=int((q.gain_over_spectral_percent>0).sum()),mean_gain_over_spectral=q.gain_over_spectral_percent.mean(),median_gain_over_spectral=q.gain_over_spectral_percent.median(),better_than_process_TO=int((q.gain_over_process_TO_percent>0).sum()),mean_gain_over_process_TO=q.gain_over_process_TO_percent.mean()))
    pd.DataFrame(summary).to_csv(P/'results/matched_transfer_summary.csv',index=False);dump(P/'audit/matched_transfer_completion.json',dict(complete=True,alpha=.1,primary_optical_expression='hist5,264 unchanged columns',source_heats=10,directed_pairs=90,gas_horizon_outputs=6,variants=variants,model_family='Ridge only',used_for_formal_model_selection=False))
if __name__=='__main__':run()
