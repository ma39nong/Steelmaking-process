"""Accelerated source-clock packet replay; truth is accessed only after forecasting."""
import json,time
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.continuous.src.evaluate import metric
from problem3.src.io import load_heat
from .runtime import Forecaster
P=BASE/'phase5';F=BASE/'final'

def run():
    data=Data();latency=[];checks=[];extended=[];start=time.perf_counter()
    for heat in data.heats:
        plan=F/'models'/f'{heat}_loho_plan.json';forecaster=Forecaster(plan);a,b=load_heat(heat);allpred={k:[] for k in forecaster.plan['outputs']};times=[];n=len(a['time'])
        for i in range(n):
            result=forecaster.update(heat,float(a['time'][i]),a['wavelength'],a['raw'][i],float(b['oxygen_cumulative_raw'][i]))
            if result['warm']:
                times.append(a['time'][i]);latency.append(dict(heat=heat,source_index=i,source_time=float(a['time'][i]),seconds=result['seconds'],feature_seconds=result['feature_seconds']))
                for task in allpred:allpred[task].append(result['predictions'][task])
        pred={k:np.asarray(v) for k,v in allpred.items()};idx=data.z[heat]['idx'];common=idx-59;archive=np.load(F/'predictions'/f'{heat}_loho_predictions.npz')
        for task in ['pure','final','time','process']:
            error=float(np.max(abs(pred[task][common]-archive[task])));checks.append(dict(heat=heat,task=task,max_abs_batch_stream_difference=error,passed=error<=3e-4))
            if error>3e-4:raise AssertionError(('batch/stream mismatch',heat,task,error))
        np.savez_compressed(F/'predictions'/f'{heat}_replay.npz',source_idx=np.arange(59,n),source_time=np.asarray(times),**pred)
        tr=[h for h in data.heats if h!=heat];_,scale=data.train_moments(tr)
        for j in range(6):
            tau=HORIZONS[j//2];g=GASES[j%2];end=n-int(tau/.5);source=np.arange(59,end);position=source-59;truth=b[g+'_raw'][source+int(tau/.5)];base=pred['time'][position,j];rapid_all=abs(np.diff(b[g+'_raw'],prepend=b[g+'_raw'][0]))/.5;rapid=rapid_all[source+int(tau/.5)]
            rv=np.concatenate([data.z[h]['rapid'][:,j] for h in tr]);rw=np.concatenate([np.full(len(data.z[h]['idx']),1/len(data.z[h]['idx'])) for h in tr]);ro=np.argsort(rv);threshold=rv[ro][np.searchsorted(np.cumsum(rw[ro])/rw.sum(),.9)]
            for task in ['pure','final','time','process']:
                p=pred[task][position,j];extended.append(dict(heat=heat,task=task,gas=g,horizon_s=tau,domain='all_model_available_targets',**metric(truth,p,scale[j],base,(rapid>=threshold)&(rapid>0),b['outlier_'+g][source+int(tau/.5)])))
        checks.append(dict(heat=heat,startup_seconds=forecaster.startup_seconds,packets=n,predicted_packets=len(times),first_prediction_index=59,first_prediction_time=float(times[0]),passed=len(times)==n-59))
        print('Replayed',heat,'packets',n,'startup',round(forecaster.startup_seconds,3),flush=True)
    df=pd.DataFrame(latency);df.to_csv(F/'tables/replay_latency.csv',index=False);pd.DataFrame(extended).to_csv(F/'tables/extended_domain_metrics.csv',index=False);dump(P/'audit/replay_checks.json',checks)
    stats=[]
    for heat,z in [('all',df)]+list(df.groupby('heat')):
        for component in ['seconds','feature_seconds']:
            a=z[component].to_numpy();stats.append(dict(heat=heat,component=component,n=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),max=float(a.max()),above_half_second=int((a>.5).sum())))
    pd.DataFrame(stats).to_csv(F/'tables/realtime_summary.csv',index=False);dump(P/'audit/replay_completion.json',dict(complete=True,heats=10,raw_packets=sum(len(data.z[h]['time_axis']) for h in data.heats),forecasts=len(df),seconds=time.perf_counter()-start,truth_available_to_predictor=False,includes_preprocessing_transfer_and_sync=True,one_time_model_loading_separate=True,batch_size=1,scope='Local software replay, not sensor communications or industrial deployment'))
if __name__=='__main__':run()
