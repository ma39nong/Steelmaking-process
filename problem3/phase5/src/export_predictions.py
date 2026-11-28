"""Join immutable observations locally; never duplicate raw observations into Git."""
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump
from problem3.continuous.src.data import Data
from problem3.src.io import sha256,load_heat

def run():
    d=Data();folder=CACHE/'final_prediction_tables';folder.mkdir(exist_ok=True);manifest=[]
    for h in d.heats:
        a=np.load(BASE/'final/predictions'/f'{h}_loho_predictions.npz');raw,gas=load_heat(h);idx=d.z[h]['idx']
        for g in ['co','co2']:
            parts=[]
            for k,tau in enumerate([0,15,30]):
                j=2*k+['co','co2'].index(g);target=idx+tau*2;z=dict(source_index=idx,target_index=target,source_s=raw['time'][idx],target_s=raw['time'][target],horizon_s=tau,observed_raw=gas[g+'_raw'][target],observed_clean=gas[g+'_clean'][target],q2_outlier=gas['outlier_'+g][target])
                z.update({n:a[n][:,j] for n in a.files if n not in ['source_idx','source_time']});parts.append(pd.DataFrame(z))
            p=folder/(h+'_'+g+'.csv');pd.concat(parts).to_csv(p,index=False);manifest.append(dict(heat=h,gas=g,path=str(p),sha256=sha256(p),rows=sum(len(z) for z in parts)))
    dump(BASE/'final/audit/prediction_csv_manifest.json',dict(local_only_observation_join=True,flow_unit='m3/s',raw_spectra='read-only original Q1 interfaces, referenced in derived_data_manifest.json; not duplicated',files=manifest))
if __name__=='__main__':run()
