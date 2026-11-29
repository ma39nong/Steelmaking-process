"""Requested oxygen-change sensitivity; fixed source-only matching, no selection changes."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .common import *
from .relations import REPRESENTATIONS

def run():
    d=Data();features={h:dict(np.load(LOCAL/(h+'_spectral.npz'))) for h in d.heats};primary=pd.read_csv(P/'results/pair_distribution_descriptors.csv');rows=[];norms={}
    for source in d.heats:
        idx=d.z[source]['idx'];ss=np.c_[features[source]['state'][idx],d.x(source,'process')[:,5:7]];mu,sd=heat_moments([ss]);tree=cKDTree((ss-mu)/sd);norms[source]=dict(train=[source],mean=mu.tolist(),sd=sd.tolist(),columns=['time/600','raw_cumulative_oxygen/3500','causal_flow10s/10','causal_flow2s/10'])
        for target in d.heats:
            if target==source:continue
            target_idx=d.z[target]['idx'];ts=np.c_[features[target]['state'][target_idx],d.x(target,'process')[:,5:7]];distance,nearest=tree.query((ts-mu)/sd);r=primary[(primary.source==source)&primary.target.eq(target)].iloc[0];row=dict(source=source,target=target,flow10_gap_source_sd=abs(ts[:,2].mean()-ss[:,2].mean())/sd[2],flow2_gap_source_sd=abs(ts[:,3].mean()-ss[:,3].mean())/sd[3],state_with_flow_distance_mean=distance.mean())
            for rep in REPRESENTATIONS:
                x=features[source][rep][idx].astype(float);y=features[target][rep][target_idx].astype(float);unmatched=np.mean((x*x).mean(0)+(y*y).mean(0)-2*x.mean(0)*y.mean(0));ratio=np.mean((y-x[nearest])**2)/max(unmatched,1e-12);row[rep+'_time_oxygen_ratio']=r[rep+'_state_matching_mse_ratio'];row[rep+'_with_flow_ratio']=ratio
            rows.append(row)
    out=pd.DataFrame(rows);out.to_csv(P/'results/flow_state_matching.csv',index=False);summary=[]
    for rep in REPRESENTATIONS:summary.append(dict(representation=rep,time_oxygen_median=out[rep+'_time_oxygen_ratio'].median(),with_flow_median=out[rep+'_with_flow_ratio'].median(),flow_better_pairs=int((out[rep+'_with_flow_ratio']<out[rep+'_time_oxygen_ratio']).sum()),pairs=90))
    pd.DataFrame(summary).to_csv(P/'results/flow_matching_summary.csv',index=False);dump(P/'audit/flow_state_training_norm.json',norms)
if __name__=='__main__':run()
