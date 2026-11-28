import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from problem3.continuous.src.common import BASE,dump
from problem3.continuous.src.data import Data
from problem3.src.io import sha256
from .ensembles import CONFIGS,cached_job
P=BASE/'phase4'
def run():
    contexts=json.loads((P/'audit/context_manifest.json').read_text());paths=set()
    def walk(obj):
        if isinstance(obj,str):yield obj
        elif isinstance(obj,list):
            for v in obj:yield from walk(v)
        elif isinstance(obj,dict):
            for v in obj.values():yield from walk(v)
    for ctx in contexts:paths.update(walk(ctx['checkpoints']));paths.update(ctx['model_paths'])
    manifest=[]
    for p in sorted(paths):
        r=json.loads((Path(p)/'meta.json').read_text());cp=Path(r['checkpoint']);manifest.append(dict(**r,sha256=sha256(cp),bytes=cp.stat().st_size))
    dump(P/'audit/checkpoint_manifest.json',manifest);data=Data();rows=[]
    for scenario in ['spectral','fusion']:
        for family,cfg in zip(['Ridge','ExtraTrees','LightGBM'],CONFIGS[scenario]):
            for h in data.heats:
                folder=cached_job(data,[h],cfg);m=joblib.load(folder/'model.joblib');r=dict(scenario=scenario,family=family,heat=h,train_n=len(data.z[h]['idx']),input_dim=len(m.mu),co_mean=float(m.ym[0]),co2_mean=float(m.ym[1]),co_scale=float(m.ys[0]),co2_scale=float(m.ys[1]),checkpoint=str(folder/'model.joblib'),sha256=sha256(folder/'model.joblib'))
                if family=='Ridge':r.update(complexity_kind='standardized coefficient L2',complexity=float(np.linalg.norm(m.models[0].coef)))
                elif family=='ExtraTrees':r.update(complexity_kind='tree node count',complexity=int(sum(t.tree_.node_count for t in m.models[0].estimators_)))
                else:r.update(complexity_kind='total leaf count over six scalar predictors',complexity=int(sum(t['num_leaves'] for model in m.models for t in model.booster_.dump_model()['tree_info'])))
                rows.append(r)
    pd.DataFrame(rows).to_csv(P/'results/single_heat_model_properties.csv',index=False)
if __name__=='__main__':run()
