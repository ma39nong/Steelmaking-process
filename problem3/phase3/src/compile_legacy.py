"""Reconstruct selected frozen Phase2 models as small, data-free inference coefficients."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump,HORIZONS,GASES
from problem3.phase2.src.data import Data
from problem3.phase2.src.probes import fit_probe
from problem3.phase2.src.experiment import Experiment
from problem3.phase2.src.features import history_features
from problem3.phase2.src.common import CFG as OLD_CFG
from problem3.src.io import sha256
P=BASE/'phase3'

def run():
    selection=pd.read_csv(P/'results/choices.csv');selection=selection[selection.chosen.str.startswith('Phase2_')];data=Data();e=Experiment(data);folder=CACHE/'compiled_legacy';folder.mkdir(exist_ok=True);manifest=[]
    for outer in data.heats:
        names=sorted(selection[selection.outer==outer].chosen.unique());train=[h for h in data.heats if h!=outer];meta=json.loads((P/'results'/f'{outer}_legacy_configs.json').read_text());archive=np.load(P/'results'/f'{outer}_all_predictions.npz');idx=data.targets[outer]['idx']
        for name in names:
            payload={};errors=[]
            for r in meta[name]:
                j=r['column'];g=j%2;k=list(OLD_CFG['horizons_s']).index(HORIZONS[j//2]);L=r['history'];m=fit_probe(e.m,train,r['family'],r['dim'],r['alpha'],k,g);s=m.space;kind=s.kind
                if L==1:
                    coef=m.coef/s.sd;intercept=m.mean-s.mu@coef;pp=np.maximum(0,data.x(outer,kind)[idx]@coef+intercept);payload[f'coef{j}']=coef;payload[f'intercept{j}']=intercept
                else:
                    mm=e.historyfit(train,r['family'],r['dim'],k,L,g);A=m.P/s.sd[:,None];offset=-s.mu@A;coef=mm.coefficient(r['alpha'])[:,0]/mm.sd;intercept=mm.mean[0]-mm.mu@coef;z=data.x(outer,kind)@A+offset;pp=np.maximum(0,history_features(z,L)[idx]@coef+intercept);payload[f'coef{j}']=coef;payload[f'intercept{j}']=intercept;payload[f'projection{j}']=A;payload[f'offset{j}']=offset
                payload[f'kind{j}']=kind;payload[f'history{j}']=L;err=float(np.max(abs(pp-archive[name][:,j])));errors.append(err)
                if err>3e-5:raise ValueError((outer,name,j,'compiled legacy does not match archive',err))
            path=folder/f'{outer}_{name}.npz';np.savez_compressed(path,**payload);manifest.append(dict(outer=outer,name=name,path=str(path),sha256=sha256(path),max_archive_abs_difference=max(errors),train=train))
    dump(P/'audit/compiled_legacy.json',manifest)
if __name__=='__main__':run()
