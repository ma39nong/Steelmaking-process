"""Only training-inner competitive neural families get fixed extra-seed refits."""
import json,time
import numpy as np
import pandas as pd
import torch
from problem3.continuous.src.common import BASE,dump
from problem3.continuous.src.data import Data
from .train_nn import Corpus
from .run_gpu import safe_fit
P=BASE/'phase3'
def run():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;data=Data();config=json.loads((P/'configs/neural_candidates.json').read_text());available=[n for n in config if (P/'audit'/f'{n}_completion.json').exists()];cv=pd.concat([pd.read_csv(P/'results'/f'{n}_inner.csv') for n in available]);elig=[]
    for outer in data.heats:
        scores=cv[cv.outer==outer].groupby('candidate').nrmse.mean().sort_values()
        for scope in ['pure','process_or_fusion']:
            names=[n for n in scores.index if ((not config[n].get('fusion') and config[n]['feature']!='process') if scope=='pure' else (config[n].get('fusion') or config[n]['feature']=='process'))]
            if names:
                name=names[0];elig.append(dict(outer=outer,candidate=name,input_scope=scope,inner_score=float(scores[name]),best_inner_score=float(scores[name])))
    dump(P/'audit/seed_eligibility.json',elig);pred={};meta=[]
    for name in available:
        relevant=[r for r in elig if r['candidate']==name]
        if not relevant:continue
        cfg=json.loads((P/'audit'/f'{name}_completion.json').read_text())['config'];corpus=Corpus(data,cfg)
        for r in relevant:
            outer=r['outer'];tr=[h for h in data.heats if h!=outer];epoch=json.loads((P/'audit'/f'{name}_completion.json').read_text())['outer_epochs'][outer]
            for seed in [123,2026]:
                folder=safe_fit(data,corpus,tr,cfg,seed,epochs=epoch);a=json.loads((folder/'meta.json').read_text());meta.append(a);pred[name+'__'+outer+'__'+str(seed)]=np.load(folder/'predictions.npz')[outer]
            print('Seed verification',name,outer,flush=True)
        del corpus;torch.cuda.empty_cache()
    np.savez_compressed(P/'results/extra_seed_predictions.npz',**pred);dump(P/'audit/extra_seed_jobs.json',meta);dump(P/'audit/seed_completion.json',dict(complete=True,extra_jobs=len(meta),eligible_outer_families=len(elig)))
if __name__=='__main__':run()
