"""One-GPU family-by-family nested LOHO, early stopping stays inside train heats."""
import json,time,traceback,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from problem3.continuous.src.common import BASE,CACHE,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from .train_nn import Corpus,fit
P=BASE/'phase3'
ORDER=['MLP','TCN5','GRU20','CNN','CNN_TCN20','TCN20','History_MLP','Fusion_TCN20','Process_MLP','FFT_MLP','Poly_MLP','MLP_independent']

def safe_fit(data,corpus,train,cfg,seed=42,validation=None,epochs=None):
    try:return fit(data,corpus,train,cfg,seed,validation,epochs)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache();fallback=dict(cfg,batch=128)
        print('OOM fallback batch128',flush=True);return fit(data,corpus,train,fallback,seed,validation,epochs)
    except (FloatingPointError,RuntimeError) as exc:
        if isinstance(exc,FloatingPointError) or any(x in str(exc).lower() for x in ['bfloat','cudnn_status','not implemented']):
            torch.cuda.empty_cache();print('Precision fallback FP32',repr(exc),flush=True);return fit(data,corpus,train,dict(cfg,precision='fp32'),seed,validation,epochs)
        raise

def run_family(data,name,cfg):
    cfg=dict(cfg,batch=512,lr=.001,max_epochs=80,patience=10,precision='bf16');corpus=Corpus(data,cfg);rows=[];manifest=[];outer_predictions={};epochs={};start=time.perf_counter()
    for outer in data.heats:
        train=[h for h in data.heats if h!=outer];best=[]
        for val in train:
            fitset=[h for h in train if h!=val];folder=safe_fit(data,corpus,fitset,cfg,42,val);meta=json.loads((folder/'meta.json').read_text());manifest.append(meta);best.append(meta['best_epoch']);pred=np.load(folder/'predictions.npz')[val];_,scale=data.train_moments(fitset);error=np.sqrt(np.mean((pred-data.y(val))**2,0))
            for j in range(6):rows.append(dict(outer=outer,validation=val,candidate=name,gas=GASES[j%2],horizon_s=HORIZONS[j//2],column=j,rmse=float(error[j]),nrmse=float(error[j]/scale[j]),best_epoch=meta['best_epoch'],job_id=meta['job_id']))
        epoch=max(1,int(np.median(best)));folder=safe_fit(data,corpus,train,cfg,42,epochs=epoch);meta=json.loads((folder/'meta.json').read_text());manifest.append(meta);outer_predictions[outer]=np.load(folder/'predictions.npz')[outer];epochs[outer]=epoch
        print('GPU',name,'outer',outer,'epochs',epoch,'elapsed',round(time.perf_counter()-start),flush=True)
        dump(P/'results'/f'{name}_partial_progress.json',dict(completed_outer=list(outer_predictions),pending_outer=[h for h in data.heats if h not in outer_predictions]))
    pd.DataFrame(rows).to_csv(P/'results'/f'{name}_inner.csv',index=False);np.savez_compressed(P/'results'/f'{name}_predictions.npz',**outer_predictions);dump(P/'audit'/f'{name}_jobs.json',manifest);dump(P/'audit'/f'{name}_completion.json',dict(complete=True,seconds=time.perf_counter()-start,config=cfg,outer_epochs=epochs));(P/'results'/f'{name}_partial_progress.json').unlink(missing_ok=True);del corpus;torch.cuda.empty_cache()

def run():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=Data();candidates=json.loads((P/'configs/neural_candidates.json').read_text());budget=json.loads((BASE/'continuous/budget.json').read_text());failures=[]
    for name in ORDER:
        complete=P/'audit'/f'{name}_completion.json'
        if complete.exists() and json.loads(complete.read_text()).get('complete'):print('Already complete',name,flush=True);continue
        # Reserve mandatory downstream work; do not leave a started family half evaluated.
        if time.time()>budget['deadline_unix']-budget['reserve_phase4_seconds']-budget['reserve_phase5_seconds']-1200:
            failures.append(dict(candidate=name,status='skipped',reason='six-hour budget, downstream reserve'));continue
        try:run_family(data,name,candidates[name])
        except Exception as exc:
            failures.append(dict(candidate=name,status='failed',error=repr(exc),traceback=traceback.format_exc()));print('GPU failure',name,repr(exc),flush=True);torch.cuda.empty_cache()
        dump(P/'audit/gpu_failures.json',failures)
    dump(P/'audit/gpu_run_status.json',dict(complete_families=[name for name in ORDER if (P/'audit'/f'{name}_completion.json').exists()],failures=failures,one_gpu_task=True))

if __name__=='__main__':run()
