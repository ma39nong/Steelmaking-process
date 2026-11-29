"""Core Q1 solver; run from the extracted support directory."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'problem1/v3/src'))
from ctx import legacy, fill_training
U = 65535.0

def solve(y,t,w,mask,eta=.003,rank=4,weights=None,max_iter=300,checkpoints=(),wall_seconds=360):
 start=time.perf_counter();z=np.where(mask,y/U,0);W=mask.astype(float) if weights is None else np.where(mask,weights,0);L=legacy.project(fill_training(np.where(mask,y/U,np.nan),t,w),rank,y.size<100000)
 def fg(a):
  r=np.where(mask,a-z,0)
  if eta:return float(np.sum(W*np.where(abs(r)<=eta,.5*r*r,eta*abs(r)-.5*eta**2))),W*np.clip(r,-eta,eta)
  return float(.5*np.sum(W*r*r)),W*r
 obj,g=fg(L);history=[];saved={};step=1.;converged=False;stop_reason='iteration_budget'
 for k in range(max_iter):
  accepted=False
  for bt in range(12):
   new=legacy.project(L-step*g,rank,y.size<100000);val,grad=fg(new)
   if val<=obj+1e-12:accepted=True;break
   step*=.5
  change=float(np.linalg.norm(new-L)/max(np.linalg.norm(L),1e-12)) if accepted else np.nan
  if accepted:L=new;obj=val;g=grad
  history.append(dict(iteration=k+1,objective=obj,relative_change=change,step=step,accepted=accepted,seconds=time.perf_counter()-start));converged=bool(accepted and change<1e-4)
  if k+1 in checkpoints:saved[k+1]=L.copy()*U
  if not accepted:stop_reason='backtracking_stalled';break
  if converged and not checkpoints:stop_reason='relative_change';break
  if time.perf_counter()-start>wall_seconds:stop_reason='wall_budget';break
  step=min(1,step*1.1)
 saved[len(history)]=L*U
 return dict(latent=L*U,history=history,checkpoints=saved,converged=converged,stop_reason=stop_reason,seconds=time.perf_counter()-start)

if __name__ == '__main__':
    t = np.arange(12) * 0.5
    w = np.linspace(400, 800, 20)
    y = np.outer(1000 + 20*t, 1 + np.linspace(0, 1, 20))
    mask = np.ones(y.shape, bool)
    mask[4, 7] = False
    result = solve(y, t, w, mask, max_iter=30)
    assert np.isfinite(result['latent']).all()
    print('Q1 core solver: finite rank-four completion verified.')
