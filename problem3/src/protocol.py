"""Future fold and causal input contracts; no fitting is performed here."""
import numpy as np

def loho_folds(heats):
    if len(heats)!=10 or len(set(heats))!=10:raise ValueError('exactly ten unique heats required')
    return [dict(test=[h],train=[g for g in heats if g!=h],inner=[dict(validation=[v],train=[g for g in heats if g not in [h,v]]) for v in heats if v!=h]) for h in heats]

def history_at(raw,time,now):
    """Raw only; Q1 offline masks/reconstruction deliberately not accepted."""
    raw=np.asarray(raw);time=np.asarray(time)
    if len(raw)!=len(time) or np.any(np.diff(time)<=0):raise ValueError('invalid time')
    return raw[time<=now].copy()

def causal_window_indices(n,history,horizon):
    if history<1 or horizon<0 or int(horizon)!=horizon:raise ValueError('integer history>=1 and horizon>=0 required')
    anchors=np.arange(history-1,n-horizon,dtype=int)
    return anchors[:,None]-np.arange(history-1,-1,-1)[None,:],anchors+horizon

def assert_train_only(fit_heats,train_heats,test_heats):
    if not set(fit_heats)<=set(train_heats) or set(fit_heats)&set(test_heats):raise ValueError('held-out heat used to fit preprocessing/selection')
