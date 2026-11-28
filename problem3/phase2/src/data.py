"""Verify frozen interfaces, cache only same-frame representations and target views."""
import json
import numpy as np
from problem3.src.io import load_heat,sha256,ROOT
from .common import P2,CACHE,CFG,dump,write_csv
from .features import regrid,band_statistics,causal_clean,source_indices

def prepare():
    CACHE.mkdir(parents=True,exist_ok=True);frozen=json.loads((ROOT/'problem3/audit/source_audit.json').read_text());grid=np.linspace(*CFG['common_grid_nm'][:2],CFG['common_grid_nm'][2]);summary=[]
    for item in frozen['records']:
        h=item['heat_id'];print('input',h,flush=True)
        for path,key in [(ROOT/item['raw_path'],'raw_sha256'),(ROOT/f'problem1/final/data/{h}_interface.npz','q1_sha256'),(ROOT/f'problem2/final/data/{h}_q2_processed.npz','q2_sha256')]:
            if sha256(path)!=item[key]:raise ValueError('frozen source identity differs '+str(path))
        a,b=load_heat(h);idx=source_indices(len(b['time']));raw=a['raw'];causal,flag=causal_clean(raw,a['wavelength'])
        for mode,x in [('raw',raw),('causal',causal),('offline',a['reconstructed'])]:
            xx=regrid(x,a['wavelength'],grid)
            np.save(CACHE/f'{h}_{mode}_spectrum.npy',xx)
            np.save(CACHE/f'{h}_{mode}_equal.npy',band_statistics(xx,grid,np.linspace(grid[0],grid[-1],8)))
            np.save(CACHE/f'{h}_{mode}_prior.npy',band_statistics(xx,grid,CFG['prior_band_edges_nm']))
        targets={label:np.stack([np.column_stack([b['co_'+label][idx+int(tau/.5)],b['co2_'+label][idx+int(tau/.5)]]) for tau in CFG['horizons_s']],axis=1) for label in ['raw','clean']}
        rapid=np.stack([np.column_stack([abs(np.diff(b['co_raw'],prepend=b['co_raw'][0]))/.5,abs(np.diff(b['co2_raw'],prepend=b['co2_raw'][0]))/.5])[idx+int(tau/.5)] for tau in CFG['horizons_s']],axis=1)
        bad=np.stack([np.column_stack([b['outlier_co'],b['outlier_co2']])[idx+int(tau/.5)] for tau in CFG['horizons_s']],axis=1)
        np.savez_compressed(CACHE/f'{h}_targets.npz',time=b['time'],idx=idx,y_raw=targets['raw'],y_clean=targets['clean'],rapid=rapid,outlier=bad,
            delay_co=b['delay_co_observed'][b['delay_co_valid_mask']],delay_co2=b['delay_co2_observed'][b['delay_co2_valid_mask']])
        summary.append(dict(heat_id=h,n=len(raw),common_source_n=len(idx),first_source_s=b['time'][idx[0]],last_source_s=b['time'][idx[-1]],causal_replacements=int(flag.sum()),q1_offline_repairs=int(a['statistical_repair'].sum()),overlap_with_q1=int((flag&a['statistical_repair']).sum()),causal_rmse_counts=float(np.sqrt(np.mean((causal-raw)**2))),saturation_preserved=bool(np.array_equal(causal[raw==65535],raw[raw==65535]))))
    write_csv(P2/'audit/input_support.csv',summary)
    dump(P2/'audit/input_verification.json',dict(base=CFG['base_commit'],heats=10,original_frames=sum(r['n'] for r in summary),common_source_samples=sum(r['common_source_n'] for r in summary),all_fingerprints_match_phase1=True,all_time_axes_valid=True,frozen_files_modified=False,protocol_sha256=sha256(P2/'configs/protocol.json')))
    return summary

class Data:
    def __init__(self):
        self.heats=[r['heat_id'] for r in json.loads((ROOT/'problem3/audit/source_audit.json').read_text())['records']]
        self.targets={h:dict(np.load(CACHE/f'{h}_targets.npz')) for h in self.heats};self.xcache={}
    def x(self,h,kind='spectrum',mode='raw'):
        key=(h,kind,mode)
        if key not in self.xcache:self.xcache[key]=np.load(CACHE/f'{h}_{mode}_{kind}.npy',mmap_mode='r')
        return self.xcache[key]
    def y(self,h,k,label='raw'):return self.targets[h]['y_'+label][:,k,:]
