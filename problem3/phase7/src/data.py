"""Read-only fixed inputs and same-frame grid metadata; no domain labels from gas."""
import json,hashlib
import numpy as np
from pathlib import Path
from problem3.continuous.src.common import BASE,CACHE,dump
from problem3.continuous.src.data import Data
from problem3.src.io import load_heat
P=BASE/'phase7';LOCAL=CACHE/'phase7';LOCAL.mkdir(exist_ok=True)
class Inputs(Data):
    def __init__(self):
        super().__init__();self.grid_hash={};self.grid_metadata={}
        for h in self.heats:
            q,_=load_heat(h);w=q['wavelength'];signature=hashlib.sha256(w.tobytes()).hexdigest();self.grid_hash[h]=signature;self.grid_metadata[h]=dict(wavelength_sha256=signature,first_nm=float(w[0]),last_nm=float(w[-1]),channels=len(w))
        self.spectral={}
    def x(self,h,feature,full=False):
        if feature.startswith('matched_'):
            _,optical,process=feature.split('|');a=np.column_stack([super().x(h,optical,True),super().x(h,process,True)]);return a if full else a[self.z[h]['idx']]
        return super().x(h,feature,full)
    def components(self,h):
        if h not in self.spectral:
            z=np.load(CACHE/'phase6'/(h+'_spectral.npz'));idx=self.z[h]['idx'];self.spectral[h]=np.column_stack([z[n][idx] for n in ['background_shape64','peak_share64','peak_background_ratio64']]).astype(float)
        return self.spectral[h]
    def state(self,h):return np.column_stack([self.z[h]['time_axis'][self.z[h]['idx']]/600,self.z[h]['oxygen_raw'][self.z[h]['idx']]/3500])
