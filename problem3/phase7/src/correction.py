"""Importable small Ridge correction with heat-equal train-only moments."""
import numpy as np
from problem3.phase6.src.common import heat_moments

class Correction:
    def __init__(self,xs,ys,alpha=.1):
        self.mu,self.sd=heat_moments(xs);self.mean=float(np.mean([y.mean() for y in ys]));X=np.concatenate([(x-self.mu)/self.sd for x in xs]);Y=np.concatenate([y-self.mean for y in ys]);w=np.concatenate([np.full(len(x),1/(len(xs)*len(x))) for x in xs]);self.coef=np.linalg.solve(X.T@(w[:,None]*X)+alpha*np.eye(X.shape[1]),X.T@(w*Y));self.alpha=alpha
    def predict(self,x):return self.mean+(x-self.mu)/self.sd@self.coef
