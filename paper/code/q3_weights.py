"""Core Q3 OOF simplex optimizer from the frozen implementation."""
import numpy as np
from scipy.optimize import minimize

def simplex(P,y,w):
    # P[n,alg], exact nonnegative sum-one least squares on OOF predictions.
    C=P.T@(P*w[:,None]);D=P.T@(y*w);result=minimize(lambda z:float(z@C@z-2*z@D),np.full(P.shape[1],1/P.shape[1]),jac=lambda z:2*(C@z-D),bounds=[(0,1)]*P.shape[1],constraints=[dict(type='eq',fun=lambda z:z.sum()-1,jac=lambda z:np.ones_like(z))],method='SLSQP',options=dict(ftol=1e-10,maxiter=100))
    if not result.success:raise ValueError('simplex stacking did not converge: '+result.message)
    z=np.maximum(0,result.x);return z/z.sum()

if __name__ == '__main__':
    y = np.linspace(0, 1, 20)
    P = np.column_stack([y, y + 1])
    weights = simplex(P, y, np.ones(20)/20)
    assert np.all(weights >= 0) and np.isclose(weights.sum(), 1)
    assert weights[0] > .999
    print('Q3 nonnegative OOF sum-one weights verified.')
