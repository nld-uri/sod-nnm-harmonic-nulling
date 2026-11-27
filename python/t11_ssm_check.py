"""Check the normal-form/SSM parametrization against shooting NNMs of the Kerschen et al. (2009) 2-DOF system,
   and test the invariant-manifold interpretation of the SOD covector psi_1."""
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh
from ssm_param import ssm, harmonics
import nl
M=np.eye(2); K=nl.K; C=np.zeros((2,2)); cub=[(0,-1,0.5)]
for order in [5,9,13]:
    S=ssm(M,K,C,cub,0,order)
    print("order",order," R21..:",{k:np.round(v,6) for k,v in S['R'].items()})
S=ssm(M,K,C,cub,0,15)
print("max |Im W_x| :",max(abs(w[:2].imag).max() for w in S['W'].values()))
bb=nl.nnm_backbone(+1,amps=np.array([0.05,0.1,0.2,0.3,0.45,0.6,0.8,1.0,1.2]))
def angle(a,b): a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); return np.degrees(np.arccos(min(1,abs(a@b))))
q0=np.array([1.,7.])
print(f"{'a':>5} {'rho':>8} {'w_shoot':>9} {'Om_nf':>9} {'relerr':>8} {'ang(psi,q_nf)':>13} {'ang(psi,q0)':>11} {'ang(q_nf,q0)':>12}")
from scipy.integrate import solve_ivp
for b in bb:
    a=b['a']
    try: rho=brentq(lambda r: harmonics(S,r)[0][:,0].sum()-a,1e-6,0.6)
    except ValueError: print(f"{a:5.2f}  outside series range"); continue
    X,Om=harmonics(S,rho)
    # SOD covector on one exact period
    Th=np.pi/b['w']; s=solve_ivp(nl.f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
    tt=np.linspace(0,2*Th,4001)[:-1]; Y=s.sol(tt); Sx=Y[:2]@Y[:2].T; Sv=Y[2:]@Y[2:].T
    mu,P=eigh(Sv,Sx); psi=P[:,0]
    qnf=np.array([X[3,1],-X[3,0]])            # orthogonal to X3 (n=2)
    print(f"{a:5.2f} {rho:8.4f} {b['w']:9.6f} {Om:9.6f} {Om/b['w']-1:8.1e} {angle(psi,qnf):13.2e} {angle(psi,q0):11.3f} {angle(qnf,q0):12.3f}")
