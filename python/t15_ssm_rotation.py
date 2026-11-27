"""Damping-induced rotation of the frozen-orbit SOD covector on the SSM: angle(psi_damped, psi_undamped)
   vs beta/rho for C=beta K, Kerschen 2-DOF NNM1. Fit: angle ~ C (beta/rho)^2."""
import numpy as np, sys; 
from scipy.linalg import eigh
from ssm_param import ssm
import nl
K=nl.K; M=np.eye(2); th=np.linspace(0,2*np.pi,512,endpoint=False)
def ang(a,b): a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); return np.degrees(np.arccos(min(1,abs(a@b))))
pts=[]
for beta in [3e-5,1e-4,3e-4,1e-3,3e-3]:
    S=ssm(M,K,beta*K,[(0,-1,0.5)],0,9); S0=ssm(M,K,0*K,[(0,-1,0.5)],0,9)
    for r in [0.1,0.05,0.03,0.02,0.01,0.005]:
        a=[]
        for SS in (S,S0):
            Y=np.zeros((4,len(th)),complex)
            for (p,q),w in SS['W'].items(): Y+=np.outer(w,r**(p+q)*np.exp(1j*(p-q)*th))
            Y=Y.real; X,V=Y[:2].T,Y[2:].T; mu,P=eigh(V.T@V,X.T@X); a.append(P[:,0])
        d=ang(a[0],a[1])
        if 1e-4<d<3: pts.append((beta/r,d))
pts=np.array(pts); np.save("figdata_ssm_rot.npy",pts); c=np.polyfit(np.log(pts[:,0]),np.log(pts[:,1]),1); print("slope",c[0]," C=",np.exp(c[1]),"n",len(pts))
print("max rel dev from fit:",np.max(abs(pts[:,1]/np.exp(np.polyval(c,np.log(pts[:,0])))-1)))
