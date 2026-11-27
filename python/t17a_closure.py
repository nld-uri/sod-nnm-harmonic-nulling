"""Closure test: SOD covector leakage on one SSM orbit window, exact 3 periods vs one sample short, beta = 0..0.01."""
import numpy as np, sys, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp; from scipy.linalg import eigh
from ssm_param import ssm; import nl
for n_end in (380,379):
  print('window of', 'exactly 3 periods' if n_end==380 else 'one sample short')
  for beta in [0,1e-5,1e-4,1e-3,1e-2]:
      S=ssm(np.eye(2),nl.K,beta*nl.K,[(0,-1,0.5)],0,13); W=S['W']; lam=S['lam']
      Om=lambda r: lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
      r0=0.25; y0=sum(w*r0**(p+q) for (p,q),w in W.items()).real
      T=2*np.pi/Om(r0); dt=T/126; t=np.arange(0,3*T+3*dt,dt)
      s=solve_ivp(nl.f,[0,t[-1]],y0,t_eval=t,args=(beta,),rtol=1e-12,atol=1e-14,method='DOP853'); X=s.y[:2].T[:n_end]
      xc=X[1:-1]; v=(X[2:]-X[:-2])/(2*dt); mu,P=eigh(v.T@v,xc.T@xc); psi=P[:,0]
      H1=sum(2*w[:2]*r0**(p+q) for (p,q),w in W.items() if p-q==1); H3=sum(2*w[:2]*r0**(p+q) for (p,q),w in W.items() if p-q==3)
      # exact-derivative version
      V=s.y[2:].T[:n_end][1:-1]; mu2,P2=eigh(V.T@V,xc.T@xc)
      print(beta, "psi",np.round(psi/psi[0],3)," leak cd",abs(psi@H3)/abs(psi@H1)," exact-v psi",np.round(P2[:,0]/P2[0,0],3),abs(P2[:,0]@H3)/abs(P2[:,0]@H1))
