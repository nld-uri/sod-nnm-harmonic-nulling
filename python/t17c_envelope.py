"""Synthetic motion built from the SSM parametrization: true manifold motion rho(t) vs scalar envelope vs frozen orbit,
   3-period windows, with and without compensation. Isolates why scalar compensation fails."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.linalg import eigh
from ssm_param import ssm; import nl
beta=0.01; S=ssm(np.eye(2),nl.K,beta*nl.K,[(0,-1,0.5)],0,13); W=S['W']; lam=S['lam']
Om=lambda r: lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
al=lambda r: lam.real+sum((c*r**(p+q-1)).real for (p,q),c in S['R'].items())
Hh=lambda r,k: sum(2*w[:2]*r**(p+q) for (p,q),w in W.items() if p-q==k)
def X_of(r,th): return sum(np.outer(r**(p+q)*np.exp(1j*(p-q)*th),w[:2]) for (p,q),w in W.items()).real
for r0 in [0.25,0.15,0.08]:
    T=2*np.pi/Om(r0); N=378; h=3*T/N; tt=h*np.arange(-1,N+1); a=al(r0)
    th=Om(r0)*tt; rt=r0*np.exp(a*tt)
    cases={"manifold motion (rho(t))":X_of(rt,th),"scalar envelope":np.exp(a*tt)[:,None]*X_of(r0*np.ones_like(tt),th),"frozen (no decay)":X_of(r0*np.ones_like(tt),th)}
    out=[]
    for name,X in cases.items():
        for comp in [0,a]:
            Xc=X*np.exp(-comp*(tt-tt.mean()))[:,None]; xc=Xc[1:-1]; v=(Xc[2:]-Xc[:-2])/(2*h)
            mu,P=eigh(v.T@v,xc.T@xc); psi=P[:,0]; out.append(f"{name}{' +comp' if comp else ''}: {abs(psi@Hh(r0,3))/abs(psi@Hh(r0,1)):.1e}")
    print(f"rho={r0}: "+" | ".join(out))
