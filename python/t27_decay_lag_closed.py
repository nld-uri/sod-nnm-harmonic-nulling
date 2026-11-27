"""SOD-NNM, review M6: noise on damped decays (Kerschen 2-DOF, C = 0.01 K, start on the NNM1 SSM at rho=0.3).
   t18 part (5) found lag-3 covariances WORSE than plain SOD on decay windows. Hypothesis: the lagged products
   v[:-L]^T v[L:] drop L samples, so the window no longer closes (closure defect O(L/N), cf. the one-sample test).
   Test: after period-differenced freezing the window is nearly periodic, so use CIRCULAR lags and CIRCULAR
   central differences on the N-sample window. Turning-point windows of 3 periods, 126 spp, 20 realizations.
   Metric: leakage |psi^T X3|/|psi^T X1| with SSM harmonics at the window centre; frequency vs Omega(rho_c)."""
import numpy as np, sys, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp; from scipy.linalg import eigh; from scipy.optimize import brentq
from ssm_param import ssm; import nl
beta=0.01
S=ssm(np.eye(2),nl.K,beta*nl.K,[(0,-1,0.5)],0,13); W=S['W']; lam=S['lam']
Om=lambda r: lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
al=lambda r: lam.real+sum((c*r**(p+q-1)).real for (p,q),c in S['R'].items())
Hh=lambda r,k: sum(2*w[:2]*r**(p+q) for (p,q),w in W.items() if p-q==k)
leak=lambda psi,r: abs(psi@Hh(r,3))/abs(psi@Hh(r,1))
rho0=0.3; y0=sum(w*rho0**(p+q) for (p,q),w in W.items()).real; Tend=400
s=solve_ivp(nl.f,[0,Tend],y0,args=(beta,),rtol=1e-12,atol=1e-14,method='DOP853',dense_output=True)
tg=np.arange(0,Tend,0.01); v1=s.sol(tg)[2]
tp=[brentq(lambda x: s.sol(x)[2],tg[i],tg[i+1]) for i in np.where((v1[:-1]>0)&(v1[1:]<=0))[0]]
sy=lambda A:(A+A.T)/2
def sod(X,h,lag,circ):
    """X: N samples spanning the window. circ: periodic differences and lags; else open (t18 style, X has 1 extra sample each end)."""
    if circ:
        v=(np.roll(X,-1,0)-np.roll(X,1,0))/(2*h); x=X
        A=sy(v.T@np.roll(v,-lag,0)) if lag else v.T@v; B=sy(x.T@np.roll(x,-lag,0)) if lag else x.T@x
    else:
        x=X[1:-1]; v=(X[2:]-X[:-2])/(2*h)
        A=sy(v[:-lag].T@v[lag:]) if lag else v.T@v; B=sy(x[:-lag].T@x[lag:]) if lag else x.T@x
    try:
        mu,P=eigh(A,B); wt=np.sqrt(mu[0]); return P[:,0], np.arcsin(min(wt*h,1))/h
    except Exception: return np.array([np.nan,np.nan]), np.nan
rng=np.random.default_rng(0)
if __name__=="__main__":
    print("leakage (frequency error) medians; columns: open plain | open lag3 | frozen open plain | frozen open lag3 | frozen circ plain | frozen circ lag3")
    for j in [3,25]:
        t0,t1=tp[j],tp[j+3]; rc=rho0*np.exp(al(0.2)*(t0+t1)/2); T=(t1-t0)/3; N=3*126; h=T/126; tc=(t0+t1)/2
        tsE=t0+h*np.arange(-1,N+1); tsC=t0+h*np.arange(N); sc=s.sol(tsE)[:2].std(1)
        raw=np.linalg.norm(Hh(rc,3))/np.linalg.norm(Hh(rc,1))
        print(f"rho={rc:.3f}, raw |X3|/|X1| = {raw:.1e}, Omega = {Om(rc):.6f}")
        for nz in [0,1e-4,1e-3,1e-2]:
            r=[]
            for rep in range(20 if nz else 1):
                def rec(ts): return s.sol(ts)[:2].T+nz*sc*rng.standard_normal((len(ts),2))
                XE=rec(tsE); XEp=rec(tsE+T); XEm=rec(tsE-T); XfE=XE-((tsE-tc)/T)[:,None]*(XEp-XEm)/2
                XfC=XfE[1:-1]                       # same samples, N points spanning the window
                row=[]
                for X,lag,circ in [(XE,0,False),(XE,3,False),(XfE,0,False),(XfE,3,False),(XfC,0,True),(XfC,3,True)]:
                    p,wh=sod(X,h,lag,circ); row+=[leak(p,rc),abs(wh/Om(rc)-1)]
                r.append(row)
            m=np.nanmedian(np.array(r),0)
            print(f"  noise={nz:.0e}: "+" | ".join(f"{m[2*i]:.1e} ({m[2*i+1]:.0e})" for i in range(6)),flush=True)
