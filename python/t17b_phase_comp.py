"""Event-locked 3-period windows on a damped decay started on the SSM: turning points vs zero crossings of x1,
   with and without exp(-alpha t) compensation (alpha from SSM or from the window energy). Usage: python t17b_phase_comp.py beta"""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp; from scipy.linalg import eigh
from scipy.optimize import brentq
from ssm_param import ssm; import nl
import sys; beta=float(sys.argv[1]); S=ssm(np.eye(2),nl.K,beta*nl.K,[(0,-1,0.5)],0,13); W=S['W']; lam=S['lam']
Om=lambda r: lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
al=lambda r: lam.real+sum((c*r**(p+q-1)).real for (p,q),c in S['R'].items())
H=lambda r,k: sum(2*w[:2]*r**(p+q) for (p,q),w in W.items() if p-q==k)
rho0=0.3; y0=sum(w*rho0**(p+q) for (p,q),w in W.items()).real
s=solve_ivp(nl.f,[0,4/beta],y0,args=(beta,),rtol=1e-12,atol=1e-14,method='DOP853',dense_output=True)
tg=np.arange(0,4/beta,0.01); v1=s.sol(tg)[2]
tp=[brentq(lambda x: s.sol(x)[2],tg[i],tg[i+1]) for i in np.where((v1[:-1]>0)&(v1[1:]<=0))[0]]   # maxima of x1
tz=[brentq(lambda x: s.sol(x)[0],tg[i],tg[i+1]) for i in np.where((s.sol(tg)[0][:-1]>0)&(s.sol(tg)[0][1:]<=0))[0]]  # downward zero crossings
def sodw(t0,t1,comp=0,N=378):
    h=(t1-t0)/N; tw=t0+h*np.arange(-1,N+1); X=s.sol(tw)[:2].T*np.exp(-comp*(tw-(t0+t1)/2))[:,None]
    xc=X[1:-1]; v=(X[2:]-X[:-2])/(2*h); mu,P=eigh(v.T@v,xc.T@xc); return P[:,0]
for name,ev in [("turning points",tp),("zero crossings",tz)]:
    print(name)
    for j in [1,5,15,30,50]:
        t0,t1=ev[j],ev[j+3]; rc=rho0*np.exp(al(0.2)*(t0+t1)/2)
        a_hat=0.5*np.log(nl.H(s.sol(t1)[:2],s.sol(t1)[2:])/nl.H(s.sol(t0)[:2],s.sol(t0)[2:]))/(t1-t0)
        out=[]
        for comp in [0,al(rc),a_hat]:
            psi=sodw(t0,t1,comp); out.append(abs(psi@H(rc,3))/abs(psi@H(rc,1)))
        print(f"  rho={rc:.3f}  raw={np.linalg.norm(H(rc,3))/np.linalg.norm(H(rc,1)):.1e}  leak none={out[0]:.4e} SSM-alpha={out[1]:.4e} data-alpha={out[2]:.4e}  (a_hat/alpha-1={a_hat/al(rc)-1:.2e})  change SSM/data={out[1]/out[0]-1:+.4f}/{out[2]/out[0]-1:+.4f}")
print("min over psi of |psi^T H3|/|psi^T H1| (complex harmonics):")
ph=np.linspace(0,np.pi,200001)
for rc in [0.27,0.17,0.11,0.06,0.03]:
    Ps=np.vstack([np.cos(ph),np.sin(ph)]); L=abs(Ps.T@H(rc,3))/abs(Ps.T@H(rc,1)); k=np.argmin(L)
    A3,B3=H(rc,3).real,H(rc,3).imag
    print(f"  rho={rc}: min leak={L[k]:.1e}  |B3|/|A3|={np.linalg.norm(B3)/np.linalg.norm(A3):.1e}  angle(A3,B3)={np.degrees(np.arccos(abs(A3@B3)/np.linalg.norm(A3)/np.linalg.norm(B3))):.1f}")
