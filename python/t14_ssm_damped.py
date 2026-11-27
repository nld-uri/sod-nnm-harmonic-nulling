"""Damped case: spectral submanifold (SSM) of NNM1 vs windowed SOD on the free decay of SOD-NNM, Sec. 7.
   System: Kerschen 2-DOF, C = beta K, beta = 0.01 (nl.f). SSM in normal-form style (ssm_param.py), the
   primary SSM of Haller & Ponsioen (2016), Theorem 3; spectral quotient sigma(E) = Int(Re l2/Re l1) = 3.
   Reduced dynamics z = rho e^{i theta}:  rho' = a(rho) rho,  theta' = Omega(rho)  (damped backbone).
   Predictions at each window's rho:
     Omega(rho)            instantaneous frequency on the SSM;
     frozen-orbit SOD      SOD of the SSM orbit at fixed rho (x and v rows of W, theta uniform): what SOD would
                           return with no window or decay effect;
   compared with windowed SOD (plain; symmetric boundary correction) on the numerical decay."""
import numpy as np, pickle, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.linalg import eigh
from ssm_param import ssm
import nl
import sys
beta=float(sys.argv[2]) if len(sys.argv)>2 else 0.01; K=nl.K; M=np.eye(2); C=beta*K; n=2
S=ssm(M,K,C,[(0,-1,0.5)],0,13); lam=S['lam']; W=S['W']
ev=np.linalg.eigvals(np.block([[np.zeros((2,2)),np.eye(2)],[-K,-C]]))
l2=ev[np.argmax(abs(ev.imag))]; print("lambda1 =",lam," lambda2 =",l2," sigma(E) =",int(l2.real/lam.real))
print("nonresonance |p l + q lb - l2|, 2<=p+q<=3:",min(abs(p*lam+(m-p)*lam.conjugate()-l)
      for m in (2,3) for p in range(m+1) for l in (l2,l2.conjugate())))
print("R coefficients:",{k:np.round(v,6) for k,v in S['R'].items()})
def Omega(r): return lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
def alpha(r): return lam.real+sum((c*r**(p+q-1)).real for (p,q),c in S['R'].items())
th=np.linspace(0,2*np.pi,512,endpoint=False)
def orbit(r):
    Y=np.zeros((4,len(th)),complex)
    for (p,q),w in W.items(): Y+=np.outer(w,r**(p+q)*np.exp(1j*(p-q)*th))
    return Y.real
def Hmean(r): Y=orbit(r); return nl.H(Y[:2].T,Y[2:].T).mean()
def frozen_sod(r):
    Y=orbit(r); X,V=Y[:2].T,Y[2:].T; mu,P=eigh(V.T@V,X.T@X); return np.sqrt(mu[0]),P[:,0],np.linalg.inv(P).T[:,0]
# conservative backbone for reference (same code, C=0)
S0=ssm(M,K,0*C,[(0,-1,0.5)],0,13)
def Omega0(r): return S0['lam'].imag+sum((c*r**(p+q-1)).imag for (p,q),c in S0['R'].items())
# numerical decay (identical to nl8)
import sys
START=sys.argv[1] if len(sys.argv)>1 else 'nnm'
dt=0.05; T_end=float(sys.argv[3]) if len(sys.argv)>3 else 1200; t=np.arange(0,T_end,dt)
RHO0=0.45                                       # SSM start radius (stored run14_ssm.pkl and the paper use 0.45)
if START=='ssm': z0=orbit(RHO0)[:,0]          # on the damped SSM, theta=0
else: z0=np.array([3.0,2.9573*3.0,0,0])        # on the conservative NNM1 at a=3 (as nl8)
s=solve_ivp(nl.f,[0,T_end],z0,t_eval=t,args=(beta,),rtol=1e-11,atol=1e-12,method='DOP853')
X=s.y[:2].T; Vx=s.y[2:].T; E=nl.H(X,Vx)
# off-manifold content: mode-2 modal amplitude energy fraction (linear modes (1,1),(1,-1))
q2=(X[:,0]-X[:,1])/np.sqrt(2); v2=(Vx[:,0]-Vx[:,1])/np.sqrt(2)
def windowed(Xw):
    xc=Xw[1:-1]; vd=(Xw[2:]-Xw[:-2])/(2*dt); Nw=len(xc); T=(Nw-1)*dt
    Sx=xc.T@xc/Nw; Sv=vd.T@vd/Nw; Bd=(np.outer(xc[-1],vd[-1])-np.outer(xc[0],vd[0]))/T
    mu,P=eigh(Sv,Sx); mus,Ps=eigh(Sv-(Bd+Bd.T)/2,Sx)
    m0=np.linalg.inv(P).T[:,0]; ms=np.linalg.inv(Ps).T[:,0]          # smooth modes (columns)
    return np.sqrt(mu[0]),P[:,0],np.sqrt(max(mus[0],0)),Ps[:,0],m0,ms
def ang(a,b): a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); return np.degrees(np.arccos(min(1,abs(a@b))))
rmax=0.5
out={}; nskip={}
for L in ([3.0] if len(sys.argv)>3 else [1.0,1.37,2.0,3.0,3.37]):
    rows=[]; i0=0
    while True:
        r_est=None
        Tloc=2*np.pi/1.0 if E[i0]<1e-3 else 2*np.pi/np.interp(np.log(E[i0]),np.log(pickle.load(open('bb.pkl','rb'))[0][:,0]),pickle.load(open('bb.pkl','rb'))[0][:,1])
        Lw=int(round(L*Tloc/dt))
        if i0+Lw>=len(t): break
        seg=slice(i0,i0+Lw); Em=E[seg].mean(); i0+=int(0.5*Tloc/dt)
        if Em>Hmean(rmax): continue
        r=brentq(lambda r: Hmean(r)-Em,1e-6,rmax)
        try:
            w0,p0,ws,ps,m0,ms=windowed(X[seg]); wf,pf,mf=frozen_sod(r)
        except np.linalg.LinAlgError:                     # Sigma_x not positive definite (frozen orbit degenerate at very low rho)
            nskip[L]=nskip.get(L,0)+1; continue
        off=np.mean(0.5*(v2[seg]**2+3*q2[seg]**2))/Em
        rows.append([Em,r,Omega(r),Omega0(r),wf,w0,ws,ang(p0,pf),ang(ps,pf),alpha(r),ang(m0,mf),ang(ms,mf),off,ang(pf,[1,7])])
    out[L]=np.array(rows)
pickle.dump(out,open(f'run14_{START}.pkl' if beta==0.01 and T_end==1200 else f'run14_{START}_b{beta:g}.pkl','wb'))
print("start rho =",RHO0 if START=='ssm' else None,"; windows skipped (Sigma_x not positive definite):",sum(nskip.values()),"of",sum(nskip.values())+sum(len(v) for v in out.values()),dict(nskip))
R=out[3.0]
print("\npsi angle windowed vs frozen by energy:",[(f"{r[0]:.1e}",f"{r[7]:.2f}",f"{r[13]:.2f}") for r in R[::max(1,len(R)//8)]])
print("\nDamping effect on the backbone and frozen-orbit SOD (window 3 periods grid):")
print(f"{'H':>9} {'rho':>6} {'Omega_SSM':>10} {'Om-Om0':>9} {'frozenSOD/Om-1':>14} {'zeta_eff':>9}")
for r in R[::max(1,len(R)//10)]: print(f"{r[0]:9.2e} {r[1]:6.3f} {r[2]:10.6f} {r[2]-r[3]:+9.1e} {r[4]/r[2]-1:+14.2e} {-r[9]/np.hypot(r[9],r[2]):9.2e}")
print("\nMedian relative frequency errors vs Omega_SSM, and psi angles vs frozen-orbit psi:")
print(f"{'window':>7} {'N':>4} {'SOD':>9} {'sym-corr':>9} {'ang psi SOD':>11} {'corr':>9} {'ang mode SOD':>12} {'corr':>9} {'off-man E':>9}")
for L,R in out.items():
    md=lambda y: np.median(abs(y))
    print(f"{L:7.2f} {len(R):4d} {md(R[:,5]/R[:,2]-1):9.2e} {md(R[:,6]/R[:,2]-1):9.2e} {np.median(R[:,7]):11.2e} {np.median(R[:,8]):9.2e} {np.median(R[:,10]):12.2e} {np.median(R[:,11]):9.2e} {np.median(R[:,12]):9.1e}")
