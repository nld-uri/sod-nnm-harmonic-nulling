"""Test: does decay compensation restore the SOD covector (harmonic nulling) on a damped NNM1 decay?
   Kerschen 2-DOF, C = beta K. Decay started on the SSM (ssm_param.py). At target amplitudes rho, windows start
   where the SSM amplitude equals rho. Estimators, all real symmetric SOD with central differences:
     A  L periods of the conservative backbone (as in SOD-NNM, Sec. 7)
     B  L true periods 2 pi/Omega(rho) (SSM)
     C  B + compensation  x~(t) = exp(-alpha (t - t_c)) x(t),  alpha from the SSM
     D  practical: period and alpha estimated from the window itself (2 fixed-point passes):
        Omega from SOD of the compensated window, alpha from a log-fit of the window energy.
   Metrics: leakage  |psi^T X3| / |psi^T X1|  with complex SSM harmonics at the window's centre rho
   (|.| over cos and sin parts), raw ratio |X3|/|X1|, and the frozen-orbit value (SOD of the SSM orbit at fixed rho)."""
import numpy as np, sys, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from ssm_param import ssm
import nl
beta=float(sys.argv[1]) if len(sys.argv)>1 else 0.01
K=nl.K; M=np.eye(2); S=ssm(M,K,beta*K,[(0,-1,0.5)],0,13); W=S['W']; lam=S['lam']
Om=lambda r: lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
al=lambda r: lam.real+sum((c*r**(p+q-1)).real for (p,q),c in S['R'].items())
th=np.linspace(0,2*np.pi,1024,endpoint=False)
def orbit(r,theta=th):
    Y=np.zeros((4,np.size(theta)),complex)
    for (p,q),w in W.items(): Y+=np.outer(w,r**(p+q)*np.exp(1j*(p-q)*np.atleast_1d(theta)))
    return Y.real
def harm(r,k):                       # complex x-harmonic k: x = Re(sum_k Hk e^{ik theta})*...; returns 2*sum W_pq rho^{p+q}
    return sum(2*w[:2]*r**(p+q) for (p,q),w in W.items() if p-q==k)
def leak(psi,r): return abs(psi@harm(r,3))/abs(psi@harm(r,1))
def raw(r): return np.linalg.norm(harm(r,3))/np.linalg.norm(harm(r,1))
def sod(X,dt):
    xc=X[1:-1]; v=(X[2:]-X[:-2])/(2*dt); mu,P=eigh(v.T@v,xc.T@xc); return np.sqrt(mu[0]),P[:,0]
def frozen(r):
    Y=orbit(r); X,V=Y[:2].T,Y[2:].T; mu,P=eigh(V.T@V,X.T@X); return P[:,0]
BB1=__import__('pickle').load(open('bb.pkl','rb'))[0]
def Om_cons(E): return np.interp(np.log(E),np.log(BB1[:,0]),BB1[:,1]) if E>BB1[0,0] else 1.0
# decay on the SSM from rho0 (reduced dynamics gives rho(t), theta(t) exactly up to series truncation)
rho0=0.3; dt=0.05; T_end=np.log(0.008/rho0)/al(0.0); t=np.arange(0,T_end,dt)
s=solve_ivp(nl.f,[0,T_end],orbit(rho0,0.0)[:,0],t_eval=t,args=(beta,),rtol=1e-12,atol=1e-14,method='DOP853')
X=s.y[:2].T; E=nl.H(X,s.y[2:].T)
rr=solve_ivp(lambda tt,y: [al(y[0])*y[0]],[0,T_end],[rho0],t_eval=t,rtol=1e-12).y[0]
from scipy.interpolate import CubicSpline
CS=CubicSpline(t,X)                                   # practical resampling of the sampled record (126 spp)
def window(i0,Nw,comp=None):                          # integer-sample window (closure error up to dt/2)
    Xw=X[i0:i0+Nw+2].copy(); tw=t[i0:i0+Nw+2]
    if comp is not None: Xw*=np.exp(-comp*(tw-tw.mean()))[:,None]
    return Xw,dt
def rwindow(t0,Tw,L,comp=None,spp=126):               # resampled window: exactly L periods of length Tw
    N=int(L*spp); h=L*Tw/N; tw=t0+h*np.arange(-1,N+1); Xw=CS(tw)
    if comp is not None: Xw*=np.exp(-comp*(tw-tw.mean()))[:,None]
    return Xw,h
print(f"beta={beta}: rows = target rho; entries = leakage |psi^T X3|/|psi^T X1| (median over 12 window phases)")
print(f"{'rho':>6} {'raw':>8} {'frozen':>8} | " + " | ".join(f"L={L:g}: {'A':>7} {'B':>7} {'C':>7} {'D':>7}" for L in (1,3)))
out=[]
for r0 in [0.25,0.15,0.1,0.06,0.04,0.025,0.015]:
    i_r=np.argmin(abs(rr-r0)); T_true=2*np.pi/Om(r0); step=int(T_true/dt/12)
    row=[r0,raw(r0),leak(frozen(r0),r0)]
    for L in (1,3):
        res={k:[] for k in 'ABCD'}
        for j in range(12):
            i0=i_r+j*step; rc=rr[min(i0+int(L*T_true/dt/2),len(rr)-1)]
            NB=int(round(L*T_true/dt)); t0=t[i0]
            res['A'].append(leak(sod(*window(i0,NB))[1],rc))                  # true period, rounded to samples
            res['B'].append(leak(sod(*rwindow(t0,T_true,L))[1],rc))           # true period, resampled exactly
            res['C'].append(leak(sod(*rwindow(t0,T_true,L,al(rc)))[1],rc))    # + SSM decay compensation
            # D: period and decay rate estimated from the data (energy log-fit; SOD of compensated window)
            Tw=2*np.pi/Om_cons(E[i0]); a_hat=0.0
            for it in range(6):
                Xw,h=rwindow(t0,Tw,L,a_hat); tw=t0+h*np.arange(-1,len(Xw)-1)
                Ew=nl.H(CS(tw),CS(tw,1)); a_hat=0.5*np.polyfit(tw,np.log(Ew),1)[0]
                w_hat,psi=sod(*rwindow(t0,Tw,L,a_hat)); Tw=2*np.pi/w_hat
            res['D'].append(leak(sod(*rwindow(t0,Tw,L,a_hat))[1],rc)); res.setdefault('Terr',[]).append(Tw/T_true-1); res.setdefault('aerr',[]).append(a_hat/al(rc)-1)
        row+= [np.median(res[k]) for k in 'ABCD']; row+=[np.median(np.abs(res['Terr'])),np.median(np.abs(res['aerr']))]
    out.append(row)
    print(f"{r0:6.3f} {row[1]:8.1e} {row[2]:8.1e} | " + " | ".join(f"{'':>6} {row[3+6*m]:7.1e} {row[4+6*m]:7.1e} {row[5+6*m]:7.1e} {row[6+6*m]:7.1e} (T {row[7+6*m]:.0e}, a {row[8+6*m]:.0e})" for m in (0,1)))
np.save(f'figdata_comp_b{beta:g}.npy',np.array(out))
