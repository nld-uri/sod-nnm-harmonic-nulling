"""Harmonic-wise decay compensation before SOD (extension of t17). Kerschen 2-DOF, C = beta K, NNM1 SSM.
   (1) Synthetic SSM motion, 3-period turning-point window: scalar compensation exp(-alpha t) vs
       harmonic-wise exp(-k alpha t) applied to harmonic k (oracle split by monomial p-q) vs
       order-wise exp(-(p+q) alpha t) (oracle split by monomial p+q; reproduces the frozen orbit).
   (2) Practical version on the simulated decay: FFT band-split of an extended segment around each odd
       harmonic k of the window frequency, band k compensated by exp(-k alpha_hat t), recombined, SOD.
   Metric: leakage |psi^T X3|/|psi^T X1| with complex SSM harmonics at the window centre."""
import numpy as np, sys, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp; from scipy.linalg import eigh; from scipy.optimize import brentq
from ssm_param import ssm; import nl
beta=float(sys.argv[1]) if len(sys.argv)>1 else 0.01
S=ssm(np.eye(2),nl.K,beta*nl.K,[(0,-1,0.5)],0,13); W=S['W']; lam=S['lam']
Om=lambda r: lam.imag+sum((c*r**(p+q-1)).imag for (p,q),c in S['R'].items())
al=lambda r: lam.real+sum((c*r**(p+q-1)).real for (p,q),c in S['R'].items())
Hh=lambda r,k: sum(2*w[:2]*r**(p+q) for (p,q),w in W.items() if p-q==k)
leak=lambda psi,r: abs(psi@Hh(r,3))/abs(psi@Hh(r,1))
def sod_psi(X,h):
    xc=X[1:-1]; v=(X[2:]-X[:-2])/(2*h); mu,P=eigh(v.T@v,xc.T@xc); return P[:,0]
print(f"beta={beta}\n(1) synthetic SSM motion, 3 periods from a turning point")
for r0 in [0.25,0.15,0.08]:
    T=2*np.pi/Om(r0); N=378; h=3*T/N; tt=h*np.arange(-1,N+1); tc=tt.mean(); a=al(r0)
    rt=r0*np.exp(a*tt); th=Om(r0)*tt      # constant-rate approximation of the reduced dynamics
    def build(weight):
        return sum(np.outer(weight(p,q)*rt**(p+q)*np.exp(1j*(p-q)*th),w[:2]) for (p,q),w in W.items()).real
    res={'none':build(lambda p,q:1),
         'scalar':build(lambda p,q:np.exp(-a*(tt-tc))),
         'harmonic':build(lambda p,q:np.exp(-abs(p-q)*a*(tt-tc))),
         'order':build(lambda p,q:np.exp(-(p+q)*a*(tt-tc)))}
    rc=r0*np.exp(a*tc)
    print(f"  rho={r0}: "+"  ".join(f"{k}={leak(sod_psi(X,h),rc):.1e}" for k,X in res.items()))
# (2) practical: simulated decay, FFT band-split
rho0=0.3; y0=sum(w*rho0**(p+q) for (p,q),w in W.items()).real; Tend=min(4/beta,400)
s=solve_ivp(nl.f,[0,Tend],y0,args=(beta,),rtol=1e-12,atol=1e-14,method='DOP853',dense_output=True)
tg=np.arange(0,Tend,0.01); v1=s.sol(tg)[2]
tp=[brentq(lambda x: s.sol(x)[2],tg[i],tg[i+1]) for i in np.where((v1[:-1]>0)&(v1[1:]<=0))[0]]
def bandsplit_comp(t0,t1,a_hat,kmax=7,pad=2,spp=126):
    """segment [t0-pad*T, t1+pad*T] sampled at spp per period; FFT mask around k*Om for odd k;
       band k multiplied by exp(-k a_hat (t-tc)); returns the window [t0,t1] (plus one sample each side)."""
    T=(t1-t0)/3; h=T/spp; n0=pad*spp; N=3*spp; ts=t0+h*np.arange(-n0-1,N+n0+1); X=s.sol(ts)[:2].T; tc=(t0+t1)/2
    F=np.fft.rfft(X,axis=0); f=np.fft.rfftfreq(len(ts),h)*2*np.pi; w0=2*np.pi/T; Y=np.zeros_like(X)
    for k in range(1,kmax+1,2):
        m=(abs(f-k*w0)<w0); Xk=np.fft.irfft(F*m[:,None],n=len(ts),axis=0); Y+=Xk*np.exp(-k*a_hat*(ts-tc))[:,None]
    return Y[n0:n0+N+2],h
def plain(t0,t1,comp=0,spp=126):
    N=3*spp; h=(t1-t0)/N; ts=t0+h*np.arange(-1,N+1); X=s.sol(ts)[:2].T*np.exp(-comp*(ts-(t0+t1)/2))[:,None]; return X,h
print("(2) simulated decay, turning-point windows of 3 periods; FFT band-split compensation")
for j in [3,10,25,45]:
    if j+3>=len(tp): break
    t0,t1=tp[j],tp[j+3]; rc=rho0*np.exp(al(0.2)*(t0+t1)/2)
    a_hat=0.5*np.log(nl.H(s.sol(t1)[:2],s.sol(t1)[2:])/nl.H(s.sol(t0)[:2],s.sol(t0)[2:]))/(t1-t0)
    out={'none':leak(sod_psi(*plain(t0,t1)),rc),'scalar':leak(sod_psi(*plain(t0,t1,a_hat)),rc),
         'band, no comp':leak(sod_psi(*bandsplit_comp(t0,t1,0.0)),rc),'band, k alpha':leak(sod_psi(*bandsplit_comp(t0,t1,a_hat)),rc)}
    print(f"  rho={rc:.3f} raw={np.linalg.norm(Hh(rc,3))/np.linalg.norm(Hh(rc,1)):.1e}: "+"  ".join(f"{k}={v:.1e}" for k,v in out.items()))
# (3) model-free first-order freezing by period differencing (needs one period of data on each side):
#     x_f(t) = x(t) - ((t - t_c)/T) * (x(t+T) - x(t-T))/2 ;  T from the turning points.
#     Removes the drift of every monomial order m to first order in m*alpha*T, without the manifold.
def frozen_pd(t0,t1,spp=126,iters=1):
    T=(t1-t0)/3; N=3*spp; h=T/spp; ts=t0+h*np.arange(-1,N+1); tc=(t0+t1)/2
    X=s.sol(ts)[:2].T; D=(s.sol(ts+T)[:2].T-s.sol(ts-T)[:2].T)/2
    Xf=X-((ts-tc)/T)[:,None]*D
    if iters>1:   # second pass: second difference for the curvature of the drift
        D2=s.sol(ts+T)[:2].T-2*X+s.sol(ts-T)[:2].T; Xf=Xf-0.5*((ts-tc)/T)[:,None]**2*D2
    return Xf,h
print("(3) period-differenced freezing on the simulated decay (model-free)")
for j in [3,10,25,45]:
    if j+4>=len(tp): break
    t0,t1=tp[j],tp[j+3]; rc=rho0*np.exp(al(0.2)*(t0+t1)/2)
    print(f"  rho={rc:.3f}: none={leak(sod_psi(*plain(t0,t1)),rc):.1e}  1st order={leak(sod_psi(*frozen_pd(t0,t1)),rc):.1e}  2nd order={leak(sod_psi(*frozen_pd(t0,t1,iters=2)),rc):.1e}")
    # arbitrary phase start: does freezing also remove the phase sensitivity?
    T=(t1-t0)/3; t0b=t0+0.37*T; t1b=t1+0.37*T
    print(f"        arbitrary phase: none={leak(sod_psi(*plain(t0b,t1b)),rc):.1e}  1st order={leak(sod_psi(*frozen_pd(t0b,t1b)),rc):.1e}  2nd order={leak(sod_psi(*frozen_pd(t0b,t1b,iters=2)),rc):.1e}")
# (4) frequency on the same windows: sqrt(mu_1) against the SSM backbone Omega(rho_c)
def sod_w(X,h):
    xc=X[1:-1]; v=(X[2:]-X[:-2])/(2*h); mu,P=eigh(v.T@v,xc.T@xc); return np.sqrt(mu[0])
print("(4) frequency error |w_SOD/Omega-1| (central differences at 126 spp; bias of the difference ~ (w h)^2/6)")
for j in [3,10,25,45]:
    if j+4>=len(tp): break
    t0,t1=tp[j],tp[j+3]; rc=rho0*np.exp(al(0.2)*(t0+t1)/2); T=(t1-t0)/3; cd=np.sin(2*np.pi/126)/(2*np.pi/126)
    for ph,lab in [(0,'turning'),(0.37,'arbitrary')]:
        a,b=t0+ph*T,t1+ph*T
        print(f"  rho={rc:.3f} {lab:>9}: none={abs(sod_w(*plain(a,b))/(cd*Om(rc))-1):.1e}  frozen(1st)={abs(sod_w(*frozen_pd(a,b))/(cd*Om(rc))-1):.1e}")
# (5) noise: white noise (fraction of channel RMS) on every sample; plain vs lag-3 symmetric covariances
rng=np.random.default_rng(0)
def noisy(ts,nz,scale): return s.sol(ts)[:2].T+nz*scale*rng.standard_normal((len(ts),2))
def sod_psi_lag(X,h,lag):
    xc=X[1:-1]; v=(X[2:]-X[:-2])/(2*h)
    if lag==0: A,B=v.T@v,xc.T@xc
    else: A=v[:-lag].T@v[lag:]; B=xc[:-lag].T@xc[lag:]; A=(A+A.T)/2; B=(B+B.T)/2
    try: mu,P=eigh(A,B); return P[:,0]
    except np.linalg.LinAlgError: return np.array([np.nan,np.nan])
print("(5) noise, turning-point windows, median of 20 realizations: leakage none / frozen(1st), plain | lag 3")
for j in [3,25]:
    t0,t1=tp[j],tp[j+3]; rc=rho0*np.exp(al(0.2)*(t0+t1)/2); T=(t1-t0)/3; N=3*126; h=T/126
    ts=t0+h*np.arange(-1,N+1); tc=(t0+t1)/2; sc=s.sol(ts)[:2].std(1)
    for nz in [1e-4,1e-3,1e-2]:
        r=[]
        for rep in range(20):
            X=noisy(ts,nz,sc); Xp=noisy(ts+T,nz,sc); Xm=noisy(ts-T,nz,sc); Xf=X-((ts-tc)/T)[:,None]*(Xp-Xm)/2
            r.append([leak(sod_psi_lag(X,h,0),rc),leak(sod_psi_lag(Xf,h,0),rc),leak(sod_psi_lag(X,h,3),rc),leak(sod_psi_lag(Xf,h,3),rc)])
        m=np.nanmedian(r,0); print(f"  rho={rc:.3f} noise={nz:.0e}: plain {m[0]:.1e} / {m[1]:.1e} | lag3 {m[2]:.1e} / {m[3]:.1e}")
