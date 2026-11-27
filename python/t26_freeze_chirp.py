"""SOD-NNM, review M5: period-differencing freeze, x_f = x - (s/T)(x(t+T)-x(t-T))/2, s = t - t_c.
   Synthetic motion: amplitude orders m=1,3,5 decaying as e^{m alpha s}, phase theta = W0 s + gamma s^2/2.
   (1) amplitude drift only: residual O(alpha^2)?   (2) chirp only: fixed-T freeze overcorrects (+1/2 -> -1/2).
   (3) warped freeze: x(t + T_+(s)) and x(t - T_-(s)), T_+- = T + Tdot (s +- T/2), Tdot from successive periods,
       so each difference spans exactly one cycle. Residual should drop to second order in alpha T and gamma T^2.
   (3b) warp + freeze: resample on uniform phase, s(phi) inverts W0 s + gamma s^2/2 = W0 phi with gamma = -W0 Tdot/T, then freeze in phi.
   (4) SOD leakage on 2-DOF NNM1 harmonics (a=0.5) under chirp, three-period window."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from nl import nnm_backbone, f
W0=1.0; T=2*np.pi/W0; s=np.linspace(-1.5*T,1.5*T,3001)
TERMS=[(1,1,1.0),(3,3,0.1),(3,1,0.05),(5,5,0.01)]
def sig(u,al,ga):
    th=W0*u+0.5*ga*u**2
    return sum(np.exp(m*al*u)*np.cos(k*th)*c for m,k,c in TERMS)
frozen=sig(s,0,0)
def freeze(fun,s,T): return fun(s)-(s/T)*(fun(s+T)-fun(s-T))/2
def wfreeze(fun,s,T,Td): return fun(s)-(s/T)*(fun(s+T+Td*(s+T/2))-fun(s-T-Td*(s-T/2)))/2
def warp(fun,ga):                     # phase-uniform resampling from the measured period drift
    return lambda p: fun(2*W0*p/(W0+np.sqrt(W0**2+2*ga*W0*p)))   # exact inverse of the quadratic phase
def Tdot(ga): return -T*ga/W0          # what successive turning-point periods measure, to first order
if __name__=="__main__":
    print("(1) amplitude drift only: max residual against the frozen orbit")
    for al in [-1e-3,-3e-3,-1e-2]:
        print(f"  alpha={al:.0e}: raw {np.abs(sig(s,al,0)-frozen).max():.2e}  frozen {np.abs(freeze(lambda u:sig(u,al,0),s,T)-frozen).max():.2e}")
    print("(2,3) chirp only, and chirp with amplitude drift alpha=-3e-3")
    for al in [0,-3e-3]:
        for ga in [1e-5,1e-4,1e-3]:
            g=lambda u:sig(u,al,ga); raw=np.abs(g(s)-frozen).max()
            fz=np.abs(freeze(g,s,T)-frozen).max(); wf=np.abs(wfreeze(g,s,T,Tdot(ga))-frozen).max()
            ga_est=-W0*Tdot(ga)/T; wz=np.abs(freeze(warp(g,ga_est),s,T)-frozen).max()
            print(f"  alpha={al:.0e} gamma={ga:.0e}: raw {raw:.2e}  fixed-T freeze {fz:.2e}  cycle-locked freeze {wf:.2e}  warp+freeze {wz:.2e}")
    print("(4) SOD leakage, 2-DOF NNM1 a=0.5, three-period window, chirp only")
    b=nnm_backbone(1,amps=np.array([0.3,0.5]))[-1]; a=b['a']; w=b['w']; Th=np.pi/w
    so=solve_ivp(f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
    tt=np.linspace(0,2*Th,4097)[:-1]; Xk=(np.fft.rfft(so.sol(tt)[:2].T,axis=0)*2/4096).real
    Tp=2*Th; N=3000; t=np.arange(N)*(3*Tp/N)-1.5*Tp; dt=t[1]-t[0]
    def orbit(t,ga): th=w*t+0.5*ga*t**2; return sum(np.outer(np.cos(k*th),Xk[k]) for k in range(1,30,2))
    def leak(X):
        V=np.gradient(X,dt,axis=0); mu,P=eigh(V.T@V,X.T@X); p=P[:,0]; return abs(p@Xk[3])/abs(p@Xk[1])
    print(f"  raw |X3|/|X1| = {np.linalg.norm(Xk[3])/np.linalg.norm(Xk[1]):.1e}; no chirp {leak(orbit(t,0)):.2e}")
    gr=2*(w-1)*0.005; print(f"  realistic gamma ~ {gr:.1e} (beta = 0.01)")
    for ga in [gr/10,gr,10*gr]:
        X=orbit(t,ga); Td=-Tp*ga/w
        Xf=X-(t/Tp)[:,None]*(orbit(t+Tp,ga)-orbit(t-Tp,ga))/2
        Xw=X-(t/Tp)[:,None]*(orbit(t+Tp+Td*(t+Tp/2),ga)-orbit(t-Tp-Td*(t-Tp/2),ga))/2
        tw=lambda p: 2*w*p/(w+np.sqrt(w**2+2*ga*w*p)); Xo=orbit(tw(t),ga); Xz=orbit(tw(t),ga)-(t/Tp)[:,None]*(orbit(tw(t+Tp),ga)-orbit(tw(t-Tp),ga))/2
        print(f"  gamma={ga:.1e}: raw {leak(X):.2e}  fixed-T freeze {leak(Xf):.2e}  cycle-locked {leak(Xw):.2e}  warp only {leak(Xo):.2e}  warp+freeze {leak(Xz):.2e}")
