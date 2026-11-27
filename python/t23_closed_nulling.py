"""Columns of B: spp, noise, [SOD: err, leak, CD-corrected err], [lag-3: err, leak, corrected err], lag non-PD fraction.
   SOD-NNM, review M2/M7: harmonic nulling under noise on CLOSED windows.
   2-DOF NNM1 at H=71, exactly ten periods, periodic central differences and periodic lagged covariances.
   Compares with the old open-window estimator (t10 style) noise-free, and checks the lagged Rayleigh quotient
   R_tau = sum (k^2-1) w_k c_k^2 / sum w_k c_k^2,  w_k = cos(k w tau)  (central-difference weights included)."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from nl import nnm_backbone, f
b=nnm_backbone(1,amps=np.array([0.5,1.5,3.0]))[-1]; a=b['a']; wn=b['w']; Th=np.pi/wn
s=solve_ivp(f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
tt=np.linspace(0,2*Th,4097)[:-1]; Xk=(np.fft.rfft(s.sol(tt)[:2].T,axis=0)*2/4096).real
raw=np.linalg.norm(Xk[3])/np.linalg.norm(Xk[1])
print("raw |Xk|/|X1|:",{k:f"{np.linalg.norm(Xk[k])/np.linalg.norm(Xk[1]):.1e}" for k in (3,5,7,9,11)})
sy=lambda A:(A+A.T)/2
def est(Xn,dt,L,closed=True):
    if closed:
        v=(np.roll(Xn,-1,0)-np.roll(Xn,1,0))/(2*dt); xc=Xn
        Sx=xc.T@xc; Sv=v.T@v
        SxL=sy(xc.T@np.roll(xc,-L,0)); SvL=sy(v.T@np.roll(v,-L,0))
    else:
        xc=Xn[1:-1]; v=(Xn[2:]-Xn[:-2])/(2*dt); Sx=xc.T@xc; Sv=v.T@v
        SxL=sy(xc[:-L].T@xc[L:]); SvL=sy(v[:-L].T@v[L:])
    out=[]
    for A,B in ((Sv,Sx),(SvL,SxL)):
        try:
            mu,P=eigh(A,B); p=P[:,0]; wt=np.sqrt(mu[0])
            wc=np.arcsin(min(wt*dt,1.0))/dt           # invert the analytic central-difference bias sin(w dt)/dt
            out+= [abs(wt/wn-1), abs(p@Xk[3])/abs(p@Xk[1]), abs(wc/wn-1)]
        except Exception: out+=[np.nan,np.nan,np.nan]
    return out
if __name__=="__main__":
    rng=np.random.default_rng(5); lev=np.r_[0,np.geomspace(1e-4,1e-1,10)]; rows=[]
    for spp in [60,120,240]:
        dt=2*Th/spp; t=np.arange(10*spp)*dt; X=s.sol(np.mod(t,2*Th))[:2].T
        wt=wn*3*dt; print(f"\nspp={spp}: lag 3 -> w*tau={wt:.3f}; cos(k w tau), k=1..9:",np.round(np.cos(np.arange(1,10,2)*wt),2))
        o=est(X,dt,3,closed=False); c=est(X,dt,3,closed=True)
        print(f"  noise-free open : SOD err {o[0]:.2e} leak {o[1]:.2e} | lag err {o[3]:.2e} leak {o[4]:.2e}")
        print(f"  noise-free closed: SOD err {c[0]:.2e} leak {c[1]:.2e} corr {c[2]:.1e} | lag err {c[3]:.2e} leak {c[4]:.2e} corr {c[5]:.1e}")
        # CD frequency bias is analytic: sin(w dt)/dt
        print(f"  analytic CD bias 1-sin(w dt)/(w dt) = {1-np.sin(wn*dt)/(wn*dt):.2e}")
        for nl in lev:
            R=np.array([est(X+nl*X.std(0)*rng.standard_normal(X.shape),dt,3) for _ in range(20)])
            rows.append([spp,nl,*np.nanmedian(R,0),np.mean(np.isnan(R[:,4]))])
            print(f"  noise {nl:.1e}: SOD err {rows[-1][2]:.1e} (CD-corrected {rows[-1][4]:.1e}) leak {rows[-1][3]:.1e} | lag err {rows[-1][5]:.1e} (corr {rows[-1][7]:.1e}) leak {rows[-1][6]:.1e}  lag non-PD {rows[-1][8]:.2f}",flush=True)
    np.savez('figdata_nullnoise_closed.npz',B=np.array(rows),X3raw=raw)
