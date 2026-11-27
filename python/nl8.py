"""Windowed tracking along NNM1 free decay with purely real SOD variants:
   standard SOD, symmetric boundary-corrected SOD; non-symmetric LS pencil kept only as an outside reference."""
from nl4 import *
from scipy.linalg import eigh
def est_real(X,dt):
    xc=X[1:-1]; vd=(X[2:]-X[:-2])/(2*dt); Nw=len(xc); T=(Nw-1)*dt
    Sx=xc.T@xc/Nw; Sv=vd.T@vd/Nw; Bd=(np.outer(xc[-1],vd[-1])-np.outer(xc[0],vd[0]))/T
    lam=eigh(Sx,Sv,eigvals_only=True); w0=np.sort(1/np.sqrt(lam))
    mu,P=eigh(Sv-(Bd+Bd.T)/2,Sx); ws=np.sqrt(np.clip(mu,0,None)); r=P[:,0]   # psi_1 ; smooth mode = inv(Psi)^T
    Ph=np.linalg.inv(P).T; rs=Ph[1,0]/Ph[0,0]
    a=(X[2:]-2*xc+X[:-2])/dt**2; m_=np.sort(np.linalg.eigvals(-np.linalg.solve(xc.T@xc,xc.T@a)).real)
    wl=2*np.arcsin(np.sqrt(np.clip(m_,0,None))*dt/2)/dt
    return w0,ws,wl,rs
def run8(z0,T_end,L_per,dt=0.05):
    t=np.arange(0,T_end,dt); s=solve_ivp(f,[0,T_end],z0,t_eval=t,args=(beta,),rtol=1e-11,atol=1e-12,method='DOP853')
    X=s.y[:2].T; E=H(X,s.y[2:].T); rows=[]; i0=0
    while True:
        Tloc=2*np.pi/fb(E[i0],BB1,1); Lw=int(L_per*Tloc/dt)
        if i0+Lw>=len(t): break
        seg=slice(i0,i0+Lw); w0,ws,wl,rs=est_real(X[seg],dt)
        rows.append(dict(E=E[seg].mean(),w0=w0[0],ws=ws[0],wl=wl[0],rs=rs)); i0+=int(0.5*Tloc/dt)
    return rows
if __name__=="__main__":
    z0=np.array([3.0,2.9573*3.0,0,0])
    for L in [1.37,3.37]:
        R=run8(z0,1200,L); pickle.dump(R,open(f'run8_{L}.pkl','wb'))
        E=np.array([r['E'] for r in R]); wb=fb(E,BB1,1); rb=fb(E,BB1,2); g=lambda k: np.array([r[k] for r in R])
        print(f"window {L} periods")
        for lo,hi in [(10,80),(0.5,10),(0.01,0.5),(1e-4,0.01)]:
            m=(E>lo)&(E<hi); md=lambda y: np.median(abs(y[m]))
            print(f"  E in [{lo},{hi}]: SOD {md(g('w0')/wb-1):.1e} | sym-corrected SOD {md(g('ws')/wb-1):.1e} (shape {md(g('rs')/rb-1):.1e}) | nonsym LS ref {md(g('wl')/wb-1):.1e}")
