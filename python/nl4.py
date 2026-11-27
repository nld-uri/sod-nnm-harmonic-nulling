from nl import *
import warnings, pickle; warnings.filterwarnings("ignore")
from scipy.linalg import eig
BB1,BB2=pickle.load(open('bb.pkl','rb')); beta=0.01
fb=lambda E,BB,c: np.interp(np.log(E),np.log(BB[:,0]),BB[:,c])
def estimators(X,dt):
    xc=X[1:-1]; vd=(X[2:]-X[:-2])/(2*dt); N=len(xc)
    # E0 standard SOD (sample covariances, central-difference velocity)
    lam,P0=eig(xc.T@xc,vd.T@vd); i=np.argsort(-lam.real); w0=1/np.sqrt(lam.real[i])
    # E1 discrete-exact corrected SOD: LS fit of second difference, arcsin map
    a=(X[2:]-2*xc+X[:-2])/dt**2; mu,P1=eig(-np.linalg.solve(xc.T@xc,xc.T@a)); j=np.argsort(mu.real)
    w1=2*np.arcsin(np.sqrt(mu.real[j])*dt/2)/dt; Ph1=np.linalg.inv(P1[:,j].real).T
    # E2 discrete state-space SOD (delay pair)
    Th=np.linalg.lstsq(np.c_[X[1:-1],X[:-2]],X[2:],rcond=None)[0].T
    Comp=np.block([[Th],[np.eye(2),np.zeros((2,2))]]); m,V=eig(Comp); s=np.log(m)/dt
    k=s.imag>0; s=s[k]; V=V[:2,k]; o=np.argsort(abs(s)); s=s[o]; V=V[:,o]
    return w0,w1,Ph1,s,V
def run(z0,T_end,L_per,noise,dt=0.05,seed=0):
    rng=np.random.default_rng(seed)
    t=np.arange(0,T_end,dt); s=solve_ivp(f,[0,T_end],z0,t_eval=t,args=(beta,),rtol=1e-11,atol=1e-12,method='DOP853')
    X=s.y[:2].T; Vv=s.y[2:].T; E=H(X,Vv); Xn=X+noise*X.std(0)*rng.standard_normal(X.shape)*np.exp(-0*t)[:,None]
    rows=[]; i0=0
    while True:
        Tloc=2*np.pi/ fb(E[i0],BB1,1); Lw=int(L_per*Tloc/dt)
        if i0+Lw>=len(t): break
        seg=slice(i0,i0+Lw); w0,w1,Ph1,sc,V=estimators(Xn[seg],dt); Em=E[seg].mean()
        rows.append(dict(E=Em,w0=w0,w1=w1,r1=Ph1[1]/Ph1[0],s=sc,rV=V[1]/V[0]))
        i0+=int(0.5*Tloc/dt)
    return rows
if __name__=="__main__":
    z0=np.array([3.0,2.9573*3.0,0,0])    # on NNM1 at a=3
    for L_per,noise in [(1.37,0),(3.37,0),(3.37,0.005)]:
        R=run(z0,1200,L_per,noise)
        E=np.array([r['E'] for r in R]); wb=fb(E,BB1,1); rb=fb(E,BB1,2); zb=fb(E,BB1,3)
        e0=np.array([r['w0'][0] for r in R])/wb-1; e1=np.array([r['w1'][0] for r in R])/wb-1
        s1=np.array([r['s'][0] if len(r['s'])>0 else np.nan for r in R]); e2=abs(s1)/wb-1; z2=(-s1.real/abs(s1))/zb-1
        m1=np.array([r['r1'][0] for r in R])/rb-1
        sel=lambda Emin,Emax: (E>Emin)&(E<Emax)
        print(f"window {L_per} periods, noise {noise}: {len(R)} windows")
        for lo,hi in [(10,80),(0.5,10),(0.01,0.5),(1e-4,0.01)]:
            m=sel(lo,hi)
            if m.sum()==0: continue
            f_=lambda y: np.nanmedian(abs(y[m]))
            print(f"   E in [{lo},{hi}]: |w/w_bb-1| SOD {f_(e0):.1e} cSOD {f_(e1):.1e} SS-SOD {f_(e2):.1e} | shape err cSOD {f_(m1):.1e} | zeta err SS-SOD {f_(z2):.1e}")
        pickle.dump(R,open(f'run_{L_per}_{noise}.pkl','wb'))
