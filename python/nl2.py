from nl import *
import warnings; warnings.filterwarnings("ignore")
for sg in [1,-1]:
  bb=nnm_backbone(sg,amps=np.array([0.5,1.5,3.0]))
  for b in bb:
    Th=np.pi/b['w']; a=b['a']
    s=solve_ivp(f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
    tt=np.linspace(0,2*Th,4097)[:-1]; Y=s.sol(tt); X=Y[:2].T; V=Y[2:].T
    lam,Psi=eig(X.T@X,V.T@V); i=np.argmax(lam.real); psi=Psi[:,i].real; smode=np.linalg.inv(Psi.real).T[:,i]
    Xk=np.fft.rfft(X,axis=0)[:8]*2/len(tt)     # harmonic vectors X_k
    q=Xk@psi
    pred=np.sqrt(sum(k*k*abs(q[k])**2 for k in range(8))/sum(abs(q[k])**2 for k in range(8)))-1
    X1=Xk[1].real
    print(f"NNM{1 if sg>0 else 2} a={a}: Rice/w-1={b['rice']/b['w']-1:.2e} (pred from harmonics {pred:.2e}); |psi.X3|/|psi.X1|={abs(q[3])/abs(q[1]):.1e} vs |X3|/|X1|={np.linalg.norm(Xk[3])/np.linalg.norm(Xk[1]):.1e}; "
          f"smooth-mode ratio {smode[1]/smode[0]:.4f}, 1st-harmonic ratio {X1[1]/X1[0]:.4f}, max-disp ratio {b['shape']:.4f}")
