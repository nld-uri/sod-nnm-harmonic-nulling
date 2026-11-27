"""SOD-NNM, review M7: lagged, central-difference Rayleigh quotient on a closed NNM orbit.
   Claim: for a closed window of N=m*spp samples, with periodic central differences and lag L,
     Sigma_x(tau) = 1/2 sum_k w_k X_k X_k^T,  Sigma_v(tau) = 1/2 sum_k s_k w_k X_k X_k^T,
     w_k = cos(k w tau), s_k = sin^2(k w dt)/dt^2, tau = L dt.
   Hence lambda^{-1}(psi) = sum s_k w_k c_k^2 / sum w_k c_k^2, and the nulling bound needs w_k > 0, s_k >= s_1."""
import numpy as np
from scipy.linalg import eigh
from t23_closed_nulling import s, wn, Th, Xk
K=np.arange(1,40,2)
for spp in [60,120,240]:
    dt=2*Th/spp; t=np.arange(10*spp)*dt; X=s.sol(np.mod(t,2*Th))[:2].T
    v=(np.roll(X,-1,0)-np.roll(X,1,0))/(2*dt); N=len(X)
    for L in [0,3]:
        Sx=(X.T@np.roll(X,-L,0)+np.roll(X,-L,0).T@X)/(2*N); Sv=(v.T@np.roll(v,-L,0)+np.roll(v,-L,0).T@v)/(2*N)
        w=np.cos(K*wn*L*dt); sk=np.sin(K*wn*dt)**2/dt**2
        Px=0.5*sum(w[i]*np.outer(Xk[k],Xk[k]) for i,k in enumerate(K)); Pv=0.5*sum(sk[i]*w[i]*np.outer(Xk[k],Xk[k]) for i,k in enumerate(K))
        ex=np.abs(Sx-Px).max()/np.abs(Sx).max(); ev=np.abs(Sv-Pv).max()/np.abs(Sv).max()
        mu,P=eigh(Sv,Sx); p=P[:,0]; c=np.array([p@Xk[k] for k in K])
        lam_formula=(sk*w*c**2).sum()/(w*c**2).sum()
        print(f"spp={spp:3d} L={L}: rel err Sx {ex:.1e}, Sv {ev:.1e}; 1/lambda sample {mu[0]:.12f}, formula {lam_formula:.12f}; "
              f"negative weights at k={list(K[(w<0)&(np.abs([np.linalg.norm(Xk[k]) for k in K])>1e-12)][:4])}")
# lag rule: L=3 is the smallest lag free of central-difference noise correlation; need k_max*w*3dt<pi/2 -> spp>12 k_max
print("spp needed for lag 3 to keep w_k>0 up to k_max = 3,5,7:", [12*k for k in (3,5,7)])
