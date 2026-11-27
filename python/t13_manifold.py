"""SOD and the NNM invariant manifold, Kerschen et al. (2009) 2-DOF system, NNM1.
   Normal-form parametrization (ssm_param.py, order 15): x(theta) = sum_k X_k(rho) cos k theta, theta = normal-form phase.
   Checks: (1) psi_1 from SOD on shooting orbits vs q_nf = perp(X_3(rho)); (2) low-energy limit q0 = perp((K-9M)^-1 e1)
   = (1,7); (3) leading-order drift angle(q,q0) = c rho^2, c from W[3,0], W[4,1]; (4) linearity of psi_1^T x in cos theta."""
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
from ssm_param import ssm, harmonics
import nl
def cross2(a,b): return a[0]*b[1]-a[1]*b[0]          # z-component of the 2-D cross product (np.cross on 2-vectors was removed in NumPy 2)
M=np.eye(2); K=nl.K; S=ssm(M,K,np.zeros((2,2)),[(0,-1,0.5)],0,15); W=S['W']
X3dir=np.linalg.solve(K-9*M,[1.,0.]); q0=np.array([-X3dir[1],X3dir[0]]); q0/=np.linalg.norm(q0)
print("q0 =",q0/q0[0]," W30 x-part =",W[(3,0)][:2].real," dir check:",cross2(W[(3,0)][:2].real,X3dir))
w30=W[(3,0)][:2].real; w41=W[(4,1)][:2].real
c_pred=np.degrees(abs(cross2(w30,w41))/(w30@w30))        # angle(X3(rho),X3(0)) ~ rho^2 |w30 x w41|/|w30|^2
print("predicted drift: angle(q,q0) = %.4f deg * rho^2"%c_pred)
def ang(a,b): a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); return np.degrees(np.arccos(min(1,abs(a@b))))
amps=np.geomspace(0.03,2.5,24); bb=nl.nnm_backbone(+1,amps=amps); rows=[]
for b in bb:
    a=b['a']; Th=np.pi/b['w']
    s=solve_ivp(nl.f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
    tt=np.linspace(0,2*Th,4001)[:-1]; Y=s.sol(tt); X=Y[:2].T; V=Y[2:].T
    mu,P=eigh(V.T@V,X.T@X); psi=P[:,0]
    c=np.fft.rfft(X,axis=0)/len(tt)*2; Xk=c.real[:16].T    # cos-harmonics (time-reversal symmetric orbit)
    qx=np.array([-Xk[1,3],Xk[0,3]])                          # exact nulling vector from shooting harmonics
    try: rho=brentq(lambda r: harmonics(S,r)[0][:,0].sum()-a,1e-6,0.6); Xn,Om=harmonics(S,rho); qnf=np.array([-Xn[3,1],Xn[3,0]])
    except ValueError: rho=np.nan; qnf=np.full(2,np.nan); Om=np.nan
    lin=np.std((X@psi)/(psi@Xk[:,1])-np.cos(b['w']*tt))       # deviation of psi^T x from a pure cos
    lin1=np.std(X[:,0]/Xk[0,1]-np.cos(b['w']*tt))
    rows.append([a,b['E'],b['w'],rho,Om,ang(psi,q0),ang(psi,qx),ang(psi,qnf) if rho==rho else np.nan,lin,lin1,*psi/psi[0]])
R=np.array(rows)
print(f"{'a':>5} {'H':>8} {'w':>7} {'rho':>6} {'ang(psi,q0)':>11} {'c rho^2':>9} {'ang(psi,qX)':>11} {'ang(psi,qnf)':>12} {'nonharm psi':>11} {'nonharm x1':>10} psi2/psi1")
for r in R: print(f"{r[0]:5.2f} {r[1]:8.3f} {r[2]:7.4f} {r[3]:6.3f} {r[5]:11.4e} {c_pred*r[3]**2:9.2e} {r[6]:11.2e} {r[7]:12.2e} {r[8]:11.2e} {r[9]:10.2e} {r[11]:.4f}")
np.savez('figdata_manifold.npz',R=R,q0=q0,c_pred=c_pred)
