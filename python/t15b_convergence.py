"""Convergence of the damping-induced covector rotation fit of t15_ssm_rotation.py (SOD-NNM, Sec. 6.3).
   t15 fits angle(psi_1^beta, psi_1^0) = C (beta/rho)^p over frozen SSM orbits, C = beta K, Kerschen 2-DOF NNM1,
   series order 9, theta grid 512, double-precision eigh, points kept if 1e-4 < angle < 3 deg.
   Here we vary, one at a time:
     A. series order 9, 11, 13, 15, 17 (double precision, as t15);
     B. theta grid 512 -> 2048 (double precision);
     C. covariances from the exact harmonic sums in 40-digit arithmetic (no round-off in Sigma_x, Sigma_v or the
        2x2 eigenproblem), orders 9..17;
     D. the point-selection window (1e-5, 1e-4, 1e-3 deg lower limit);
     E. direct integration of the damped 2-DOF system from the series SSM at spot points (beta, rho), two solver
        tolerances: distance of the trajectory from the series prediction over two periods, relative to the
        third-harmonic amplitude |X_3(rho)|, which is what fixes psi_1.
   Reported: C, p, max relative deviation from the fit, and rho at which the fit gives 1 deg at beta = 0.01
   (with the fitted p and with p = 2), plus the conservative energy H there."""
import numpy as np, mpmath as mp, warnings, time; warnings.filterwarnings("ignore")
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from ssm_param import ssm, harmonics
import nl
mp.mp.dps = 40
K = nl.K; M = np.eye(2)
BETAS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]; RHOS = [0.1, 0.05, 0.03, 0.02, 0.01, 0.005]
def ang(a, b): a = a/np.linalg.norm(a); b = b/np.linalg.norm(b); return np.degrees(np.arccos(min(1, abs(a@b))))
def psi_double(S, r, nth=512):
    th = np.linspace(0, 2*np.pi, nth, endpoint=False); Y = np.zeros((4, nth), complex)
    for (p, q), w in S['W'].items(): Y += np.outer(w, r**(p+q)*np.exp(1j*(p-q)*th))
    Y = Y.real; X, V = Y[:2].T, Y[2:].T; mu, P = eigh(V.T@V, X.T@X); return P[:, 0]
def psi_mp(S, r):
    """exact theta-average: Y = sum_k 2 Re(Y_k e^{ik theta}), <Y Y^T> = sum_{k>0} 2 Re(Y_k Y_k^H) (Y_0 = 0, odd system)."""
    r = mp.mpf(r); Yk = {}
    for (p, q), w in S['W'].items():
        k = p - q
        if k > 0: Yk[k] = [Yk.get(k, [0]*4)[i] + mp.mpc(complex(w[i]))*r**(p+q) for i in range(4)]
    Sx = mp.zeros(2, 2); Sv = mp.zeros(2, 2)
    for y in Yk.values():
        for i in range(2):
            for j in range(2):
                Sx[i, j] += 2*mp.re(y[i]*mp.conj(y[j])); Sv[i, j] += 2*mp.re(y[2+i]*mp.conj(y[2+j]))
    # smallest root of det(Sv - mu Sx) = 0
    a = Sx[0, 0]*Sx[1, 1] - Sx[0, 1]**2; b = -(Sv[0, 0]*Sx[1, 1] + Sv[1, 1]*Sx[0, 0] - 2*Sv[0, 1]*Sx[0, 1]); c = Sv[0, 0]*Sv[1, 1] - Sv[0, 1]**2
    mu = (-b - mp.sqrt(b*b - 4*a*c))/(2*a); A = Sv - mu*Sx
    v = [-A[0, 1], A[0, 0]] if abs(A[0, 0]) + abs(A[0, 1]) > abs(A[1, 0]) + abs(A[1, 1]) else [-A[1, 1], A[1, 0]]
    return v
def ang_mp(u, v):
    nu = mp.sqrt(u[0]**2 + u[1]**2); nv = mp.sqrt(v[0]**2 + v[1]**2)
    cth = min(mp.mpf(1), abs(u[0]*v[0] + u[1]*v[1])/(nu*nv)); return float(mp.degrees(mp.acos(cth)))
def points(order, method='double', nth=512, lo=1e-4, hi=3.0):
    S0 = ssm(M, K, 0*K, [(0, -1, 0.5)], 0, order); pts = []
    for beta in BETAS:
        S = ssm(M, K, beta*K, [(0, -1, 0.5)], 0, order)
        for r in RHOS:
            if method == 'double': d = ang(psi_double(S, r, nth), psi_double(S0, r, nth))
            else: d = ang_mp(psi_mp(S, r), psi_mp(S0, r))
            pts.append((beta, r, beta/r, d))
    P = np.array(pts); keep = (P[:, 3] > lo) & (P[:, 3] < hi); return P, keep
S15 = ssm(M, K, 0*K, [(0, -1, 0.5)], 0, 15)
def Hrho(r):
    X, Om = harmonics(S15, r); th = np.linspace(0, 2*np.pi, 512, endpoint=False)
    x = X[1:, :].T @ np.cos(np.outer(np.arange(1, X.shape[0]), th)); v = -(X[1:, :].T*np.arange(1, X.shape[0])*Om) @ np.sin(np.outer(np.arange(1, X.shape[0]), th))
    return float(nl.H(x.T, v.T).mean())
def fit(P, keep, tag):
    Q = P[keep]; c = np.polyfit(np.log(Q[:, 2]), np.log(Q[:, 3]), 1); C = np.exp(c[1]); p = c[0]
    dev = np.max(abs(Q[:, 3]/(C*Q[:, 2]**p) - 1))
    r1 = 0.01*C**(1/p); C2 = np.exp(np.mean(np.log(Q[:, 3]) - 2*np.log(Q[:, 2]))); r12 = 0.01*np.sqrt(C2)
    print(f"{tag:<34} n={keep.sum():2d}  C={C:8.3f} deg  p={p:.5f}  maxdev={dev:.4f}  rho(1deg,b=0.01)={r1:.4f}  [p=2: C={C2:8.3f}, rho={r12:.4f}, H={Hrho(r12):.4f}]", flush=True)
    return dict(C=C, p=p, dev=dev, r1=r1, C2=C2, r12=r12, n=int(keep.sum()))
res = {}
print("A. series order, double precision, theta grid 512 (t15 = order 9)")
for o in [9, 11, 13, 15, 17]: P, k = points(o); res[('A', o)] = fit(P, k, f"order {o}"); res[('Apts', o)] = P
print("B. theta grid 2048, double precision")
for o in [9, 13]: P, k = points(o, nth=2048); res[('B', o)] = fit(P, k, f"order {o}, 2048 points")
print("C. exact harmonic covariances, 40-digit arithmetic")
for o in [9, 11, 13, 15, 17]: P, k = points(o, 'mp'); res[('C', o)] = fit(P, k, f"order {o}, mp"); res[('Cpts', o)] = P
print("D. selection window (mp, order 13)")
P = res[('Cpts', 13)]
for lo in [1e-5, 1e-4, 1e-3]: res[('D', lo)] = fit(P, (P[:, 3] > lo) & (P[:, 3] < 3), f"angle > {lo:g} deg")
print("   all 30 points (mp, order 13):"); fit(P, P[:, 3] > 0, "no selection")
print("   per-point: beta, rho, beta/rho, angle double order 9 | mp order 9 | mp order 13 | mp order 17 (deg)")
for i in range(len(P)):
    print(f"   {P[i,0]:.0e} {P[i,1]:6.3f} {P[i,2]:.2e}  {res[('Apts',9)][i,3]:.5e} | {res[('Cpts',9)][i,3]:.5e} | {res[('Cpts',13)][i,3]:.5e} | {res[('Cpts',17)][i,3]:.5e}")
print("E. direct integration from the series SSM (two periods), max |x_traj - x_SSM| / |X_3(rho)|")
for beta, r in [(3e-3, 0.1), (1e-3, 0.05), (3e-4, 0.03), (1e-4, 0.01)]:
    for o in [9, 13, 17]:
        S = ssm(M, K, beta*K, [(0, -1, 0.5)], 0, o); lam = S['lam']
        al = lambda x: lam.real + sum((c*x**(p+q-1)).real for (p, q), c in S['R'].items())
        Om = lambda x: lam.imag + sum((c*x**(p+q-1)).imag for (p, q), c in S['R'].items())
        Wy = lambda x, t: sum(w*x**(p+q)*np.exp(1j*(p-q)*t) for (p, q), w in S['W'].items()).real
        X3 = np.linalg.norm(sum(2*w[:2]*r**(p+q) for (p, q), w in S['W'].items() if p-q == 3))
        T = 2*2*np.pi/Om(r); tt = np.linspace(0, T, 801)
        red = solve_ivp(lambda t, u: [al(u[0])*u[0], Om(u[0])], [0, T], [r, 0.0], t_eval=tt, rtol=1e-13, atol=1e-15, method='DOP853')
        pred = np.array([Wy(a, b) for a, b in zip(*red.y)])
        out = []
        for rtol in (1e-10, 1e-13):
            s = solve_ivp(nl.f, [0, T], Wy(r, 0.0), t_eval=tt, args=(beta,), rtol=rtol, atol=rtol*1e-3, method='DOP853')
            out.append(np.max(np.abs(s.y[:2].T - pred[:, :2]))/X3)
        print(f"   beta={beta:.0e} rho={r:5.3f} order {o:2d}: rtol 1e-10 -> {out[0]:.2e}, rtol 1e-13 -> {out[1]:.2e}   (|X_3|={X3:.2e})", flush=True)
np.savez('figdata_t15b.npz', **{f"{k[0]}_{k[1]}": (v if isinstance(v, np.ndarray) else np.array([v[x] for x in ('C','p','dev','r1','C2','r12','n')])) for k, v in res.items()})
# summary over every variant with the t15 selection window or the D variants (A, B, C, D)
V = [v for k, v in res.items() if k[0] in ('A', 'B', 'C', 'D')]
rng = lambda key: (min(v[key] for v in V), max(v[key] for v in V))
print("SUMMARY over", len(V), "variants (orders 9-17, grids 512/2048, double/40-digit, selection 1e-5/1e-4/1e-3 deg):")
for key, lab in [('C', 'coefficient C (deg), exponent fitted'), ('p', 'exponent p'), ('dev', 'max rel. deviation from fit'),
                 ('r1', 'rho at 1 deg, beta=0.01, fitted p'), ('C2', 'coefficient C (deg), p fixed at 2'), ('r12', 'rho at 1 deg, beta=0.01, p=2')]:
    lo, hi = rng(key); print(f"   {lab:<40} {lo:.5g} .. {hi:.5g}   half-range/mid = {(hi-lo)/(hi+lo):.2%}")
print(f"   H at rho(1 deg), p=2: {Hrho(rng('r12')[0]):.4f} .. {Hrho(rng('r12')[1]):.4f}")
