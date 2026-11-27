"""SOD-NNM, review M4: the nulling bound in extended precision.
   Harmonics of symmetric (synchronous, odd-harmonic) NNM orbits are computed by harmonic balance (HB):
     (K - k^2 w^2 M) X_k + F_k(X) = 0,  k = 1,3,...,2K-1,   amplitude constraint  sum_k X_k[0] = a,
   with the cubic link forces g(x) = D^T (kn * (D x)^3) projected exactly by collocation.
   Double-precision continuation in a gives the guess; Newton in mpmath (dps digits) refines it.
   SOD is then evaluated in mpmath from the harmonic covariances
     Sx = 1/2 sum X_k X_k^T,  Sv = 1/2 w^2 sum k^2 X_k X_k^T,
   so cond(Sx) no longer limits the test. Reported: R(psi1)/rho_n (tightness), max leakage/bound,
   angle(psi1, q), cond(Sx), and the HB residual. Only odd harmonics are retained, so mean-offset orbits
   are excluded by construction (a k=0 term would enter R with weight -1)."""
import numpy as np, mpmath as mp, sys, time, pickle
from scipy.linalg import eigh
mp.mp.dps = 60
SYS = {2: (np.array([1.0, 1.0]), np.array([1.0, 1.0, 1.0])),            # Kerschen 2009 Eq. (2)
       3: (np.array([1.0, 1.3, 0.8]), np.array([1.0, 1.4, 0.9, 1.2])),
       4: (np.array([1.0, 1.3, 0.8, 1.1]), np.array([1.0, 1.4, 0.9, 1.2, 1.1]))}

def model(n, knl, dist):
    m, k = SYS[n]
    K = np.diag(k[:-1] + k[1:]) - np.diag(k[1:-1], 1) - np.diag(k[1:-1], -1)
    D = np.zeros((n + 1, n)); D[np.arange(n), np.arange(n)] = 1; D[np.arange(1, n + 1), np.arange(n)] = -1
    kn = knl * np.ones(n + 1) if dist else np.r_[knl, np.zeros(n)]
    return np.diag(m), K, D, kn

class HB:
    """odd-harmonic balance; unknown vector u = [X_1,X_3,...,X_{2K-1} (each n), w]"""
    def __init__(self, n, knl, dist, Kh=25):
        self.n, self.Kh = n, Kh; self.M, self.K, self.D, self.kn = model(n, knl, dist)
        self.ks = np.arange(1, 2 * Kh, 2); Nt = 4 * (2 * Kh) + 8           # exact projection of cubic products
        self.th = 2 * np.pi * np.arange(Nt) / Nt; self.C = np.cos(np.outer(self.th, self.ks)); self.Nt = Nt
    def unpack(self, u): return u[:-1].reshape(self.Kh, self.n), u[-1]
    def res_jac(self, u, a):                                                 # double precision
        X, w = self.unpack(u); n, Kh = self.n, self.Kh
        x = self.C @ X; e = x @ self.D.T; g = (self.kn * e**3) @ self.D       # Nt x n
        F = (2 / self.Nt) * self.C.T @ g                                      # Kh x n
        Lk = self.K[None] - (self.ks**2 * w**2)[:, None, None] * self.M[None]
        r = np.einsum('kij,kj->ki', Lk, X) + F
        J = np.zeros((Kh * n + 1, Kh * n + 1))
        dg = np.einsum('ai,ta,aj->tij', self.D, 3 * self.kn * e**2, self.D)           # Nt x n x n  dg/dx
        Jnl = (2 / self.Nt) * np.einsum('tk,tij,tl->kilj', self.C, dg, self.C).reshape(Kh * n, Kh * n)
        Jl = np.zeros((Kh * n, Kh * n))
        for i in range(Kh): Jl[i*n:(i+1)*n, i*n:(i+1)*n] = Lk[i]
        J[:-1, :-1] = Jl + Jnl
        J[:-1, -1] = (-2 * self.ks**2 * w)[:, None].repeat(n, 1).reshape(-1) * (X @ self.M.T).reshape(-1)
        rr = np.r_[r.reshape(-1), X[:, 0].sum() - a]
        J[-1, :-1] = np.tile(np.r_[1.0, np.zeros(n - 1)], Kh)
        return rr, J
    def newton(self, u, a, tol=1e-13, it=30):
        for _ in range(it):
            r, J = self.res_jac(u, a); du = np.linalg.solve(J, -r); u = u + du
            if np.abs(du).max() < tol * (1 + np.abs(u).max()): break
        return u, np.abs(self.res_jac(u, a)[0]).max()
    def mp_refine(self, u0, a, it=6):
        n, Kh, Nt = self.n, self.Kh, self.Nt
        C = mp.matrix([[mp.cos(k * 2 * mp.pi * t / Nt) for k in self.ks] for t in range(Nt)])
        M = mp.matrix(self.M.tolist()); K = mp.matrix(self.K.tolist()); D = mp.matrix(self.D.tolist())
        kn = [mp.mpf(v) for v in self.kn]; a = mp.mpf(a)
        u = mp.matrix([mp.mpf(v) for v in u0])
        for _ in range(it):
            X = mp.matrix(Kh, n)
            for i in range(Kh):
                for j in range(n): X[i, j] = u[i * n + j]
            w = u[Kh * n]
            x = C * X; e = x * D.T; Nl = n + 1
            g = mp.matrix(Nt, n); dg = []
            for t in range(Nt):
                fs = [kn[l] * e[t, l]**3 for l in range(Nl)]; d2 = [3 * kn[l] * e[t, l]**2 for l in range(Nl)]
                for j in range(n): g[t, j] = sum(D[l, j] * fs[l] for l in range(Nl))
                dg.append([[sum(D[l, i] * d2[l] * D[l, j] for l in range(Nl)) for j in range(n)] for i in range(n)])
            F = (mp.mpf(2) / Nt) * (C.T * g)
            N = Kh * n + 1; r = mp.matrix(N, 1); J = mp.matrix(N, N)
            for i, k in enumerate(self.ks):
                Lk = K - (k * k * w * w) * M
                for p in range(n):
                    r[i * n + p] = sum(Lk[p, q] * X[i, q] for q in range(n)) + F[i, p]
                    for q in range(n): J[i * n + p, i * n + q] += Lk[p, q]
                    J[i * n + p, N - 1] = -2 * k * k * w * sum(M[p, q] * X[i, q] for q in range(n))
            # nonlinear Jacobian: (2/Nt) sum_t C[t,i] dg_t[p][q] C[t,l]
            for t in range(Nt):
                ct = [C[t, i] for i in range(Kh)]; dgt = dg[t]
                for i in range(Kh):
                    ci = ct[i] * 2 / mp.mpf(Nt)
                    for l in range(Kh):
                        cc = ci * ct[l]
                        for p in range(n):
                            for q in range(n): J[i * n + p, l * n + q] += cc * dgt[p][q]
            r[N - 1] = sum(X[i, 0] for i in range(Kh)) - a
            for i in range(Kh): J[N - 1, i * n] = 1
            du = mp.lu_solve(J, -r); u = u + du
            if mp.norm(du, mp.inf) < mp.mpf(10)**(-(mp.mp.dps - 8)): break
        return u, mp.norm(r, mp.inf)

def mp_sod(X, w, n):
    """X: Kh x n mp matrix of odd harmonics (k=1,3,..). Returns R(psi1), rho_n, leak/bound, angle, cond, leak list."""
    Kh = X.rows; ks = [2 * i + 1 for i in range(Kh)]
    Sx = mp.matrix(n, n); Sv = mp.matrix(n, n)
    for i, k in enumerate(ks):
        for p in range(n):
            for q in range(n):
                Sx[p, q] += X[i, p] * X[i, q] / 2; Sv[p, q] += w * w * k * k * X[i, p] * X[i, q] / 2
    L = mp.cholesky(Sx); Li = mp.inverse(L); A = Li * Sv * Li.T
    A = (A + A.T) / 2; E, Q = mp.eigsy(A)
    i0 = min(range(n), key=lambda i: E[i]); psi = Li.T * Q[:, i0]; psi = psi / mp.norm(psi)
    c = lambda v: [sum(X[i, p] * v[p] for p in range(n)) for i in range(Kh)]
    R = lambda v: (lambda cc: sum((ks[i]**2 - 1) * cc[i]**2 for i in range(Kh)) / sum(cc[i]**2 for i in range(Kh)))(c(v))
    # exact nulling vector q of X_3..X_{2n-1}: null space of the (n-1) x n matrix, via SVD
    B = mp.matrix([[X[i, p] for p in range(n)] for i in range(1, n)])
    Qf, _ = mp.qr(B.T, mode='full'); q = Qf[:, n - 1]; q = q / mp.norm(q)
    Rp, rho = R(psi), R(q); cp = c(psi); nc = mp.sqrt(sum(v**2 for v in cp))
    lb = max(abs(cp[i]) / nc / mp.sqrt(rho / (ks[i]**2 - 1)) for i in range(1, n))
    ang = mp.degrees(mp.acos(min(mp.mpf(1), abs(sum(psi[p] * q[p] for p in range(n))))))
    ev = mp.eigsy((Sx + Sx.T) / 2)[0]; cond = max(ev) / min(ev)
    leak = [abs(cp[i]) / abs(cp[0]) for i in range(1, min(Kh, n + 2))]
    raw = [mp.sqrt(sum(X[i, p]**2 for p in range(n))) / mp.sqrt(sum(X[0, p]**2 for p in range(n))) for i in range(1, min(Kh, n + 2))]
    err = mp.sqrt(E[i0]) / w - 1
    return dict(R=Rp, rho=rho, lb=lb, ang=ang, cond=cond, leak=leak, raw=raw, err=err)

def run(n, knl, dist, mode, targets, Kh=25, da=0.025):
    hb = HB(n, knl, dist, Kh); M, K = hb.M, hb.K
    w2, P = eigh(K, M); phi = P[:, mode] / P[0, mode]
    a = 0.02; X = np.zeros((Kh, n)); X[0] = a * phi; u = np.r_[X.reshape(-1), np.sqrt(w2[mode])]
    out = []; grid = np.unique(np.r_[np.arange(a, max(targets) + 1e-9, da), targets]); grid.sort()
    for aa in grid:
        u, res = hb.newton(u, aa)
        if not np.isfinite(res) or res > 1e-9: print(f"   n={n} knl={knl} dist={dist} NNM{mode+1}: HB lost at a={aa:.3f} (res {res:.0e})", flush=True); break
        if np.any(np.isclose(aa, targets)):
            t0 = time.time(); um, rm = hb.mp_refine(u, aa)
            Xm = mp.matrix(Kh, n)
            for i in range(Kh):
                for j in range(n): Xm[i, j] = um[i * n + j]
            d = mp_sod(Xm, um[Kh * n], n); d.update(n=n, knl=knl, dist=dist, mode=mode + 1, a=aa, res=float(rm),
                     tail=float(mp.sqrt(sum(Xm[Kh - 1, p]**2 for p in range(n))) / mp.sqrt(sum(Xm[0, p]**2 for p in range(n)))))
            out.append(d)
            print(f"n={n} knl={knl} {'dist' if dist else 'single'} NNM{mode+1} a={aa:.2f}: R/rho={mp.nstr(d['R']/d['rho'],6)} "
                  f"leak/bound={mp.nstr(d['lb'],3)} angle={mp.nstr(d['ang'],3)}deg cond={mp.nstr(d['cond'],2)} rho={mp.nstr(d['rho'],3)} "
                  f"HBres={float(rm):.0e} tail={d['tail']:.0e} | " + " ".join(f"k{3+2*i}:{mp.nstr(l,1)}[{mp.nstr(r,1)}]" for i, (l, r) in enumerate(zip(d['leak'], d['raw'])))
                  + f"  ({time.time()-t0:.0f}s)", flush=True)
    return out

if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "all"
    T = [0.5, 1.0, 1.5, 2.0, 2.5]
    cases = {"2": [(2, 0.5, False, m, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) for m in range(2)],
             "3": [(3, 0.5, False, m, T) for m in range(3)],
             "4": [(4, 0.5, False, m, T) for m in range(4)],
             "4s": [(4, kk, False, m, [0.5, 1.0, 1.5, 2.0]) for kk in (5.0, 20.0) for m in range(4)],
             "d": [(3, 0.5, True, m, [0.5, 1.0, 1.5, 2.0]) for m in range(3)] + [(4, 2.0, True, m, [0.5, 1.0, 1.5, 2.0]) for m in range(4)]}
    sel = sum(cases.values(), []) if cfg == "all" else cases[cfg]
    res = []; failed = []
    for c in sel:
        try: res += run(*c)
        except Exception as e:      # e.g. mpmath Cholesky: Sigma_x not positive definite (n=4, coefficient 20, NNM1)
            failed.append((c[:4], f"{type(e).__name__}: {e}")); print(f"   FAILED case n={c[0]} knl={c[1]} dist={c[2]} NNM{c[3]+1}: {type(e).__name__}: {e}", flush=True)
    print(f"completed {len(sel) - len(failed)} of {len(sel)} cases, {len(res)} orbits; failed cases: {len(failed)}", flush=True)
    for c, msg in failed: print(f"   failed: n={c[0]} knl={c[1]} dist={c[2]} NNM{c[3]+1} -> {msg}", flush=True)
    pickle.dump([{k: (float(v) if isinstance(v, mp.mpf) else ([float(x) for x in v] if isinstance(v, list) else v)) for k, v in d.items()} for d in res],
                open(f'run25_{cfg}.pkl', 'wb'))
