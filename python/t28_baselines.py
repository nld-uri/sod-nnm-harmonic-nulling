"""SOD-NNM, review M1 + M6: backbone extraction from one damped decay, SOD against standard baselines, with noise.
   Decay: Kerschen 2-DOF, C = 0.01 K, started on NNM1 at a = 3 (H = 71), dt = 0.05 (about 126 samples per period).
   Reference: conservative NNM1 backbone at the true energy of each estimate (as in Section 7 of SOD-NNM).
   Methods (all output-only; energy is taken from the simulated state for every method alike):
     SODsc  windowed SOD with the symmetric boundary correction, 3.37 local periods, advance 1/2 period (nl8);
     SODfl  turning-point windows of 3 periods, resampled to 126 spp, period-differenced freezing,
            circular central differences, circular lag-3 covariances, central-difference bias inverted;
     Pre-filtering, zero-phase Butterworth (order 4): ZC, PK, HT and the SODfl window placement use x1 low-passed at 2 rad/s;
     SODsc, SODfl and SSMfit use both channels low-passed at 8 rad/s, which keeps harmonics 3 to 5.
     ZC     upward zero crossings of x1, linear interpolation, one cycle each;
     PK     maxima of x1, parabolic interpolation, one cycle each;
     HT     Hilbert-transform instantaneous frequency of x1, averaged over 3.37 local periods;
     SSMfit (final version: ssm_nf_fit) chart: tangent plane = dominant 2D SVD subspace of the record tail,
            complex modal coordinate z from a 2x2 linear map on that plane; full polynomial fit of zdot (order 7,
            relative residual), trained on H <= 0.5, input low-passed at 8 rad/s (keeps harmonics 3-5);
            normal form by the parametrization method; backbone Im r(rho) with rho ~ |z| (first-order chart).
     (ssm_fit below: earlier resonant-only variant, kept for the record)
     SSMfit-old data-driven reduced model: slow linear mode from the tail (least-squares state map),
            projection z = u^H y, resonant normal-form fit  zdot = z (lam + sum_j c_j |z|^{2j}),  backbone Im(.)
            fitted as zdot/z on powers of |z|^2 (order 7). No manifold graph: z is the linear-mode projection.
   Noise: white, fraction of each channel's RMS over the record, 5 realizations (median per energy bin)."""
import numpy as np, pickle, sys, warnings; warnings.filterwarnings("ignore")
from scipy.integrate import solve_ivp
from scipy.signal import hilbert, butter, filtfilt
bl, al_ = butter(4, 2.0 / (np.pi / 0.05), 'low')     # 2 rad/s low-pass (fundamental 1.0-1.3 rad/s), zero phase
lp = lambda x: filtfilt(bl, al_, x)
b8, a8 = butter(4, 8.0 / (np.pi / 0.05), 'low'); lp8 = lambda X: filtfilt(b8, a8, X, axis=0)   # keeps harmonics 3-5, for SSMfit
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from nl import f, H, K
from nl8 import est_real
BB1, BB2 = pickle.load(open('bb.pkl', 'rb')); beta = 0.01
fb = lambda E: np.interp(np.log(E), np.log(BB1[:, 0]), BB1[:, 1])
dt = 0.05; Tend = 1200; t = np.arange(0, Tend, dt)
z0 = np.array([3.0, 2.9573 * 3.0, 0, 0])
sol = solve_ivp(f, [0, Tend], z0, t_eval=t, args=(beta,), rtol=1e-11, atol=1e-12, method='DOP853')
X0 = sol.y[:2].T; E0 = H(X0, sol.y[2:].T)
Eint = lambda tt: np.exp(np.interp(tt, t, np.log(E0)))
sy = lambda A: (A + A.T) / 2

def crossings(x, kind):
    """times of upward zero crossings ('zc') or maxima ('pk') of x"""
    if kind == 'zc':
        i = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]; return t[i] + dt * (-x[i]) / (x[i + 1] - x[i])
    i = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    y0, y1, y2 = x[i - 1], x[i], x[i + 1]; d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2); return t[i] + d * dt

def cycle_freq(x, kind):
    tc = crossings(x, kind); T = np.diff(tc); keep = (T > 0.5 * 2 * np.pi / 1.4) & (T < 2 * 2 * np.pi)   # reject noise-induced crossings
    tm = 0.5 * (tc[1:] + tc[:-1]); return Eint(tm[keep]), 2 * np.pi / T[keep]

def hilbert_freq(x, Lper=3.37):
    ph = np.unwrap(np.angle(hilbert(x))); wi = np.gradient(ph, dt); out = []; i0 = int(50 / dt)
    while True:
        Tl = 2 * np.pi / fb(E0[i0]); Lw = int(Lper * Tl / dt)
        if i0 + Lw >= len(t) - int(50 / dt): break
        seg = slice(i0, i0 + Lw); out.append((E0[seg].mean(), (ph[seg][-1] - ph[seg][0]) / (t[seg][-1] - t[seg][0])))
        i0 += int(0.5 * Tl / dt)
    return np.array(out).T

def sod_sc(X, Lper=3.37):
    out = []; i0 = 0
    while True:
        Tl = 2 * np.pi / fb(E0[i0]); Lw = int(Lper * Tl / dt)
        if i0 + Lw >= len(t): break
        seg = slice(i0, i0 + Lw); w0, ws, wl, rs = est_real(X[seg], dt); out.append((E0[seg].mean(), ws[0])); i0 += int(0.5 * Tl / dt)
    return np.array(out).T

def sod_frozen_lag(X, lag=3, spp=126):
    """turning-point windows of 3 periods (maxima of x1), spline-resampled to spp per local period"""
    cs = CubicSpline(t, X, axis=0); tp = crossings(lp(X[:, 0]), 'pk'); out = []    # placement from low-passed x1 only
    for j in range(1, len(tp) - 4, 2):
        t0, t1 = tp[j], tp[j + 3]; T = (t1 - t0) / 3
        if t0 - T < 0 or t1 + T > t[-1]: continue
        h = T / spp; ts = t0 + h * np.arange(3 * spp); tc = (t0 + t1) / 2
        Xf = cs(ts) - ((ts - tc) / T)[:, None] * (cs(ts + T) - cs(ts - T)) / 2
        v = (np.roll(Xf, -1, 0) - np.roll(Xf, 1, 0)) / (2 * h)
        A = sy(v.T @ np.roll(v, -lag, 0)); B = sy(Xf.T @ np.roll(Xf, -lag, 0))
        try:
            mu = eigh(A, B, eigvals_only=True); wt = np.sqrt(mu[0]); out.append((Eint(tc), np.arcsin(min(wt * h, 1)) / h))
        except Exception: pass
    return np.array(out).T

def ssm_fit(X, order=7, tail=0.25, Emax=np.inf):
    """data-driven reduced model from the same record (see module doc). Returns (E, Omega) along the record:
       Omega(rho(t)) from the fitted resonant reduced dynamics, E(t) from the state, as for every other method."""
    cs = CubicSpline(t, X, axis=0); V = cs(t, 1); Y = np.c_[X, V]
    n0 = int((1 - tail) * len(t)); A = np.linalg.lstsq(Y[n0:-1], Y[n0 + 1:], rcond=None)[0].T     # y_{k+1} = A y_k
    ev, VL = np.linalg.eig(A.T); s = np.log(ev) / dt; i = np.argmin(np.where(s.imag > 0, abs(s.imag), np.inf))
    z = Y @ VL[:, i]                                     # left-eigenvector projection: z_{k+1} = ev_i z_k on the tail
    zd = CubicSpline(t, z)(t, 1); r2 = abs(z)**2
    m = np.zeros(len(t), bool); m[int(20 / dt):len(t) - int(20 / dt)] = True; m &= E0 <= Emax   # training range
    Phi = np.stack([r2**j for j in range(order // 2 + 1)], 1)[m].astype(complex)
    c = np.linalg.lstsq(Phi, (zd / z)[m], rcond=None)[0]     # zdot/z = lam + sum_j c_j |z|^{2j}  (relative residual)
    Om = (Phi @ c).imag; k = slice(None, None, 20)
    return E0[m][k], Om[k]

def binned(E, w, bins):
    err = abs(w / fb(E) - 1); idx = np.digitize(E, bins)
    return np.array([np.nanmedian(err[idx == k]) if np.any(idx == k) else np.nan for k in range(1, len(bins))])

def _main():
    bins = np.array([1e-4, 1e-2, 0.5, 10, 80]); labels = ['[1e-4,1e-2]', '[1e-2,0.5]', '[0.5,10]', '[10,80]']
    rng = np.random.default_rng(1); store = {}
    for nz in [0, 1e-4, 1e-3, 1e-2]:
        reps = 1 if nz == 0 else 5; acc = {}
        for r in range(reps):
            Xn = X0 + nz * X0.std(0) * rng.standard_normal(X0.shape)
            Xf = lp8(Xn); res = {'SODsc': sod_sc(Xf), 'SODfl': sod_frozen_lag(Xf), 'ZC': cycle_freq(lp(Xn[:, 0]), 'zc'),
                   'PK': cycle_freq(lp(Xn[:, 0]), 'pk'), 'HT': hilbert_freq(lp(Xn[:, 0])), 'SSMfit': ssm_nf_fit(lp8(Xn), order=7, Emax=0.5)}
            nanfrac = np.mean(~np.isfinite(res['SODfl'][1]))
            if nanfrac: print(f"   (noise {nz:.0e}, rep {r}: lagged pencil not positive definite in {100*nanfrac:.0f}% of SODfl windows)")
            for k, (E, w) in res.items(): acc.setdefault(k, []).append(binned(E, w, bins)); store[(nz, r, k)] = (E, w)
        print(f"noise {nz:.0e}: median |w/w_NNM - 1| in energy bins {labels}")
        for k, v in acc.items(): print(f"   {k:7s} " + "  ".join(f"{x:.1e}" for x in np.nanmedian(np.array(v), 0)), flush=True)
    pickle.dump(store, open('run28_baselines.pkl', 'wb'))

# ---------------- data-driven SSM fit with normal form (in the spirit of SSMLearn) -----------------
def pmul(a, b, N):
    out = {}
    for (p1, q1), c1 in a.items():
        for (p2, q2), c2 in b.items():
            k = (p1 + p2, q1 + q2)
            if sum(k) <= N: out[k] = out.get(k, 0) + c1 * c2
    return out
def pconj(a): return {(q, p): np.conj(c) for (p, q), c in a.items()}

def normal_form(R, N):
    """R: dict (p,q)->coef of zdot = sum R_pq z^p zb^q (R[(1,0)] = lam). Parametrization z = w(zeta),
       zeta_dot = sum r_pq zeta^p zetab^q with r only at p = q+1. Returns r (backbone Omega = Im sum r rho^(p+q-1))."""
    lam = R[(1, 0)]; w = {(1, 0): 1.0 + 0j}; r = {(1, 0): lam}
    for m in range(2, N + 1):
        # F(w) up to order m, with w known to order m-1 (order-m part of w enters F only linearly through lam)
        wb = pconj(w); Fw = {}
        pw = {0: {(0, 0): 1.0 + 0j}}; pb = {0: {(0, 0): 1.0 + 0j}}
        for k in range(1, max(max(p, q) for p, q in R) + 1): pw[k] = pmul(pw[k - 1], w, m); pb[k] = pmul(pb[k - 1], wb, m)
        for (p, q), c in R.items():
            if (p, q) == (1, 0): continue
            for kk, v in pmul(pw[p], pb[q], m).items(): Fw[kk] = Fw.get(kk, 0) + c * v
        for p in range(m, -1, -1):
            q = m - p
            # lower-order part of Dw . r : d w/d zeta * r + d w/d zetab * conj(r) (conj dynamics)
            L = 0j
            for (a, b), wc in w.items():
                for (c_, d_), rc in r.items():
                    if (a, b) == (1, 0) and (c_, d_) == (1, 0): continue
                    if a >= 1 and (a - 1 + c_, b + d_) == (p, q): L += a * wc * rc
                    if b >= 1 and (a + d_, b - 1 + c_) == (p, q): L += b * wc * np.conj(rc)
            rhs = Fw.get((p, q), 0) - L
            sig = p * lam + q * np.conj(lam) - lam
            if p == q + 1: r[(p, q)] = rhs                       # resonant: keep in the reduced dynamics
            else: w[(p, q)] = rhs / sig
    return r

def ssm_nf_fit(X, order=7, tail=0.25, Emax=np.inf, nf_order=None):
    cs = CubicSpline(t, X, axis=0); V = cs(t, 1); Y = np.c_[X, V]
    n0 = int((1 - tail) * len(t))
    Pl = np.linalg.svd(Y[n0:], full_matrices=False)[2][:2].T           # tangent plane at the origin: dominant 2D subspace of the tail
    eta = Y @ Pl; B = np.linalg.lstsq(eta[n0:-1], eta[n0 + 1:], rcond=None)[0].T
    ev, VL = np.linalg.eig(B.T); i = int(np.argmax(ev.imag)); VL = Pl @ VL   # complex modal chart z = w^T P^T y
    z = Y @ VL[:, i]; z = z / abs(z).max(); zd = CubicSpline(t, z)(t, 1)    # spline derivative (central differences bias by (w dt)^2/6)
    m = np.zeros(len(t), bool); m[int(20 / dt):len(t) - int(20 / dt)] = True; m &= E0 <= Emax
    mons = [(p, q) for d in range(1, order + 1) for p in range(d + 1) for q in [d - p]]
    G = np.stack([z**p * np.conj(z)**q for p, q in mons], 1)[m]; wgt = 1 / abs(z[m])          # relative residual
    c = np.linalg.lstsq(G * wgt[:, None], zd[m] * wgt, rcond=None)[0]
    R = dict(zip(mons, c)); rr = normal_form(R, nf_order or order)
    # backbone along the record: rho(t) of the normal-form coordinate ~ |z| to leading order; use |z| (first-order chart)
    rho = abs(z); Om = np.imag(sum(cc * rho**(p + q - 1) for (p, q), cc in rr.items())); k = np.where(m)[0][::20]
    return E0[k], Om[k]
if __name__ == "__main__": _main()
