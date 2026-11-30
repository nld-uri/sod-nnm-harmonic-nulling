"""SOD-NNM Section 7: backbone extraction from one damped decay, SOD against upgraded baselines, with noise.

Upgrades over initial version:
1. Exact properly inverted normal-form SSM baseline (Cenedese et al. 2022):
   - normal_form(R, N) returns both (r, w) for z = w(zeta, conj(zeta)).
   - Vectorized Newton inversion of w(zeta, conj(zeta)) = z_k in (Re zeta, Im zeta)
     starting from zeta^(0) = z_k, requiring |w(zeta, conj(zeta)) - z_k| < 1e-10;
     non-convergent points are excluded as outside the normal-form domain.
   - Backbone Omega(|zeta_k|) is evaluated at the true normal-form modulus |zeta_k|.
   - Savitzky--Golay derivative estimation (window 25, order 5; derivative -3 dB = 9.66 rad/s
     at dt = 0.05, band-matched to the 8 rad/s low-pass filter) for V and zdot.
   - Output-only amplitude training criterion: sliding 1-period RMS ||x||_2 <= Amax (0.70 for 2-DOF).
2. Data-driven local period T_loc(t) from upward zero crossings of a low-passed signal
   (no oracle fb(E0) window sizing in hilbert_freq, sod_sc, pod1_ht, or pod1_zc3).
3. Clean Hilbert endpoint-ringing removal via local extended windows with cosine taper on the
   outer padding (leaving the evaluation interior untapered).
4. Fair common 8 rad/s low-pass pre-filtering (lp8) across all methods, plus separate
   narrow-band (2 rad/s, lp2) single-channel ZC/PK/HT, plus multi-channel POD1-ZC3 and POD1-HT.
5. Phase-warped freezing (SODwfl, Section 5.3): quadratic phase fit through turning points
   spanning the 5-period support of Eq. (9), uniform-phase resampling, period differencing,
   circular central differences, circular lag-3 covariances, and central-difference bias inversion.
6. Exact shooting NNM1 IC comparison vs rounded 2.9573*3.0.
7. Measured-amplitude reference backbone omega_NNM(A_rms) alongside conservative energy H(t).
8. Generalization tests: 2-DOF at beta = 0.003 and beta = 0.02, plus 3-DOF asymmetric chain
   (C = 0.005 K) from t25_mp_bound.py.

Writes: python/out_t28.txt, python/run28_baselines.pkl, python/run28_second.pkl.
"""
import os, sys, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import hilbert, butter, filtfilt, savgol_filter, savgol_coeffs, find_peaks
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.optimize import fsolve

from nl import f, H, K, nnm_backbone
from nl8 import est_real
from t25_mp_bound import model as model_ndof

BB1, BB2 = pickle.load(open('bb.pkl', 'rb'))
beta = 0.01
dt = 0.05
Tend = 1200
t = np.arange(0, Tend, dt)

b_lp2, a_lp2 = butter(4, 2.0 / (np.pi / dt), 'low')
lp = lambda x: filtfilt(b_lp2, a_lp2, x, axis=0)
b8, a8 = butter(4, 8.0 / (np.pi / dt), 'low')
lp8 = lambda X: filtfilt(b8, a8, X, axis=0)

sy = lambda A: (A + A.T) / 2
fb = lambda E: np.interp(np.log(E), np.log(BB1[:, 0]), BB1[:, 1])

# Exact shooting IC at a = 3.0 on NNM1 (computed once at import for clean benchmark)
_b3_shot = nnm_backbone(+1, amps=np.array([0.5, 1.0, 2.0, 3.0]))[-1]
z0_exact = np.array([3.0, float(_b3_shot['shape']) * 3.0, 0.0, 0.0])
z0_round = np.array([3.0, 2.9573 * 3.0, 0.0, 0.0])
sol = solve_ivp(f, [0, Tend], z0_exact, t_eval=t, args=(beta,), rtol=1e-11, atol=1e-12, method='DOP853')
X0 = sol.y[:2].T
V0 = sol.y[2:].T
E0 = H(X0, V0)
Eint = lambda tt: np.exp(np.interp(tt, t, np.log(np.maximum(E0, 1e-30))))


def sg_cutoff_rad(win, poly, dt_val):
    """Measured -3 dB cutoff (rad/s) of SG smoothing and derivative filters."""
    nfft = 1 << 16
    hs = savgol_coeffs(win, poly)
    Hs = np.abs(np.fft.rfft(hs, nfft))
    w_grid = np.arange(len(Hs)) / nfft / dt_val * 2 * np.pi
    wc_s = w_grid[np.argmax(Hs < 1 / np.sqrt(2))]
    hd = savgol_coeffs(win, poly, deriv=1, delta=dt_val)
    Hd = np.abs(np.fft.rfft(hd, nfft))
    rel = np.where(w_grid > 0, Hd / np.where(w_grid > 0, w_grid, 1.0), 1.0)
    wc_d = w_grid[np.argmax(rel < 1 / np.sqrt(2))]
    return float(wc_s), float(wc_d)


def compute_bb_arms_2dof():
    """Shooting NNM1 orbits covering H in [1e-4, 100], recording (E, w, Arms)."""
    amps = np.geomspace(0.01, 3.3, 60)
    bb = nnm_backbone(+1, amps=amps)
    rows = []
    for b in bb:
        a = b['a']
        Th = np.pi / b['w']
        s = solve_ivp(f, [0, 2 * Th], [a, b['shape'] * a, 0, 0], rtol=1e-12, atol=1e-13, dense_output=True)
        tt = np.linspace(0, 2 * Th, 2001)[:-1]
        X = s.sol(tt)[:2].T
        Arms = float(np.sqrt(np.mean(np.sum(X**2, axis=1))))
        rows.append((float(b['E']), float(b['w']), Arms, float(b['shape'])))
    return np.array(rows)


def compute_bb_3dof(knl=0.5):
    """Shooting NNM1 backbone for asymmetric 3-DOF chain from t25_mp_bound.py."""
    M, K3, _, _ = model_ndof(3, knl, False)
    w2, P = eigh(K3, M)
    w_lin = np.sqrt(w2)

    def f3(tt, y, bval=0.0):
        x, v = y[:3], y[3:]
        acc = np.linalg.solve(M, -K3 @ x - bval * (K3 @ v) - np.array([knl * x[0]**3, 0.0, 0.0]))
        return np.r_[v, acc]

    def H3(x, v):
        return 0.5 * np.einsum('...i,ij,...j', v, M, v) + 0.5 * np.einsum('...i,ij,...j', x, K3, x) + 0.25 * knl * x[..., 0]**4

    amps = np.geomspace(0.01, 3.1, 55)
    x0_r = P[1:, 0] / P[0, 0]
    Th = np.pi / w_lin[0]
    rows = []
    for a in amps:
        def R(u):
            s = solve_ivp(f3, [0, u[2]], [a, u[0] * a, u[1] * a, 0, 0, 0], rtol=1e-11, atol=1e-12)
            return s.y[3:, -1]
        u = fsolve(R, [x0_r[0], x0_r[1], Th], xtol=1e-12)
        x0_r, Th = u[:2], u[2]
        w_nnm = float(np.pi / Th)
        s = solve_ivp(f3, [0, 2 * Th], [a, x0_r[0] * a, x0_r[1] * a, 0, 0, 0], rtol=1e-11, atol=1e-12, dense_output=True)
        tt = np.linspace(0, 2 * Th, 1601)[:-1]
        X = s.sol(tt)[:3].T
        Arms = float(np.sqrt(np.mean(np.sum(X**2, axis=1))))
        E_val = float(H3(np.array([a, x0_r[0] * a, x0_r[1] * a]), np.zeros(3)))
        rows.append((E_val, w_nnm, Arms, float(x0_r[0]), float(x0_r[1]), float(a)))
    return M, K3, w_lin, f3, H3, np.array(rows)


def estimate_omega1_tail(x, dt_val):
    """Output-only estimate of linear fundamental frequency from the record tail."""
    tail = x[int(0.65 * len(x)):]
    tail = tail - tail.mean()
    win = np.hanning(len(tail))
    spec = np.abs(np.fft.rfft(tail * win))
    freqs = np.fft.rfftfreq(len(tail), dt_val) * 2 * np.pi
    mask = freqs > 0.2
    idx = np.argmax(spec[mask])
    return float(freqs[mask][idx])


def make_det_lp(w1_est, dt_val):
    """Low-pass filter at 2 * w1_est for output-only cycle/period detection."""
    wc = min(2.0 * w1_est, 0.8 * (np.pi / dt_val))
    b, a = butter(4, wc / (np.pi / dt_val), 'low')
    return lambda x: filtfilt(b, a, x, axis=0)


def crossings_clean(x, t_arr, dt_val, kind, T1_est):
    """Upward zero crossings ('zc') or maxima ('pk') with refractory noise rejection."""
    if kind == 'zc':
        i = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
        if len(i) == 0:
            return np.array([])
        tc_raw = t_arr[i] + dt_val * (-x[i]) / (x[i + 1] - x[i])
        # Group bursts of noise crossings within 0.35 * T1_est and average each cluster
        clusters = [[tc_raw[0]]]
        for tt in tc_raw[1:]:
            if tt - clusters[-1][-1] < 0.35 * T1_est:
                clusters[-1].append(tt)
            else:
                clusters.append([tt])
        return np.array([np.mean(c) for c in clusters])
    # 'pk': maxima separated by at least 0.45 * T1_est
    dist = max(1, int(0.45 * T1_est / dt_val))
    i, _ = find_peaks(x, distance=dist)
    i = i[(i >= 1) & (i <= len(x) - 2)]
    if len(i) == 0:
        return np.array([])
    y0, y1, y2 = x[i - 1], x[i], x[i + 1]
    denom = y0 - 2 * y1 + y2
    d = np.where(np.abs(denom) > 1e-15, 0.5 * (y0 - y2) / denom, 0.0)
    d = np.clip(d, -0.5, 0.5)
    return t_arr[i] + d * dt_val


def estimate_Tloc(x_det, t_arr, dt_val, T1_est):
    """Output-only smooth local period T_loc(t) interpolated from detected zero crossings."""
    tc = crossings_clean(x_det, t_arr, dt_val, 'zc', T1_est)
    if len(tc) < 3:
        return np.full_like(t_arr, T1_est)
    T = np.diff(tc)
    keep = (T > 0.45 * T1_est) & (T < 1.5 * T1_est)
    if keep.sum() < 2:
        return np.full_like(t_arr, T1_est)
    tm = 0.5 * (tc[1:] + tc[:-1])[keep]
    return np.interp(t_arr, tm, T[keep])


def local_rms_envelope(X, t_arr, dt_val, T1_est):
    """Output-only sliding 1-period RMS of ||x(t)||_2."""
    w_rms = max(3, int(round(T1_est / dt_val)))
    ker = np.ones(w_rms) / w_rms
    return np.sqrt(np.convolve(np.sum(X**2, axis=1), ker, mode='same'))


def cycle_freq(x, X_ref, E_true, t_arr, dt_val, kind, T1_est):
    """Single-cycle frequency from zero crossings or peaks; returns (E, w, Arms)."""
    tc = crossings_clean(x, t_arr, dt_val, kind, T1_est)
    if len(tc) < 2:
        return np.array([]), np.array([]), np.array([])
    T = np.diff(tc)
    keep = (T > 0.45 * T1_est) & (T < 1.5 * T1_est)
    tc0 = tc[:-1][keep]
    tc1 = tc[1:][keep]
    T_k = T[keep]
    tm = 0.5 * (tc0 + tc1)
    E_k = np.exp(np.interp(tm, t_arr, np.log(np.maximum(E_true, 1e-30))))
    Arms_k = np.empty(len(tm))
    for k in range(len(tm)):
        ia = max(0, int(np.searchsorted(t_arr, tc0[k])))
        ib = min(len(t_arr), max(ia + 2, int(np.searchsorted(t_arr, tc1[k]))))
        Arms_k[k] = np.sqrt(np.mean(np.sum(X_ref[ia:ib]**2, axis=1)))
    return E_k, 2 * np.pi / T_k, Arms_k


def hilbert_freq(x, X_ref, E_true, Tloc_t, t_arr, dt_val, Lper=3.37, buf_per=4.0, tap_per=4.0, trim_s=20.0):
    """Hilbert-transform frequency averaged over Lper local periods with padded cosine taper."""
    out = []
    i0 = int(trim_s / dt_val)
    i_end = len(t_arr) - int(trim_s / dt_val)
    while True:
        Tl = Tloc_t[i0]
        Lw = int(Lper * Tl / dt_val)
        if i0 + Lw >= i_end or Lw < 4:
            break
        Lp = int((buf_per + tap_per) * Tl / dt_val)
        Lt = int(tap_per * Tl / dt_val)
        a = max(0, i0 - Lp)
        b = min(len(t_arr), i0 + Lw + Lp)
        seg_ext = x[a:b].copy()
        n_l = i0 - a
        n_r = b - (i0 + Lw)
        kl = min(Lt, n_l)
        kr = min(Lt, n_r)
        if kl > 2:
            seg_ext[:kl] *= 0.5 * (1 - np.cos(np.pi * np.arange(kl) / kl))
        if kr > 2:
            seg_ext[-kr:] *= 0.5 * (1 + np.cos(np.pi * np.arange(kr) / kr))
        ph_ext = np.unwrap(np.angle(hilbert(seg_ext)))
        s0 = n_l
        s1 = n_l + Lw - 1
        w_est = (ph_ext[s1] - ph_ext[s0]) / (t_arr[i0 + Lw - 1] - t_arr[i0])
        E_m = E_true[i0:i0 + Lw].mean()
        Arms_m = float(np.sqrt(np.mean(np.sum(X_ref[i0:i0 + Lw]**2, axis=1))))
        out.append((E_m, w_est, Arms_m))
        i0 += max(1, int(0.5 * Tl / dt_val))
    if not out:
        return np.array([]), np.array([]), np.array([])
    arr = np.array(out).T
    return arr[0], arr[1], arr[2]


def pod1_ht(X, E_true, Tloc_t, t_arr, dt_val, Lper=3.37, buf_per=4.0, tap_per=4.0, trim_s=20.0):
    """Hilbert instantaneous frequency on the leading POD projection over Lper local periods."""
    out = []
    i0 = int(trim_s / dt_val)
    i_end = len(t_arr) - int(trim_s / dt_val)
    while True:
        Tl = Tloc_t[i0]
        Lw = int(Lper * Tl / dt_val)
        if i0 + Lw >= i_end or Lw < 4:
            break
        Lp = int((buf_per + tap_per) * Tl / dt_val)
        Lt = int(tap_per * Tl / dt_val)
        Xw = X[i0:i0 + Lw]
        v1 = np.linalg.svd(Xw, full_matrices=False)[2][0]
        if v1[0] < 0:
            v1 = -v1
        a = max(0, i0 - Lp)
        b = min(len(t_arr), i0 + Lw + Lp)
        seg_ext = (X[a:b] @ v1).copy()
        n_l = i0 - a
        n_r = b - (i0 + Lw)
        kl = min(Lt, n_l)
        kr = min(Lt, n_r)
        if kl > 2:
            seg_ext[:kl] *= 0.5 * (1 - np.cos(np.pi * np.arange(kl) / kl))
        if kr > 2:
            seg_ext[-kr:] *= 0.5 * (1 + np.cos(np.pi * np.arange(kr) / kr))
        ph_ext = np.unwrap(np.angle(hilbert(seg_ext)))
        s0 = n_l
        s1 = n_l + Lw - 1
        w_est = (ph_ext[s1] - ph_ext[s0]) / (t_arr[i0 + Lw - 1] - t_arr[i0])
        E_m = E_true[i0:i0 + Lw].mean()
        Arms_m = float(np.sqrt(np.mean(np.sum(Xw**2, axis=1))))
        out.append((E_m, w_est, Arms_m))
        i0 += max(1, int(0.5 * Tl / dt_val))
    if not out:
        return np.array([]), np.array([]), np.array([])
    arr = np.array(out).T
    return arr[0], arr[1], arr[2]


def pod1_zc3(X, E_true, Tloc_t, t_arr, dt_val, T1_est, trim_s=20.0):
    """3-period averaged zero-crossing frequency on the leading POD projection of each window."""
    out = []
    i0 = int(trim_s / dt_val)
    i_end = len(t_arr) - int(trim_s / dt_val)
    while True:
        Tl = Tloc_t[i0]
        Lw = int(3.37 * Tl / dt_val)
        if i0 + Lw >= i_end or Lw < 10:
            break
        Xw = X[i0:i0 + Lw]
        tw = t_arr[i0:i0 + Lw]
        v1 = np.linalg.svd(Xw, full_matrices=False)[2][0]
        if v1[0] < 0:
            v1 = -v1
        p = Xw @ v1
        clean = crossings_clean(p, tw, dt_val, 'zc', T1_est)
        if len(clean) >= 4:
            T3 = clean[3] - clean[0]
            if 1.35 * T1_est < T3 < 4.5 * T1_est:
                w_est = 3 * 2 * np.pi / T3
                ia = max(0, int(np.searchsorted(t_arr, clean[0])))
                ib = min(len(t_arr), max(ia + 2, int(np.searchsorted(t_arr, clean[3]))))
                E_m = E_true[ia:ib].mean()
                Arms_m = float(np.sqrt(np.mean(np.sum(X[ia:ib]**2, axis=1))))
                out.append((E_m, w_est, Arms_m))
        i0 += max(1, int(0.5 * Tl / dt_val))
    if not out:
        return np.array([]), np.array([]), np.array([])
    arr = np.array(out).T
    return arr[0], arr[1], arr[2]


def sod_sc(X, E_true, Tloc_t, t_arr, dt_val, Lper=3.37):
    """Windowed SOD with symmetric boundary correction and data-driven Tloc(t)."""
    out = []
    i0 = 0
    while True:
        Tl = Tloc_t[i0]
        Lw = int(Lper * Tl / dt_val)
        if i0 + Lw >= len(t_arr) or Lw < 6:
            break
        seg = slice(i0, i0 + Lw)
        w0, ws, wl, rs = est_real(X[seg], dt_val)
        Arms_m = float(np.sqrt(np.mean(np.sum(X[seg]**2, axis=1))))
        out.append((E_true[seg].mean(), ws[0], Arms_m))
        i0 += max(1, int(0.5 * Tl / dt_val))
    if not out:
        return np.array([]), np.array([]), np.array([])
    arr = np.array(out).T
    return arr[0], arr[1], arr[2]


def sod_frozen_lag(X, x_det, E_true, t_arr, dt_val, T1_est, lag=3, spp=126, warped=False):
    """3-period turning-point windows with period-differenced freezing, circular central
    differences, circular lag-3 covariances, and central-difference bias inversion.
    If warped=True (SODwfl, Sec. 5.3): fits quadratic phase theta(t') through the turning
    points spanning the 5-period support of Eq. (9) and resamples onto uniform phase."""
    cs = CubicSpline(t_arr, X, axis=0)
    tp = crossings_clean(x_det, t_arr, dt_val, 'pk', T1_est)
    out = []
    for j in range(1, len(tp) - 4, 2):
        t0, t1 = tp[j], tp[j + 3]
        T = (t1 - t0) / 3
        if not (0.45 * T1_est < T < 1.5 * T1_est):
            continue
        if not warped:
            if t0 - T < t_arr[0] or t1 + T > t_arr[-1]:
                continue
            h = T / spp
            ts = t0 + h * np.arange(3 * spp)
            tc = 0.5 * (t0 + t1)
            Xf = cs(ts) - ((ts - tc) / T)[:, None] * (cs(ts + T) - cs(ts - T)) / 2
            X_win = cs(ts)
            t_eval = tc
        else:
            if j - 1 < 0 or j + 4 >= len(tp):
                continue
            tp_sub = tp[j - 1 : j + 5]  # 6 turning points spanning the 5-period support [t0-T, t1+T]
            th_sub = 2 * np.pi * np.arange(len(tp_sub))
            tc_w = 0.5 * (t0 + t1)
            c2, c1, c0 = np.polyfit(tp_sub - tc_w, th_sub, 2)
            th_mid = 0.5 * (th_sub[1] + th_sub[4])
            disc0 = c1**2 - 4 * c2 * (c0 - th_mid)
            if disc0 <= 0 or c1 <= 0:
                continue
            uc = 2 * (th_mid - c0) / (c1 + np.sqrt(disc0))
            tc_eff = tc_w + uc
            w_inst = c1 + 2 * c2 * uc
            if w_inst <= 0:
                continue
            gamma = 2 * c2
            T_inst = 2 * np.pi / w_inst
            h = T_inst / spp
            tau = h * np.arange(-1.5 * spp, 1.5 * spp)
            disc_tau = w_inst**2 + 2 * gamma * w_inst * tau
            disc_p = w_inst**2 + 2 * gamma * w_inst * (tau + T_inst)
            disc_m = w_inst**2 + 2 * gamma * w_inst * (tau - T_inst)
            if np.any(disc_tau <= 0) or np.any(disc_p <= 0) or np.any(disc_m <= 0):
                continue
            tw0 = tc_eff + 2 * w_inst * tau / (w_inst + np.sqrt(disc_tau))
            twp = tc_eff + 2 * w_inst * (tau + T_inst) / (w_inst + np.sqrt(disc_p))
            twm = tc_eff + 2 * w_inst * (tau - T_inst) / (w_inst + np.sqrt(disc_m))
            if twm[0] < t_arr[0] or twp[-1] > t_arr[-1]:
                continue
            Xf = cs(tw0) - (tau / T_inst)[:, None] * (cs(twp) - cs(twm)) / 2
            X_win = cs(tw0)
            t_eval = tc_eff

        v = (np.roll(Xf, -1, 0) - np.roll(Xf, 1, 0)) / (2 * h)
        A = sy(v.T @ np.roll(v, -lag, 0))
        B = sy(Xf.T @ np.roll(Xf, -lag, 0))
        Arms_m = float(np.sqrt(np.mean(np.sum(X_win**2, axis=1))))
        E_m = float(np.exp(np.interp(t_eval, t_arr, np.log(np.maximum(E_true, 1e-30)))))
        try:
            mu = eigh(A, B, eigvals_only=True)
            wt = np.sqrt(mu[0])
            w_est = np.arcsin(min(wt * h, 1.0)) / h
        except Exception:
            w_est = np.nan
        out.append((E_m, w_est, Arms_m))
    if not out:
        return np.array([]), np.array([]), np.array([])
    arr = np.array(out).T
    return arr[0], arr[1], arr[2]


# ---------------- data-driven SSM fit with normal form (Cenedese et al. 2022) -----------------
def pmul(a, b, N):
    out = {}
    for (p1, q1), c1 in a.items():
        for (p2, q2), c2 in b.items():
            k = (p1 + p2, q1 + q2)
            if sum(k) <= N:
                out[k] = out.get(k, 0) + c1 * c2
    return out


def pconj(a):
    return {(q, p): np.conj(c) for (p, q), c in a.items()}


def normal_form(R, N):
    """R: dict (p,q)->coef of zdot = sum R_pq z^p zb^q (R[(1,0)] = lam).
    Parametrization z = w(zeta, zetab) = zeta + sum_{p+q>=2} w_{pq} zeta^p zetab^q,
    zeta_dot = sum r_{pq} zeta^p zetab^q with r only at p = q+1.
    Returns (r, w)."""
    lam = R[(1, 0)]
    w = {(1, 0): 1.0 + 0j}
    r = {(1, 0): lam}
    for m in range(2, N + 1):
        wb = pconj(w)
        Fw = {}
        pw = {0: {(0, 0): 1.0 + 0j}}
        pb = {0: {(0, 0): 1.0 + 0j}}
        for k in range(1, max(max(p, q) for p, q in R) + 1):
            pw[k] = pmul(pw[k - 1], w, m)
            pb[k] = pmul(pb[k - 1], wb, m)
        for (p, q), c in R.items():
            if (p, q) == (1, 0):
                continue
            for kk, v in pmul(pw[p], pb[q], m).items():
                Fw[kk] = Fw.get(kk, 0) + c * v
        for p in range(m, -1, -1):
            q = m - p
            L = 0j
            for (a, b), wc in w.items():
                for (c_, d_), rc in r.items():
                    if (a, b) == (1, 0) and (c_, d_) == (1, 0):
                        continue
                    if a >= 1 and (a - 1 + c_, b + d_) == (p, q):
                        L += a * wc * rc
                    if b >= 1 and (a + d_, b - 1 + c_) == (p, q):
                        L += b * wc * np.conj(rc)
            rhs = Fw.get((p, q), 0) - L
            sig = p * lam + q * np.conj(lam) - lam
            if p == q + 1:
                r[(p, q)] = rhs
            else:
                w[(p, q)] = rhs / sig
    return r, w


def invert_w(w, z_arr, tol=1e-10, maxit=30):
    """Vectorized Newton inversion of w(zeta, conj(zeta)) = z in (Re zeta, Im zeta).
    Starts from zeta^(0) = z. Requires residual |w(zeta, conj(zeta)) - z| < tol.
    Returns (zeta, converged_mask)."""
    items = list(w.items())
    max_deg = max(max(p, q) for (p, q) in w)
    zeta = z_arr.astype(complex).copy()
    active = np.isfinite(z_arr)
    for _ in range(maxit):
        if not np.any(active):
            break
        zc = zeta[active]
        zcb = np.conj(zc)
        # Precompute powers zc^k, zcb^k up to max_deg
        pz = [np.ones_like(zc)]
        pzb = [np.ones_like(zc)]
        for _k in range(1, max_deg + 1):
            pz.append(pz[-1] * zc)
            pzb.append(pzb[-1] * zcb)
        val = np.zeros_like(zc)
        wz = np.zeros_like(zc)
        wzb = np.zeros_like(zc)
        for (p, q), c in items:
            val += c * pz[p] * pzb[q]
            if p >= 1:
                wz += c * p * pz[p - 1] * pzb[q]
            if q >= 1:
                wzb += c * pz[p] * q * pzb[q - 1]
        g = val - z_arr[active]
        not_done = np.abs(g) >= tol
        if not np.any(not_done):
            break
        du_re = wz + wzb
        dv_im = 1j * (wz - wzb)
        j00, j01 = du_re.real, dv_im.real
        j10, j11 = du_re.imag, dv_im.imag
        det = j00 * j11 - j01 * j10
        good = not_done & np.isfinite(det) & (np.abs(det) > 1e-14)
        dz_re = np.zeros_like(det)
        dz_im = np.zeros_like(det)
        dz_re[good] = -(j11[good] * g.real[good] - j01[good] * g.imag[good]) / det[good]
        dz_im[good] = -(-j10[good] * g.real[good] + j00[good] * g.imag[good]) / det[good]
        z_next = zc + dz_re + 1j * dz_im
        ok_step = good & np.isfinite(np.abs(z_next)) & (np.abs(z_next) < 10.0 * (1.0 + np.abs(z_arr[active])))
        act_idx = np.where(active)[0]
        # Freeze converged ones, kill diverging ones, update active ones
        zeta[act_idx[ok_step]] = z_next[ok_step]
        active[act_idx[~not_done]] = False
        active[act_idx[not_done & ~ok_step]] = False

    # Final exact residual verification on all samples
    zcb = np.conj(zeta)
    pz = [np.ones_like(zeta)]
    pzb = [np.ones_like(zeta)]
    for _k in range(1, max_deg + 1):
        pz.append(pz[-1] * zeta)
        pzb.append(pzb[-1] * zcb)
    val = np.zeros_like(zeta)
    for (p, q), c in items:
        val += c * pz[p] * pzb[q]
    res = np.abs(val - z_arr)
    ok = np.isfinite(res) & (res < tol)
    return zeta, ok


def ssm_nf_fit(X, order=7, tail=0.25, Emax=None, Amax=0.70, nf_order=None,
               E_true=None, t_arr=None, dt_val=None, T1_est=2 * np.pi,
               eval_full=False, use_invert=True, return_details=False):
    """Data-driven SSM normal-form fit (Cenedese et al. 2022).
    - Band-matched Savitzky--Golay derivative (win=25, poly=5) for V and zdot.
    - Output-only training mask from sliding RMS amplitude Arms_loc <= Amax
      (unless Emax is explicitly supplied for legacy calls).
    - Exact Newton inversion of z = w(zeta, conj(zeta)) to obtain rho = |zeta|.
    """
    t_u = t if t_arr is None else t_arr
    dt_u = dt if dt_val is None else dt_val
    E_u = E0 if E_true is None else E_true

    V = savgol_filter(X, 25, 5, deriv=1, delta=dt_u, axis=0)
    Y = np.c_[X, V]
    n0 = int((1 - tail) * len(t_u))
    Pl = np.linalg.svd(Y[n0:], full_matrices=False)[2][:2].T
    eta = Y @ Pl
    B = np.linalg.lstsq(eta[n0:-1], eta[n0 + 1:], rcond=None)[0].T
    ev, VL = np.linalg.eig(B.T)
    i = int(np.argmax(ev.imag))
    VL = Pl @ VL
    z = Y @ VL[:, i]
    z = z / np.abs(z).max()
    zd = savgol_filter(z.real, 25, 5, deriv=1, delta=dt_u) + 1j * savgol_filter(z.imag, 25, 5, deriv=1, delta=dt_u)

    Arms_loc = local_rms_envelope(X, t_u, dt_u, T1_est)
    m = np.zeros(len(t_u), dtype=bool)
    trim = int(20.0 / dt_u)
    m[trim:len(t_u) - trim] = True
    if Emax is not None:
        m &= (E_u <= Emax)
    else:
        m &= (Arms_loc <= Amax)

    mons = [(p, q) for d in range(1, order + 1) for p in range(d + 1) for q in [d - p]]
    G = np.stack([z**p * np.conj(z)**q for p, q in mons], axis=1)[m]
    wgt = 1.0 / np.abs(z[m])
    c = np.linalg.lstsq(G * wgt[:, None], zd[m] * wgt, rcond=None)[0]
    R = dict(zip(mons, c))
    rr, ww = normal_form(R, nf_order or order)

    k = np.arange(trim, len(t_u) - trim, 20) if eval_full else np.where(m)[0][::20]
    z_eval = z[k]
    if use_invert:
        zeta, ok = invert_w(ww, z_eval)
        k_keep = k[ok]
        rho = np.abs(zeta[ok])
    else:
        k_keep = k
        rho = np.abs(z_eval)
        ok = np.ones(len(k), dtype=bool)

    Om = np.imag(sum(cc * rho**(p + q - 1) for (p, q), cc in rr.items()))
    if return_details:
        info = dict(n_train=int(m.sum()), H_train_max=float(E_u[m].max()),
                    Arms_train_max=float(Arms_loc[m].max()),
                    n_eval=int(len(k)), n_conv=int(ok.sum()),
                    H_conv_max=float(E_u[k_keep].max()) if len(k_keep) else 0.0,
                    Arms_conv_max=float(Arms_loc[k_keep].max()) if len(k_keep) else 0.0)
        return E_u[k_keep], Om, Arms_loc[k_keep], info
    return E_u[k_keep], Om


def binned(E, w, bins, ref_fn=fb):
    if len(E) == 0:
        return np.full(len(bins) - 1, np.nan)
    err = np.abs(w / ref_fn(E) - 1)
    idx = np.digitize(E, bins)
    return np.array([np.nanmedian(err[idx == k]) if np.any(idx == k) else np.nan for k in range(1, len(bins))])


def run_benchmark_2dof(bb_rows, beta_val=0.01, Tend_val=1200, z0_init=None,
                       noise_levels=(0, 1e-4, 1e-3, 1e-2), reps_noisy=5,
                       seed=1, Amax_ssm=0.70, out_fn=print, store_dict=None):
    """Run all methods on 2-DOF decay at given beta_val and noise levels."""
    t_u = np.arange(0, Tend_val, dt)
    z0_use = z0_exact if z0_init is None else z0_init
    sol_u = solve_ivp(f, [0, Tend_val], z0_use, t_eval=t_u, args=(beta_val,), rtol=1e-11, atol=1e-12, method='DOP853')
    X_clean = sol_u.y[:2].T
    E_clean = H(X_clean, sol_u.y[2:].T)

    fb_E = lambda E: np.interp(np.log(E), np.log(bb_rows[:, 0]), bb_rows[:, 1])
    fb_A = lambda A: np.interp(np.log(A), np.log(bb_rows[:, 2]), bb_rows[:, 1])

    bins_E = np.array([1e-4, 1e-2, 0.5, 10.0, 80.0])
    labels_E = ['[1e-4,1e-2]', '[1e-2,0.5]', '[0.5,10]', '[10,80]']
    bins_A = np.array([0.01, 0.1, 0.7, 2.5, 8.0])
    labels_A = ['[0.01,0.1]', '[0.1,0.7]', '[0.7,2.5]', '[2.5,8.0]']

    rng = np.random.default_rng(seed)
    methods = ['SODsc', 'SODfl', 'SODwfl', 'ZC-lp8', 'PK-lp8', 'HT-lp8',
               'POD1-ZC3', 'POD1-HT', 'SSMfit', 'SSMfit-ex', 'SSMfit-rz',
               'ZC-lp2', 'PK-lp2', 'HT-lp2']

    for nz in noise_levels:
        reps = 1 if nz == 0 else reps_noisy
        acc_E = {m: [] for m in methods}
        acc_A = {m: [] for m in methods}
        nan_fl, nan_wfl = [], []
        ssm_infos = []
        for r in range(reps):
            Xn = X_clean + nz * X_clean.std(0) * rng.standard_normal(X_clean.shape)
            Xf = lp8(Xn)
            x1_lp2 = lp(Xn[:, 0])
            w1_est = estimate_omega1_tail(Xn[:, 0], dt)
            T1_est = 2 * np.pi / w1_est
            det_lp = make_det_lp(w1_est, dt)
            x1_det = det_lp(Xn[:, 0])
            Tloc_t = estimate_Tloc(x1_det, t_u, dt, T1_est)

            res = {}
            res['SODsc'] = sod_sc(Xf, E_clean, Tloc_t, t_u, dt)
            res['SODfl'] = sod_frozen_lag(Xf, x1_det, E_clean, t_u, dt, T1_est, warped=False)
            res['SODwfl'] = sod_frozen_lag(Xf, x1_det, E_clean, t_u, dt, T1_est, warped=True)
            res['ZC-lp8'] = cycle_freq(Xf[:, 0], Xf, E_clean, t_u, dt, 'zc', T1_est)
            res['PK-lp8'] = cycle_freq(Xf[:, 0], Xf, E_clean, t_u, dt, 'pk', T1_est)
            res['HT-lp8'] = hilbert_freq(Xf[:, 0], Xf, E_clean, Tloc_t, t_u, dt)
            res['POD1-ZC3'] = pod1_zc3(Xf, E_clean, Tloc_t, t_u, dt, T1_est)
            res['POD1-HT'] = pod1_ht(Xf, E_clean, Tloc_t, t_u, dt)

            E_s, w_s, A_s, info_s = ssm_nf_fit(Xf, order=7, Amax=Amax_ssm, E_true=E_clean,
                                               t_arr=t_u, dt_val=dt, T1_est=T1_est,
                                               eval_full=False, use_invert=True, return_details=True)
            res['SSMfit'] = (E_s, w_s, A_s)
            ssm_infos.append(info_s)

            E_sx, w_sx, A_sx, _ = ssm_nf_fit(Xf, order=7, Amax=Amax_ssm, E_true=E_clean,
                                             t_arr=t_u, dt_val=dt, T1_est=T1_est,
                                             eval_full=True, use_invert=True, return_details=True)
            res['SSMfit-ex'] = (E_sx, w_sx, A_sx)

            E_sr, w_sr, A_sr, _ = ssm_nf_fit(Xf, order=7, Amax=Amax_ssm, E_true=E_clean,
                                             t_arr=t_u, dt_val=dt, T1_est=T1_est,
                                             eval_full=False, use_invert=False, return_details=True)
            res['SSMfit-rz'] = (E_sr, w_sr, A_sr)

            res['ZC-lp2'] = cycle_freq(x1_lp2, Xf, E_clean, t_u, dt, 'zc', T1_est)
            res['PK-lp2'] = cycle_freq(x1_lp2, Xf, E_clean, t_u, dt, 'pk', T1_est)
            res['HT-lp2'] = hilbert_freq(x1_lp2, Xf, E_clean, Tloc_t, t_u, dt)

            if len(res['SODfl'][1]):
                nan_fl.append(float(np.mean(~np.isfinite(res['SODfl'][1]))))
            if len(res['SODwfl'][1]):
                nan_wfl.append(float(np.mean(~np.isfinite(res['SODwfl'][1]))))

            for m_name, (E_m, w_m, A_m) in res.items():
                acc_E[m_name].append(binned(E_m, w_m, bins_E, fb_E))
                acc_A[m_name].append(binned(A_m, w_m, bins_A, fb_A))
                if store_dict is not None:
                    store_dict[(nz, r, m_name)] = (E_m, w_m)
                    store_dict[(nz, r, f"{m_name}_arms")] = A_m

        out_fn(f"noise {nz:.0e}: median |w/w_NNM(H) - 1| in energy bins {labels_E}")
        for m_name in methods:
            med_E = np.nanmedian(np.array(acc_E[m_name]), 0)
            out_fn(f"   {m_name:9s} " + "  ".join(f"{x:.1e}" for x in med_E))
        if nz == 0:
            i_inf = ssm_infos[0]
            out_fn(f"   [SSMfit domain] train Arms<={Amax_ssm:.2f} -> H_max={i_inf['H_train_max']:.3f}, "
                   f"conv={i_inf['n_conv']}/{i_inf['n_eval']} (eval_full={ssm_nf_fit(lp8(X_clean), order=7, Amax=Amax_ssm, E_true=E_clean, t_arr=t_u, dt_val=dt, T1_est=T1_est, eval_full=True, use_invert=True, return_details=True)[3]['n_conv']}/"
                   f"{ssm_nf_fit(lp8(X_clean), order=7, Amax=Amax_ssm, E_true=E_clean, t_arr=t_u, dt_val=dt, T1_est=T1_est, eval_full=True, use_invert=True, return_details=True)[3]['n_eval']})")
            out_fn(f"noise {nz:.0e} [Arms-ref]: median |w/w_NNM(Arms) - 1| in Arms bins {labels_A}")
            for m_name in methods:
                med_A = np.nanmedian(np.array(acc_A[m_name]), 0)
                out_fn(f"   {m_name:9s} " + "  ".join(f"{x:.1e}" for x in med_A))
        elif nan_fl or nan_wfl:
            out_fn(f"   (non-PD windows: SODfl {100*np.mean(nan_fl):.1f}%, SODwfl {100*np.mean(nan_wfl):.1f}%)")


def run_benchmark_3dof(beta_val=0.005, Tend_val=3600, noise_levels=(0, 1e-4, 1e-3, 1e-2),
                       reps_noisy=5, seed=2, out_fn=print):
    """Run baselines on the asymmetric 3-DOF chain from t25_mp_bound.py (C = 0.005 K)."""
    M, K3, w_lin, f3, H3, bb3 = compute_bb_3dof(knl=0.5)
    b_top = bb3[-1]  # a = 3.1? Let's shoot exact a = 3.0
    x0_r = bb3[-1, 3:5]
    Th = np.pi / bb3[-1, 1]
    a3 = 3.0
    u = fsolve(lambda u_: solve_ivp(f3, [0, u_[2]], [a3, u_[0]*a3, u_[1]*a3, 0, 0, 0], rtol=1e-12, atol=1e-13).y[3:, -1],
               [x0_r[0], x0_r[1], Th], xtol=1e-13)
    z0_3 = np.array([a3, u[0]*a3, u[1]*a3, 0.0, 0.0, 0.0])

    t_u = np.arange(0, Tend_val, dt)
    sol3 = solve_ivp(f3, [0, Tend_val], z0_3, t_eval=t_u, args=(beta_val,), rtol=1e-11, atol=1e-12, method='DOP853')
    X_clean = sol3.y[:3].T
    V_clean = sol3.y[3:].T
    E_clean = H3(X_clean, V_clean)

    fb_E3 = lambda E: np.interp(np.log(E), np.log(bb3[:, 0]), bb3[:, 1])
    fb_A3 = lambda A: np.interp(np.log(A), np.log(bb3[:, 2]), bb3[:, 1])

    bins_E = np.array([1e-3, 0.05, 0.5, 5.0, 40.0])
    labels_E = ['[1e-3,0.05]', '[0.05,0.5]', '[0.5,5]', '[5,40]']

    # Narrow-band filter for 3-DOF: 1.5 rad/s (~2 * w_lin[0]) cleanly isolates NNM1 from 3*w >= 2.26
    b_nb3, a_nb3 = butter(4, (2.0 * w_lin[0]) / (np.pi / dt), 'low')
    lp_nb3 = lambda x: filtfilt(b_nb3, a_nb3, x, axis=0)

    methods = ['SODsc', 'SODfl', 'SODwfl', 'ZC-lp8', 'PK-lp8', 'HT-lp8',
               'POD1-ZC3', 'POD1-HT', 'SSMfit', 'ZC-nb', 'PK-nb', 'HT-nb']
    rng = np.random.default_rng(seed)
    res_store = {}

    out_fn(f"\n=== 3-DOF Asymmetric Chain (C = {beta_val} K, w_lin = {np.round(w_lin, 4)}, E0 = {E_clean[0]:.2f}, Eend = {E_clean[-1]:.2e}) ===")
    for nz in noise_levels:
        reps = 1 if nz == 0 else reps_noisy
        acc_E = {m: [] for m in methods}
        for r in range(reps):
            Xn = X_clean + nz * X_clean.std(0) * rng.standard_normal(X_clean.shape)
            Xf = lp8(Xn)
            x1_nb = lp_nb3(Xn[:, 0])
            w1_est = estimate_omega1_tail(Xn[:, 0], dt)
            T1_est = 2 * np.pi / w1_est
            det_lp = make_det_lp(w1_est, dt)
            x1_det = det_lp(Xn[:, 0])
            Tloc_t = estimate_Tloc(x1_det, t_u, dt, T1_est)

            res = {}
            res['SODsc'] = sod_sc(Xf, E_clean, Tloc_t, t_u, dt)
            res['SODfl'] = sod_frozen_lag(Xf, x1_det, E_clean, t_u, dt, T1_est, warped=False)
            res['SODwfl'] = sod_frozen_lag(Xf, x1_det, E_clean, t_u, dt, T1_est, warped=True)
            res['ZC-lp8'] = cycle_freq(Xf[:, 0], Xf, E_clean, t_u, dt, 'zc', T1_est)
            res['PK-lp8'] = cycle_freq(Xf[:, 0], Xf, E_clean, t_u, dt, 'pk', T1_est)
            res['HT-lp8'] = hilbert_freq(Xf[:, 0], Xf, E_clean, Tloc_t, t_u, dt)
            res['POD1-ZC3'] = pod1_zc3(Xf, E_clean, Tloc_t, t_u, dt, T1_est)
            res['POD1-HT'] = pod1_ht(Xf, E_clean, Tloc_t, t_u, dt)
            E_s, w_s, A_s, _ = ssm_nf_fit(Xf, order=7, Amax=0.65, E_true=E_clean,
                                          t_arr=t_u, dt_val=dt, T1_est=T1_est,
                                          eval_full=False, use_invert=True, return_details=True)
            res['SSMfit'] = (E_s, w_s, A_s)
            res['ZC-nb'] = cycle_freq(x1_nb, Xf, E_clean, t_u, dt, 'zc', T1_est)
            res['PK-nb'] = cycle_freq(x1_nb, Xf, E_clean, t_u, dt, 'pk', T1_est)
            res['HT-nb'] = hilbert_freq(x1_nb, Xf, E_clean, Tloc_t, t_u, dt)

            for m_name, (E_m, w_m, A_m) in res.items():
                acc_E[m_name].append(binned(E_m, w_m, bins_E, fb_E3))
                res_store[(nz, r, m_name)] = (E_m, w_m, A_m)

        out_fn(f"3-DOF noise {nz:.0e}: median |w/w_NNM(H) - 1| in {labels_E}")
        for m_name in methods:
            med_E = np.nanmedian(np.array(acc_E[m_name]), 0)
            out_fn(f"   {m_name:9s} " + "  ".join(f"{x:.1e}" for x in med_E))
    return dict(bb3=bb3, w_lin=w_lin, res=res_store)


def _main():
    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    wc_s, wc_d = sg_cutoff_rad(25, 5, dt)
    log(f"Savitzky-Golay (win=25, poly=5, dt={dt}): smoothing -3dB={wc_s:.2f} rad/s, deriv -3dB={wc_d:.2f} rad/s")

    # 1. Initial condition comparison: exact shooting vs rounded 2.9573*3.0
    sol_r = solve_ivp(f, [0, Tend], z0_round, t_eval=t, args=(beta,), rtol=1e-11, atol=1e-12, method='DOP853')
    Xr = sol_r.y[:2].T
    Er = H(Xr, sol_r.y[2:].T)
    max_dx = float(np.max(np.abs(X0 - Xr)))
    log(f"IC check at a=3.0: exact shape={_b3_shot['shape']:.12f} (H0={E0[0]:.6f}) vs rounded 2.9573 (H0={Er[0]:.6f}); "
        f"max |X_exact - X_round| = {max_dx:.2e}, |dH0| = {abs(E0[0]-Er[0]):.2e}")

    # 2. Compute measured-amplitude reference backbone
    bb_2dof = compute_bb_arms_2dof()

    # 3. Primary 2-DOF benchmark (beta = 0.01)
    log("\n=== Primary 2-DOF Benchmark (C = 0.01 K, exact shooting IC a = 3.0) ===")
    store_primary = {}
    run_benchmark_2dof(bb_2dof, beta_val=0.01, Tend_val=1200, z0_init=z0_exact,
                       noise_levels=(0, 1e-4, 1e-3, 1e-2), reps_noisy=5, seed=1,
                       Amax_ssm=0.70, out_fn=log, store_dict=store_primary)
    pickle.dump(store_primary, open('run28_baselines.pkl', 'wb'))

    # 4. Second damping levels (beta = 0.003 and beta = 0.02) on 2-DOF chain
    second_store = {'bb_2dof': bb_2dof}
    for b2, T2 in [(0.003, 4000), (0.02, 600)]:
        log(f"\n=== Second Damping 2-DOF (C = {b2} K, Tend = {T2}) ===")
        d_sub = {}
        run_benchmark_2dof(bb_2dof, beta_val=b2, Tend_val=T2, z0_init=z0_exact,
                           noise_levels=(0, 1e-3, 1e-2), reps_noisy=5, seed=1,
                           Amax_ssm=0.70, out_fn=log, store_dict=d_sub)
        second_store[f'2dof_b{b2}'] = d_sub

    # 5. 3-DOF asymmetric chain (C = 0.005 K)
    second_store['3dof_b0.005'] = run_benchmark_3dof(beta_val=0.005, Tend_val=3600,
                                                     noise_levels=(0, 1e-4, 1e-3, 1e-2),
                                                     reps_noisy=5, seed=2, out_fn=log)
    pickle.dump(second_store, open('run28_second.pkl', 'wb'))

    with open('out_t28.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == "__main__":
    _main()
