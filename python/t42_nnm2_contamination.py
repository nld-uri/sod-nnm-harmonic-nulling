"""SOD-NNM: Single-NNM isolation / NNM2 contamination test.

Tests how NNM2 / linear mode-2 contamination affects SOD frequency estimation,
third-harmonic leakage |psi_1^T X_3| / |psi_1^T X_1|, and covector angle
angle(psi_1, q) on:
  1. Kerschen 2-DOF benchmark chain: NNM1 at moderate (a=1.5, H=4.3033) and
     high (a=3.0, H=71.2200) energy, with NNM2 injected at energy fractions
     E_2 / E_1 in {0, 1e-4, 1e-3, 1e-2, 0.03, 0.05, 0.10}
     (20 random relative phases per level, 10-period records).
     Reports both closed circular central-difference SOD (exact E_2=0 baseline)
     and symmetric boundary-corrected SOD (est_real on open window).
  2. Asymmetric 3-DOF chain (from t25_mp_bound.py, knl=0.5): NNM1 at a=1.5
     and a=2.5 with 1%-5% NNM2 contamination (20 random phases, 10-period records),
     checking whether the extra DOF preserves partial nulling of k=3.

Writes: python/out_t42.txt and python/t42.npz.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import fsolve

import nl
from nl8 import est_real
from t25_mp_bound import model as model_ndof


def ang(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(min(1.0, abs(float(a @ b))))))


def ang_subspace(v, B):
    """Angle (deg) between vector v and the nullspace of matrix B (rows = constraints)."""
    v = v / np.linalg.norm(v)
    _, s, Vt = np.linalg.svd(B, full_matrices=True)
    rank = int(np.sum(s > 1e-12 * s[0]))
    Q_null = Vt[rank:].T
    if Q_null.shape[1] == 0:
        return 90.0
    proj = np.linalg.norm(Q_null.T @ v)
    return float(np.degrees(np.arccos(min(1.0, float(proj)))))


def shoot_nnm_ndof(M, K, knl, mode, a_target, x0_guess=None, Th_guess=None):
    """Shoot symmetric synchronous NNM orbit at amplitude x_1(0) = a_target."""
    n = M.shape[0]
    w2, P = eigh(K, M)
    w_lin = np.sqrt(w2)

    def f_ndof(tt, y):
        x, v = y[:n], y[n:]
        fnl = np.zeros(n)
        fnl[0] = knl * x[0]**3
        acc = np.linalg.solve(M, -K @ x - fnl)
        return np.r_[v, acc]

    def H_ndof(x, v):
        return 0.5 * np.einsum('...i,ij,...j', v, M, v) + 0.5 * np.einsum('...i,ij,...j', x, K, x) + 0.25 * knl * x[..., 0]**4

    if x0_guess is None:
        r_cur = P[1:, mode] / P[0, mode]
        Th_cur = np.pi / w_lin[mode]
        grid = np.geomspace(0.02, a_target, 16) if a_target > 0.05 else np.array([a_target])
    else:
        r_cur = x0_guess
        Th_cur = Th_guess
        grid = np.array([a_target])

    for aa in grid:
        def R(u):
            y0 = np.r_[aa, u[:-1] * aa, np.zeros(n)]
            s = solve_ivp(f_ndof, [0, u[-1]], y0, rtol=1e-12, atol=1e-13)
            return s.y[n:, -1]
        u = fsolve(R, np.r_[r_cur, Th_cur], xtol=1e-13)
        r_cur, Th_cur = u[:-1], u[-1]

    y0 = np.r_[a_target, r_cur * a_target, np.zeros(n)]
    T_full = 2.0 * Th_cur
    w_nnm = float(np.pi / Th_cur)
    E_val = float(H_ndof(y0[:n], y0[n:]))
    s_orb = solve_ivp(f_ndof, [0, T_full], y0, rtol=1e-12, atol=1e-13, dense_output=True)
    tt = np.linspace(0, T_full, 2048, endpoint=False)
    Y_orb = s_orb.sol(tt)
    Xk = (2.0 / len(tt)) * np.fft.rfft(Y_orb[:n].T, axis=0).real
    return dict(y0=y0, T=T_full, w=w_nnm, E=E_val, sol=s_orb, Xk=Xk, f=f_ndof, H=H_ndof)


def shoot_nnm2_at_energy(M, K, knl, E_target):
    """Find NNM2 shooting orbit whose conservative energy equals E_target."""
    if E_target <= 0:
        return None
    w2, P = eigh(K, M)
    w2_lin = np.sqrt(w2[1])
    phi2 = P[:, 1] / P[0, 1]
    m_eff = float(phi2 @ M @ phi2)
    a0 = np.sqrt(2.0 * E_target / (w2_lin**2 * m_eff))
    orb0 = shoot_nnm_ndof(M, K, knl, 1, min(a0, 0.2))
    r_guess = orb0['y0'][1:M.shape[0]] / orb0['y0'][0]
    Th_guess = orb0['T'] / 2.0

    a = a0
    for _ in range(10):
        orb = shoot_nnm_ndof(M, K, knl, 1, a, r_guess, Th_guess)
        r_guess = orb['y0'][1:M.shape[0]] / a
        Th_guess = orb['T'] / 2.0
        err = np.log(orb['E'] / E_target)
        if abs(err) < 1e-10:
            break
        a = a * np.exp(-0.5 * err)
    return orb


def sod_closed_and_open(f_ode, y_init, T1, n_per, spp, n_dof):
    """Evaluate closed circular central-diff SOD on [0, n_per*T1) and open boundary-corrected SOD."""
    dt = T1 / spp
    N = n_per * spp
    tt = dt * np.arange(N)
    sol_c = solve_ivp(f_ode, [0, n_per * T1], y_init, t_eval=tt, rtol=1e-11, atol=1e-12, method='DOP853')
    X = sol_c.y[:n_dof].T

    # 1. Closed circular central-difference SOD (exact closure at E2 = 0)
    vc = (np.roll(X, -1, 0) - np.roll(X, 1, 0)) / (2 * dt)
    mu_c, P_c = eigh(vc.T @ vc, X.T @ X)
    w_circ = float(np.arcsin(min(np.sqrt(max(mu_c[0], 0.0)) * dt, 1.0)) / dt)
    psi_circ = P_c[:, 0]

    # 2. Symmetric boundary-corrected SOD on open window (using X as open record)
    xc = X[1:-1]
    vd = (X[2:] - X[:-2]) / (2 * dt)
    Nw = len(xc)
    Tw = (Nw - 1) * dt
    Bd = (np.outer(xc[-1], vd[-1]) - np.outer(xc[0], vd[0])) / Tw
    mu_s, P_s = eigh(vd.T @ vd / Nw - 0.5 * (Bd + Bd.T), xc.T @ xc / Nw)
    w_sc = float(np.arcsin(min(np.sqrt(max(mu_s[0], 0.0)) * dt, 1.0)) / dt)
    psi_sc = P_s[:, 0]

    return w_circ, psi_circ, w_sc, psi_sc


def run_2dof_test(rng, lines):
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    M = np.eye(2)
    K = nl.K
    knl = 0.5
    fracs = np.array([0.0, 1e-4, 1e-3, 1e-2, 0.03, 0.05, 0.10])
    n_phases = 20
    spp = 128
    n_per = 10

    log("=== 2-DOF NNM1 + NNM2 Contamination (10-period records, 20 random phases) ===")
    data_2dof = {}

    for a1 in [1.5, 3.0]:
        orb1 = shoot_nnm_ndof(M, K, knl, 0, a1)
        E1, w1, T1 = orb1['E'], orb1['w'], orb1['T']
        X1, X3 = orb1['Xk'][1], orb1['Xk'][3]
        q_exact = np.array([-X3[1], X3[0]])
        q_exact /= np.linalg.norm(q_exact)
        raw_31 = np.linalg.norm(X3) / np.linalg.norm(X1)
        log(f"\n2-DOF NNM1 a={a1:.1f}: H1={E1:.4f}, w_NNM1={w1:.6f}, raw |X3|/|X1|={raw_31:.3e}")
        log(f"  {'E2/E1':>8s} | {'|w_circ/w1-1| med(p90)':>22s} | {'|w_sc/w1-1| med(p90)':>22s} | {'k3 leak med (p90)':>21s} | {'ang(psi,q) med (p90)':>21s}")

        rows_summary = []
        for frac in fracs:
            reps = 1 if frac == 0.0 else n_phases
            orb2 = shoot_nnm2_at_energy(M, K, knl, frac * E1) if frac > 0 else None
            errs_c, errs_s, leaks, angs = [], [], [], []
            for _ in range(reps):
                phi = 2 * np.pi * rng.random() if frac > 0 else 0.0
                y2_0 = orb2['sol'].sol((phi / (2 * np.pi)) * orb2['T']) if orb2 is not None else np.zeros(4)
                y_init = orb1['y0'] + y2_0
                wc, psic, ws, psis = sod_closed_and_open(orb1['f'], y_init, T1, n_per, spp, 2)
                errs_c.append(abs(wc / w1 - 1))
                errs_s.append(abs(ws / w1 - 1))
                leaks.append(abs(psic @ X3) / abs(psic @ X1))
                angs.append(ang(psic, q_exact))

            s_row = [
                frac,
                np.median(errs_c), np.percentile(errs_c, 90),
                np.median(errs_s), np.percentile(errs_s, 90),
                np.median(leaks), np.percentile(leaks, 90),
                np.median(angs), np.percentile(angs, 90),
            ]
            rows_summary.append(s_row)
            log(f"  {frac:8.1e} | {s_row[1]:9.2e} ({s_row[2]:9.2e}) | {s_row[3]:9.2e} ({s_row[4]:9.2e}) | "
                f"{s_row[5]:9.2e} ({s_row[6]:9.2e}) | {s_row[7]:9.3f} ({s_row[8]:9.3f})")
        data_2dof[f'a{a1}'] = np.array(rows_summary)
    return data_2dof


def run_3dof_test(rng, lines):
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    M, K, _, _ = model_ndof(3, 0.5, False)
    knl = 0.5
    fracs = np.array([0.0, 0.01, 0.03, 0.05])
    n_phases = 20
    spp = 128
    n_per = 10

    log("\n=== 3-DOF Asymmetric Chain NNM1 + NNM2 Contamination (10-period records, 20 random phases) ===")
    data_3dof = {}

    for a1 in [1.5, 2.5]:
        orb1 = shoot_nnm_ndof(M, K, knl, 0, a1)
        E1, w1, T1 = orb1['E'], orb1['w'], orb1['T']
        X1, X3, X5 = orb1['Xk'][1], orb1['Xk'][3], orb1['Xk'][5]
        raw_31 = np.linalg.norm(X3) / np.linalg.norm(X1)
        raw_51 = np.linalg.norm(X5) / np.linalg.norm(X1)
        B35 = np.vstack([X3, X5])
        q35 = np.linalg.svd(B35, full_matrices=True)[2][-1]
        log(f"\n3-DOF NNM1 a={a1:.1f}: H1={E1:.4f}, w_NNM1={w1:.6f}, raw |X3|/|X1|={raw_31:.3e}, raw |X5|/|X1|={raw_51:.3e}")
        log(f"  {'E2/E1':>8s} | {'|w_circ/w1-1| med(p90)':>22s} | {'k3 leak med (p90)':>21s} | {'k5 leak med (p90)':>21s} | {'ang(perp X3) med':>16s}")

        rows_summary = []
        for frac in fracs:
            reps = 1 if frac == 0.0 else n_phases
            orb2 = shoot_nnm2_at_energy(M, K, knl, frac * E1) if frac > 0 else None
            errs_c, lk3, lk5, ang_p3, ang_q35 = [], [], [], [], []
            for _ in range(reps):
                phi = 2 * np.pi * rng.random() if frac > 0 else 0.0
                y2_0 = orb2['sol'].sol((phi / (2 * np.pi)) * orb2['T']) if orb2 is not None else np.zeros(6)
                y_init = orb1['y0'] + y2_0
                wc, psic, _, _ = sod_closed_and_open(orb1['f'], y_init, T1, n_per, spp, 3)
                errs_c.append(abs(wc / w1 - 1))
                lk3.append(abs(psic @ X3) / abs(psic @ X1))
                lk5.append(abs(psic @ X5) / abs(psic @ X1))
                ang_p3.append(ang_subspace(psic, X3[None, :]))
                ang_q35.append(ang(psic, q35))

            s_row = [
                frac,
                np.median(errs_c), np.percentile(errs_c, 90),
                np.median(lk3), np.percentile(lk3, 90),
                np.median(lk5), np.percentile(lk5, 90),
                np.median(ang_p3), np.median(ang_q35),
            ]
            rows_summary.append(s_row)
            log(f"  {frac:8.2f} | {s_row[1]:9.2e} ({s_row[2]:9.2e}) | {s_row[3]:9.2e} ({s_row[4]:9.2e}) | "
                f"{s_row[5]:9.2e} ({s_row[6]:9.2e}) | {s_row[7]:7.3f} deg (q35:{s_row[8]:6.2f})")
        data_3dof[f'a{a1}'] = np.array(rows_summary)
    return data_3dof


def main():
    rng = np.random.default_rng(42)
    lines = []
    d2 = run_2dof_test(rng, lines)
    d3 = run_3dof_test(rng, lines)
    np.savez('t42.npz',
             dof2_a1p5=d2['a1.5'], dof2_a3p0=d2['a3.0'],
             dof3_a1p5=d3['a1.5'], dof3_a2p5=d3['a2.5'])
    with open('out_t42.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == "__main__":
    main()
