"""SOD-NNM: 3-DOF double-precision & low-noise observability check + 2-DOF conditioning floor.

Part 1: Asymmetric 3-DOF chain (M=(1, 1.3, 0.8), K=(1, 1.4, 0.9, 1.2), single cubic
knl = 0.5 and stronger knl = 5.0, NNM1 at a = 1.5 and a = 2.5).
Closed 10-period sampled orbits in IEEE double precision:
  - Noise-free and relative noise levels {1e-6, 1e-5, 1e-4, 1e-3} (20 realizations each).
  - Circular plain SOD (lag=0) and circular lag-3 SOD (lag=3).
  - Reports k=3 leakage, k=5 leakage, frequency error, cond(Sigma_x), and non-PD rate.

Part 2: 2-DOF NNM1 double-precision conditioning floor for rho in [0.01, 0.1]
(matching t13_manifold.py), comparing double-precision shooting-orbit SOD against
40-digit mpmath covariance SOD to quantify the cond(Sigma_x) floor behind the
upward hook in angle(psi_1, q) at rho < 0.06 in fig_manifold.pdf panel (b).

Writes: python/out_t43.txt and python/t43.npz.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import fsolve, brentq

import nl
from ssm_param import ssm, harmonics
from t25_mp_bound import model as model_ndof

mp.mp.dps = 40
sy = lambda A: (A + A.T) / 2


def ang(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(min(1.0, abs(float(a @ b))))))


def shoot_nnm1_3dof(knl, a_target):
    M, K, _, _ = model_ndof(3, knl, False)
    w2, P = eigh(K, M)
    w_lin = np.sqrt(w2)

    def f3(tt, y):
        x, v = y[:3], y[3:]
        acc = np.linalg.solve(M, -K @ x - np.array([knl * x[0]**3, 0.0, 0.0]))
        return np.r_[v, acc]

    r_cur = P[1:, 0] / P[0, 0]
    Th_cur = np.pi / w_lin[0]
    for aa in np.geomspace(0.02, a_target, 22):
        def R(u):
            s = solve_ivp(f3, [0, u[2]], [aa, u[0] * aa, u[1] * aa, 0, 0, 0], rtol=1e-12, atol=1e-13)
            return s.y[3:, -1]
        u = fsolve(R, [r_cur[0], r_cur[1], Th_cur], xtol=1e-13)
        r_cur, Th_cur = u[:2], u[2]

    T1 = 2.0 * Th_cur
    w1 = float(np.pi / Th_cur)
    y0 = np.array([a_target, r_cur[0] * a_target, r_cur[1] * a_target, 0.0, 0.0, 0.0])
    s1 = solve_ivp(f3, [0, T1], y0, rtol=1e-12, atol=1e-13, dense_output=True)
    # Harmonics from 1 closed period
    tt1 = np.linspace(0, T1, 2048, endpoint=False)
    X1p = s1.sol(tt1)[:3].T
    Xk = (2.0 / len(tt1)) * np.fft.rfft(X1p, axis=0).real
    # Closed 10-period sampled orbit (126 spp -> N = 1260)
    spp = 126
    n_per = 10
    N = n_per * spp
    h = T1 / spp
    tt_10 = h * np.arange(N)
    # Periodic evaluation via t mod T1 for exact closedness without secular integration drift
    X_closed = s1.sol(np.mod(tt_10, T1))[:3].T
    return dict(w=w1, T=T1, h=h, X_closed=X_closed, Xk=Xk)


def sod_circ(X, h, lag=0):
    v = (np.roll(X, -1, 0) - np.roll(X, 1, 0)) / (2 * h)
    A = sy(v.T @ np.roll(v, -lag, 0)) if lag else (v.T @ v)
    B = sy(X.T @ np.roll(X, -lag, 0)) if lag else (X.T @ X)
    Sx = X.T @ X / len(X)
    ev = eigh(Sx, eigvals_only=True)
    cond_sx = float(ev[-1] / max(ev[0], 1e-300))
    try:
        mu, P = eigh(A, B)
        if mu[0] <= 0 or not np.isfinite(mu[0]):
            return None, np.nan, cond_sx
        w_hat = float(np.arcsin(min(np.sqrt(mu[0]) * h, 1.0)) / h)
        return P[:, 0], w_hat, cond_sx
    except Exception:
        return None, np.nan, cond_sx


def part1_3dof(lines):
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    rng = np.random.default_rng(43)
    noise_levels = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
    cases = [(0.5, 1.5), (0.5, 2.5), (5.0, 1.5), (5.0, 2.5)]
    results = {}

    log("=== Part 1: Asymmetric 3-DOF Chain Double-Precision & Low-Noise Observability ===")
    for knl, a in cases:
        orb = shoot_nnm1_3dof(knl, a)
        X0 = orb['X_closed']
        h = orb['h']
        w1 = orb['w']
        X1, X3, X5 = orb['Xk'][1], orb['Xk'][3], orb['Xk'][5]
        raw3 = float(np.linalg.norm(X3) / np.linalg.norm(X1))
        raw5 = float(np.linalg.norm(X5) / np.linalg.norm(X1))
        _, _, cond0 = sod_circ(X0, h, lag=0)
        log(f"\nknl={knl:g}, NNM1 a={a:.1f}: w={w1:.6f}, raw |X3|/|X1|={raw3:.2e}, raw |X5|/|X1|={raw5:.2e}, clean cond(Sx)={cond0:.2e}")
        log(f"  {'noise':>8s} | {'lag':>4s} | {'k3 leak':>9s} | {'k5 leak':>9s} | {'|w/w1-1|':>9s} | {'cond(Sx)':>9s} | {'fail':>4s}")

        rows = []
        for nz in noise_levels:
            reps = 1 if nz == 0.0 else 20
            for lag in (0, 3):
                lk3, lk5, werr, conds = [], [], [], []
                fails = 0
                for rep in range(reps):
                    # Fixed seed progression per (knl, a, nz, rep) so lag=0 and lag=3 see identical realizations
                    r_rng = np.random.default_rng(10000 * int(knl * 10) + 100 * int(a * 10) + 20 * noise_levels.index(nz) + rep)
                    Xn = X0 + nz * X0.std(0) * r_rng.standard_normal(X0.shape) if nz > 0 else X0
                    psi, wh, csx = sod_circ(Xn, h, lag=lag)
                    conds.append(csx)
                    if psi is None or not np.isfinite(wh):
                        fails += 1
                    else:
                        lk3.append(abs(psi @ X3) / abs(psi @ X1))
                        lk5.append(abs(psi @ X5) / abs(psi @ X1))
                        werr.append(abs(wh / w1 - 1))
                med_k3 = float(np.median(lk3)) if lk3 else np.nan
                med_k5 = float(np.median(lk5)) if lk5 else np.nan
                med_we = float(np.median(werr)) if werr else np.nan
                med_cd = float(np.median(conds))
                rows.append([nz, lag, med_k3, med_k5, med_we, med_cd, fails])
                log(f"  {nz:8.1e} | {lag:4d} | {med_k3:9.2e} | {med_k5:9.2e} | {med_we:9.2e} | {med_cd:9.2e} | {fails:2d}/{reps:<2d}")
        results[f'k{knl}_a{a}'] = np.array(rows)
    return results


def part2_2dof_conditioning(lines):
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    M = np.eye(2)
    K = nl.K
    S = ssm(M, K, np.zeros((2, 2)), [(0, -1, 0.5)], 0, 15)
    X3dir = np.linalg.solve(K - 9 * M, [1.0, 0.0])
    q0 = np.array([-X3dir[1], X3dir[0]])
    q0 /= np.linalg.norm(q0)

    rhos = np.geomspace(0.01, 0.10, 19)
    rows = []
    log("\n=== Part 2: 2-DOF NNM1 Double-Precision Conditioning Floor (rho in [0.01, 0.10], matching t13_manifold.py) ===")
    log(f"  {'rho':>7s} {'a':>8s} {'cond(Sx)':>10s} {'ang_dp(psi,qX)':>14s} {'ang_dp(psi,q0)':>14s} {'ang_mp(psi,q0)':>14s} {'c*rho^2':>10s}")

    w30 = S['W'][(3, 0)][:2].real
    w41 = S['W'][(4, 1)][:2].real
    c_pred = float(np.degrees(abs(w30[0]*w41[1] - w30[1]*w41[0]) / (w30 @ w30)))

    # Continuation for shooting NNM1
    x20 = 1.0
    Th = np.pi
    for rho in rhos:
        a = float(harmonics(S, rho)[0][:, 0].sum())
        def R(u):
            s = solve_ivp(nl.f, [0, u[1]], [a, u[0] * a, 0, 0], rtol=1e-12, atol=1e-13)
            return s.y[2:, -1]
        u = fsolve(R, [x20, Th], xtol=1e-13)
        x20, Th = u[0], u[1]
        s = solve_ivp(nl.f, [0, 2 * Th], [a, x20 * a, 0, 0], rtol=1e-12, atol=1e-13, dense_output=True)
        tt = np.linspace(0, 2 * Th, 4001)[:-1]
        Y = s.sol(tt)
        X, V = Y[:2].T, Y[2:].T
        Sx = X.T @ X / len(tt)
        Sv = V.T @ V / len(tt)
        ev_sx = eigh(Sx, eigvals_only=True)
        cond_sx = float(ev_sx[-1] / max(ev_sx[0], 1e-300))
        _, P = eigh(Sv, Sx)
        psi_dp = P[:, 0]
        Xk = (2.0 / len(tt)) * np.fft.rfft(X, axis=0).real
        qx = np.array([-Xk[3, 1], Xk[3, 0]])
        qx /= np.linalg.norm(qx)
        ang_qx = ang(psi_dp, qx)
        ang_q0_dp = ang(psi_dp, q0)

        # 40-digit mpmath SOD on SSM harmonics at rho to verify exact theoretical trend without roundoff
        r_mp = mp.mpf(float(rho))
        Yk = {}
        for (p, q), w in S['W'].items():
            k = p - q
            if k > 0:
                Yk[k] = [Yk.get(k, [mp.mpc(0)] * 4)[i] + mp.mpc(complex(w[i])) * r_mp**(p + q) for i in range(4)]
        Sx_m = mp.zeros(2, 2)
        Sv_m = mp.zeros(2, 2)
        for y in Yk.values():
            for i in range(2):
                for j in range(2):
                    Sx_m[i, j] += 2 * mp.re(y[i] * mp.conj(y[j]))
                    Sv_m[i, j] += 2 * mp.re(y[2 + i] * mp.conj(y[2 + j]))
        aa = Sx_m[0, 0] * Sx_m[1, 1] - Sx_m[0, 1]**2
        bb = -(Sv_m[0, 0] * Sx_m[1, 1] + Sv_m[1, 1] * Sx_m[0, 0] - 2 * Sv_m[0, 1] * Sx_m[0, 1])
        cc = Sv_m[0, 0] * Sv_m[1, 1] - Sv_m[0, 1]**2
        mu_m = (-bb - mp.sqrt(bb * bb - 4 * aa * cc)) / (2 * aa)
        Am = Sv_m - mu_m * Sx_m
        psi_m = [-Am[0, 1], Am[0, 0]] if abs(Am[0, 0]) + abs(Am[0, 1]) > abs(Am[1, 0]) + abs(Am[1, 1]) else [-Am[1, 1], Am[1, 0]]
        q0_m = [mp.mpf(float(q0[0])), mp.mpf(float(q0[1]))]
        ang_q0_mp = float(mp.degrees(mp.acos(min(mp.mpf(1), abs(psi_m[0]*q0_m[0] + psi_m[1]*q0_m[1]) / (mp.sqrt(psi_m[0]**2 + psi_m[1]**2) * mp.sqrt(q0_m[0]**2 + q0_m[1]**2))))))

        rows.append([rho, a, cond_sx, ang_qx, ang_q0_dp, ang_q0_mp, c_pred * rho**2])
        log(f"  {rho:7.4f} {a:8.5f} {cond_sx:10.2e} {ang_qx:14.2e} {ang_q0_dp:14.4e} {ang_q0_mp:14.4e} {c_pred*rho**2:10.2e}")
    return np.array(rows)


def main():
    lines = []
    r1 = part1_3dof(lines)
    r2 = part2_2dof_conditioning(lines)
    np.savez('t43.npz',
             k0p5_a1p5=r1['k0.5_a1.5'], k0p5_a2p5=r1['k0.5_a2.5'],
             k5p0_a1p5=r1['k5.0_a1.5'], k5p0_a2p5=r1['k5.0_a2.5'],
             dof2_cond=r2)
    with open('out_t43.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == "__main__":
    main()
