"""Graphical abstract (Nonlinear Dynamics), SOD-NNM paper. Three panels whose titles read as one sentence.
   (a) harmonic content of x1, x2 and the smooth coordinate, 2-DOF NNM1 at H=71 (same computation as mkfig_harmonic.py);
   (b) residual R(psi_1) against the variational bound rho_n, 86 harmonic-balance orbits in 60-digit arithmetic
       (run25_all.pkl, as mkfig_bound.py);
   (c) frequency-energy plot: NNM1 backbone and closed, frozen, lagged SOD from one noise-free damped decay
       (bb.pkl, run28_baselines.pkl, as mkfig_fep.py panel a).
   Run from python/ with matplotlib 3.10.9 and TeX on PATH. Writes ../SOD-NNM/graphical_abstract.{pdf,png}
   and ../SOD-NNM/graphical_abstract_numbers.json (every plotted and labeled number)."""
import os, json, pickle, warnings
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from scipy.linalg import eig
from scipy.integrate import solve_ivp
from nl import nnm_backbone, f
import plotprefs as pp

H = os.path.dirname(os.path.abspath(__file__))
_default_out = os.path.join(H, "..", "SOD-NNM") if os.path.isdir(os.path.join(H, "..", "SOD-NNM")) else os.path.join(H, "..", "figures")
OUT = os.environ.get("GA_OUT", _default_out)
pp.apply_preferences(sizes=(9, 9, 8)); c = pp.MATLAB
plt.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "legend.fontsize": 7.5})
mm = 1 / 25.4
J = {"source": "mkfig_graphical_abstract.py", "panels": {}}

# ---------- (a) harmonic nulling, 2-DOF NNM1 at H = 71 (mkfig_harmonic.py data path) ----------
b = nnm_backbone(1, amps=np.array([0.5, 1.5, 3.0]))[-1]; a = b['a']; Th = np.pi / b['w']
s = solve_ivp(f, [0, 2 * Th], [a, b['shape'] * a, 0, 0], rtol=1e-12, atol=1e-13, dense_output=True)
tt = np.linspace(0, 2 * Th, 4097)[:-1]; Y = s.sol(tt); X = Y[:2].T; V = Y[2:].T
lam, Psi = eig(X.T @ X, V.T @ V); i = np.argmax(lam.real); psi = Psi[:, i].real; psi /= np.linalg.norm(psi)
Xk = np.fft.rfft(X, axis=0) * 2 / len(tt); q = Xk @ psi
ks = np.array([1, 3, 5, 7])
ratios = {"x1": np.abs(Xk[ks, 0]) / np.abs(Xk[1, 0]), "x2": np.abs(Xk[ks, 1]) / np.abs(Xk[1, 1]),
          "smooth": np.abs(q[ks]) / np.abs(q[1])}
J["panels"]["a"] = {"system": "2-DOF NNM1, H=71 (label)", "amplitude_a": float(a), "omega_NNM": float(b['w']),
                    "harmonics_k": ks.tolist(), "ratio_|X_k|/|X_1|": {k: v.tolist() for k, v in ratios.items()}}

# ---------- (b) variational bound, 86 orbits (mkfig_bound.py data) ----------
D = pickle.load(open('run25_all.pkl', 'rb')); g = lambda k: np.array([d[k] for d in D])
n = g('n'); dist = g('dist'); R = g('R'); rho = g('rho')
cls = [('2 DOF', n == 2, 'o', c['blue']), ('3--4 DOF, 1 cubic spring', (n > 2) & ~dist, 's', c['orange']),
       ('3--4 DOF, all springs cubic', dist, '^', c['darkgreen'])]
J["panels"]["b"] = {"n_orbits": int(len(D)), "all_R_le_rho": bool(np.all(R <= rho * (1 + 1e-12))),
                    "tightness_R_over_rho_min": float((R / rho).min()), "tightness_R_over_rho_max": float((R / rho).max()),
                    "rho_min": float(rho.min()), "rho_max": float(rho.max()),
                    "class_counts": {lab: int(m.sum()) for lab, m, _, _ in cls},
                    "points": [{"n": int(d['n']), "dist": bool(d['dist']), "knl": float(d['knl']), "mode": int(d['mode']),
                                "a": float(d['a']), "rho": float(d['rho']), "R": float(d['R'])} for d in D]}

# ---------- (c) frequency-energy plot from one damped decay (mkfig_fep.py data) ----------
BB1, BB2 = pickle.load(open('bb.pkl', 'rb'))
S = pickle.load(open('run28_baselines.pkl', 'rb')); E, w = S[(0, 0, 'SODwfl')]
Ep, wp = E[::2], w[::2]
fb = lambda e: np.interp(np.log(e), np.log(BB1[:, 0]), BB1[:, 1]); err = np.abs(w / fb(E) - 1)
J["panels"]["c"] = {"decay": "C=0.01K, from H=71, noise-free (label)", "estimator": "SOD closed, warped, frozen, lag 3",
                    "backbone_E": BB1[:, 0].tolist(), "backbone_omega": BB1[:, 1].tolist(),
                    "SOD_E_plotted": Ep.tolist(), "SOD_omega_plotted": wp.tolist(),
                    "SOD_E_range": [float(E.min()), float(E.max())],
                    "rel_error_median_all": float(np.median(err)), "rel_error_max_all": float(err.max())}

cv = pp.cvd_check([x[3] for x in cls]); J["cvd_check_panel_b"] = [list(map(str, p)) for p in cv]
cv2 = pp.cvd_check([c['blue'], c['orange'], c['darkgreen']]); J["cvd_check_panel_a"] = [list(map(str, p)) for p in cv2]

# ---------- figure ----------
fig = plt.figure(figsize=(174 * mm, 72 * mm))
L, Wd, gap, bot, ht = 0.082, 0.235, 0.095, 0.135, 0.665
ax = [fig.add_axes([L + j * (Wd + gap), bot, Wd, ht]) for j in range(3)]
titles = [r"On an isolated NNM," "\n" r"SOD's smoothest coordinate" "\n" r"nearly cancels the 3rd harmonic,",
          r"a variational bound" "\n" r"caps what leaks" "\n" r"through,",
          r"so closed, frozen, lagged SOD" "\n" r"tracks the backbone along" "\n" r"damped decays."]
J["titles"] = [t.replace("\n", " ") for t in titles]

A = ax[0]; wb = 0.26
for j, (key, lab, col) in enumerate([("x1", r"$x_1$", c['blue']), ("x2", r"$x_2$", c['orange']),
                                     ("smooth", r"smooth, $\bm{\psi}_1^{\mathsf{T}}\bm{x}$", c['darkgreen'])]):
    A.bar(np.arange(len(ks)) + (j - 1) * wb, ratios[key], width=wb * 0.95, color=col, label=lab, log=True)
A.set_xticks(np.arange(len(ks))); A.set_xticklabels([str(k) for k in ks]); A.set_xlabel(r"harmonic $k$")
A.set_ylabel(r"$|X_k|/|X_1|$"); A.set_ylim(1e-9, 1e5); A.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
A.legend(frameon=False, loc="upper left", fontsize=7, ncol=3, handlelength=0.8, handletextpad=0.3, columnspacing=0.6, borderaxespad=0.25)
A.text(0.03, 0.80, r"2 DOF, energy $H=71$", transform=A.transAxes, fontsize=7)

B = ax[1]
xx = np.array([1e-37, 1e-1]); B.fill_between(xx, xx, 1e3, color="#EDEDED", lw=0)
B.loglog(xx, xx, 'k-', lw=0.8)
for lab, m, mk, col in cls:
    B.loglog(rho[m], R[m], mk, color=col, ms=3.2, mfc='none', mew=0.7, label=lab)
B.set_xlim(*xx); B.set_ylim(1e-44, 1e-1); B.set_xticks([1e-32, 1e-24, 1e-16, 1e-8]); B.set_yticks([1e-32, 1e-24, 1e-16, 1e-8]); B.minorticks_off()
B.set_xlabel(r"bound $\varrho_n$"); B.set_ylabel(r"residual $R(\bm{\psi}_1)$")
B.text(0.05, 0.94, r"excluded: $R>\varrho_n$", transform=B.transAxes, fontsize=7, va="top")
B.text(0.05, 0.80, r"$R/\varrho_n=%.2f$--$%.2f$" % ((R / rho).min(), (R / rho).max()), transform=B.transAxes, fontsize=7, va="top")
B.text(0.97, 0.235, r"%d orbits, 60 digits" % len(D), transform=B.transAxes, fontsize=7, ha="right")
J["panels"]["b"]["label_tightness_range_2dp"] = ["%.2f" % (R / rho).min(), "%.2f" % (R / rho).max()]
B.legend(frameon=False, loc="lower right", fontsize=7, handletextpad=0.1, borderaxespad=0.15, labelspacing=0.15, handlelength=1.2)

C = ax[2]
C.semilogx(BB1[:, 0], BB1[:, 1], 'k-', lw=1.0, label="NNM1 backbone")
C.semilogx(Ep, wp, 'o', ms=3.0, mfc='none', mew=0.7, color=c['blue'], label="SOD (warped, lag 3)")
C.set_xlim(1e-4, 1e2); C.set_ylim(0.985, 1.355); C.set_xlabel(r"energy $H$"); C.set_ylabel(r"frequency $\omega$")
C.legend(frameon=False, loc="upper left", fontsize=6.5, handlelength=1.2, borderaxespad=0.2)

for k, (axk, t) in enumerate(zip(ax, titles)):
    axk.set_title(t, fontsize=9, loc="left", x=-0.22, pad=5, linespacing=1.15)

pp.latexify(fig)
J["min_text_pt"] = min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip())
fig.savefig(f"{OUT}/graphical_abstract.pdf")
fig.savefig(f"{OUT}/graphical_abstract.png", dpi=600)
json.dump(J, open(f"{OUT}/graphical_abstract_numbers.json", "w"), indent=1)
print("omega", b['w'], "| ratios", {k: np.array2string(v, precision=3) for k, v in ratios.items()})
print("bound: n", len(D), "all R<=rho", J["panels"]["b"]["all_R_le_rho"], "tight", (R / rho).min(), (R / rho).max(),
      "rho", rho.min(), rho.max(), "R", R.min(), R.max(), "counts", J["panels"]["b"]["class_counts"])
print("fep: E range", E.min(), E.max(), "w range", w.min(), w.max(), "bb E", BB1[0, 0], BB1[-1, 0], "median err", np.median(err), "max", err.max())
print("cvd", cv, cv2)
