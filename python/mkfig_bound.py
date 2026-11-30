"""Fig. (SOD-NNM): variational nulling bound, harmonic-balance orbits and SOD in 60-digit arithmetic (t25_mp_bound.py).
   (a) tightness R(psi_1)/rho_n against rho_n; (b) angle between psi_1 and the exact nulling vector q against cond(Sigma_x);
   (c) harmonic content of 4-DOF NNM2 at a=2 (cubic coefficient 5), raw and in the smooth coordinate. Data: run25_all.pkl."""
import os
import sys
import pickle
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("NLD_FIGSTYLE_DIR"),
           H,
           os.path.expanduser("~/Library/CloudStorage/GoogleDrive-chelidze@uri.edu/My Drive/NLD Templates/NLD brand 2026/Figure guide/python")):
    if _p and os.path.isfile(os.path.join(_p, "nld_figstyle.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
if H not in sys.path:
    sys.path.insert(0, H)

from nld_figstyle import COLORS, REF, AXIS, WIDTH, setup, figure, panel_label, save
from nld_figlayout import bar_safe
import plotprefs as pp

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

D = pickle.load(open(os.path.join(H, "run25_all.pkl"), "rb"))
g = lambda k: np.array([d[k] for d in D])
n, dist, knl = g("n"), g("dist"), g("knl")
R, rho, ang, cond = g("R"), g("rho"), g("ang"), g("cond")

cls = [
    ("2-DOF", (n == 2), "o", COLORS[0]),
    ("3,4-DOF, single cubic", (n > 2) & ~dist, "s", COLORS[1]),
    ("3,4-DOF, distributed cubic", dist, "^", COLORS[3]),
]
print("cvd_check fig_bound:", pp.cvd_check([x[3] for x in cls]))

fig, ax = figure("double", height_mm=68, nrows=1, ncols=3)
for lab, m, mk, col in cls:
    ax[0].semilogx(rho[m], R[m] / rho[m], mk, color=col, ms=3.5, mfc="none", mew=0.85, label=lab)
    ax[1].loglog(cond[m], ang[m], mk, color=col, ms=3.5, mfc="none", mew=0.85)

ax[0].axhline(1.0, color=AXIS, lw=0.8)
ax[0].set_ylim(0.6, 1.04)
ax[0].set_xlabel(r"$\varrho_n=R(\bm{q})$")
ax[0].set_ylabel(r"$R(\bm{\psi}_1)/\varrho_n$")
ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
ax[0].text(0.95, 0.93, "bound", transform=ax[0].transAxes, ha="right", fontsize=7.0, color=AXIS)
panel_label(ax[0], "(a)")

ax[1].set_xlabel(r"$\operatorname{cond}\bm{\varSigma}_x$")
ax[1].set_ylabel(r"$\angle(\bm{\psi}_1,\bm{q})$ (deg)")
panel_label(ax[1], "(b)")

k = [i for i, d in enumerate(D)
     if d["n"] == 4 and d["knl"] == 5.0 and not d["dist"] and d["mode"] == 2 and abs(d["a"] - 2.0) < 1e-9][0]
raw = np.r_[1, D[k]["raw"]]
lk = np.r_[1, D[k]["leak"]]
ks = np.arange(1, 2 * len(raw), 2)
wdt = 0.55
bar_cols = bar_safe([COLORS[0], COLORS[1]])
ax[2].bar(ks - wdt / 2, raw, width=wdt, color=bar_cols[0], edgecolor="none",
          label=r"$|\bm{X}_k|/|\bm{X}_1|$", log=True)
ax[2].bar(ks + wdt / 2, lk, width=wdt, color=bar_cols[1], edgecolor="none",
          label=r"$|\bm{\psi}_1^{\mathsf{T}}\bm{X}_k|/|\bm{\psi}_1^{\mathsf{T}}\bm{X}_1|$", log=True)
ax[2].set_xticks(ks)
ax[2].set_xlabel("harmonic $k$")
ax[2].set_ylabel("harmonic ratio")
ax[2].set_ylim(1e-13, 3.0)
ax[2].legend(frameon=False, fontsize=6.5, loc="upper right")
ax[2].set_title(r"4-DOF NNM2, $a=2$, cubic coeff.\ 5", fontsize=7.5, loc="right")
panel_label(ax[2], "(c)")

pp.latexify(fig)
save(fig, "fig_bound", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_bound.pdf")
