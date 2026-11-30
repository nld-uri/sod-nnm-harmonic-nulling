"""Fig. FEP (SOD-NNM): backbone extraction from one damped NNM1 decay (C = 0.01 K, from H = 71).
   2x2 layout:
   (a) frequency-energy plot: NNM1 backbone and SODwfl;
   (b) median error against energy H, noise-free;
   (c) median error against energy H, noise 1e-3;
   (d) median error against energy H, noise 1e-2.
   Data: run28_baselines.pkl, bb.pkl."""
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
import plotprefs as pp

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

BB1, _ = pickle.load(open(os.path.join(H, "bb.pkl"), "rb"))
fb = lambda E: np.interp(np.log(E), np.log(BB1[:, 0]), BB1[:, 1])
S = pickle.load(open(os.path.join(H, "run28_baselines.pkl"), "rb"))

# 7 methods: COLORS[:6] + #000000 (line only) passes cvd_check with 0 DO_NOT_PAIR hits,
# plus 7 distinct markers and linestyles.
METH = [
    ("SODwfl",   "SODwfl",                    COLORS[0], "-",  "o", 3.6, False),
    ("SODfl",    "SODfl",                     COLORS[1], "--", "s", 3.4, True),
    ("SODsc",    "SODsc",                     COLORS[2], ":",  "^", 3.8, True),
    ("POD1-ZC3", "POD1-ZC3",                  COLORS[3], "-.", "D", 3.2, True),
    ("POD1-HT",  "POD1-HT",                   COLORS[4], "-",  "v", 3.6, True),
    ("HT-lp2",   "HT-lp2",                    COLORS[5], "--", "P", 3.6, True),
    ("SSMfit",   r"SSMfit ($H\lesssim 0.5$)", "#000000", ":",  "x", 4.0, True),
]
print("cvd_check fig_fep:", pp.cvd_check([m[2] for m in METH]))

bins = np.geomspace(2e-4, 80, 16)
bc = np.sqrt(bins[1:] * bins[:-1])


def curve(nz, k):
    reps = [r for (n, r, kk) in S if n == nz and kk == k]
    out = []
    for r in reps:
        E, w = S[(nz, r, k)]
        e = np.abs(w / fb(E) - 1.0)
        idx = np.digitize(E, bins)
        out.append([np.nanmedian(e[idx == j]) if np.sum(idx == j) > 0 else np.nan for j in range(1, len(bins))])
    return np.nanmedian(np.array(out), 0)


fig, ax = figure("double", height_mm=134, nrows=2, ncols=2)

# --- (a) FEP: NNM1 backbone + SODwfl
a = ax[0, 0]
a.semilogx(BB1[:, 0], BB1[:, 1], "-", color="#000000", lw=1.25, label="NNM1 backbone")
E_wfl, w_wfl = S[(0, 0, "SODwfl")]
a.semilogx(E_wfl[::2], w_wfl[::2], "o", ms=3.6, mfc="none", mew=0.9, color=COLORS[0], label="SODwfl")
a.set_xlabel("energy $H$")
a.set_ylabel(r"frequency $\omega$")
a.set_xlim(1e-4, 1e2)
a.legend(frameon=False, fontsize=7.5, loc="upper left")
panel_label(a, "(a)")

# --- (b), (c), (d): Error vs H for noise-free, 1e-3, 1e-2
panels = [
    (ax[0, 1], 0,    "(b)", "noise-free"),
    (ax[1, 0], 1e-3, "(c)", r"noise $10^{-3}$"),
    (ax[1, 1], 1e-2, "(d)", r"noise $10^{-2}$"),
]
for A, nz, plab, nlab in panels:
    for k, lab, col, ls, mk, ms, hollow in METH:
        y = curve(nz, k)
        A.loglog(bc, y, ls=ls, color=col, marker=mk, ms=ms, lw=1.1,
                 mfc="none" if hollow else col, mew=0.85, label=lab)
    A.set_xlabel("energy $H$")
    A.set_ylabel(r"$|\hat\omega/\omega_{\mathrm{NNM}}-1|$")
    A.set_xlim(1e-4, 1e2)
    A.set_ylim(5e-6, 4e-1)
    A.text(0.96, 0.93, nlab, transform=A.transAxes, ha="right", va="top", fontsize=8.0, color=AXIS)
    panel_label(A, plab)

h, l = ax[0, 1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, loc="outside lower center", ncol=4, columnspacing=1.2)

pp.latexify(fig)
save(fig, "fig_fep", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_fep.pdf")
