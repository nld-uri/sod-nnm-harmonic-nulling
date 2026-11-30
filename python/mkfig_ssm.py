"""Fig. (SOD-NNM): damped NNM1 decay (C=0.01K) started on the SSM vs windowed SOD.
   Data: run14_ssm.pkl (t14_ssm_damped.py ssm), figdata_ssm_rot.npy (t15_ssm_rotation.py).
   (a) frequency error vs the SSM backbone Omega(rho) (log-energy binned medians + IQR);
   (b) smooth-mode angle vs the SSM frozen-orbit mode (log-energy binned medians + IQR);
   (c) covector rotation by damping, frozen orbit, with fit."""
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

O = pickle.load(open(os.path.join(H, "run14_ssm.pkl"), "rb"))
P = np.load(os.path.join(H, "figdata_ssm_rot.npy"))

SERIES = [
    (3.0,  5, 10, "SOD, 3 periods",       COLORS[0], ":",  "o", True),
    (3.0,  6, 11, "corrected, 3 periods", COLORS[1], "-",  "s", False),
    (3.37, 5, 10, "SOD, 3.37",            COLORS[2], "--", "^", True),
    (3.37, 6, 11, "corrected, 3.37",      COLORS[3], "-.", "D", False),
]
print("cvd_check fig_ssm:", pp.cvd_check([s[4] for s in SERIES]))

bins = np.geomspace(5e-6, 0.85, 13)
bc = np.sqrt(bins[:-1] * bins[1:])


def binned_iqr(x, y):
    idx = np.digitize(x, bins)
    bx, q25, q50, q75 = [], [], [], []
    for j in range(1, len(bins)):
        sel = idx == j
        if np.sum(sel) >= 2:
            p25, p50, p75 = np.percentile(y[sel], [25, 50, 75])
            bx.append(bc[j - 1])
            q25.append(p25)
            q50.append(p50)
            q75.append(p75)
    return np.array(bx), np.array(q25), np.array(q50), np.array(q75)


fig, ax = figure("double", height_mm=68, nrows=1, ncols=3)
fig.set_constrained_layout_pads(w_pad=5 / 72, h_pad=4 / 72, wspace=0.05)

def top_panel_label(A, text):
    A.text(0.0, 1.03, text, transform=A.transAxes, ha="left", va="bottom")

for L, col_w, col_m, lab, col, ls, mk, hollow in SERIES:
    R = O[L]
    Ew = R[:, 0]
    ew = np.maximum(np.abs(R[:, col_w] / R[:, 2] - 1.0), 1e-7)
    em = np.maximum(R[:, col_m], 1e-7)

    bx, q25, q50, q75 = binned_iqr(Ew, ew)
    ax[0].errorbar(bx, q50, yerr=[q50 - q25, q75 - q50], fmt=mk, ls=ls, color=col,
                   ms=3.5, mfc="none" if hollow else col, mew=0.85, lw=1.05,
                   elinewidth=0.7, capsize=1.5, label=lab)

    bx, q25, q50, q75 = binned_iqr(Ew, em)
    ax[1].errorbar(bx, q50, yerr=[q50 - q25, q75 - q50], fmt=mk, ls=ls, color=col,
                   ms=3.5, mfc="none" if hollow else col, mew=0.85, lw=1.05,
                   elinewidth=0.7, capsize=1.5, label=lab)

for A in (ax[0], ax[1]):
    A.set_xscale("log")
    A.set_yscale("log")
    A.set_xlabel("energy $H$")
    A.set_xlim(3.5e-6, 1.2)
    A.set_ylim(1e-6, 1.0)

ax[0].set_ylabel(r"$|\hat\omega/\varOmega(\rho)-1|$")
ax[1].set_ylabel("smooth-mode angle (deg)")
ax[1].legend(frameon=False, fontsize=6.3, loc="upper left")
top_panel_label(ax[0], "(a)")
top_panel_label(ax[1], "(b)")

ax[2].loglog(P[:, 0], P[:, 1], "D", color=COLORS[3], ms=3.2, mfc="none", mew=0.85,
             label="frozen SSM orbit")
x = np.geomspace(P[:, 0].min(), P[:, 0].max(), 50)
cf = np.polyfit(np.log(P[:, 0]), np.log(P[:, 1]), 1)
ax[2].loglog(x, np.exp(np.polyval(cf, np.log(x))), "-", color="#000000", lw=0.9,
             label=rf"${np.exp(cf[1]):.0f}^\circ(\beta/\rho)^{{{cf[0]:.2f}}}$")
ax[2].set_xlabel(r"$\beta/\rho$")
ax[2].set_ylabel(r"$\angle(\bm{\psi}_1^{\beta},\bm{\psi}_1^{0})$ (deg)")
ax[2].set_xlim(4e-4, 0.095)
ax[2].set_ylim(1e-4, 4.0)
ax[2].legend(frameon=False, fontsize=6.6, loc="upper left")
top_panel_label(ax[2], "(c)")

pp.latexify(fig)
save(fig, "fig_ssm", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_ssm.pdf")
