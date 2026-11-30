"""Fig. (SOD-NNM): SOD and the NNM invariant manifold, 2-DOF NNM1. Data: figdata_manifold.npz (t13_manifold.py).
   (a) one period at a=2.5: departure of x1, x2 and the smooth coordinate psi_1^T x from a pure cosine in the
       normal-form phase; (b) angle of psi_1 from the low-energy limit q0=(1,7), with the normal-form
       prediction 7.73 deg rho^2, and angle from the exact nulling vector (annotating double-precision floor);
   (c) non-harmonic content vs energy."""
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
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
import nl

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

Z = np.load(os.path.join(H, "figdata_manifold.npz"))
R = Z["R"]
cp = float(Z["c_pred"])

print("cvd_check fig_manifold:", pp.cvd_check([COLORS[0], COLORS[1], "#000000"]))

fig, ax = figure("double", height_mm=68, nrows=1, ncols=3)

# --- (a) Departure from pure cosine at a = 2.5
b = nl.nnm_backbone(+1, amps=np.geomspace(0.03, 2.5, 24))[-1]
a = b["a"]
Th = np.pi / b["w"]
s = solve_ivp(nl.f, [0, 2 * Th], [a, b["shape"] * a, 0, 0], rtol=1e-12, atol=1e-13, dense_output=True)
tt = np.linspace(0, 2 * Th, 2001)[:-1]
Y = s.sol(tt)
X, V = Y[:2].T, Y[2:].T
_, P = eigh(V.T @ V, X.T @ X)
psi = P[:, 0]
th = b["w"] * tt
C = np.cos(th)


def dev(y):
    c1 = 2 * np.mean(y * C)
    return y / c1 - C


for y, col, ls, lw, lab in [
    (X[:, 0], COLORS[0], "-",  1.2, r"$x_1$"),
    (X[:, 1], COLORS[1], "--", 1.2, r"$x_2$"),
    (X @ psi, "#000000", "-",  1.5, r"$\bm{\psi}_1^{\mathsf{T}}\bm{x}$"),
]:
    ax[0].plot(th / np.pi, dev(y), ls=ls, color=col, lw=lw, label=lab)

ax[0].set_xlabel(r"$\theta/\uppi$")
ax[0].set_ylabel(r"$y/Y_1-\cos\theta$")
ax[0].legend(frameon=False, fontsize=7.0, loc="upper right")
ax[0].set_title(rf"$a={a:.1f}$, $H={b['E']:.0f}$", fontsize=8.5)
panel_label(ax[0], "(a)")

# --- (b) Covector rotation and double-precision conditioning floor
rho = R[:, 3]
ok = np.isfinite(rho)
ax[1].axvspan(0.01, 0.06, color="#EFEFEF", lw=0, zorder=0)
ax[1].axvline(0.06, color=REF, ls="--", lw=0.85, zorder=1)
ax[1].loglog(rho[ok], R[ok, 5], "o", color=COLORS[0], ms=3.5, mfc="none", mew=0.85,
             label=r"$\angle(\bm{\psi}_1,\bm{q}_0)$")
rr = np.geomspace(rho[ok].min(), rho[ok].max(), 50)
ax[1].loglog(rr, cp * rr ** 2, "-", color="#000000", lw=0.9,
             label=rf"${cp:.2f}^\circ\rho^2$ (normal form)")
ax[1].loglog(rho[ok], np.where(R[ok, 6] > 1e-6, R[ok, 6], np.nan), "s", color=COLORS[1],
             ms=3.2, label=r"$\angle(\bm{\psi}_1,\bm{q})$")
ax[1].annotate("double-precision\nfloor",
               xy=(0.022, 8e-6), xytext=(0.016, 1.5e-4),
               fontsize=6.3, color=AXIS,
               arrowprops=dict(arrowstyle="->", color=AXIS, lw=0.7))
ax[1].set_xlabel(r"normal-form amplitude $\rho$")
ax[1].set_ylabel("angle (deg)")
ax[1].set_xlim(1.1e-2, 0.8)
ax[1].set_ylim(8e-7, 35.0)
ax[1].set_xticks([0.02, 0.06, 0.1, 0.3, 0.6])
ax[1].set_xticklabels([r"$0.02$", r"$0.06$", r"$0.1$", r"$0.3$", r"$0.6$"])
ax[1].xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax[1].legend(frameon=False, fontsize=6.4, loc="upper left")
panel_label(ax[1], "(b)")

# --- (c) Non-harmonic content vs energy
ax[2].loglog(R[:, 1], R[:, 9], "-o", color=COLORS[0], ms=3.2, mfc="none", lw=1.1, label=r"$x_1$")
ax[2].loglog(R[:, 1], R[:, 8], "-D", color="#000000", ms=3.0, lw=1.1, label=r"$\bm{\psi}_1^{\mathsf{T}}\bm{x}$")
ax[2].set_xlabel("energy $H$")
ax[2].set_ylabel("non-harmonic RMS")
ax[2].legend(frameon=False, fontsize=7.0, loc="center right")
panel_label(ax[2], "(c)")

pp.latexify(fig)
save(fig, "fig_manifold", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_manifold.pdf")
