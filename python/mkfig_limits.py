"""Fig. (SOD-NNM, Paper 2): practical limits and observability of windowed SOD.
   (a) Single-NNM isolation (t42.npz, a=1.5): 2-DOF vs 3-DOF k=3 leakage and frequency error vs E2/E1;
   (b) 3-DOF double-precision & low-noise observability (t43.npz, knl=0.5, a=1.5): k=3 and k=5 leakage vs noise;
   (c) Measured-amplitude backbone errors (no oracle H(t)) vs A_rms on 2-DOF beta=0.01 decay.
   Data: t42.npz, t43.npz, run28_baselines.pkl, run28_second.pkl."""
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

t42 = np.load(os.path.join(H, "t42.npz"))
t43 = np.load(os.path.join(H, "t43.npz"))
S = pickle.load(open(os.path.join(H, "run28_baselines.pkl"), "rb"))
bb2 = pickle.load(open(os.path.join(H, "run28_second.pkl"), "rb"))["bb_2dof"]
fb_A = lambda A: np.interp(np.log(A), np.log(bb2[:, 2]), bb2[:, 1])

fig, ax = figure("double", height_mm=70, nrows=1, ncols=3)
fig.set_constrained_layout_pads(w_pad=6 / 72, h_pad=4 / 72, wspace=0.06)

def top_panel_label(A, text):
    A.text(0.0, 1.03, text, transform=A.transAxes, ha="left", va="bottom")

# --- (a) Single-NNM isolation (a = 1.5): 2-DOF vs 3-DOF
A = ax[0]
d2 = t42["dof2_a1p5"]
d3 = t42["dof3_a1p5"]
print("cvd_check fig_limits (a,b):", pp.cvd_check(COLORS[:4]))

# Plot E2/E1 > 0 on log-log axes
m2 = d2[:, 0] > 0
m3 = d3[:, 0] > 0
A.loglog(d2[m2, 0], d2[m2, 5], "-o", color=COLORS[0], ms=3.5, lw=1.15,
         label=r"2-DOF $k=3$ leak")
A.loglog(d3[m3, 0], d3[m3, 3], "-s", color=COLORS[1], ms=3.5, lw=1.15,
         label=r"3-DOF $k=3$ leak")
A.loglog(d2[m2, 0], d2[m2, 1], "--o", color=COLORS[0], ms=3.5, mfc="none", lw=1.05,
         label=r"2-DOF $|\hat\omega/\omega_1-1|$")
A.loglog(d3[m3, 0], d3[m3, 1], "--s", color=COLORS[1], ms=3.5, mfc="none", lw=1.05,
         label=r"3-DOF $|\hat\omega/\omega_1-1|$")
A.axhline(d2[0, 5], color=COLORS[0], ls=":", lw=0.75, alpha=0.8)
A.text(1.1e-4, d2[0, 5] * 1.25, r"2-DOF $E_2=0$", fontsize=6.0, color=COLORS[0])
A.set_xlabel(r"NNM2 energy fraction $E_2/E_1$")
A.set_ylabel("leakage / frequency error")
A.set_xlim(6e-5, 0.16)
A.set_ylim(1.2e-6, 1.2e-1)
A.legend(frameon=False, fontsize=6.0, loc="upper left")
top_panel_label(A, "(a)")

# --- (b) 3-DOF double-precision & low-noise observability (knl=0.5, a=1.5)
B = ax[1]
r43 = t43["k0p5_a1p5"]  # nz, lag, med_k3, med_k5, med_we, med_cd, fails
nz_map = lambda nz: np.where(nz == 0.0, 1e-7, nz)
for lag, col_k3, col_k5, mk3, mk5, ls3, ls5, hol in [
    (0, COLORS[0], COLORS[2], "o", "^", "-",  "-",  False),
    (3, COLORS[1], COLORS[3], "s", "D", "--", "-.", True),
]:
    sel = r43[:, 1] == lag
    x = nz_map(r43[sel, 0])
    B.loglog(x, r43[sel, 2], ls=ls3, color=col_k3, marker=mk3, ms=3.5,
             mfc="none" if hol else col_k3, mew=0.85, lw=1.1, label=rf"$k=3$, lag {lag}")
    B.loglog(x, r43[sel, 3], ls=ls5, color=col_k5, marker=mk5, ms=3.5,
             mfc="none" if hol else col_k5, mew=0.85, lw=1.1, label=rf"$k=5$, lag {lag}")

# Raw harmonic amplitudes for knl=0.5, a=1.5 (from t43 out: raw k3=4.28e-2, k5=2.19e-3)
B.axhline(2.19e-3, color=REF, ls=":", lw=0.9)
B.text(1.3e-7, 2.7e-3, r"raw $|\bm{X}_5|/|\bm{X}_1|$", fontsize=6.0, color=AXIS)
B.set_xscale("log")
B.set_yscale("log")
B.set_xticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
B.set_xticklabels([r"$0$", r"$10^{-6}$", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$"])
B.set_xlabel("relative noise level")
B.set_ylabel(r"leakage $|\bm{\psi}_1^{\mathsf{T}}\bm{X}_k|/|\bm{\psi}_1^{\mathsf{T}}\bm{X}_1|$")
B.set_xlim(6e-8, 2e-3)
B.set_ylim(1e-9, 1e-2)
B.legend(frameon=False, fontsize=6.2, loc="lower right")
top_panel_label(B, "(b)")

# --- (c) Measured-amplitude backbone errors (no oracle H(t)) vs A_rms
C = ax[2]
METH_C = [
    ("SODwfl",   "SODwfl",   COLORS[0], "-",  "o", 3.5, False),
    ("SODfl",    "SODfl",    COLORS[1], "--", "s", 3.3, True),
    ("POD1-ZC3", "POD1-ZC3", COLORS[3], "-.", "D", 3.2, True),
    ("POD1-HT",  "POD1-HT",  COLORS[4], "-",  "v", 3.5, True),
    ("HT-lp2",   "HT-lp2",   COLORS[5], "--", "P", 3.5, True),
    ("SSMfit",   "SSMfit",   "#000000", ":",  "x", 3.8, True),
]
print("cvd_check fig_limits (c):", pp.cvd_check([m[2] for m in METH_C]))

bins_A = np.geomspace(0.014, 6.0, 14)
bc_A = np.sqrt(bins_A[:-1] * bins_A[1:])
for k, lab, col, ls, mk, ms, hollow in METH_C:
    A_arr = S[(0, 0, f"{k}_arms")]
    _, w_arr = S[(0, 0, k)]
    err = np.abs(w_arr / fb_A(A_arr) - 1.0)
    idx = np.digitize(A_arr, bins_A)
    y = np.array([np.nanmedian(err[idx == j]) if np.sum(idx == j) > 0 else np.nan
                  for j in range(1, len(bins_A))])
    C.loglog(bc_A, y, ls=ls, color=col, marker=mk, ms=ms, lw=1.05,
             mfc="none" if hollow else col, mew=0.85, label=lab)

C.set_xlabel(r"measured RMS amplitude $A_{\mathrm{rms}}$")
C.set_ylabel(r"$|\hat\omega/\omega_{\mathrm{NNM}}(A_{\mathrm{rms}})-1|$")
C.set_xlim(1.2e-2, 7.0)
C.set_ylim(7e-6, 1.5e-2)
C.legend(frameon=False, fontsize=6.1, loc="upper left", ncol=2, columnspacing=0.8)
top_panel_label(C, "(c)")

pp.latexify(fig)
save(fig, "fig_limits", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_limits.pdf")
