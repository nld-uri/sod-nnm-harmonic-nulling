"""Statistics of run14_ssm.pkl (t14_ssm_damped.py ssm) quoted in SOD-NNM Sec. 6.3.
   Columns: H, rho, Omega_SSM, Omega0, frozen SOD, SOD, sym-corr SOD, ang psi SOD, ang psi corr, alpha,
   ang mode SOD, ang mode corr, off-manifold energy, ang(psi_frozen,(1,7))."""
import numpy as np, pickle
O = pickle.load(open('run14_ssm.pkl', 'rb')); A = np.vstack(list(O.values())); R3 = O[3.0]
print("windows per length:", {L: len(R) for L, R in O.items()}, " total", len(A))
print(f"H range, 3-period windows: {R3[:,0].min():.4e} .. {R3[:,0].max():.4e};  all windows: {A[:,0].min():.4e} .. {A[:,0].max():.4e}")
print(f"rho range (all): {A[:,1].min():.4e} .. {A[:,1].max():.4e}")
d = A[:, 2] - A[:, 3]; print(f"Omega_SSM - Omega0: min {d.min():.4e}  max {d.max():.4e}")
m = A[:, 1] <= 0.4; al = A[m, 9]; print(f"alpha over rho<=0.4: (max-min)/|mean| = {(al.max()-al.min())/abs(al.mean()):.4e}  (rho max in run {A[:,1].max():.4f})")
fz = A[:, 4]/A[:, 2] - 1; print(f"frozen SOD/Omega - 1: min {fz.min():+.4e}  max {fz.max():+.4e}")
lo = A[:, 1] < 0.02; print(f"   low rho (<0.02): {fz[lo].min():+.4e} .. {fz[lo].max():+.4e}")
print("median |freq err| per window length: SOD, sym-corr")
mp_ = {L: np.median(abs(R[:,5]/R[:,2]-1)) for L, R in O.items()}; ms_ = {L: np.median(abs(R[:,6]/R[:,2]-1)) for L, R in O.items()}
for L in O: print(f"   {L:5.2f}: {mp_[L]:.4e}  {ms_[L]:.4e}")
print(f"   SOD range {min(mp_.values()):.4e} .. {max(mp_.values()):.4e}; sym range {min(ms_.values()):.4e} .. {max(ms_.values()):.4e}")
print(f"smooth-mode angle max (plain and corr, all windows): {max(A[:,10].max(), A[:,11].max()):.4e} deg")
med = [np.median(R[:, c]) for R in O.values() for c in (10, 11)]; print(f"   medians over lengths and variants: {min(med):.4e} .. {max(med):.4e} deg")
print("psi angle windowed vs frozen, H > 1e-2, medians: plain SOD per L | corr per L")
for L, R in O.items():
    h = R[:, 0] > 1e-2; print(f"   {L:5.2f}: n={h.sum():3d}  plain {np.median(R[h,7]):.4f}  corr {np.median(R[h,8]):.4f}")
