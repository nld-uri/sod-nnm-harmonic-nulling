"""Values printed in SOD-NNM that no other script prints.
   (1) 2-DOF NNM1 at a = 3 (H = 71): third-to-first harmonic ratio |X_3|/|X_1| of x_1 alone;
   (2) naive mean-square-frequency (Rice) bias of x_1 on the same orbit, Rice(x_1)/omega - 1;
   (3) omega_4, the highest linear natural frequency of the 4-DOF chain of t25_mp_bound.py.
   Orbit: shooting as in nl.nnm_backbone (one exact period, 4000 samples)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
import nl
from t25_mp_bound import HB
b = nl.nnm_backbone(+1, amps=np.geomspace(0.05, 3, 40))[-1]          # same continuation path as nl2.py, last point a = 3
a = b['a']; Th = np.pi / b['w']
s = solve_ivp(nl.f, [0, 2 * Th], [a, b['shape'] * a, 0, 0], rtol=1e-12, atol=1e-13, dense_output=True)
tt = np.linspace(0, 2 * Th, 4001)[:-1]; Y = s.sol(tt)
c = np.fft.rfft(Y[0]) / len(tt)
rice = np.sqrt(np.mean(Y[2]**2) / np.mean(Y[0]**2))
print(f"2-DOF NNM1 a = {a:.3f}, H = {b['E']:.3f}, omega = {b['w']:.6f}")
print(f"(1) x_1 third/first harmonic |X_3|/|X_1| = {abs(c[3]) / abs(c[1]):.6f}")
print(f"(2) naive Rice bias of x_1: Rice(x_1)/omega - 1 = {rice / b['w'] - 1:.6f}")
print(f"    harmonic estimate sum_k (k^2-1)|X_k|^2/sum_k |X_k|^2 /2 = {0.5*sum((k*k-1)*abs(c[k])**2 for k in range(1,40,2))/sum(abs(c[k])**2 for k in range(1,40,2)):.6f}")
hb = HB(4, 0.5, False, 25); w2 = eigh(hb.K, hb.M, eigvals_only=True)
print("(3) 4-DOF chain linear natural frequencies:", " ".join(f"{w:.5f}" for w in np.sqrt(w2)), f"; 3*omega_1 = {3*np.sqrt(w2[0]):.5f}")
