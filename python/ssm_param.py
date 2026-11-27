"""Parametrization method (normal-form style) for the 2D invariant manifold of mode `mode` of
   M xdd + C xd + K x + f(x) = 0,  f(x) = knl * x[j]^3 e_j  (cubic at DOF j), or distributed.
   First-order form y = (x, v), yd = A y + N(y).
   Manifold  y = W(z, zb) = sum_{p,q} W[p,q] z^p zb^q,  reduced dynamics  zd = lam z + sum R[p,q] z^p zb^q.
   Normal-form style: R has only near-resonant terms (p = q+1). Conservative case -> Touze normal form;
   damped case -> primary spectral submanifold (SSM) of Haller & Ponsioen, same algorithm.
   Invariance DW(z) R(z) = A W(z) + N(W(z)), solved order by order:
     (sigma I - A) W[p,q] = N[p,q] - L[p,q] - v R[p,q] delta_{p,q+1},  sigma = p lam + q conj(lam),
   where L collects lower-order products DW . R. Resonant R chosen so the RHS is orthogonal to the left
   eigenvector u. W[q,p] = conj(W[p,q]) (real manifold)."""
import numpy as np
from scipy.linalg import eig, lstsq

def cubic_series(Wx, order, cub):
    """coefficients of the cubic force in terms of (z, zb) up to `order`; Wx: dict (p,q)->x-vector.
       cub: list of (i, j, c): force c*(x_i - x_j)^3 applied +at i, -at j (j=-1 means ground)."""
    n = len(next(iter(Wx.values())))
    out = {}
    for (i, j, c) in cub:
        d = {k: (w[i] - (w[j] if j >= 0 else 0)) for k, w in Wx.items()}   # scalar series of the stretch
        d2 = {}
        for k1, a in d.items():
            for k2, b in d.items():
                k = (k1[0]+k2[0], k1[1]+k2[1])
                if sum(k) <= order-1: d2[k] = d2.get(k, 0) + a*b
        for k1, a in d2.items():
            for k2, b in d.items():
                k = (k1[0]+k2[0], k1[1]+k2[1])
                if sum(k) <= order:
                    e = np.zeros(n, complex); e[i] += c;
                    if j >= 0: e[j] -= c
                    out[k] = out.get(k, 0) + a*b*e
    return out

def ssm(M, K, C, cub, mode=0, order=9):
    n = M.shape[0]; Mi = np.linalg.inv(M)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Mi@K, -Mi@C]])
    ev, VR = eig(A); ev_l, VL = eig(A.T)
    # master eigenvalue: positive imaginary part, sorted by |Im|
    idx = [k for k in np.argsort(abs(ev.imag)) if ev[k].imag > 0][mode]
    lam = ev[idx]; v = VR[:, idx]; v = v/v[:n][np.argmax(abs(v[:n]))]      # normalise: largest x-entry = 1
    k = np.argmin(abs(ev_l - lam)); u = VL[:, k].conj()                  # left eigvec: u^H A = lam u^H
    W = {(1, 0): v, (0, 1): v.conj()}; R = {}
    for m in range(2, order+1):
        Wx = {kk: w[:n] for kk, w in W.items()}
        Nf = cubic_series(Wx, m, cub)
        for p in range(m, -1, -1):
            q = m-p
            if p < q: break
            sig = p*lam + q*lam.conjugate()
            # lower-order terms of DW.R : W[a,b] with R[c,d] (z-derivative) and conj R (zb-derivative)
            L = np.zeros(2*n, complex)
            for (a, b), w in W.items():
                for (c, d), r in R.items():
                    if a >= 1 and (a-1+c, b+d) == (p, q): L += a*w*r
                    if b >= 1 and (a+d, b-1+c) == (p, q): L += b*w*np.conj(r)
            Nv = np.zeros(2*n, complex)
            if (p, q) in Nf: Nv[n:] = -Mi@Nf[(p, q)]
            rhs = Nv - L
            if p == q+1:
                r = (u.conj()@rhs)/(u.conj()@v); R[(p, q)] = r; rhs = rhs - v*r
                Wpq = lstsq(sig*np.eye(2*n)-A, rhs)[0]
                Wpq = Wpq - v*(u.conj()@Wpq)/(u.conj()@v)                  # remove master component
            else:
                Wpq = np.linalg.solve(sig*np.eye(2*n)-A, rhs)
            W[(p, q)] = Wpq
            if p != q: W[(q, p)] = Wpq.conj()
    return dict(lam=lam, v=v, W=W, R=R, n=n)

def harmonics(S, rho, kmax=None):
    """conservative case: z = rho e^{i theta}. Returns real X_k (k=0..kmax) of x(theta)=sum X_k cos k theta,
       and the backbone frequency Omega(rho)."""
    n = S['n']; order = max(p+q for p, q in S['W']); kmax = kmax or order
    X = np.zeros((kmax+1, n))
    for (p, q), w in S['W'].items():
        k = p-q
        if k >= 0:
            c = w[:n]*rho**(p+q)
            X[k] += (2*c).real if k > 0 else c.real
    Om = S['lam'].imag + sum((r*rho**(p+q-1)).imag for (p, q), r in S['R'].items())
    return X, Om
