"""Fig. (SOD-NNM): SOD and the NNM invariant manifold, 2-DOF NNM1. Data: figdata_manifold.npz (t13_manifold.py).
   (a) one period at a=2.5: departure of x1, x2 and the smooth coordinate psi_1^T x from a pure cosine in the
       normal-form phase; (b) angle of psi_1 from the low-energy limit q0=(1,7), with the normal-form
       prediction 7.73 deg rho^2, and angle from the exact nulling vector; (c) non-harmonic content vs energy."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp; from scipy.linalg import eigh
import plotprefs as pp, nl
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
Z=np.load('figdata_manifold.npz'); R=Z['R']; cp=float(Z['c_pred'])
fig,ax=plt.subplots(1,3,figsize=(7.8,2.8))
b=nl.nnm_backbone(+1,amps=np.geomspace(0.03,2.5,24))[-1]; a=b['a']; Th=np.pi/b['w']
s=solve_ivp(nl.f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
tt=np.linspace(0,2*Th,2001)[:-1]; Y=s.sol(tt); X=Y[:2].T; V=Y[2:].T
mu,P=eigh(V.T@V,X.T@X); psi=P[:,0]; th=b['w']*tt; C=np.cos(th)
def dev(y): c1=2*np.mean(y*C); return y/c1-C
for y,col,lab in [(X[:,0],c['blue'],'$x_1$'),(X[:,1],c['orange'],'$x_2$'),(X@psi,'k',r'$\bm{\psi}_1^{\mathsf T}\bm{x}$')]:
    ax[0].plot(th/np.pi,dev(y),color=col,lw=1.2 if col!='k' else 1.6,label=lab)
ax[0].set_xlabel(r'$\theta/\uppi$'); ax[0].set_ylabel(r'$y/Y_1-\cos\theta$'); ax[0].legend(frameon=False,fontsize=7,loc='upper right')
ax[0].set_title(f'$a={a:.1f}$, $H={b["E"]:.0f}$',fontsize=8)
rho=R[:,3]; ok=np.isfinite(rho)
ax[1].loglog(rho[ok],R[ok,5],'o',color=c['blue'],ms=3.5,label=r'$\angle(\bm{\psi}_1,\bm{q}_0)$')
rr=np.geomspace(rho[ok].min(),rho[ok].max(),50); ax[1].loglog(rr,cp*rr**2,'k-',lw=0.8,label=rf'${cp:.2f}^\circ\rho^2$ (normal form)')
ax[1].loglog(rho[ok],np.where(R[ok,6]>1e-6,R[ok,6],np.nan),'s',color=c['orange'],ms=3,label=r'$\angle(\bm{\psi}_1,\bm{q})$')
ax[1].set_xlabel(r'normal-form amplitude $\rho$'); ax[1].set_ylabel('angle (deg)'); ax[1].legend(frameon=False,fontsize=6.5,loc='upper left'); ax[1].set_ylim(1e-6,30)
ax[2].loglog(R[:,1],R[:,9],'-o',color=c['blue'],ms=3,lw=1,label='$x_1$')
ax[2].loglog(R[:,1],R[:,8],'-D',color='k',ms=3,lw=1,label=r'$\bm{\psi}_1^{\mathsf T}\bm{x}$')
ax[2].set_xlabel('energy $H$'); ax[2].set_ylabel('non-harmonic RMS'); ax[2].legend(frameon=False,fontsize=7,loc='center right')
for k,l in enumerate('abc'): ax[k].text(0.88 if k==1 else 0.05,0.06 if k<2 else 0.9,f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_manifold.pdf'); fig.savefig('/tmp/claude-0/fig_manifold.png',dpi=130)
