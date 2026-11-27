"""Fig. harmonic nulling: on an NNM orbit the smoothest SOD coordinate annihilates the 3rd-harmonic vector."""
import numpy as np, matplotlib, warnings; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from scipy.linalg import eig
from scipy.integrate import solve_ivp
from nl import nnm_backbone, f
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
b=nnm_backbone(1,amps=np.array([0.5,1.5,3.0]))[-1]; a=b['a']; Th=np.pi/b['w']
s=solve_ivp(f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
tt=np.linspace(0,2*Th,4097)[:-1]; Y=s.sol(tt); X=Y[:2].T; V=Y[2:].T
lam,Psi=eig(X.T@X,V.T@V); i=np.argmax(lam.real); psi=Psi[:,i].real; psi/=np.linalg.norm(psi)
phi=np.linalg.inv(Psi.real).T[:,i]; phi/=np.linalg.norm(phi)
Xk=np.fft.rfft(X,axis=0)*2/len(tt); X1=Xk[1].real; X3=Xk[3].real
print("omega NNM",b['w'],"Rice",b['rice'],"| psi.X3/psi.X1",abs(psi@Xk[3])/abs(psi@Xk[1]))
fig,ax=plt.subplots(1,2,figsize=(7.0,3.0),gridspec_kw=dict(width_ratios=[1,1.1]))
A=ax[0]; A.plot(X[:,0],X[:,1],'-',color=c['lightgray'],lw=3,label='NNM1 orbit ($H=71$)')
A.plot([0,a],[0,b['shape']*a],':',color='k',lw=1); A.plot(a,b['shape']*a,'ko',ms=3); A.text(a,b['shape']*a,'  max. displ.',fontsize=7,va='center')
def arrow(v,col,lab,off):
    A.annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=col,lw=1.4)); A.text(v[0]+off[0],v[1]+off[1],lab,color=col,fontsize=8)
arrow(X1,c['blue'],r'$\bm{X}_1$',(0.5,-2.6))
arrow(15*X3,c['orange'],r'$15\,\bm{X}_3$',(0.1,0.2))
pv=psi*4; A.plot([-pv[0],pv[0]],[-pv[1],pv[1]],'-',color=c['darkgreen'],lw=1.2,label=r'direction of $\bm{\psi}_1$')
d=0.35; u3=X3/np.linalg.norm(X3); p=psi
A.plot([d*u3[0],d*u3[0]+d*p[0],d*p[0]],[d*u3[1],d*u3[1]+d*p[1],d*p[1]],'-',color='k',lw=0.6)
A.set_aspect('equal'); A.set_xlim(-4,14); A.set_ylim(-10,10); A.set_xlabel(r'$x_1$'); A.set_ylabel(r'$x_2$'); A.legend(frameon=False,fontsize=7,loc='lower right')
B=ax[1]; ks=np.array([1,3,5,7,9]); w_=0.26
q=Xk@psi
for j,(sig,lab,col) in enumerate([(Xk[:,0],r'$x_1$',c['blue']),(Xk[:,1],r'$x_2$',c['orange']),(q,r'$\bm{\psi}_1^{\mathsf T}\bm{x}$',c['darkgreen'])]):
    B.bar(ks+(j-1)*w_*1.6,np.abs(sig[ks])/np.abs(sig[1]),width=w_*1.5,color=col,label=lab,log=True)
B.set_xticks(ks); B.set_xlabel(r'harmonic $k$'); B.set_ylabel(r'$|X_k|/|X_1|$'); B.set_ylim(1e-9,2); B.legend(frameon=False,fontsize=7)
for k,l in enumerate('ab'): ax[k].text(-0.02,1.03,f'({l})',transform=ax[k].transAxes,ha='right',va='bottom')   # labels outside the panels
print("cvd:",pp.cvd_check([c['blue'],c['orange'],c['darkgreen']]))
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_harmonic.pdf')
