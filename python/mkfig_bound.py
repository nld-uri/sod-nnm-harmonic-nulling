"""Fig. (SOD-NNM): variational nulling bound, harmonic-balance orbits and SOD in 60-digit arithmetic (t25_mp_bound.py).
   (a) tightness R(psi_1)/rho_n against rho_n; (b) angle between psi_1 and the exact nulling vector q against cond(Sigma_x);
   (c) harmonic content of 4-DOF NNM2 at a=2 (cubic coefficient 5), raw and in the smooth coordinate. Data: run25_all.pkl."""
import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
D=pickle.load(open('run25_all.pkl','rb'))
g=lambda k: np.array([d[k] for d in D])
n=g('n'); dist=g('dist'); knl=g('knl'); R=g('R'); rho=g('rho'); ang=g('ang'); cond=g('cond')
cls=[('2-DOF',(n==2),'o',c['blue']),('3,4-DOF, single cubic',(n>2)&~dist,'s',c['orange']),('3,4-DOF, distributed cubic',dist,'^',c['darkgreen'])]
print("cvd:",pp.cvd_check([x[3] for x in cls]))
fig,ax=plt.subplots(1,3,figsize=(7.8,2.8))
for lab,m,mk,col in cls:
    ax[0].semilogx(rho[m],R[m]/rho[m],mk,color=col,ms=3.5,mfc='none',label=lab)
    ax[1].loglog(cond[m],ang[m],mk,color=col,ms=3.5,mfc='none')
ax[0].axhline(1,color='k',lw=0.8); ax[0].set_ylim(0.6,1.04); ax[0].set_xlabel(r'$\varrho_n=R(\bm{q})$'); ax[0].set_ylabel(r'$R(\bm{\psi}_1)/\varrho_n$')
ax[0].legend(frameon=False,fontsize=6.5,loc='lower left'); ax[0].text(0.95,0.93,'bound',transform=ax[0].transAxes,ha='right',fontsize=7)
ax[1].set_xlabel(r'$\operatorname{cond}\bm{\varSigma}_x$'); ax[1].set_ylabel(r'angle$(\bm{\psi}_1,\bm{q})$ (deg)')
k=[i for i,d in enumerate(D) if d['n']==4 and d['knl']==5.0 and not d['dist'] and d['mode']==2 and abs(d['a']-2.0)<1e-9][0]
raw=np.r_[1,D[k]['raw']]; lk=np.r_[1,D[k]['leak']]; ks=np.arange(1,2*len(raw),2); wdt=0.55
ax[2].bar(ks-wdt/2,raw,width=wdt,color=c['blue'],label=r'$|\bm{X}_k|/|\bm{X}_1|$',log=True)
ax[2].bar(ks+wdt/2,lk,width=wdt,color=c['orange'],label=r'$|\bm{\psi}_1^{\mathsf T}\bm{X}_k|/|\bm{\psi}_1^{\mathsf T}\bm{X}_1|$',log=True)
ax[2].set_xticks(ks); ax[2].set_xlabel('harmonic $k$'); ax[2].set_ylim(1e-13,3); ax[2].legend(frameon=False,fontsize=6.5,loc='upper right')
ax[2].set_title(r'4-DOF NNM2, $a=2$, cubic coefficient 5',fontsize=7,loc='right')
for j,l in enumerate('abc'): ax[j].text(-0.12,1.03,f'({l})',transform=ax[j].transAxes,ha='right',va='bottom')
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_bound.pdf')
print(len(D),"cases; all R<=rho:",np.all(R<=rho*(1+1e-12)),"; tightness min",(R/rho).min(),"; max angle",ang.max(),"; cond range",cond.min(),cond.max())
