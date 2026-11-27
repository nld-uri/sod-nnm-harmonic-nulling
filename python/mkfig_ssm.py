"""Fig. (SOD-NNM): damped NNM1 decay (C=0.01K) started on the SSM vs windowed SOD. Data: run14_ssm.pkl (t14_ssm_damped.py ssm),
   figdata_ssm_rot.npy (t15_ssm_rotation.py). (a) frequency error vs the SSM backbone Omega(rho); (b) smooth-mode angle
   vs the SSM frozen-orbit mode; (c) covector rotation by damping, frozen orbit, with fit."""
import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
O=pickle.load(open('run14_ssm.pkl','rb')); P=np.load('figdata_ssm_rot.npy')
fig,ax=plt.subplots(1,3,figsize=(7.8,2.8))
for L,col,mk in [(3.0,c['blue'],'o'),(3.37,c['orange'],'s')]:
    R=O[L]; ax[0].loglog(R[:,0],abs(R[:,5]/R[:,2]-1),mk,color=col,ms=2,mfc='none',label=f'SOD, {L:g} periods')
    ax[0].loglog(R[:,0],abs(R[:,6]/R[:,2]-1),mk,color=col,ms=2,label=f'corrected, {L:g}')
    ax[1].loglog(R[:,0],np.maximum(R[:,10],1e-7),mk,color=col,ms=2,mfc='none',label=f'SOD, {L:g}')
    ax[1].loglog(R[:,0],np.maximum(R[:,11],1e-7),mk,color=col,ms=2,label=f'corrected, {L:g}')
ax[0].set_xlabel('energy $H$'); ax[0].set_ylabel(r'$|\hat\omega/\varOmega(\rho)-1|$'); ax[0].set_ylim(1e-6,1)
ax[1].set_xlabel('energy $H$'); ax[1].set_ylabel('smooth-mode angle (deg)'); ax[1].set_ylim(1e-6,1); ax[1].legend(frameon=False,fontsize=6,loc='upper left')
ax[2].loglog(P[:,0],P[:,1],'D',color=c['plum'],ms=3,label='frozen SSM orbit')
x=np.geomspace(P[:,0].min(),P[:,0].max(),50); cf=np.polyfit(np.log(P[:,0]),np.log(P[:,1]),1)
ax[2].loglog(x,np.exp(np.polyval(cf,np.log(x))),'k-',lw=0.8,label=rf'${np.exp(cf[1]):.0f}^\circ(\beta/\rho)^{{{cf[0]:.2f}}}$')
ax[2].set_xlabel(r'$\beta/\rho$'); ax[2].set_ylabel(r'$\angle(\bm{\psi}_1^{\beta},\bm{\psi}_1^{0})$ (deg)'); ax[2].legend(frameon=False,fontsize=6.5,loc='upper left')
for k,l in enumerate('abc'): ax[k].text(0.88,0.06,f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_ssm.pdf'); fig.savefig('/tmp/claude-0/fig_ssm.png',dpi=130)
