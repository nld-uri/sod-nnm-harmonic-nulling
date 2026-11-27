"""Fig. (SOD-NNM): harmonic nulling under measurement noise, 2-DOF NNM1 at H=71, ten periods, 20 noise
   realizations per point. Closed ten-period windows, periodic central differences (review M2).
   (a) third-harmonic leakage; (b) frequency error after inverting the central-difference bias.
   Data: figdata_nullnoise_closed.npz['B'] from t23_closed_nulling.py."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
Z=np.load('figdata_nullnoise_closed.npz'); B=Z['B']; raw=float(Z['X3raw'])
fig,ax=plt.subplots(1,2,figsize=(7.0,3.1))
cols={60:c['blue'],120:c['orange'],240:c['darkgreen']}
for spp,col in cols.items():
    m=B[:,0]==spp; nl=np.where(B[m,1]==0,2.5e-5,B[m,1])
    ax[0].loglog(nl,B[m,3],'-o',color=col,ms=3,lw=1.1,label=f'SOD, {spp} spp')
    ax[0].loglog(nl,B[m,6],'--s',color=col,ms=3,lw=1.1,mfc='none',label=f'lagged SOD, {spp} spp')
    ax[1].loglog(nl,B[m,4],'-o',color=col,ms=3,lw=1.1); ax[1].loglog(nl,B[m,7],'--s',color=col,ms=3,lw=1.1,mfc='none')
ax[0].axhline(raw,color='k',lw=0.8); ax[0].text(1.2e-4,raw*1.3,r'raw $|\bm{X}_3|/|\bm{X}_1|$',fontsize=7)
ax[0].axhline(3.7e-5,color='k',lw=0.6,ls=':'); ax[0].text(1.2e-2,1.7e-5,'exact covariances',fontsize=7,ha='center')
for A in ax: A.axvline(5e-5,color='k',lw=0.4); A.set_xlabel('noise / channel RMS')
ax[0].set_ylabel(r'$|\bm{\psi}_1^{\mathsf T}\bm{X}_3|/|\bm{\psi}_1^{\mathsf T}\bm{X}_1|$'); ax[1].set_ylabel(r'$|\hat\omega/\omega_{\mathrm{NNM}}-1|$')
ax[0].set_ylim(3e-7,0.3)
for A in ax: A.set_xticks([2.5e-5,1e-4,1e-3,1e-2,1e-1]); A.set_xticklabels(['0',r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$',r'$10^{-1}$']); A.minorticks_off()
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=7,loc='lower center',ncol=3)
for k,lab in enumerate('ab'): ax[k].text(0.9,0.06,f'({lab})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(rect=(0,0.13,1,1)); fig.savefig('../figures/fig_nullnoise.pdf')
