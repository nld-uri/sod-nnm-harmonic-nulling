"""Fig. FEP (SOD-NNM): backbone extraction from one damped NNM1 decay (C = 0.01 K, from H = 71).
   (a) frequency-energy plot with closed, frozen, lagged SOD; (b) error against energy, noise-free;
   (c) error at noise 1e-3 of the record RMS. Medians in log-energy bins (5 realizations in (c)).
   Data: t28_baselines.py -> run28_baselines.pkl. Older version (windowed SOD only): git history / nl8.py."""
import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
BB1,BB2=pickle.load(open('bb.pkl','rb')); fb=lambda E: np.interp(np.log(E),np.log(BB1[:,0]),BB1[:,1])
S=pickle.load(open('run28_baselines.pkl','rb'))
meth=[('SODfl','SOD: closed, frozen, lag 3',c['blue'],'-','o'),('SODsc','SOD: symmetric correction',c['orange'],'--','s'),
      ('ZC','zero crossings',c['darkgreen'],'-','^'),('PK','peak timing',c['yellow'],':','v'),
      ('HT','Hilbert transform',c['plum'],'-.','D'),('SSMfit','SSM fit ($H\\leq 0.5$)',c['cyan'],'-','x')]
print("cvd:",pp.cvd_check([m[2] for m in meth]))
bins=np.geomspace(2e-4,80,16); bc=np.sqrt(bins[1:]*bins[:-1])
def curve(nz,k):
    reps=[r for (n,r,kk) in S if n==nz and kk==k]; out=[]
    for r in reps:
        E,w=S[(nz,r,k)]; e=abs(w/fb(E)-1); idx=np.digitize(E,bins)
        out.append([np.nanmedian(e[idx==j]) if np.sum(idx==j)>0 else np.nan for j in range(1,len(bins))])
    return np.nanmedian(np.array(out),0)
fig,ax=plt.subplots(1,3,figsize=(7.2,2.7))
a=ax[0]; a.semilogx(BB1[:,0],BB1[:,1],'k-',lw=1.1,label='NNM backbones'); a.semilogx(BB2[:,0],BB2[:,1],'k-',lw=1.1)
E,w=S[(0,0,'SODfl')]; a.semilogx(E[::2],w[::2],'o',ms=3,mfc='none',color=c['blue'])
a.set_xlabel('energy $H$'); a.set_ylabel(r'frequency $\omega$'); a.set_xlim(1e-4,1e2)
for A,nz in [(ax[1],0),(ax[2],1e-3)]:
    for k,lab,col,ls,mk in meth:
        y=curve(nz,k); A.loglog(bc,y,ls=ls,color=col,marker=mk,ms=3,lw=1.0,mfc='none',label=lab)
    A.set_xlabel('energy $H$'); A.set_xlim(1e-4,1e2); A.set_ylim(3e-6,1e-1)
ax[1].set_ylabel(r'$|\hat\omega/\omega_{\mathrm{NNM}}-1|$'); ax[2].set_yticklabels([])
for k,lab in enumerate('abc'): ax[k].text(0.04,0.9,f'({lab})',transform=ax[k].transAxes)
ax[1].text(0.96,0.9,'noise-free',transform=ax[1].transAxes,ha='right',fontsize=8)
ax[2].text(0.96,0.9,r'noise $10^{-3}$',transform=ax[2].transAxes,ha='right',fontsize=8)
h,l=ax[1].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=7.5,loc='lower center',ncol=3)
pp.latexify(fig); fig.tight_layout(rect=(0,0.17,1,1)); fig.savefig('../figures/fig_fep.pdf')
