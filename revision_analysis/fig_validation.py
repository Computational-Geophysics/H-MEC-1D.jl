"""Fig. 10: band thickness vs linear stability prediction for k = 1e-18 (reference) and 4e-18 m^2."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures

import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, BLUE, letter, save
from perm_test import slices
ref=slices('RS_ref',1e-18); k4=slices('RS_k4',4e-18)
m=(ref[:,0]>=1e-2)&(ref[:,6]>=10)
kappa=np.exp(np.mean(np.log(ref[m,2]/ref[m,4])))
phi=0.01
fig,ax=plt.subplots(1,2,figsize=(7.7,3.0)); fig.subplots_adjust(wspace=0.4,left=0.09,right=0.98,bottom=0.17,top=0.88)
for d,lab,c,mk in ((ref,r'$k=10^{-18}~\mathrm{m^2}$',BLUE,'o'),(k4,r'$k=4\times10^{-18}~\mathrm{m^2}$',(0.80,0.33,0.25),'s')):
    o=np.argsort(d[:,1])
    ax[0].loglog(d[o,1],kappa*d[o,4],'-',color=c,lw=1.3)
    ax[0].plot(d[:,1],d[:,2],mk,mfc='white',mec=c,mew=1.0,ms=5,zorder=3,label=lab)
    ax[1].loglog(kappa*d[:,4],d[:,2],mk,mfc='white',mec=c,mew=1.0,ms=5,label=lab)
lim=[1e-4,1]
ax[1].loglog(lim,lim,'k-',lw=0.8)
ax[0].set_xlabel(r'$V~[\mathrm{m/s}]$'); ax[0].set_ylabel(r'$h~[\mathrm{m}]$')
ax[0].plot([],[],'-',color='0.3',lw=1.3,label=r'prediction $\kappa\lambda_c$'); ax[0].legend(loc='lower left',fontsize=8,handletextpad=0.4,borderpad=0.3,labelspacing=0.2)
ax[1].set_xlabel(r'predicted thickness $\kappa\lambda_c~[\mathrm{m}]$'); ax[1].set_ylabel(r'$h~[\mathrm{m}]$'); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].text(0.05,0.92,r'$\kappa=%.2f$'%kappa,transform=ax[1].transAxes,fontsize=9,va='top')
for i,a in enumerate(ax): letter(a,'ab'[i])
save(fig,FIGS+'/figure_validation')
r=k4[:,2]/(kappa*k4[:,4]); print('kappa',kappa,'k4 pred/h',np.round(1/r,2),'mean',np.mean(1/r))
