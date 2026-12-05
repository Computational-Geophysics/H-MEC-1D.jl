
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, BLUE, letter, save
from band import load, widths
runs=[('RS_mesh_b100',r'$100~\upmu\mathrm{m}$',(0.65,0.65,0.65),'s'),
      ('RS_ref',r'$50~\upmu\mathrm{m}$',(0.35,0.35,0.35),'o'),
      ('RS_mesh_b25',r'$25~\upmu\mathrm{m}$',(0,0,0),'^')]
ctrl=[('RS_ref','Reference','black','-'),('RS_ctrl_nodarcyinertia','No Darcy inertia',(0.55,0.55,0.55),'--'),
      ('RS_ctrl_frozenpeff','No pressure feedback',BLUE,'-')]
vt=0.2   # matched slip rate across the band (m/s)
fig,ax=plt.subplots(1,3,figsize=(7.7,2.9)); fig.subplots_adjust(wspace=0.45,left=0.08,right=0.99,bottom=0.17,top=0.88)
for r,l,c,m in runs:
    t,y,g=load(RUNS+'/'+r); gm=g.max(axis=1); dy=np.gradient(y); Vb=(g*dy).sum(axis=1)
    k=np.where(Vb>=vt)[0][0]; ic=np.argmax(g[k]); sel=np.abs(y-y[ic])<1.0e-3
    ax[0].plot((y[sel]-y[ic])*1e3,g[k,sel]/g[k].max(),'-',marker=m,ms=3.2,mfc='white',mec=c,mew=0.8,color=c,lw=0.9,label=l)
    G=[];H=[];H9=[]
    for kk in range(len(t)):
        if gm[kk]<1e-3: continue
        w=widths(y,g[kk]); G.append(w[0]); H.append(w[4]); H9.append(w[3])
    ax[1].loglog(G,H,'-',color=c,lw=1.2); ax[1].loglog(G,H9,'--',color=c,lw=1.2)
ax[0].set_xlim(-1,1); ax[0].set_ylim(-0.03,1.08)
ax[0].set_xlabel(r'$y-y_c~[\mathrm{mm}]$'); ax[0].set_ylabel(r'$\dot\gamma/\dot\gamma_{\max}$')
ax[0].legend(title=r'$\Delta y_{\min}$',title_fontsize=8,loc='upper left',fontsize=8,handlelength=1.4,borderpad=0.3,labelspacing=0.2)
ax[0].text(0.97,0.62,r'$V=%.1f~\mathrm{m/s}$'%vt,transform=ax[0].transAxes,ha='right',va='top',fontsize=8.5)
ax[1].set_xlabel(r'$V~[\mathrm{m/s}]$'); ax[1].set_ylabel(r'$h,\ h_{90}~[\mathrm{m}]$')
ax[1].set_xlim(1e-6,1); ax[1].set_ylim(1e-4,1e1)
ax[1].plot([],[],'k-',lw=1.2,label=r'$h$'); ax[1].plot([],[],'k--',lw=1.2,label=r'$h_{90}$'); ax[1].legend(loc='upper right',fontsize=8.5)
for r,l,c,ls in ctrl:
    t,y,g=load(RUNS+'/'+r); dy=np.gradient(y); V=(g*dy).sum(axis=1)
    ax[2].semilogy(t/3.15576e7,V,ls,color=c,lw=1.3,label=l)
ax[2].set_xlim(0,1800); ax[2].set_ylim(1e-10,10); ax[2].axhline(2e-9,color='0.5',ls=':',lw=0.9)
ax[2].set_xlabel(r'$t~[\mathrm{yr}]$'); ax[2].set_ylabel(r'$V~[\mathrm{m/s}]$')
ax[2].legend(loc='center right',fontsize=7.5,handlelength=1.6,borderpad=0.3,labelspacing=0.25)
for i,a in enumerate(ax): letter(a,'abc'[i],dx=-0.26)
save(fig,FIGS+'/figure_mesh')
