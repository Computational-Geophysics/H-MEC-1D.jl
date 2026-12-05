"""Fig. 11: predicted band thickness vs slip rate (Eq. 32 solved self-consistently) and sensitivity."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures

import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, BLUE, letter, save
import cmcrameri.cm as cmc
from scipy.optimize import brentq
kappa=1.32; phi=0.01; C=5e6; mu=0.3; ef=1e-3
def h_pred(V,k,pe,a=0.03,eps0=5e-13):
    g0=2*eps0; Lw=mu*pe/(a*(C+mu*pe))-1
    if Lw<=0: return np.nan
    def f(lh):
        h=np.exp(lh); g=V/h; tau=(C+mu*pe)*(g/g0)**a; etaphi=tau/(phi*g)
        return lh-np.log(2*np.pi*kappa*np.sqrt((1-phi)*etaphi*k/(Lw*ef)))
    return np.exp(brentq(f,np.log(1e-12),np.log(1e12)))
if __name__=='__main__':
    V=np.logspace(-10,1,220)
    fig,ax=plt.subplots(1,2,figsize=(7.7,3.9),gridspec_kw={'width_ratios':[1.25,1]}); fig.subplots_adjust(wspace=0.55,left=0.09,right=0.98,bottom=0.27,top=0.92)
    ks=[1e-20,1e-18,1e-16,1e-14]
    for i,k in enumerate(ks):
        c=cmc.lipari(0.1+0.75*i/3)
        ax[0].loglog(V,[h_pred(v,k,2e6) for v in V],'-',color=c,lw=1.3,label=r'$10^{%d}$'%int(np.log10(k)))
        ax[0].loglog(V,[h_pred(v,k,20e6) for v in V],'--',color=c,lw=1.3)
    ax[0].fill_between([0.1,10],1e-3,1e-2,facecolor=(0.5,0.5,0.5,0.25),edgecolor='black',lw=0.7,zorder=5); ax[0].text(1.0,3.16e-3,'PSZ',ha='center',va='center',fontsize=8.5,zorder=6,bbox=dict(boxstyle='square,pad=0.15',fc=(0.875,0.875,0.875),ec='none'))
    ax[0].fill_between([1e-9,1e-7],10,100,facecolor=(0.5,0.5,0.5,0.25),edgecolor='black',lw=0.7,zorder=5); ax[0].text(1e-8,31.6,'CN',ha='center',va='center',fontsize=8.5,zorder=6,bbox=dict(boxstyle='square,pad=0.15',fc=(0.875,0.875,0.875),ec='none'))
    for gd,lab,x in ((1e-5,r'$V/h=10^{-5}~1/\mathrm{s}$',2e-9),(1e-3,r'$10^{-3}~1/\mathrm{s}$',3e-7)):
        ax[0].loglog(V,V/gd,':',color='black',lw=0.9)
    ax[0].set_xlim(1e-10,10); ax[0].set_ylim(1e-5,1e5)
    ax[0].set_xticks(10.0**np.arange(-10,1.1,2)); ax[0].set_yticks(10.0**np.arange(-5,5.1,2))
    ax[0].set_xlabel(r'$V~[\mathrm{m/s}]$'); ax[0].set_ylabel(r'$h~[\mathrm{m}]$')
    from matplotlib.lines import Line2D
    H=[Line2D([],[],color=cmc.lipari(0.1+0.75*i/3),lw=1.3) for i in range(4)]
    L=[r'$k=10^{%d}~\mathrm{m^2}$'%int(np.log10(k)) for k in ks]
    H+=[Line2D([],[],color='k',ls='-',lw=1.3),Line2D([],[],color='k',ls='--',lw=1.3),Line2D([],[],color='k',ls=':',lw=0.9),Line2D([],[],alpha=0)]
    L+=[r'$p_{\mathrm{eff}}=2$ MPa',r'$p_{\mathrm{eff}}=20$ MPa',r'$V/h=10^{-5},\,10^{-3}~1/\mathrm{s}$','']
    fig.legend(H,L,loc='lower center',bbox_to_anchor=(0.5,0.0),ncol=4,fontsize=8.5,handlelength=1.8,borderpad=0.4,labelspacing=0.3,columnspacing=1.6)
    base=h_pred(1.0,1e-18,2e6); labs=[];vals=[]
    cases=[(r'$m=0.01$',dict(a=0.01)),(r'$m=0.05$',dict(a=0.05)),(r'$\dot\varepsilon_0\times10^{-3}$',dict(eps0=5e-16)),(r'$\dot\varepsilon_0\times10^{3}$',dict(eps0=5e-10))]
    for n_,kw in cases: labs.append(n_); vals.append(h_pred(1.0,1e-18,2e6,**kw)/base)
    for n_,pe in [(r'$p_{\mathrm{eff}}=1$ MPa',1e6),(r'$p_{\mathrm{eff}}=10$ MPa',10e6),(r'$p_{\mathrm{eff}}=50$ MPa',50e6)]: labs.append(n_); vals.append(h_pred(1.0,1e-18,pe)/base)
    for n_,k in [(r'$k\times10$',1e-17),(r'$k/10$',1e-19)]: labs.append(n_); vals.append(h_pred(1.0,k,2e6)/base)
    yy=np.arange(len(vals))[::-1]
    ax[1].barh(yy,np.log10(vals),height=0.6,color='0.6',edgecolor='black',lw=0.6)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(labs); ax[1].tick_params(axis='y',right=False,length=0)
    ax[1].axvline(0,color='black',lw=0.8); ax[1].set_xlim(-1.2,1.2)
    ax[1].set_xlabel(r'$\log_{10}(h/h_{\mathrm{ref}})$')
    print('h_ref_mm', base*1e3)
    letter(ax[0],'a',dx=-0.17); letter(ax[1],'b',dx=-0.5)
    save(fig,FIGS+'/figure_parametric')
    for i,v in enumerate(vals): print(labs[i], round(v,3))
