
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures
import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, BLUE, letter, save
import cmcrameri.cm as cmc
exec(open(os.path.dirname(os.path.abspath(__file__))+'/lsa_measure.py').read().split('rows=[]')[0])
r=np.loadtxt(os.path.dirname(os.path.abspath(__file__))+'/lsa_growth.txt')
modes=[4,8,12,16,17,20,24,32]
fig,ax=plt.subplots(1,2,figsize=(7.7,3.2),gridspec_kw={'width_ratios':[1,1]}); fig.subplots_adjust(wspace=0.62,left=0.09,right=0.98,bottom=0.16,top=0.9)
cmap=cmc.lipari
for i,m in enumerate(modes):
    t,pf,pe,eta,_=load(m); q=m*np.pi/L; mode=np.sin(q*y); A=[]
    for k_,tt in enumerate(t):
        base=np.array([np.interp(tt,t0,pf0[:,j]) for j in range(n)])
        A.append(np.sum((pf[k_]-base)[inner]*mode[inner])/np.sum(mode[inner]**2))
    A=np.abs(np.array(A)); keep=t<=t0.max(); t=t[keep]; A=A[keep]
    ax[0].semilogy(t*1e3,A/A[0],color=cmap(0.08+0.84*i/(len(modes)-1)),lw=1.3,label=r'$%d$'%round(q))
ax[0].axvspan(1,4,color='0.9',lw=0,zorder=0)
ax[0].set_xlim(0,11.5); ax[0].set_ylim(1e-2,3e2)
ax[0].set_xlabel(r'$t~[\mathrm{ms}]$'); ax[0].set_ylabel(r'$|\hat p_f|/|\hat p_{f,0}|$')
ax[0].legend(title=r'$q~[\mathrm{m^{-1}}]$',title_fontsize=8.5,fontsize=8.5,ncol=1,loc='upper left',bbox_to_anchor=(1.02,1.0),borderaxespad=0,handlelength=1.3,borderpad=0.35,labelspacing=0.25)
jc=n//2; tm=2.5e-3; pb=np.interp(tm,t0,pe0[:,jc]); es=np.interp(tm,t0,eta0[:,jc])
Lw=mu*pb/(a*(C+mu*pb))-1; Sp=al*bd/B; qc=r[0,5]
qq=np.linspace(0,2200,400); sth=(-k*qq**2/ef+Lw/((es/phi)*(1-phi)))/Sp
ax[1].axhline(0,color='0.35',lw=0.9,zorder=0)
qc0=np.sqrt(Lw*ef/((es/phi)*k*(1-phi)))            # Eq. (26), fixed total pressure
ax[1].plot(qq,sth,color=BLUE,lw=1.3,label=r'fixed $p^{\,t}$ (dispersion relation)')
ax[1].plot(r[:,1],r[:,2],'o',mfc='white',mec='black',mew=1.0,ms=6,label='Numerical',zorder=5)
ax[1].plot(r[:,1],r[:,3],'x',color='0.2',ms=7.5,mew=1.8,label='with vertical momentum',zorder=6)
# inset: the sign change, with the two predicted cutoffs and the measured one
qm=1067.0
ins=ax[1].inset_axes([0.64,0.67,0.33,0.30])
ins.axhline(0,color='0.35',lw=0.9,zorder=0)
ins.plot(qq,sth,color=BLUE,lw=1.3)
ins.plot(r[:,1],r[:,2],'o',mfc='white',mec='black',mew=1.0,ms=6,zorder=5)
ins.plot(r[:,1],r[:,3],'x',color='0.2',ms=7.5,mew=1.8,zorder=6)
for qv,c,ls in [(qc0,BLUE,'-'),(qc,'0.2',(0,(3,1.5))),(qm,'black',(0,(1,1.2)))]:
    ins.axvline(qv,color=c,lw=1.1,ls=ls,zorder=1)
ins.set_xlim(995,1080); ins.set_ylim(-40,45); ins.set_xticks([1000,1050]); ins.set_yticks([-30,0,30])
ins.tick_params(labelsize=7.5)
ax[1].set_xlim(0,2200); ax[1].set_ylim(-900,320)
ax[1].set_xlabel(r'$q~[\mathrm{m^{-1}}]$'); ax[1].set_ylabel(r'$\Gamma~[1/\mathrm{s}]$')
ax[1].legend(loc='lower left',fontsize=8.5)
print('qc fixed-pt %.1f  qc vertical %.1f'%(qc0,qc))
letter(ax[0],'a'); letter(ax[1],'b')
save(fig,FIGS+'/figure_lsa_numerical')
