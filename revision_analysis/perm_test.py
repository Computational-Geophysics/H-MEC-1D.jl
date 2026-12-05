"""Blind test: kappa fitted on RS_ref, applied unchanged to runs with other permeability."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures

import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from band import load, widths
phi=0.01;C=5e6;mu=0.3;a=0.03;ef=1e-3
def slices(run,k):
    d=RUNS+'/'+run; t,y,g=load(d)
    E=np.loadtxt(d+'/EVO_viscosity.txt')[:,2:]; P=np.loadtxt(d+'/EVO_press_eff.txt')[:,2:]
    gm=g.max(axis=1); out=[]
    for th in 10.0**np.arange(-4,3.01,0.5):
        idx=np.where(gm>=th)[0]
        if not len(idx): continue
        i=idx[0]; ic=np.argmax(g[i]); w=widths(y,g[i])
        es=E[i,min(ic,E.shape[1]-1)]; pe=P[i,min(ic+1,P.shape[1]-1)]
        Lw=mu*pe/(a*(C+mu*pe))-1
        if Lw<=0: continue
        lam=2*np.pi*np.sqrt((1-phi)*(es/phi)*k/(Lw*ef))
        out.append((gm[i],w[0],w[4],w[3],lam,pe,w[6]))
    return np.array(out)
ref=slices('RS_ref',1e-18)
m=(ref[:,0]>=1e-2)&(ref[:,6]>=10)       # localized, resolved slices
kappa=np.exp(np.mean(np.log(ref[m,2]/ref[m,4]))); print('kappa (RS_ref, resolved localized slices) = %.3f'%kappa)
for run,k in [('RS_ref',1e-18)]+[(r,float(kk)) for r,kk in zip(sys.argv[1::2],sys.argv[2::2])]:
    s=slices(run,k); print('==',run,'k=%g'%k)
    for r in s: print('  gmax=%9.3e V=%9.3e h=%9.3e h90=%9.3e  pred=%9.3e  pred/h=%.2f  peff=%.1f MPa cells=%d'%(r[0],r[1],r[2],r[3],kappa*r[4],kappa*r[4]/r[2],r[5]/1e6,r[6]))
