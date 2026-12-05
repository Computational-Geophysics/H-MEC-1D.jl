
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures
import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from band import load, widths
runs=sys.argv[1:]
targets=[1e-4,1e-2,1,10,100,300,500]
for r in runs:
    t,y,g=load(RUNS+'/'+r)
    gm=g.max(axis=1); print('==',r,'peak gdot %.1f'%gm.max(), 'Ny', len(y))
    for gt in targets:
        idx=np.where(gm>=gt)[0]
        if len(idx)==0: print('  %7.0e  not reached'%gt); continue
        k=idx[0]; tot,gmax,h50,h90,hin,dyin,nin=widths(y,g[k])
        print('  gdot>=%7.0e  Vband=%.3e  h50=%.3e  h90=%.3e  hinfl=%.3e  dy_in=%.2e  cells_in_h50=%d'%(gt,tot,h50,h90,hin,dyin,nin))
