"""Table 2: band metrics of the mesh series at matched slip rate across the band (accelerating phase)."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures

import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from band import load, widths
runs=['RS_mesh_b100','RS_ref','RS_mesh_b25']; targets=[1e-4,1e-2,0.05,0.1,0.2,0.24]
data={}
for r in runs:
    t,y,g=load(RUNS+'/'+r); W=np.array([widths(y,gk) for gk in g],dtype=object); V=np.array([w[0] for w in W]); kp=int(np.argmax(V)); data[r]={}
    for vt in targets:
        idx=np.where(V[:kp+1]>=vt)[0]
        if len(idx): data[r][vt]=W[idx[0]]
    data[r]['peak']=W[kp]
rows=[]
for vt in targets+['peak']:
    cells=['%g'%vt if vt!='peak' else 'peak']
    for r in runs:
        d=data[r].get(vt)
        cells += (['%.3g'%(d[4]*1e3),'%.3g'%(d[3]*1e3),'%d'%d[6]] if d is not None else ['--','--','--'])
    rows.append(' & '.join(cells)+r' \\')
open(os.path.dirname(os.path.abspath(__file__))+'/mesh_rows.tex','w').write('\n'.join(rows)+'\n')
print('\n'.join(rows))
for vt in targets:
    a,b=data['RS_ref'][vt],data['RS_mesh_b25'][vt]
    print('V=%g  h90 50/25 diff %.1f%%  h diff %.1f%%  gmax %.3g %.3g'%(vt,100*abs(a[3]/b[3]-1),100*abs(a[4]/b[4]-1),a[1],b[1]))
for r in runs: d=data[r]['peak']; print(r,'peak V %.3f gmax %.0f h90 %.3f mm h %.3f'%(d[0],d[1],d[3]*1e3,d[4]*1e3))
