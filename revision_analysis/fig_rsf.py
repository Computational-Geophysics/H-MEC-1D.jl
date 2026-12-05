"""Fig. 4: rate-and-state friction in a uniformly resolved 5-cm layer. The band collapses onto one grid cell."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures

import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, BLUE, letter, save
from band import load, widths

R = RUNS+'/'
runs = [(R+'RSF_uni_ny401', 125), (R+'RSF_uni_ny801', 62.5), (R+'RSF_uni_ny1001', 50), (R+'RSF_uni_ny1601', 31.25)]
grey = {125: (0.78,0.78,0.78), 62.5: (0.55,0.55,0.55), 50: (0.30,0.30,0.30), 31.25: (0.0,0.0,0.0)}
mk = {125: 's', 62.5: 'D', 50: 'o', 31.25: '^'}

def pf_load(d):
    yp = np.loadtxt(d+'/fault.txt'); P = np.loadtxt(d+'/EVO_press_flu.txt')
    return yp, P[:, 2:2+len(yp)]

fig, ax = plt.subplots(1, 3, figsize=(7.7, 2.9))
fig.subplots_adjust(wspace=0.45, left=0.08, right=0.99, bottom=0.17, top=0.88)

# a: normalized strain-rate profiles through localization, 50-um grid
t, y, g = load(R+'RSF_uni_ny1001'); yc = 0.5*(y[0]+y[-1])
gm = g.max(axis=1); Vl = (g*np.gradient(y)).sum(axis=1); k0 = int(np.argmin(Vl))
levels = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
cols = plt.cm.Greys(np.linspace(0.35, 1.0, len(levels)))
for c, L in zip(cols, levels):
    k = k0 + int(np.argmin(np.abs(np.log(Vl[k0:]/L))))
    ax[0].plot((y-yc)*1e3, g[k]/gm[k], '-', color=c, lw=1.1, label=r'$%g$' % float('%.2g' % Vl[k]))
ax[0].set_xlim(-25, 25); ax[0].set_ylim(-0.03, 1.62); ax[0].set_yticks(np.arange(0, 1.01, 0.2))
ax[0].set_xlabel(r'$y-y_c~[\mathrm{mm}]$'); ax[0].set_ylabel(r'$\dot\gamma/\dot\gamma_{\max}$')
ax[0].legend(title=r'$V~[\mathrm{m/s}]$', title_fontsize=8.5, fontsize=8.5, loc='upper center', ncol=3,
             handlelength=1.2, borderpad=0.3, labelspacing=0.2, columnspacing=0.7)

# b: final profile for each grid, nodes marked
for d, dy in runs:
    t, y, g = load(d); yc = y[np.argmax(g[-1])]
    ax[1].plot((y-yc)*1e3, g[-1]/g[-1].max(), '-', marker=mk[dy], ms=3.5, mfc='white', mew=0.9,
               color=grey[dy], lw=1.0, label=r'$%g~\upmu\mathrm{m}$' % dy)
ax[1].set_xlim(-0.3, 0.3); ax[1].set_ylim(-0.03, 1.62); ax[1].set_yticks(np.arange(0, 1.01, 0.2))
ax[1].set_xlabel(r'$y-y_c~[\mathrm{mm}]$'); ax[1].set_ylabel(r'$\dot\gamma/\dot\gamma_{\max}$')
ax[1].legend(title=r'$\Delta y$', title_fontsize=8.5, fontsize=8.5, loc='upper center', ncol=2, handlelength=1.6,
             borderpad=0.3, labelspacing=0.2, columnspacing=0.7)

# c: half-slip width h50 against the slip rate across the layer (accelerating phase)
for d, dy in runs:
    t, y, g = load(d)
    W = np.array([widths(y, gk) for gk in g]); k0 = int(np.argmin(W[:, 0]))
    ax[2].loglog(W[k0:, 0], W[k0:, 2], '-', color=grey[dy], lw=1.3)
    ax[2].axhline(dy*1e-6, color=grey[dy], ls=':', lw=0.9)
ax[2].set_xlabel(r'$V~[\mathrm{m/s}]$'); ax[2].set_ylabel(r'$h_{50}~[\mathrm{m}]$')
ax[2].set_xlim(5e-3, 1); ax[2].set_ylim(1e-5, 0.1)

for i, a in enumerate(ax): letter(a, 'abc'[i])
save(fig, FIGS+'/figure_rsf')

# numbers quoted in the text
for d, dy in runs:
    t, y, g = load(d); W = widths(y, g[-1]); yp, P = pf_load(d)
    print(f'{d.split("/")[-1]}: dy={dy} um  V={W[0]:.3f}  gmax={W[1]:.0f}  h50={W[2]*1e6:.1f} um  h90={W[3]*1e6:.1f} um'
          f'  n_in={W[6]}  pf range={P[-1].min()/1e6:.3f}-{P[-1].max()/1e6:.3f} MPa  steps={len(t)}  t_end={t[-1]*1e3:.4f} ms')
