"""Response figure R1: permeability scan of the reference setup (Reply 1.12)."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, letter, save
from band import load
import cmcrameri.cm as cmc

cases = [('RS_ref', 1.0), ('RS_k4', 4.0), ('SSE_k4.1e-18', 4.1), ('SSE_k4.2e-18', 4.2), ('SSE_k4.3e-18', 4.3), ('SSE_k4.4e-18', 4.4),
         ('SSE_k4.7e-18', 4.7), ('SSE_k5e-18', 5.0), ('SSE_k6e-18', 6.0), ('SSE_k7e-18', 7.0), ('SSE_k1e-17', 10.0)]
yr = 3.156e7
fig, ax = plt.subplots(1, 2, figsize=(7.7, 3.1))
fig.subplots_adjust(wspace=0.4, left=0.09, right=0.98, bottom=0.17, top=0.9)
rows = []
for i, (name, k) in enumerate(cases):
    t, y, g = load(RUNS + '/' + name)
    dy = np.gradient(y); V = (g * dy).sum(axis=1)
    c = cmc.lipari(0.1 + 0.75 * i / (len(cases) - 1))
    ax[0].semilogy(t / yr, V, '-', color=c, lw=1.2, label=r'$%.1f$' % k if k < 10 else r'$10$')
    kp = int(np.argmax(V)); rows.append((k, V[kp], t[kp] / yr))
    ax[1].loglog(k * 1e-18, V[kp], 'o', mfc='white', mec='black', mew=1.0, ms=6)
ax[0].axhline(2e-9, color='0.5', ls=':', lw=0.9)
ax[0].set_xlim(150, 320); ax[0].set_ylim(1e-11, 1)
ax[0].set_xlabel(r'$t~[\mathrm{yr}]$'); ax[0].set_ylabel(r'$V~[\mathrm{m/s}]$')
ax[0].legend(title=r'$k~[10^{-18}~\mathrm{m^2}]$', title_fontsize=8.5, fontsize=8, ncol=1, loc='upper left',
             bbox_to_anchor=(1.01, 1.0), borderaxespad=0, handlelength=1.2, borderpad=0.3, labelspacing=0.15)
ax[1].axhline(2e-9, color='0.5', ls=':', lw=0.9)
ax[1].set_xlabel(r'$k~[\mathrm{m^2}]$'); ax[1].set_ylabel(r'$V_{\max}~[\mathrm{m/s}]$')
ax[1].set_ylim(1e-11, 1)
fig.subplots_adjust(wspace=0.75)
letter(ax[0], 'a'); letter(ax[1], 'b')
save(fig, FIGS + '/figure_R1_kscan')
for r in rows: print('k=%.1fe-18  Vmax=%.3e m/s  at t=%.1f yr' % r)
