"""Candidate panel: band thickness against slip rate for fast and slow (dilatant) events."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs'); FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, letter, save
from band import load, widths
import cmcrameri.cm as cmc

# labels and colours as in Fig. 11c (index i of the 11-run dilatancy scan)
# last entry: label offset from the peak marker in points
runs = [('RS_ref', r'$0.003^\circ$', 0, (-8, -1, 'right')), ('DIL_1e-2', r'$0.206^\circ$', 1, (6, 0, 'left')),
        ('DIL_0.02', r'$0.408^\circ$', 2, (6, 0, 'left')), ('DIL_0.025', r'$0.508^\circ$', 3, (6, 2, 'left')),
        ('DIL_0.028', r'$0.567^\circ$', 4, (-4, -13, 'right')), ('DIL_0.0288_full', r'$0.583^\circ$', 6, (-5, -8, 'right'))]

def curves(ax, col=3, **legkw):
    OFF4 = {'DIL_0.028': (2, 9, 'left'), 'DIL_0.0288_full': (-3, 9, 'right')}
    for r, lab, i, (dx, dy, ha) in runs:
        if col == 4 and r in OFF4: dx, dy, ha = OFF4[r]
        t, y, g = load(RUNS + '/' + r)
        W = np.array([widths(y, gk)[:5] for gk in g]); kp = int(np.argmax(W[:, 0]))
        V, h90 = W[:kp+1, 0], W[:kp+1, col]; m = (V > 5e-9) & (h90 < 2e3)
        c = cmc.lipari(0.08 + 0.8*i/10)
        ax.loglog(V[m], h90[m], '-', color=c, lw=1.4)
        ax.plot(V[kp], h90[kp], 'o', mfc='white', mec=c, mew=1.1, ms=5, zorder=4)
        ax.annotate(lab, (V[kp], h90[kp]), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=7.5, color=c)
    if col == 4:
        # first crossing of V = 1e-7 m/s in the 0.583 deg run (Reviewer 1, broad band near 1e-7 m/s)
        t, y, g = load(RUNS + '/DIL_0.0288_full')
        W = np.array([widths(y, gk)[:5] for gk in g]); i7 = int(np.argmax(W[:, 0] >= 1e-7))
        ax.axvline(1e-7, ymin=0.3, color='0.45', lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.plot(W[i7, 0], W[i7, 4], 'D', color='black', ms=4.5, zorder=6)
        ax.annotate(r'$%.0f$ m at' % W[i7, 4] + '\n' + r'$10^{-7}$ m/s', (W[i7, 0], W[i7, 4]), xytext=(1.3e-7, 1.6),
                    textcoords='data', fontsize=7.5, ha='left', va='top', color='black', linespacing=1.1)
    Vr = np.array([4e-6, 3e-2])
    ax.loglog(Vr, 1.7e-4*0.25/Vr, ':', color='0.4', lw=1.0, label=(r'$h_{90}$' if col == 3 else r'$h$') + r'$\propto V^{-1}$')
    ax.set_xlim(1e-8, 1); ax.set_ylim(1e-4, 1e3 if col == 4 else 1e4)
    ax.set_xlabel(r'$V~[\mathrm{m/s}]$'); ax.set_ylabel(r'$h_{90}~[\mathrm{m}]$' if col == 3 else r'$h~[\mathrm{m}]$')
    ax.plot([], [], 'o', mfc='white', mec='0.3', mew=1.1, ms=5, label=r'largest $V$, labeled by $\psi$')
    kw = dict(fontsize=7.5, loc='lower left', handlelength=1.6, borderpad=0.3); kw.update(legkw)
    ax.legend(**kw)

if __name__ == '__main__':
    fig, ax = plt.subplots(figsize=(3.6, 3.1)); fig.subplots_adjust(left=0.2, right=0.96, bottom=0.16, top=0.9)
    curves(ax); letter(ax, 'e'); save(fig, FIGS + '/candidate_h_vs_V_dilatancy')


LS = {2: '-', 3: (0, (5, 2)), 4: (0, (5, 1.5, 1, 1.5)), 6: (0, (1.2, 1.2))}

def profiles(ax, half=40.0):
    """Normalised strain-rate profiles at each event's peak slip rate, for the slower events."""
    for r, lab, i, _ in runs[2:]:
        t, y, g = load(RUNS + '/' + r); dy = np.gradient(y); Vb = (g*dy).sum(axis=1)
        k = int(np.argmax(Vb)); ic = np.argmax(g[k]); sel = np.abs(y - y[ic]) < half
        e = int(np.floor(np.log10(Vb[k]))); m = Vb[k]/10**e
        ax.plot(y[sel] - y[ic], g[k, sel]/g[k].max(), ls=LS[i], color=cmc.lipari(0.08 + 0.8*i/10), lw=1.5,
                label=lab + r', $%.1f\times10^{%d}$' % (m, e))
    ax.set_xlim(-half, half); ax.set_ylim(-0.03, 1.48); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(r'$y-y_c~[\mathrm{m}]$'); ax.set_ylabel(r'$\dot\gamma/\dot\gamma_{\max}$')
    ax.legend(title=r'$\psi$, largest $V$ [m/s]', title_fontsize=8, fontsize=7.5, loc='upper center', ncol=2, handlelength=1.6,
              borderpad=0.3, labelspacing=0.15, columnspacing=0.8)
