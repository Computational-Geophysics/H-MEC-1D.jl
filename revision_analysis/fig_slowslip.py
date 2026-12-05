"""Fig. 11: permeability and dilatancy scans of the reference setup. Fast events, steady creep and slow slip,
band thickness against slip rate (e) and band profiles at peak slip rate (f)."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, letter, save
from band import load, widths
import fig_h_vs_V_dil as hv
import cmcrameri.cm as cmc

yr = 3.156e7; VL = 2e-9

def psi_deg(d, peff=60.0):
    aa = 20.93 + 35.28*np.exp(-peff/2.34); bb = 0.99 + 44.39*np.exp(-peff/0.73); cc = 0.37 + 3.54*0.01*peff**0.47
    return aa*bb*(np.exp(-bb*d) - np.exp(-cc*d))/(cc - bb)

kscan = [('RS_ref', 1.0), ('RS_k4', 4.0), ('SSE_k4.1e-18', 4.1), ('SSE_k4.2e-18', 4.2), ('SSE_k4.3e-18', 4.3),
         ('SSE_k4.4e-18', 4.4), ('SSE_k4.7e-18', 4.7), ('SSE_k5e-18', 5.0), ('SSE_k6e-18', 6.0), ('SSE_k7e-18', 7.0),
         ('SSE_k1e-17', 10.0)]
dscan = [('RS_ref', 1.5e-4), ('DIL_1e-2', 1e-2), ('DIL_0.02', 0.02), ('DIL_0.025', 0.025), ('DIL_0.028', 0.028), ('DIL_0.0285', 0.0285), ('DIL_0.0288_full', 0.0288), ('DIL_0.029', 0.029),
         ('DIL_0.03', 0.03), ('DIL_0.1', 0.1), ('DIL_0.3', 0.3)]
dscan = [c for c in dscan if os.path.exists(RUNS + '/' + c[0] + '/EVO_EIIp.txt')]

def series(name):
    t, y, g = load(RUNS + '/' + name)
    V = (g*np.gradient(y)).sum(axis=1)
    kp = int(np.argmax(V)); w = widths(y, g[kp])
    meta = open(RUNS + '/' + name + '/meta.txt').read()
    done = not any(w in meta for w in ('lower bound', 'and rising', 'still rising'))   # False: stopped while accelerating
    return t, V, V[kp], t[kp], w[3], done

fig = plt.figure(figsize=(7.7, 8.2)); gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1], height_ratios=[1, 1, 1.1])
ax = np.array([[fig.add_subplot(gs[r, c]) for c in (0, 1)] for r in (0, 1)]); axe = fig.add_subplot(gs[2, 0]); axf = fig.add_subplot(gs[2, 1])
fig.subplots_adjust(wspace=0.32, hspace=0.42, left=0.09, right=0.97, bottom=0.06, top=0.96)
rows = []
for r, (scan, key) in enumerate(((kscan, 'k'), (dscan, 'psi'))):
    n = len(scan)
    for i, (name, p) in enumerate(scan):
        t, V, Vm, tp, h90, done = series(name)
        c = cmc.lipari(0.08 + 0.8*i/max(n - 1, 1))
        lab = r'$%.1f$' % p if key == 'k' else r'$%.3f^\circ$' % psi_deg(p) if psi_deg(p) < 1 else r'$%.2f^\circ$' % psi_deg(p)
        ax[r, 0].semilogy(t/yr, np.minimum(V, 10), '-', color=c, lw=1.2, label=lab)
        x = p*1e-18 if key == 'k' else psi_deg(p)
        ax[r, 1].plot(x, min(Vm, 10), 'o' if done else '^', mfc='white' if done else c, mec=c, mew=1.1, ms=6)
        rows.append((key, name, x, Vm, tp/yr, h90))
    ax[r, 0].axhline(VL, color='0.5', ls=':', lw=0.9); ax[r, 1].axhline(VL, color='0.5', ls=':', lw=0.9)
    ax[r, 0].set_xlim(150, 330); ax[r, 0].set_ylim(1e-11, 10)
    ax[r, 0].set_xlabel(r'$t~[\mathrm{yr}]$'); ax[r, 0].set_ylabel(r'$V~[\mathrm{m/s}]$')
    ax[r, 1].set_yscale('log'); ax[r, 1].set_ylim(1e-11, 10); ax[r, 1].set_ylabel(r'$V_{\max}~[\mathrm{m/s}]$')
    ax[r, 0].legend(title=r'$k~[10^{-18}~\mathrm{m^2}]$' if key == 'k' else r'dilation angle $\psi$', title_fontsize=8, fontsize=7.5,
                    ncol=2, loc='upper right', bbox_to_anchor=(0.995, 0.99), handlelength=1.0,
                    borderpad=0.3, labelspacing=0.12, columnspacing=0.6)
ax[0, 1].set_xscale('log'); ax[0, 1].set_xlabel(r'$k~[\mathrm{m^2}]$')
ax[1, 1].set_xlim(-0.02, 0.66); ax[1, 1].set_xlabel(r'dilation angle $\psi$')
ax[1, 1].text(0.64, 1e-10*3, r'decay toward creep', ha='right', va='center', fontsize=8, color='0.3')
for a in ax[:, 1]:
    a.axhspan(1e-8, 1e-4, color='0.88', zorder=0, lw=0)
    a.text(0.03, 10**-6, 'slow slip', transform=a.get_yaxis_transform(), ha='left', va='center', fontsize=8, color='0.3')
    a.text(0.03, 2.6e-9, 'loading', transform=a.get_yaxis_transform(), ha='left', va='bottom', fontsize=8, color='0.3')
ax[1, 1].set_xticks([0, 0.2, 0.4, 0.6]); ax[1, 1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: r'$%g^\circ$' % v))
hv.curves(axe, col=4)
hv.profiles(axf)
for a, l in zip(list(ax.flat) + [axe, axf], 'abcdef'): letter(a, l)
save(fig, FIGS + '/figure_slowslip')
for r in rows: print('%-4s %-14s x=%.3g  Vmax=%.3e m/s  t=%.1f yr  h90(peak)=%.3g m' % r)
