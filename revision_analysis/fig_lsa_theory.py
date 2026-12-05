"""Fig. 9: linear stability analysis (Eqs. 25-27). Same parameters as the submitted figure (analysis/LSA_dispersion_analysis.jl)."""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hstyle import plt, letter, save

phi, C, mu, m, k, etaf, G, bS, bF = 0.01, 5e6, 0.3, 0.03, 1e-18, 1e-3, 30e9, 2.5e-11, 4e-10
def storage():
    GB = G/phi; bdr = (1/GB + bS)/(1 - phi); KBW = 1 - bS/bdr
    KSK = (bdr - bS)/(bdr - bS + phi*(bF - bS)); return bdr*KBW/KSK
Lw = lambda pe: mu*pe/(m*(C + mu*pe)) - 1
S0, etaphi0, pe0 = storage(), 1e17, 1.5e7
D0 = k/(etaf*S0); W0 = Lw(pe0)/(S0*etaphi0*(1 - phi)); qc0 = np.sqrt(W0/D0); lc0 = 1/qc0
pe_crit = m*C/(mu*(1 - m))
BLUE, RED, GREY = (0.16, 0.30, 0.66), (0.80, 0.10, 0.15), (0.5, 0.5, 0.5)

fig, ax = plt.subplots(2, 2, figsize=(7.7, 5.6))
fig.subplots_adjust(wspace=0.32, hspace=0.42, left=0.09, right=0.98, bottom=0.09, top=0.95)
a, b, c, d = ax.flat

q = 10**np.linspace(np.log10(qc0/30), np.log10(qc0*30), 400)
a.semilogx(q, -D0*q**2 + W0, color=BLUE, lw=1.8)
a.axhline(0, color=GREY, ls='--', lw=1); a.axvline(qc0, color=RED, ls='--', lw=1)
a.text(qc0*1.15, -0.004, r'$q_c$', color=RED, fontsize=11, va='top')
a.set_xlabel(r'$q~[1/\mathrm{m}]$'); a.set_ylabel(r'$\Gamma(q)~[1/\mathrm{s}]$')

S = 10**np.linspace(np.log10(S0/30), np.log10(S0*30), 60)
lc = 1/np.sqrt((Lw(pe0)/(S*etaphi0*(1 - phi)))/(k/(etaf*S)))
b.semilogx(S, lc/lc0, color=BLUE, lw=1.8, label=r'$\ell_c/\ell_c^0$')
b.semilogx(S, (Lw(pe0)/(S*etaphi0*(1 - phi)))/W0, color=RED, ls='--', lw=1.5, label=r'$W/W^0\ (\propto 1/S)$')
b.axhline(1, color=GREY, ls='--', lw=1); b.set_ylim(0, 2)
b.set_xlabel(r'$S~[1/\mathrm{Pa}]$'); b.set_ylabel('normalized')
b.legend(loc='upper right', fontsize=8.5, handlelength=1.8, borderpad=0.35)

eta = 10**np.linspace(13, 21, 200)
c.semilogx(eta, 1/np.sqrt((Lw(pe0)/(S0*eta*(1 - phi)))/(k/(etaf*S0))), color=BLUE, lw=1.8)
c.set_xticks([1e14, 1e16, 1e18, 1e20])
c.text(0.05, 0.92, r'$\ell_c\propto\sqrt{\eta_\phi}$', transform=c.transAxes, fontsize=10, va='top')
c.set_xlabel(r'$\eta_\phi~[\mathrm{Pa\,s}]$'); c.set_ylabel(r'$\ell_c~[\mathrm{m}]$')

pe = 10**np.linspace(5, 8, 200)
d.semilogx(pe, Lw(pe), color=BLUE, lw=1.8)
d.axhline(0, color=RED, ls='--', lw=1); d.axvline(pe_crit, color=GREY, ls='--', lw=1)
d.text(pe_crit*1.3, 0.92, r'instability: $\Lambda_w>0$', transform=d.get_xaxis_transform(), fontsize=9.5, va='top')
d.set_xticks([1e5, 1e6, 1e7, 1e8])
d.set_xlabel(r'$p_{\mathrm{eff}}~[\mathrm{Pa}]$'); d.set_ylabel(r'$\Lambda_w$')

for x, l in zip(ax.flat, 'abcd'): letter(x, l)
save(fig, FIGS + '/figure_lsa_theory')
print('S0=%.3e  qc0=%.3e 1/m  lc0=%.3e m  pe_crit=%.3e Pa' % (S0, qc0, lc0, pe_crit))
