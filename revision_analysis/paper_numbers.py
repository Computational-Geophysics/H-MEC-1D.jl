"""Numbers quoted in the text of the paper that are not printed by a figure or table script.

Usage, from the repository root:  HMEC_RUNS=runs python3 revision_analysis/paper_numbers.py
Each block prints the quantity, the value and the section of the paper where it is quoted."""
import os, sys
import numpy as np
RUNS = os.environ.get('HMEC_RUNS', 'runs')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band import load, widths

YR = 3.15576e7
phi, mu0, C, m = 0.01, 0.3, 5e6, 0.03          # Table 1
k_ref, etaf = 1e-18, 1e-3
kappa = 1.32


def evo(run, name):
    a = np.loadtxt(f'{RUNS}/{run}/{name}')
    return a[:, 0], a[:, 1], a[:, 2:]


def band(run):
    t, y, g = load(f'{RUNS}/{run}')
    W = np.array([widths(y, gk)[:5] for gk in g])   # V, gmax, h50, h90, h
    return t, y, g, W


def up_to_peak(W):
    kp = int(np.argmax(W[:, 0]))
    return W[:kp + 1]


def at_V(W, v):
    """Row of the first output step at which the slip rate across the band reaches v."""
    i = np.where(W[:, 0] >= v)[0]
    return W[i[0]] if len(i) else None


def section(title):
    print('\n== ' + title)


# Mesh convergence, Sec. 4.3: h90 on the 50- and 25-um grids at 500 slip rates between 0.01 and 0.24 m/s
section('Mesh convergence (Sec. 4.3)')
A = up_to_peak(band('RS_ref')[3]); B = up_to_peak(band('RS_mesh_b25')[3])
Vs = np.logspace(np.log10(0.01), np.log10(0.24), 500)
d = np.array([abs(at_V(A, v)[3] / at_V(B, v)[3] - 1) for v in Vs])
i = int(np.argmax(d))
print('h90 difference 50 vs 25 um: median %.1f%%, 95th percentile %.1f%%, max %.1f%% at V = %.2f m/s'
      % (100 * np.median(d), 100 * np.percentile(d, 95), 100 * d[i], Vs[i]))
for r in ('RS_mesh_b100', 'RS_ref', 'RS_mesh_b25'):
    W = band(r)[3]
    print('%-13s peak V %.3f m/s, h90 at 0.24 m/s %.2f mm' % (r, W[:, 0].max(), at_V(W, 0.24)[3] * 1e3))

# Controls, Sec. 4.4
section('Fluid acceleration removed (Sec. 4.4)')
_, _, _, Wr = band('RS_ref'); _, _, _, Wn = band('RS_ctrl_nodarcyinertia')
n = min(len(Wr), len(Wn))
rel = np.abs(Wn[:n, 0] / Wr[:n, 0] - 1)
print('common output steps %d, up to V = %.3f m/s, max relative difference of V %.1e'
      % (n, Wr[n - 1, 0], rel.max()))
print('V at the end of the control %.3f m/s, peak of the reference %.3f m/s (%.0f%% of the rise compared)'
      % (Wn[-1, 0], Wr[:, 0].max(), 100 * Wn[-1, 0] / Wr[:, 0].max()))
for j, lab in ((2, 'h50'), (3, 'h90'), (4, 'h')):
    ok = Wr[:n, j] > 0
    print('largest relative difference of %s %.1e' % (lab, np.max(np.abs(Wn[:n, j][ok] / Wr[:n, j][ok] - 1))))

section('Pore-pressure feedback removed (Sec. 4.4)')
t, y, g, W = band('RS_ctrl_frozenpeff')
print('simulated time %.0f yr, final V %.2e m/s, inflection width %.2f km, largest V %.2e m/s'
      % (t[-1] / YR, W[-1, 0], W[-1, 4] / 1e3, W[:, 0].max()))
s = np.where(np.abs(W[:, 0] / 2e-9 - 1) < 0.01)[0]
print('V within 1%% of the imposed 2e-9 m/s from %.0f yr' % (t[s[0]] / YR if len(s) else np.nan))
tr, _, _, Wr2 = band('RS_ref')
i = np.where(Wr2[:, 0] > 1e-8)[0][0]
print('reference: V exceeds 1e-8 m/s at %.0f yr, peak at %.0f yr' % (tr[i] / YR, tr[np.argmax(Wr2[:, 0])] / YR))

section('Cumulative compaction at the band center (Sec. 4.4)')
for r in ('RS_ref', 'DIL_0.02', 'DIL_0.025', 'DIL_0.028', 'DIL_0.0288_full'):
    t, dt, comp = evo(r, 'EVO_COMP.txt'); _, _, dil = evo(r, 'EVO_DILP.txt'); _, _, pe = evo(r, 'EVO_press_eff.txt')
    ic = int(np.argmin(pe[-1, 1:-1])) + 1
    W = band(r)[3]; fast = W[:len(dt), 0] > 1e-4
    gross = np.sum(comp[:, ic] * dt); dl = np.sum(dil[:, ic] * dt)
    print('%-16s compaction %.2e (%.1e while V > 1e-4 m/s), dilatancy %.1e, net %.2e = %.1f%% of porosity'
          % (r, gross, np.sum(comp[fast, ic] * dt[fast]), dl, gross - dl, 100 * (gross - dl) / phi))

# Dilatancy correction to the weakening number, Eq. (26), Sec. 3.2
section('Dilatancy correction to the weakening number (Sec. 3.2)')


def sinpsi(pe, eps=1.5e-4):
    s3 = np.clip(pe * 1e-6, 0, 100)
    aa = 20.93 + 35.28 * np.exp(-s3 / 2.34); bb = 0.99 + 44.39 * np.exp(-s3 / 0.73); cc = 0.37 + 3.54 * 0.01 * s3**0.47
    return np.sin(aa * bb * (np.exp(-bb * eps) - np.exp(-cc * eps)) / (cc - bb) * np.pi / 180)


def lambdas(pe, tau):
    Lw = mu0 * pe / (m * (C + mu0 * pe)) - 1
    ds = (sinpsi(pe * 1.001) - sinpsi(pe * 0.999)) / (0.002 * pe)
    dLw = tau * (1 - phi) / phi * (ds - mu0 * sinpsi(pe) / (m * (C + mu0 * pe)))
    return Lw, dLw


_, _, pe0 = evo('LSA_num_m0', 'EVO_press_eff.txt'); _, _, sy0 = evo('LSA_num_m0', 'EVO_SigmaY.txt')
Lw, dLw = lambdas(np.median(pe0[50]), np.median(sy0[50]))
print('perturbation experiments (base state of LSA_num_m0): |dLw|/Lw = %.1f%%' % (100 * abs(dLw / Lw)))
_, _, pe = evo('RS_ref', 'EVO_press_eff.txt'); _, _, sy = evo('RS_ref', 'EVO_SigmaY.txt')
W = band('RS_ref')[3]; n = min(len(W), len(pe))
for v in (0.02, 0.09, 0.2, None):
    k = int(np.argmax(W[:n, 0])) if v is None else int(np.where(W[:n, 0] >= v)[0][0])
    ic = int(np.argmin(pe[k, 1:-1])) + 1
    Lw, dLw = lambdas(pe[k, ic], sy[k, min(ic, sy.shape[1] - 1)])
    print('V = %.3f m/s: peff %.1f MPa, Lw %.2f, dLw %.2f, |dLw|/Lw %.0f%%, psi %.3f deg'
          % (W[k, 0], pe[k, ic] / 1e6, Lw, dLw, 100 * abs(dLw / Lw), np.degrees(np.arcsin(sinpsi(pe[k, ic])))))
for p in (60e6, 2.3e6, 1.4e6):
    print('psi at %.1f MPa: %.3f deg' % (p / 1e6, np.degrees(np.arcsin(sinpsi(p)))))

# Dilatancy removed, Sec. 4.7
section('Dilatancy removed (Sec. 4.7)')
A = up_to_peak(band('RS_ref')[3]); _, _, _, B = band('RS_nodil')
Vs = np.logspace(-4, np.log10(0.15), 200)
dh = np.array([at_V(B, v)[4] / at_V(A, v)[4] - 1 for v in Vs])
d9 = np.array([at_V(B, v)[3] / at_V(A, v)[3] - 1 for v in Vs])
dv = np.array([at_V(B, v)[0] / at_V(A, v)[0] - 1 for v in Vs])
print('200 rates from 1e-4 to 0.15 m/s: h identical at %d, largest difference %.0f%% at %.2f m/s'
      % (np.sum(np.abs(dh) < 1e-4), 100 * np.abs(dh).max(), Vs[np.argmax(np.abs(dh))]))
print('h90 identical at %d, largest difference %.1f%%; slip rates of the matched steps differ by up to %.1f%%'
      % (np.sum(np.abs(d9) < 1e-4), 100 * np.abs(d9).max(), 100 * np.abs(dv).max()))
print('with dilatancy: peak V %.3f m/s, h90 %.2f and %.2f mm at 0.2 and 0.24 m/s'
      % (A[:, 0].max(), at_V(A, 0.2)[3] * 1e3, at_V(A, 0.24)[3] * 1e3))
print('without: final V %.3f m/s, last relative increase per step %.2f%%, h90 %.2f, %.2f, %.2f mm at 0.2, 0.24, 0.3 m/s'
      % (B[-1, 0], 100 * (B[-1, 0] / B[-2, 0] - 1), *(at_V(B, v)[3] * 1e3 for v in (0.2, 0.24, 0.3))))
print('without, last step: h90 %.2f mm, about %.0f cells of the minimum spacing' % (B[-1, 3] * 1e3, B[-1, 3] / 5e-5))

# Slow events, Sec. 4.8
section('Band widths at 1e-7 m/s and wider dilatant bands (Sec. 4.8)')
ref = up_to_peak(band('RS_ref')[3])
for r in ('RS_ref', 'DIL_1e-2', 'DIL_0.02', 'DIL_0.025', 'DIL_0.028', 'DIL_0.0288_full'):
    W = up_to_peak(band(r)[3]); w7 = at_V(W, 1e-7)
    t, y, g = load(f'{RUNS}/{r}'); k = int(np.where(W[:, 0] >= 1e-7)[0][0])
    gg = g[k]; above = y[gg >= 0.5 * gg.max()]
    print('%-16s at 1e-7 m/s: h %.1f m, FWHM %.1f m; largest V %.2e m/s, h there %.3g m'
          % (r, w7[4], above.max() - above.min(), W[-1, 0], W[-1, 4]))
for r, v in (('DIL_0.0288_full', 1e-6), ('DIL_0.025', 1e-5), ('DIL_0.02', 1e-4)):
    a = at_V(up_to_peak(band(r)[3]), v)[4]; b = at_V(ref, v)[4]
    print('%-16s at %.0e m/s: h %.2f m against %.2f m in the reference, ratio %.1f' % (r, v, a, b, a / b))

# Eq. (33) and the sensitivity of Sec. 5.5
section('Eq. (33): thickness against slip rate (Secs. 5.3 and 5.5)')


def h_eq33(V, k=k_ref, pe=20e6, mm=m, eps0=5e-13):
    """Solve h = (2 pi kappa)^2 (1-phi) k tau / (phi Lw etaf V) with tau = (C + mu0 pe) (V/(h 2 eps0))^m."""
    Lw = mu0 * pe / (mm * (C + mu0 * pe)) - 1
    h = 1.0
    for _ in range(200):
        tau = (C + mu0 * pe) * (V / h / (2 * eps0))**mm
        h = (2 * np.pi * kappa)**2 * (1 - phi) * k * tau / (phi * Lw * etaf * V)
    return h


for V in (1e-7, 1e-8, 1e-9):
    h = h_eq33(V); print('k = 1e-18, peff = 20 MPa, V = %.0e m/s: h = %.3g m, V/h = %.1e 1/s' % (V, h, V / h))
print('laboratory permeabilities at 1e-7 m/s: %.2f m (2.3e-21) to %.1f m (3.5e-19)' % (h_eq33(1e-7, 2.3e-21), h_eq33(1e-7, 3.5e-19)))
print('k = 1e-18, peff = 2 MPa, V = 1 m/s: h = %.3g mm' % (h_eq33(1, pe=2e6) * 1e3))
for h_obs in (1e-3, 1e-2):
    kk = np.exp(np.interp(np.log(h_obs), [np.log(h_eq33(1, k, pe=2e6)) for k in np.logspace(-19, -14, 60)], np.log(np.logspace(-19, -14, 60))))
    print('h = %g m at 1 m/s and 2 MPa needs k = %.1e m2' % (h_obs, kk))
h0 = h_eq33(1, pe=2e6)
print('m 0.01 and 0.05: factors %.2f and %.1f' % (h_eq33(1, pe=2e6, mm=0.01) / h0, h_eq33(1, pe=2e6, mm=0.05) / h0))
f = [h_eq33(1, pe=p) / h0 for p in np.logspace(6, np.log10(5e7), 300)]
print('peff from 1 to 50 MPa: factors from %.2f to %.1f' % (min(f), max(f)))
print('k x10: factor %.1f; eps0 x1000: factor %.2f' % (h_eq33(1, 1e-17, pe=2e6) / h0, h_eq33(1, pe=2e6, eps0=5e-10) / h0))
