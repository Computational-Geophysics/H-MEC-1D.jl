"""Fig. 1a: block diagram of a right-lateral strike-slip fault.

Smooth shaded topography with landforms offset across the trace, the fault trace and plane, the
deforming zone at depth, and the interseismic velocity profile across the fault. Projection and depth
ordering are done here (painter's algorithm), so every element is drawn in a controlled order.
"""
import os, sys
RUNS = os.environ.get('HMEC_RUNS', 'runs')            # directory with the simulation outputs
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')  # output directory for figures

import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hstyle import plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch, Polygon
FIGS = os.environ.get('HMEC_FIGS', 'figures_revision')

INK, FAULT = 'black', '#d40000'
LX, LY, DEPTH = 1.6, 1.0, 0.55      # half-length along strike (x), half-width across (y), block depth
OFF = 0.16                           # right-lateral offset of landforms across the fault

# ---------------------------------------------------------------- topography
def ridges(u, v, seed, oct=3):
    r = np.random.default_rng(seed); z = np.zeros_like(u); a, f, w = 1.0, 1.4, 0.0
    for k in range(oct):
        ang = np.deg2rad(55 + r.normal(0, 15)); ph = r.uniform(0, 2*np.pi)
        s = u*np.cos(ang) + v*np.sin(ang) + 0.2*np.sin(1.5*f*(v*np.cos(ang) - u*np.sin(ang)) + ph)
        z += a*(0.5 + 0.5*np.cos(f*s + ph))**2.0
        w += a; a *= 0.40; f *= 2.2
    return z/w

def height(x, y):
    xs = x + np.where(y > 0, -OFF/2, OFF/2)        # north block displaced east relative to the south block
    # high range on the far (north) side, lower hills on the near side, open valley along the fault
    ranges = np.exp(-((y - 0.62)/0.30)**2) + 0.42*np.exp(-((y + 0.62)/0.26)**2)
    valley = 1 - 0.85*np.exp(-(y/0.26)**2)
    # shutter ridge: a low hill just south of the trace
    knolls = 0.065*np.exp(-((x - 0.35)/0.18)**2 - ((y + 0.12)/0.07)**2)
    z = 0.62*ridges(xs, y, 3)*(0.12 + ranges)*valley + 0.04*valley + knolls
    return z - 0.02*np.exp(-(y/0.04)**2)           # shallow trough along the trace

# regular grid on each block, split at the fault
nx, ny = 420, 140
xg = np.linspace(-LX, LX, nx)
def block(y0, y1):
    yg = np.linspace(y0, y1, ny); X, Y = np.meshgrid(xg, yg); return X, Y, height(X, Y)
blocks = [block(-LY, -1e-4), block(1e-4, LY)]

# ---------------------------------------------------------------- projection
AZ, EL = np.deg2rad(-28.0), np.deg2rad(33.0)
VEX = 1.35                                         # vertical exaggeration of the drawing
def proj(p):
    p = np.atleast_2d(p); x, y, z = p[:, 0], p[:, 1], p[:, 2]
    xr = x*np.cos(AZ) - y*np.sin(AZ); yr = x*np.sin(AZ) + y*np.cos(AZ)
    return np.c_[xr, yr*np.sin(EL) + VEX*z*np.cos(EL)], yr*np.cos(EL) - z*np.sin(EL)

def hidden(x, y, z, tmax=3.0, n=600, tol=1e-3):
    """True where the point (x, y, z) lies behind the topography, seen from the viewer."""
    xr0 = x*np.cos(AZ) - y*np.sin(AZ); yr0 = x*np.sin(AZ) + y*np.cos(AZ)
    tt = np.linspace(0.005, tmax, n)
    yr = yr0[:, None] - tt[None, :]; zr = z[:, None] + tt[None, :]*np.sin(EL)/(VEX*np.cos(EL))
    xw = xr0[:, None]*np.cos(AZ) + yr*np.sin(AZ); yw = -xr0[:, None]*np.sin(AZ) + yr*np.cos(AZ)
    inside = (np.abs(xw) <= LX) & (np.abs(yw) <= LY)
    return (inside & (height(xw, yw) > zr + tol)).any(1)

def plot_visible(x, y, z, **kw):
    p2, _ = proj(np.c_[x, y, z]); m = np.where(hidden(x, y, z, tol=0.012), np.nan, 1.0)
    ax.plot(p2[:, 0]*m, p2[:, 1]*m, **kw)

fig = plt.figure(figsize=(6.2, 3.7))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect('equal')

# ---------------------------------------------------------------- block walls
WALL = {'S': 0.86, 'E': 0.76}
def edge(xa, ya, xb, yb, n=300):
    s = np.linspace(0, 1, n); x = xa + s*(xb - xa); y = ya + s*(yb - ya); return x, y, height(x, y)
for key, (xa, ya, xb, yb) in {'S': (-LX, -LY, LX, -LY), 'E': (LX, -LY, LX, LY)}.items():
    x, y, z = edge(xa, ya, xb, yb)
    top = np.c_[x, y, z]; bot = np.c_[x[::-1], y[::-1], -DEPTH + 0*x]
    poly, _ = proj(np.vstack([top, bot]))
    ax.add_patch(Polygon(poly, closed=True, fc=str(WALL[key]), ec='none', zorder=1))
    for zl in np.linspace(-0.07, -DEPTH + 0.06, 6):                     # layering
        zz = np.minimum(zl + 0.015*np.sin(5*x + 3*y), z - 0.025)
        l2, _ = proj(np.c_[x, y, zz]); ax.plot(l2[:, 0], l2[:, 1], color='0.45', lw=0.35, zorder=2)
    p2, _ = proj(bot); ax.plot(p2[:, 0], p2[:, 1], color=INK, lw=0.6, zorder=3)
for (x, y) in [(-LX, -LY), (LX, -LY), (LX, LY)]:
    c2, _ = proj(np.array([[x, y, height(np.array([x]), np.array([y]))[0]], [x, y, -DEPTH]]))
    ax.plot(c2[:, 0], c2[:, 1], color=INK, lw=0.6, zorder=3)

# fault plane on the east wall and the deforming zone
zf = 0.5*(height(np.array([LX]), np.array([1e-4]))[0] + height(np.array([LX]), np.array([-1e-4]))[0])
fp, _ = proj(np.array([[LX, 0, zf], [LX, 0, -DEPTH]]))
ax.plot(fp[:, 0], fp[:, 1], color=FAULT, lw=1.2, solid_capstyle='butt', zorder=4)
zone = np.array([[LX, -0.07, -0.18], [LX, 0.07, -0.18], [LX, 0.07, -0.36], [LX, -0.07, -0.36]])
z2, _ = proj(zone)
ax.add_patch(Polygon(z2, closed=True, fc='none', ec=INK, lw=0.7, zorder=5))

# ---------------------------------------------------------------- shaded topography (no mesh lines)
light = np.array([-0.55, 0.45, 0.70]); light /= np.linalg.norm(light)
quads, cols, deps = [], [], []
for X, Y, Z in blocks:
    dzdy, dzdx = np.gradient(Z, Y[:, 0], X[0, :])
    nrm = np.stack([-dzdx*VEX, -dzdy*VEX, np.ones_like(Z)], -1); nrm /= np.linalg.norm(nrm, axis=-1)[..., None]
    sh = np.clip(nrm @ light, 0, 1)
    P = np.stack([X, Y, Z], -1)
    S, D = proj(P.reshape(-1, 3)); S = S.reshape(*X.shape, 2); D = D.reshape(X.shape)
    q = np.stack([S[:-1, :-1], S[:-1, 1:], S[1:, 1:], S[1:, :-1]], 2).reshape(-1, 4, 2)
    shq = 0.25*(sh[:-1, :-1] + sh[:-1, 1:] + sh[1:, 1:] + sh[1:, :-1]).ravel()
    dq = 0.25*(D[:-1, :-1] + D[:-1, 1:] + D[1:, 1:] + D[1:, :-1]).ravel()
    quads.append(q); cols.append(shq); deps.append(dq)
quads = np.concatenate(quads); shq = np.concatenate(cols); dq = np.concatenate(deps)
grey = 0.60 + 0.38*shq**1.3
order = np.argsort(-dq)
ax.add_collection(PolyCollection(quads[order], facecolors=np.repeat(grey[order, None], 3, 1),
                                 edgecolors=np.repeat(grey[order, None], 3, 1), linewidths=0.15,
                                 zorder=6, rasterized=True))
# outline of the top surface along the back edges
# outline of the block top: the near (south, east) edges, and the skyline of the topography,
# i.e. the upper envelope of the projected surface, which follows the back edge where it is visible
# and the crest of any relief that rises in front of it
for (xa, ya, xb, yb) in [(-LX, -LY, LX, -LY), (LX, -LY, LX, -1e-4), (LX, 1e-4, LX, LY)]:
    x, y, z = edge(xa, ya, xb, yb, n=800)
    plot_visible(x, y, z, color=INK, lw=0.6, zorder=9, solid_joinstyle='round')
xf = np.linspace(-LX, LX, 1600); yf = np.linspace(-LY, LY, 900); XF, YF = np.meshgrid(xf, yf)
SF, _ = proj(np.c_[XF.ravel(), YF.ravel(), height(XF, YF).ravel()])
nb = 1400; edges_ = np.linspace(SF[:, 0].min(), SF[:, 0].max(), nb + 1)
ib = np.clip(np.digitize(SF[:, 0], edges_) - 1, 0, nb - 1)
top_ = np.full(nb, -np.inf); np.maximum.at(top_, ib, SF[:, 1])
xc = 0.5*(edges_[1:] + edges_[:-1]); ok = np.isfinite(top_)
ax.plot(xc[ok], top_[ok], color=INK, lw=0.6, zorder=9, solid_joinstyle='round')

# fault trace
fx = np.linspace(-LX, LX, 500)
ft, _ = proj(np.c_[fx, 0*fx, 0.5*(height(fx, 0*fx + 1e-4) + height(fx, 0*fx - 1e-4))])
# hide the parts of the trace that lie behind topography: march from each point toward the viewer
zt = 0.5*(height(fx, 0*fx + 1e-4) + height(fx, 0*fx - 1e-4))
xr0 = fx*np.cos(AZ); yr0 = fx*np.sin(AZ)
tt = np.linspace(0.005, 3.0, 600)
yr = yr0[:, None] - tt[None, :]; zr = zt[:, None] + tt[None, :]*np.sin(EL)/(VEX*np.cos(EL))
xw = xr0[:, None]*np.cos(AZ) + yr*np.sin(AZ); yw = -xr0[:, None]*np.sin(AZ) + yr*np.cos(AZ)
inside = (np.abs(xw) <= LX) & (np.abs(yw) <= LY)
hid = (inside & (height(xw, yw) > zr + 1e-3)).any(1)
print('fault trace visible: %.0f%%' % (100*(1 - hid.mean()))); d = np.diff(np.r_[0, hid.astype(int), 0]); print('hidden x-intervals:', [(round(fx[a], 2), round(fx[b-1], 2)) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])])
vis = np.where(hid, np.nan, 1.0)
ax.plot(ft[:, 0]*vis, ft[:, 1]*vis, color=FAULT, lw=1.3, solid_capstyle='butt', zorder=8)

# ---------------------------------------------------------------- interseismic velocity profile
D, A, LIFT, X0, YE = 0.13, 0.36, 0.72, -0.85, 0.95
yy = np.linspace(-YE, YE, 400); v = (2/np.pi)*np.arctan(yy/D)    # v/(V_p/2)
b2, _ = proj(np.c_[X0 + 0*yy, yy, LIFT + 0*yy]); c2, _ = proj(np.c_[X0 + A*v, yy, LIFT + 0*yy])
ax.plot(b2[:, 0], b2[:, 1], color=INK, lw=0.5, ls=(0, (3, 2)), zorder=14)
ax.plot(c2[:, 0], c2[:, 1], color=INK, lw=1.1, zorder=15)
for yk in np.r_[np.linspace(-0.85, -0.15, 5), np.linspace(0.15, 0.85, 5)]:
    vk = (2/np.pi)*np.arctan(yk/D); a2, _ = proj(np.array([[X0, yk, LIFT], [X0 + A*vk, yk, LIFT]]))
    ax.add_patch(FancyArrowPatch(a2[0], a2[1], arrowstyle='-|>', mutation_scale=5, color=INK, lw=0.6,
                                 shrinkA=0, shrinkB=0, zorder=16))
for yk in (-YE, YE):                                               # ends of the transect, dropped to the surface
    d2, _ = proj(np.array([[X0, yk, height(np.array([X0]), np.array([yk]))[0]], [X0, yk, LIFT]]))
    ax.plot(d2[:, 0], d2[:, 1], color=INK, lw=0.5, ls=(0, (3, 2)), zorder=14)

# ---------------------------------------------------------------- labels
fs = 10
cN, _ = proj(np.array([[X0 + A*(2/np.pi)*np.arctan(YE/D), YE, LIFT]]))
cS, _ = proj(np.array([[X0 - A*(2/np.pi)*np.arctan(YE/D), -YE, LIFT]]))
ax.text(cN[0, 0] + 0.05, cN[0, 1] + 0.01, r'interseismic velocity', fontsize=fs, ha='left', va='center')
ax.text(cN[0, 0] + 0.05, cN[0, 1] - 0.13, r'$+V_p/2$', fontsize=fs, ha='left', va='center')
ax.text(cS[0, 0] - 0.03, cS[0, 1] + 0.06, r'$-V_p/2$', fontsize=fs, ha='right', va='bottom', zorder=20)
# fault label in the open space right of the block, with a leader to the trace
xr_ = 1.40; t2, _ = proj(np.array([[xr_, 0.0, 0.5*(height(np.array([xr_]), np.array([1e-4]))[0] + height(np.array([xr_]), np.array([-1e-4]))[0])]]))
cornerNE, _ = proj(np.array([[LX, LY, height(np.array([LX]), np.array([LY]))[0]]]))
lab_xy = (cornerNE[0, 0] + 0.10, t2[0, 1] + 0.12)
ax.annotate(r'strike-slip fault', t2[0], xytext=lab_xy, fontsize=fs, ha='left', va='center',
            arrowprops=dict(arrowstyle='-', color=INK, lw=0.5, shrinkA=2, shrinkB=0))
zc = z2[[1, 2]].mean(0)
ax.annotate(r'deforming zone', zc, xytext=(lab_xy[0], zc[1] - 0.16), fontsize=fs, ha='left', va='center',
            arrowprops=dict(arrowstyle='-', color=INK, lw=0.5, shrinkA=2, shrinkB=0))

allp, _ = proj(np.vstack([np.c_[xg, 0*xg - LY, 0*xg - DEPTH], np.c_[xg, 0*xg + LY, 0*xg + 0.4],
                          np.c_[X0 + A*v, yy, LIFT + 0*yy], [[LX, LY, 0], [-LX, -LY, 0.3]]]))
x0, y0 = allp.min(0); x1, y1 = allp.max(0)
ax.set_xlim(x0 - 0.05, x1 + 0.72); ax.set_ylim(y0 - 0.04, y1 + 0.06)
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(f'{FIGS}/figure1_context.{ext}', dpi=800 if ext == 'pdf' else 400)
print('saved')
