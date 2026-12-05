"""Matplotlib style matching the original H-MEC figures (Julia Plots, Computer Modern, box frames)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.legend
import matplotlib.pyplot as plt
plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage{upgreek}',
    'font.size': 10, 'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
    'axes.linewidth': 0.8, 'axes.edgecolor': 'black',
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.minor.size': 2, 'ytick.minor.size': 2,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.minor.visible': False, 'ytick.minor.visible': False,
    'legend.frameon': True, 'legend.fancybox': False, 'legend.edgecolor': 'black', 'legend.framealpha': 1.0,
    'legend.borderpad': 0.4, 'legend.handlelength': 1.6, 'patch.linewidth': 0.8,
    'lines.linewidth': 1.3, 'axes.grid': False, 'savefig.dpi': 300,
})
BLUE = (0.16, 0.30, 0.66)     # line colour of the original Fig. 8
GREYS = [(0.70,0.70,0.70), (0.40,0.40,0.40), (0.0,0.0,0.0)]
_pending = []
# Panel letters as in the original Illustrator figures: Computer Modern roman with a thin dark outline.
# Sizes are on the printed page (figures are included at \linewidth = 6.535 in).
TEXTWIDTH_IN = 6.535
LETTER_PT = 11.2      # font size, gives a 'b' 8.0 pt tall as in Figs. 1 and 9
LETTER_STROKE = 0.17  # outline width (pt), as the 0.2 pt stroke of the originals at their print scale
LETTER_GAP = 7.5      # baseline above the top of the axes (pt)
def letter(ax, s, **kw):
    _pending.append((ax, s))
def _place_letters(fig):
    from matplotlib import patheffects as pe
    if not _pending: return
    r = fig.canvas.get_renderer()
    sc = fig.get_tightbbox(r).width / TEXTWIDTH_IN      # figure units per printed unit
    for ax, s in _pending:
        labs = [t for t in ax.get_yticklabels() + [ax.yaxis.label] if t.get_text() and t.get_visible()]
        x0 = min(t.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted()).x0 for t in labs) if labs \
             else ax.get_position().x0 * fig.get_figwidth()
        top = ax.get_position().y1 * fig.get_figheight()
        fig.text(x0 / fig.get_figwidth(), (top + LETTER_GAP*sc/72) / fig.get_figheight(), s,
                 fontsize=LETTER_PT*sc, va='baseline', ha='left', color='#010101',
                 path_effects=[pe.Stroke(linewidth=LETTER_STROKE*sc, foreground='#231f20'), pe.Normal()])
    _pending.clear()
def check_legends(fig):
    """Report data drawn under a legend box (lines sampled densely, markers, patches)."""
    import numpy as np
    r = fig.canvas.get_renderer(); bad = []
    for ax in fig.axes:
        legs = [c for c in ax.get_children() if isinstance(c, matplotlib.legend.Legend)]
        for lg in legs:
            bb = lg.get_window_extent(r)
            for ln in ax.get_lines():
                xy = ln.get_xydata()
                if len(xy) == 0: continue
                xy = ax.transData.transform(xy)
                if len(xy) > 1:
                    t = np.linspace(0, 1, 30)[:, None]
                    xy = np.concatenate([a + t*(b - a) for a, b in zip(xy[:-1], xy[1:])])
                ok = np.isfinite(xy).all(1)
                ab = ax.get_window_extent(r); xy = xy[ok]
                inside_ax = (xy[:, 0] >= ab.x0) & (xy[:, 0] <= ab.x1) & (xy[:, 1] >= ab.y0) & (xy[:, 1] <= ab.y1)
                hit = inside_ax & (xy[:, 0] > bb.x0) & (xy[:, 0] < bb.x1) & (xy[:, 1] > bb.y0) & (xy[:, 1] < bb.y1)
                if hit.any(): bad.append((ax.get_label() or str(fig.axes.index(ax)), ln.get_label(), int(hit.sum())))
            for p in ax.patches + ax.collections:
                try: pb = p.get_window_extent(r)
                except Exception: continue
                if pb.width > 0 and pb.overlaps(bb) and pb.width < ax.get_window_extent(r).width*0.9:
                    bad.append((str(fig.axes.index(ax)), 'patch', 1))
    for b in bad: print('LEGEND OVERLAP: axes %s, %s, %d points' % b)
    return bad
def save(fig, stem):
    _place_letters(fig)
    check_legends(fig)
    for ext in ('pdf','svg','png'):
        fig.savefig(f'{stem}.{ext}', bbox_inches='tight', pad_inches=0.03)
