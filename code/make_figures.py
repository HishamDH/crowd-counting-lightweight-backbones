"""Draw the result figures of the paper from results/summary.json and the stored run files. Usage: python make_figures.py

A figure whose data are not complete yet is skipped and reported.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

FIG = os.path.join(C.ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(C.RESULTS, 'summary.json')))
CORE = C.CORE
NAME = {k: v['name'] for k, v in C.MODELS.items()}
FAM = {k: v['family'] for k, v in C.MODELS.items()}
COL = {'mnv2': '#1f77b4', 'mnv3': '#17becf', 'effb0': '#2ca02c', 'mnv4': '#8c564b', 'mvit_xs': '#ff7f0e', 'mvit_s': '#d62728', 'evit_b1': '#9467bd',
       'fastvit': '#e377c2', 'vgg19': '#444444'}
MARK = {'CNN': 'o', 'Hybrid': '^'}
TS = {'sha': 'Part A', 'shb': 'Part B', 'qnrf': 'UCF-QNRF'}
TGT = {'sha': 'Part A', 'shb': 'Part B', 'qnrf': 'QNRF', 'jhu': 'JHU', 'mall': 'Mall', 'cc50': 'CC50', 'hajj': 'Hajj'}
CN = {'noise': 'Sensor noise', 'low_light': 'Low light', 'overexposure': 'Over-exposure', 'low_contrast': 'Low contrast', 'haze': 'Haze',
      'defocus': 'Defocus', 'motion': 'Motion blur', 'jpeg': 'JPEG', 'low_res': 'Low resolution'}
# Springer asks for sans-serif lettering of 8-12 pt at the printed size. The placed figures are drawn at about their printed width
# (wide figures 6.2 in, single figures 4.9 in), so a font size here is close to its printed size; nothing placed is below 8.5 pt.
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8.5,
                     'axes.linewidth': 0.6, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'legend.frameon': False})
W1, W2 = 3.45, 7.16
WIDE, SINGLE = 6.2, 4.9
done, skipped = [], []


def complete(train, models=CORE):
    return train in S['main'] and all(m in S['main'][train] for m in models)


def seeds(t, m):
    """Own-test MAE of every seed of one configuration, read from summary.json."""
    return S['main'][t][m]['mae'].get('per_seed') or [S['main'][t][m]['mae']['mean']]


def place_labels(a, pts, fs=8.5, pad=1.5, tries=120):
    """Write each name at a spot beside its point where it touches no marker, seed dot, other label or leader line.

    Candidate spots lie on rings around the point, nearest first; a label set off further than a few points gets a thin leader line
    to its point. Labels are placed one after another, so the order matters: several orders are tried and the one that places every
    label with the shortest total distance wins. Call after the layout is final, since positions are computed in display space.
    """
    fig = a.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    k = fig.dpi / 72.0                           # display pixels per point
    tr = a.transData
    frame = a.get_window_extent(rend)
    D = np.array([(x, y, np.sqrt(c.get_sizes()[0]) / 2 * k) for c in a.collections for x, y in tr.transform(c.get_offsets())]
                 + [(x, y, ln.get_markersize() / 2 * k) for ln in a.lines for x, y in tr.transform(ln.get_xydata())])
    size = {}
    for name, _ in pts:
        t = a.text(0, 0, name, fontsize=fs)
        bb = t.get_window_extent(rend)
        size[name] = (bb.width, bb.height)
        t.remove()
    own = {name: max((i for i in range(len(D)) if np.allclose(D[i, :2], tr.transform(p))), key=lambda i: D[i, 2]) for name, p in pts}

    def box_hits_disc(g):
        cx, cy = np.clip(D[:, 0], g[0], g[2]), np.clip(D[:, 1], g[1], g[3])
        return bool(np.any((cx - D[:, 0]) ** 2 + (cy - D[:, 1]) ** 2 < (D[:, 2] + pad * k) ** 2))

    def line_pts(p, q):
        n = max(2, int(np.hypot(q[0] - p[0], q[1] - p[1]) / k))
        s = np.linspace(0, 1, n)[:, None]
        return np.asarray(p) + (np.asarray(q) - np.asarray(p)) * s

    def in_box(P, b):
        return (P[:, 0] >= b[0]) & (P[:, 0] <= b[2]) & (P[:, 1] >= b[1]) & (P[:, 1] <= b[3])

    def overlaps(g, o):
        return not (g[2] < o[0] or g[0] > o[2] or g[3] < o[1] or g[1] > o[3])

    def own_is_nearest(b, name):
        """A label without a leader line must sit clearly closer to its own point than to any other point's main marker."""
        def dist(i):
            return np.hypot(min(max(D[i, 0], b[0]), b[2]) - D[i, 0], min(max(D[i, 1], b[1]), b[3]) - D[i, 1])
        return all(dist(own[name]) + 6 * k < dist(own[o]) for o, _ in pts if o != name)

    cands = []                                   # (distance in points, cos, sin, horizontal anchor, vertical anchor)
    for r in (2.5, 5, 9, 14, 20, 28, 38, 50, 64, 80, 100):
        for ang in ((0, 180, 35, -35, 145, -145, 90, -90) if r <= 5 else range(0, 360, 15)):
            c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            fx = 0.0 if c > 0.3 else 1.0 if c < -0.3 else 0.5
            fy = 0.0 if s > 0.3 else 1.0 if s < -0.3 else 0.5
            cands += [(r, c, s, fx, fy)] + ([(r, c, s, gx, fy) for gx in (0.0, 0.5, 1.0) if gx != fx] if r > 5 else [])

    def run(order):
        boxes, lines, out, cost = [], [], {}, 0.0
        for name in order:
            i = own[name]
            cx, cy, rad = D[i]
            others = np.ones(len(D), bool)
            others[i] = False
            w, h = size[name]
            for r, c, s, fx, fy in cands:
                px, py = cx + c * (rad + r * k), cy + s * (rad + r * k)
                b = (px - fx * w, py - fy * h, px - fx * w + w, py - fy * h + h)
                if b[0] < frame.x0 + 2 or b[2] > frame.x1 - 2 or b[1] < frame.y0 + 2 or b[3] > frame.y1 - 2:
                    continue
                g = (b[0] - pad * k, b[1] - pad * k, b[2] + pad * k, b[3] + pad * k)
                wide = (g[0] - 1.5 * pad * k, g[1] - 1.5 * pad * k, g[2] + 1.5 * pad * k, g[3] + 1.5 * pad * k)   # keeps leader lines well clear
                if box_hits_disc(g) or any(overlaps(g, o) for o in boxes) or any(in_box(L, wide).any() for L in lines):
                    continue
                lead = r > 6
                if lead:
                    L = line_pts((px, py), (cx + c * (rad + 0.8 * k), cy + s * (rad + 0.8 * k)))
                    # seed dots overlapping the point's own marker would block every line, so the line is checked from 4 pt out
                    L = L[np.hypot(L[:, 0] - cx, L[:, 1] - cy) > rad + 4 * k]
                    if len(L):
                        dd = np.hypot(L[:, None, 0] - D[None, others, 0], L[:, None, 1] - D[None, others, 1])
                        if (dd < D[None, others, 2] + pad * k).any():
                            continue
                        if any(in_box(L, (o[0] - 3 * k, o[1] - 3 * k, o[2] + 3 * k, o[3] + 3 * k)).any() for o in boxes) or in_box(L, (b[0] + 1, b[1] + 1, b[2] - 1, b[3] - 1)).any():
                            continue
                        if any((np.hypot(L[:, None, 0] - M[None, :, 0], L[:, None, 1] - M[None, :, 1]) < 1.5 * k).any() for M in lines):
                            continue
                elif not own_is_nearest(b, name):
                    continue
                out[name] = (px, py, fx, fy, lead)
                boxes.append(b)
                if lead:
                    lines.append(line_pts((px, py), (cx, cy)))
                cost += r
                break
        return len(order) - len(out), cost, out

    crowd = {name: int((np.hypot(D[:, 0] - D[own[name], 0], D[:, 1] - D[own[name], 1]) < 60 * k).sum()) for name, _ in pts}
    names = [n for n, _ in pts]
    rng = np.random.default_rng(0)
    orders = [sorted(names, key=lambda n: -crowd[n])] + [list(rng.permutation(names)) for _ in range(tries)]
    missing, _, out = min((run(o) for o in orders), key=lambda z: z[:2])
    if missing:
        print('  warning: %d label(s) found no free spot' % missing)
    for name, p in pts:
        cx, cy, rad = D[own[name]]
        px, py, fx, fy, lead = out.get(name, (cx + rad + 2 * k, cy, 0.0, 0.5, False))
        a.annotate(name, p, xytext=((px - cx) / k, (py - cy) / k), textcoords='offset points', fontsize=fs,
                   ha={0.0: 'left', 1.0: 'right', 0.5: 'center'}[fx], va={0.0: 'bottom', 1.0: 'top', 0.5: 'center'}[fy],
                   arrowprops=dict(arrowstyle='-', lw=0.5, color='0.4', relpos=(fx, fy), shrinkA=0, shrinkB=rad / k + 0.8) if lead else None)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    print('%s: %.2f in wide, smallest text %.1f pt' % (name, plt.imread(path).shape[1] / plt.rcParams['savefig.dpi'], min(sizes)))
    plt.close(fig)
    done.append(name)


# ---------------------------------------------------------------- error against CPU latency
def tradeoff():
    eff = S.get('efficiency', {}).get('models', {})
    if not (complete('sha') and complete('shb') and all(m in eff and 'cpu_fp32_4t' in eff[m] for m in CORE)):
        return skipped.append('fig_tradeoff (needs both training sets and the cost measurements)')
    fig, ax = plt.subplots(1, 2, figsize=(WIDE, 3.5))
    labels = []
    for a, t in zip(ax, ('sha', 'shb')):
        pts, allv = [], []
        for m in CORE + (['vgg19'] if 'vgg19' in S['main'][t] and 'vgg19' in eff and 'cpu_fp32_4t' in eff['vgg19'] else []):
            e = S['main'][t][m]
            x = eff[m]['cpu_fp32_4t']['median_ms']
            v = seeds(t, m)
            allv += v
            a.scatter([x] * len(v), v, s=6, color=COL[m], alpha=0.45, lw=0)
            a.plot(x, e['mae']['mean'], MARK.get(FAM[m], 's') if m != 'vgg19' else '*', color=COL[m], ms=5 if m != 'vgg19' else 8)
            pts.append((NAME[m], (x, e['mae']['mean'])))
        a.set_xscale('log')
        if max(allv) / min(allv) > 4:
            a.set_yscale('log')
            ticks = [t for t in (10, 15, 20, 30, 50, 100, 200, 500, 1000) if min(allv) * 0.8 <= t <= max(allv) * 1.25]
            a.set_yticks(ticks)
            a.set_yticklabels([str(t) for t in ticks])
            a.minorticks_off()
        xs = [p[0] for _, p in pts]
        a.set_xlim(min(xs) / 1.5, max(xs) * 2.2)   # room on the right for the names of the slowest models
        a.margins(y=0.1)
        a.set_xlabel('CPU latency, 4 threads, 32-bit\n(ms, log scale)')
        a.set_ylabel('Test MAE on %s%s' % (TS[t], ' (log scale)' if a.get_yscale() == 'log' else ''))
        a.grid(alpha=0.25, lw=0.4)
        labels.append(pts)
    fig.tight_layout(w_pad=1.5)
    for a, pts in zip(ax, labels):
        place_labels(a, pts)
    save(fig, 'fig_tradeoff.png')


# ---------------------------------------------------------------- ranks across test conditions
def ranks():
    for t in ('sha', 'shb'):
        if not complete(t) or t not in S['corruption'] or not all(m in S['corruption'][t] for m in CORE):
            return skipped.append('fig_ranks (needs complete runs and corruption tests)')
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.55), sharey=True)
    for a, t in zip(ax, ('sha', 'shb')):
        conds = [('Own test', {m: S['main'][t][m]['mae']['mean'] for m in CORE})]
        for g in ('sha', 'shb', 'qnrf', 'jhu', 'cc50', 'mall', 'hajj'):
            if g != t and g in S['cross'].get(t, {}) and all(m in S['cross'][t][g] for m in CORE):
                conds.append((TGT[g], {m: S['cross'][t][g][m]['mae']['mean'] for m in CORE}))
        conds.append(('Corrupted', {m: S['corruption'][t][m]['mc_mae']['mean'] for m in CORE}))
        R = np.array([[sorted(CORE, key=lambda k: c[1][k]).index(m) + 1 for c in conds] for m in CORE])
        for i, m in enumerate(CORE):
            a.plot(range(len(conds)), R[i], marker=MARK[FAM[m]], ms=4, lw=1.0, color=COL[m], label=NAME[m])
        a.set_xticks(range(len(conds)))
        a.set_xticklabels([c[0] for c in conds], rotation=30, ha='right')
        a.set_yticks(range(1, len(CORE) + 1))
        a.invert_yaxis()
        a.set_title('Trained on %s' % TS[t], fontsize=8, pad=3)
        a.grid(alpha=0.25, lw=0.4)
    ax[0].set_ylabel('Rank by MAE (1 = lowest error)')
    ax[1].legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=6.8, handlelength=1.6)
    save(fig, 'fig_ranks.png')


# ---------------------------------------------------------------- relative degradation per corruption
def corruption_heat():
    ts = [t for t in ('sha', 'shb') if t in S['corruption'] and all(m in S['corruption'][t] for m in CORE)]
    if len(ts) < 2:
        return skipped.append('fig_corruption (needs the corruption tests of both training sets)')
    fig, ax = plt.subplots(2, 1, figsize=(WIDE, 7.0))
    order = CORE + (['vgg19'] if all('vgg19' in S['corruption'][t] for t in ts) else [])
    for a, t, tag in zip(ax, ts, 'ab'):
        M = np.array([[S['corruption'][t][m]['rd_by_kind_median'][k] for k in C.CORRUPTIONS] for m in order])
        im = a.imshow(M, cmap='YlOrRd', vmin=0, vmax=max(150, np.percentile(M, 90)), aspect='auto')
        cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.02, aspect=16)
        cb.ax.tick_params(labelsize=8.5)
        cb.set_label('Relative degradation (%%), panel (%s)' % tag, fontsize=8.5)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, '%.0f' % M[i, j], ha='center', va='center', fontsize=9, color='white' if M[i, j] > 0.6 * im.get_clim()[1] else 'black')
        a.set_xticks(range(len(C.CORRUPTIONS)))
        a.set_xticklabels([CN[k] for k in C.CORRUPTIONS], rotation=30, ha='right', rotation_mode='anchor', fontsize=8.5)
        a.set_yticks(range(len(order)))
        a.set_yticklabels([NAME[m] for m in order], fontsize=8.5)
        a.tick_params(length=2.5)
        a.set_title('(%s) Trained and tested on %s' % (tag, TS[t]), fontsize=9.5, loc='left', pad=4)
    fig.tight_layout(h_pad=1.2)
    save(fig, 'fig_corruption.png')


# ---------------------------------------------------------------- severity curves
def severity():
    ts = [t for t in ('sha', 'shb') if t in S['corruption'] and all(m in S['corruption'][t] for m in CORE)]
    if len(ts) < 2:
        return skipped.append('fig_severity')
    fig, ax = plt.subplots(1, 2, figsize=(W1, 1.9))
    for a, t in zip(ax, ts):
        for m in CORE:
            c = S['corruption'][t][m]
            a.plot([0, 1, 2, 3], [c['clean_mae']] + c['by_severity'], marker=MARK[FAM[m]], ms=3, lw=0.9, color=COL[m], label=NAME[m])
        a.set_xticks([0, 1, 2, 3])
        a.set_xticklabels(['clean', '1', '2', '3'])
        a.set_xlabel('Severity (%s)' % TS[t])
        a.grid(alpha=0.25, lw=0.4)
    ax[0].set_ylabel('MAE, mean over 9 corruptions')
    save(fig, 'fig_severity.png')


# ---------------------------------------------------------------- checkpoint selection
def selection():
    ts = [t for t in ('sha', 'shb') if t in S['selection'] and all(m in S['selection'][t] for m in CORE)]
    if len(ts) < 2:
        return skipped.append('fig_selection (needs the recorded test traces of both training sets)')
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.2))
    for a, t in zip(ax, ts):
        x = np.arange(len(CORE))
        for key, lab, mk, col, dx in (('val_selected', 'lowest validation MAE (all checkpoints)', 'v', '#d62728', -0.22),
                                      ('val_selected_late', 'lowest validation MAE (second half)', 's', '#ff7f0e', -0.07),
                                      ('final', 'last step (reported)', 'o', '#1f77b4', 0.08), ('oracle', 'lowest test MAE (choice on the test set)', '*', '#2ca02c', 0.23)):
            y = [S['selection'][t][m][key]['mean'] for m in CORE]
            for i, m in enumerate(CORE):
                v = S['selection'][t][m][key].get('per_seed') or []
                a.scatter([x[i] + dx] * len(v), v, s=4, color=col, alpha=0.4, lw=0)
            a.plot(x + dx, y, mk, color=col, ms=4 if mk != '*' else 6, label=lab)
        vals = [w for m in CORE for key in ('val_selected', 'val_selected_late', 'final', 'oracle')
                for w in (S['selection'][t][m][key].get('per_seed') or [S['selection'][t][m][key]['mean']])]
        if max(vals) / min(vals) > 4:
            a.set_yscale('log')
        a.set_xticks(x)
        a.set_xticklabels([NAME[m] for m in CORE], rotation=30, ha='right', fontsize=7)
        a.set_ylabel('Test MAE on %s%s' % (TS[t], ' (log scale)' if a.get_yscale() == 'log' else ''))
        a.grid(alpha=0.25, lw=0.4, axis='y')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.8, loc='lower center', bbox_to_anchor=(0.5, 0.9), ncol=4, handletextpad=0.3, columnspacing=1.2)
    save(fig, 'fig_selection.png')


# ---------------------------------------------------------------- one run: validation and test error over the steps
def trace():
    d = os.path.join(C.RESULTS, 'sha', 'mnv2', 's0')
    if not os.path.exists(os.path.join(d, 'trace_test.npz')):
        return skipped.append('fig_trace')
    info = json.load(open(os.path.join(d, 'run.json')))
    z = np.load(os.path.join(d, 'trace_test.npz'))
    test = np.abs(z['pred'] - z['gt'][None]).mean(axis=1)
    val = [h['val_mae'] for h in info['history']]
    fig, a = plt.subplots(figsize=(SINGLE, 2.7))
    a.plot(z['steps'], val, marker='v', ms=4, lw=1.0, ls='--', color='#d62728', label='validation (%d images)' % info['n_val'])
    a.plot(z['steps'], test, marker='o', ms=4, lw=1.0, color='#1f77b4', label='test (%d images)' % len(z['gt']))
    i = int(np.argmin(val))
    # the test curve runs just above the lowest validation point, so the note goes below both curves, in room left under them
    lo, hi = min(min(val), test.min()), max(max(val), test.max())
    a.set_ylim(lo - 0.36 * (hi - lo), hi + 0.06 * (hi - lo))
    a.annotate('lowest validation MAE', (z['steps'][i], val[i]), textcoords='offset points', xytext=(0, -24), fontsize=8.5, ha='center', va='top',
               arrowprops=dict(arrowstyle='-', lw=0.6, shrinkA=0, shrinkB=3))
    a.set_xlabel('Training step')
    a.set_ylabel('MAE (people)')
    a.grid(alpha=0.25, lw=0.4)
    a.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, 'fig_trace.png')


# ---------------------------------------------------------------- 8-bit quantisation
def int8():
    eff = S.get('efficiency', {}).get('models', {})
    ok = [m for m in CORE + ['vgg19'] if m in eff and 'mae_onnx_fp32' in eff[m]]
    if len(ok) < len(CORE):
        return skipped.append('fig_int8 (needs the cost measurements)')
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.1))
    x = np.arange(len(ok))
    f32 = [eff[m]['mae_onnx_fp32'] for m in ok]
    i8 = [eff[m].get('mae_onnx_int8', np.nan) for m in ok]
    ax[0].bar(x - 0.2, f32, 0.4, color='#1f77b4', label='32-bit')
    ax[0].bar(x + 0.2, i8, 0.4, color='#ff7f0e', label='8-bit')
    ax[0].set_ylabel('Test MAE on Part B (first seed)')
    ax[0].set_ylim(0, min(max(f32) * 3, np.nanmax(i8 + f32) * 1.08))
    l32 = [eff[m]['cpu_fp32_4t']['median_ms'] for m in ok]
    l8 = [eff[m].get('cpu_int8_4t', {}).get('median_ms', np.nan) for m in ok]
    ax[1].bar(x - 0.2, l32, 0.4, color='#1f77b4', label='32-bit')
    ax[1].bar(x + 0.2, l8, 0.4, color='#ff7f0e', label='8-bit')
    ax[1].set_yscale('log')
    ax[1].set_ylabel('CPU latency, 4 threads (ms, log scale)')
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([NAME[m] for m in ok], rotation=30, ha='right', fontsize=7)
        a.grid(alpha=0.25, lw=0.4, axis='y')
        a.legend(fontsize=7)
    save(fig, 'fig_int8.png')


for f in (tradeoff, ranks, corruption_heat, severity, selection, trace, int8):
    f()
print('figures written:', done)
print('skipped:', skipped)
