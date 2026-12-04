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
CN = {'noise': 'Noise', 'low_light': 'Low light', 'overexposure': 'Over-exp.', 'low_contrast': 'Low contr.', 'haze': 'Haze', 'defocus': 'Defocus',
      'motion': 'Motion', 'jpeg': 'JPEG', 'low_res': 'Low res.'}
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'axes.linewidth': 0.6, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.02, 'legend.frameon': False})
W1, W2 = 3.45, 7.16
done, skipped = [], []


def complete(train, models=CORE):
    return train in S['main'] and all(m in S['main'][train] for m in models)


def seeds(t, m):
    """Own-test MAE of every seed of one configuration, read from summary.json."""
    return S['main'][t][m]['mae'].get('per_seed') or [S['main'][t][m]['mae']['mean']]


def spread_labels(a, pts, min_gap=8.5):
    """Write each name beside its point and push labels apart vertically (in points) where they would overlap."""
    fig = a.figure
    fig.canvas.draw()
    tr = a.transData
    xy = [tr.transform(p) for _, p in pts]
    order = sorted(range(len(pts)), key=lambda i: xy[i][1])
    ys = {}
    k = 72.0 / fig.dpi
    for i in order:
        y = xy[i][1] * k + 3
        for j in ys:
            if abs(xy[j][0] - xy[i][0]) * k < 80 and abs(ys[j] - y) < min_gap:
                y = ys[j] + min_gap
        ys[i] = y
    for i, (name, p) in enumerate(pts):
        a.annotate(name, p, textcoords='offset points', xytext=(4, ys[i] - xy[i][1] * k), fontsize=6.5,
                   arrowprops=dict(arrowstyle='-', lw=0.3, color='0.6') if abs(ys[i] - xy[i][1] * k - 3) > 2 else None)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    done.append(name)


# ---------------------------------------------------------------- error against CPU latency
def tradeoff():
    eff = S.get('efficiency', {}).get('models', {})
    if not (complete('sha') and complete('shb') and all(m in eff and 'cpu_fp32_4t' in eff[m] for m in CORE)):
        return skipped.append('fig_tradeoff (needs both training sets and the cost measurements)')
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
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
        a.set_xlabel('CPU latency, 4 threads, 32-bit (ms, log scale)')
        a.set_ylabel('Test MAE on %s%s' % (TS[t], ' (log scale)' if a.get_yscale() == 'log' else ''))
        a.grid(alpha=0.25, lw=0.4)
        spread_labels(a, pts)
    fig.tight_layout(w_pad=1.5)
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
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
    order = CORE + (['vgg19'] if all('vgg19' in S['corruption'][t] for t in ts) else [])
    for a, t in zip(ax, ts):
        M = np.array([[S['corruption'][t][m]['rd_by_kind_median'][k] for k in C.CORRUPTIONS] for m in order])
        im = a.imshow(M, cmap='YlOrRd', vmin=0, vmax=max(150, np.percentile(M, 90)), aspect='auto')
        cb = fig.colorbar(im, ax=a, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=6)
        cb.set_label('RD (%)', fontsize=6.5)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, '%.0f' % M[i, j], ha='center', va='center', fontsize=7, color='white' if M[i, j] > 0.6 * im.get_clim()[1] else 'black')
        a.set_xticks(range(len(C.CORRUPTIONS)))
        a.set_xticklabels([CN[k] for k in C.CORRUPTIONS], rotation=35, ha='right', fontsize=7)
        a.set_yticks(range(len(order)))
        a.set_yticklabels([NAME[m] for m in order], fontsize=7)
        a.set_title('Trained and tested on %s' % TS[t], fontsize=8, pad=3)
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
    fig, a = plt.subplots(figsize=(W1, 1.85))
    a.plot(z['steps'], val, marker='v', ms=3, lw=0.9, ls='--', color='#d62728', label='validation (%d images)' % info['n_val'])
    a.plot(z['steps'], test, marker='o', ms=3, lw=0.9, color='#1f77b4', label='test (%d images)' % len(z['gt']))
    i = int(np.argmin(val))
    a.annotate('lowest validation MAE', (z['steps'][i], val[i]), textcoords='offset points', xytext=(-10, 28), fontsize=6.5, ha='center',
               arrowprops=dict(arrowstyle='-', lw=0.5))
    a.set_xlabel('Training step')
    a.set_ylabel('MAE (people)')
    a.grid(alpha=0.25, lw=0.4)
    a.legend(fontsize=6.8)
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
