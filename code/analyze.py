"""Collect all finished runs into results/summary.json. Every number in the paper and the slides comes from that file.

Usage: python analyze.py
Reads results/<train set>/<model>[_<tag>]/s<seed>/{run.json, pred_*.npz, corrupt_*.npz, trace_test.npz}, results/lr_choice*.json,
results/efficiency.json and the dataset manifests. Works on partial results; the builders check completeness themselves.
"""
import glob
import itertools
import json
import os
import platform
import time

import numpy as np
from scipy import stats

import common as C

TRAIN_SETS = ['sha', 'shb', 'qnrf']
TARGETS = ['sha', 'shb', 'qnrf', 'jhu', 'mall', 'cc50', 'hajj']
ORDER = list(C.MODELS)
BOOT = 10000


def seed_runs(train, cfg):
    """Finished runs of one configuration: {seed: folder}; finished = trained and tested on its own test set."""
    out = {}
    for d in sorted(glob.glob(os.path.join(C.RESULTS, train, cfg, 's[0-9]'))):
        if os.path.exists(os.path.join(d, 'run.json')) and os.path.exists(os.path.join(d, 'pred_%s.npz' % train)):
            out[int(os.path.basename(d)[1:])] = d
    return out


def ms(v):
    v = np.asarray(v, float)
    return {'mean': float(v.mean()), 'std': float(v.std(ddof=1)) if len(v) > 1 else 0.0, 'per_seed': v.tolist()}


def errors(dirs, target, subset=None):
    """Per-seed absolute errors on one target: array seeds x images, plus ground truth and signed errors."""
    ae, se, gt = [], [], None
    for d in dirs:
        z = np.load(os.path.join(d, 'pred_%s.npz' % target))
        g, p = z['gt'], z['pred']
        if subset is not None:
            g, p = g[subset], p[subset]
        gt = g
        ae.append(np.abs(p - g))
        se.append(p - g)
    return np.array(ae), np.array(se), gt


def metrics(ae, se, gt):
    """MAE, RMSE, normalised absolute error and bias, each as mean and std over seeds."""
    pos = gt > 0          # the normalised absolute error leaves out images without people, as in the NWPU-Crowd benchmark
    return {'mae': ms(ae.mean(axis=1)), 'rmse': ms(np.sqrt((se ** 2).mean(axis=1))), 'nae': ms((ae[:, pos] / gt[pos]).mean(axis=1)),
            'bias': ms(se.mean(axis=1)), 'n_images': int(ae.shape[1]), 'n_empty': int((~pos).sum()), 'mean_count': float(gt.mean())}


def game(dirs, target):
    """GAME(1), GAME(2), GAME(3) per seed, from the predicted and annotated counts in 8 x 8 cells stored by evaluate.py.

    GAME(L) cuts the image into 2^L x 2^L regions and sums the absolute count errors of the regions; GAME(0) is the MAE.
    Returns {} when a run has no cell counts (runs tested before 2026-12-02, and targets that have totals only).
    """
    out = {1: [], 2: [], 3: []}
    for d in dirs:
        z = np.load(os.path.join(d, 'pred_%s.npz' % target))
        if 'pred_cells' not in z.files:
            return {}
        p, g = z['pred_cells'].astype(float), z['gt_cells'].astype(float)
        n, side = p.shape[0], p.shape[1]
        for L in out:
            k = 2 ** L
            b = side // k
            e = np.abs(p.reshape(n, k, b, k, b).sum(axis=(2, 4)) - g.reshape(n, k, b, k, b).sum(axis=(2, 4))).sum(axis=(1, 2))
            out[L].append(e.mean())
    return {'game%d' % L: ms(v) for L, v in out.items()}


BINS = (('1-100', 1, 100), ('101-500', 101, 500), ('501-5000', 501, 5000), ('>5000', 5001, 10 ** 9))      # count ranges of the NWPU-Crowd benchmark


def strata(ae, gt):
    """Error by number of people in the image (the count ranges of NWPU-Crowd): MAE and normalised error, mean over seeds."""
    out = {}
    for name, lo, hi in BINS:
        m = (gt >= lo) & (gt <= hi)
        if m.sum():
            out[name] = {'mae': float(ae[:, m].mean()), 'nae': float((ae[:, m] / gt[m]).mean()), 'n': int(m.sum())}
    return out


def holm(pvals):
    """Holm-adjusted p-values for a dict name -> p."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(names), {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def paired(a, b, rng):
    """Paired comparison of two per-image error vectors (already averaged over seeds): Wilcoxon test and bootstrap CI of the MAE difference a - b."""
    d = a - b
    p = 1.0 if not np.any(d != 0) else float(stats.wilcoxon(d, zero_method='wilcox').pvalue)
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    bs = d[idx].mean(axis=1)
    return {'diff': float(d.mean()), 'ci_low': float(np.percentile(bs, 2.5)), 'ci_high': float(np.percentile(bs, 97.5)), 'p': p,
            'a_better': int((d < 0).sum()), 'b_better': int((d > 0).sum())}


def spearman_exact(x, y):
    """Spearman correlation with an exact permutation p-value (two-sided); feasible for up to nine items."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if len(x) > 9:
        return {'rho': rho, 'p': float(stats.spearmanr(x, y).pvalue), 'n': len(x)}
    cx = rx - rx.mean()
    den = np.sqrt((cx ** 2).sum() * ((ry - ry.mean()) ** 2).sum())
    cnt = tot = 0
    for perm in itertools.permutations(ry):
        r = float((cx * (np.array(perm) - ry.mean())).sum() / den)
        cnt += abs(r) >= abs(rho) - 1e-12
        tot += 1
    return {'rho': rho, 'p': cnt / tot, 'n': len(x)}


def dataset_stats():
    out = {}
    for name in TARGETS:
        p = os.path.join(C.DATA, name, 'manifest.json')
        if not os.path.exists(p):
            continue
        recs = json.load(open(p, encoding='utf-8'))['items']
        d = {'images': {}, 'heads': {}, 'count_min': {}, 'count_max': {}, 'count_mean': {}, 'count_median': {}}
        for s in sorted({r['split'] for r in recs}):
            n = np.array([r['n'] for r in recs if r['split'] == s])
            d['images'][s], d['heads'][s] = int(len(n)), int(n.sum())
            d['count_min'][s], d['count_max'][s], d['count_mean'][s], d['count_median'][s] = int(n.min()), int(n.max()), float(n.mean()), float(np.median(n))
        d['n_images'], d['n_heads'] = len(recs), int(sum(r['n'] for r in recs))
        na = np.array([r['n'] for r in recs])
        d['count_all'] = {'min': int(na.min()), 'mean': float(na.mean()), 'max': int(na.max())}
        d['mean_size'] = [float(np.mean([r['h'] for r in recs])), float(np.mean([r['w'] for r in recs]))]      # stored images, height x width
        te = [r for r in recs if r['split'] == 'test']
        d['mean_size_test'] = [float(np.mean([r['h'] for r in te])), float(np.mean([r['w'] for r in te]))] if te else None
        d['min_side'] = int(min(min(r['w'], r['h']) for r in recs))
        d['max_side'] = int(max(max(r['w'], r['h']) for r in recs))
        d['smaller_than_crop'] = int(sum(min(r['w'], r['h']) < C.CROP for r in recs))
        d['resized'] = int(sum(r.get('scale', 1.0) != 1.0 for r in recs))
        d['grey'] = int(sum(r.get('mode') == 'L' for r in recs))
        d['distinct_sizes'] = len({(r['w'], r['h']) for r in recs})
        d['points_outside'] = int(sum(r['n'] - r['points_inside'] for r in recs if not r.get('count_only')))
        by = {}
        for r in recs:
            by.setdefault(r['sha1'], []).append(r)
        d['identical_files'] = [[{'id': r['id'], 'split': r['split'], 'n': r['n']} for r in g] for g in by.values() if len(g) > 1]
        out[name] = d
    return out


def subsets(target):
    """Named subsets of a target's test images (index arrays), for datasets that carry labels."""
    recs = C.items(target, 'test')
    if target == 'jhu':
        w = np.array([r.get('weather', 0) for r in recs])
        return {'clear': np.where(w == 0)[0], 'adverse': np.where(w > 0)[0], 'fog': np.where(w == 1)[0], 'rain': np.where(w == 2)[0],
                'snow': np.where(w == 3)[0]}
    if target == 'hajj':
        part = np.array([r['partition'] for r in recs])
        return {'benchmark_test': np.where(part == 'test')[0], 'benchmark_train': np.where(part == 'train')[0]}
    return {}


def main():
    rng = np.random.default_rng(0)
    S = {'generated': time.strftime('%Y-%m-%d %H:%M'), 'datasets': dataset_stats(), 'models': {}, 'main': {}, 'cross': {}, 'corruption': {},
         'selection': {}, 'tests': {}, 'ranks': {}, 'variants': {}, 'conditions': C.CONDITIONS, 'corruptions': C.CORRUPTIONS,
         'protocol': {'crop': C.CROP, 'stride': C.STRIDE, 'val_fraction': C.VAL_FRACTION, 'split_seed': C.SPLIT_SEED, 'bootstrap': BOOT}}
    for k, v in C.MODELS.items():
        S['models'][k] = {'name': v['name'], 'family': v['family'], 'year': v['year'], 'role': v['role'], 'tag': v['tag']}
    import plan
    # the rates in use, per training dataset (PROTOCOL.md, 2026-11-17): {dataset: {model: {...}}}
    S['lr_choice'] = {}
    for data in plan.LR_SETS:
        p = plan.lr_choice_file(data)
        if os.path.exists(p):
            S['lr_choice'][data] = json.load(open(p))
    S['lr_rates'] = list(plan.LRS)
    p = os.path.join(C.RESULTS, 'efficiency.json')
    if os.path.exists(p):
        S['efficiency'] = json.load(open(p))
    # full-length learning-rate grid of each training dataset (seed 0): validation error at the end of each run (what the choice
    # uses) and the test error of the same weights (reported as a sensitivity analysis; it plays no part in the choice).
    # A run is called collapsed when its mean predicted count on the test images is below 5% of the mean annotated count.
    p = os.path.join(C.RESULTS, 'lr_choice_short.json')
    if os.path.exists(p):
        S['lr_short'] = json.load(open(p))
    S['lr_grid'] = {}
    for data in plan.LR_SETS:
        for m in C.CORE:
            rows = {}
            for lr in plan.LRS:
                run = plan.grid_run(m, lr, data)
                if not os.path.exists(os.path.join(run, 'run.json')):
                    continue
                d = json.load(open(os.path.join(run, 'run.json')))
                row = {'diverged': bool(d.get('diverged'))}
                if not row['diverged']:
                    row['end_val_mae'], row['end_val_rmse'] = plan.end_val(run)
                    if os.path.exists(os.path.join(run, 'trace_test.npz')):
                        z = np.load(os.path.join(run, 'trace_test.npz'))
                        e = z['pred'][-1] - z['gt']
                        row['test_mae'], row['test_rmse'], row['test_bias'] = float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())), float(e.mean())
                        row['test_mean_pred'], row['test_mean_gt'] = float(z['pred'][-1].mean()), float(z['gt'].mean())
                        row['collapsed'] = bool(row['test_mean_pred'] < 0.05 * row['test_mean_gt'])
                rows[lr] = row
            if rows:
                S['lr_grid'].setdefault(data, {})[m] = rows
    PER_IMAGE = {}          # (train, target, model) -> per-image absolute error averaged over seeds
    for train in TRAIN_SETS:
        if not os.path.isdir(os.path.join(C.RESULTS, train)):
            continue
        cfgs = sorted(os.listdir(os.path.join(C.RESULTS, train)))
        for cfg in cfgs:
            runs = seed_runs(train, cfg)
            if not runs:
                continue
            dirs = [runs[s] for s in sorted(runs)]
            infos = [json.load(open(os.path.join(d, 'run.json'))) for d in dirs]
            ae, se, gt = errors(dirs, train)
            entry = dict(metrics(ae, se, gt), seeds=sorted(runs), n_seeds=len(runs), model=infos[0]['model'], tag=infos[0]['tag'],
                         lr=infos[0]['args']['lr'], steps=infos[0]['args']['steps'], batch=infos[0]['args']['bs'], loss=infos[0]['args']['loss'],
                         aug=infos[0]['args']['aug'], width=infos[0]['args']['width'], parameters=infos[0]['parameters'],
                         best_step=[i['best_step'] for i in infos], val_mae=ms([i['final_val_mae'] for i in infos]),
                         lowest_val_mae=ms([i['best_val_mae'] for i in infos]),
                         train_minutes=ms([i['train_seconds'] / 60 for i in infos]), device=infos[0].get('device'))
            lo, hi = np.percentile(ae.mean(axis=0)[rng.integers(0, ae.shape[1], size=(BOOT, ae.shape[1]))].mean(axis=1), [2.5, 97.5])
            entry['mae_ci95'] = [float(lo), float(hi)]          # bootstrap over test images of the seed-averaged error
            entry['strata'] = strata(ae, gt)
            entry.update(game(dirs, train))
            (S['main'] if cfg in C.MODELS else S['variants']).setdefault(train, {})[cfg] = entry
            PER_IMAGE[(train, train, cfg)] = ae.mean(axis=0)
            # other datasets, no adaptation
            for t in TARGETS:
                if t == train or not all(os.path.exists(os.path.join(d, 'pred_%s.npz' % t)) for d in dirs):
                    continue
                a2, s2, g2 = errors(dirs, t)
                c = metrics(a2, s2, g2)
                c['strata'] = strata(a2, g2)
                c.update(game(dirs, t))
                c['subsets'] = {}
                for name, idx in subsets(t).items():
                    if len(idx):
                        a3, s3, g3 = errors(dirs, t, idx)
                        c['subsets'][name] = metrics(a3, s3, g3)
                S['cross'].setdefault(train, {}).setdefault(t, {})[cfg] = c
                PER_IMAGE[(train, t, cfg)] = a2.mean(axis=0)
            # corrupted copies of the own test set
            if all(os.path.exists(os.path.join(d, 'corrupt_%s.npz' % train)) for d in dirs):
                zs = [np.load(os.path.join(d, 'corrupt_%s.npz' % train)) for d in dirs]
                assert all(list(z['conditions']) == C.CONDITIONS for z in zs)
                cae = np.array([np.abs(z['pred'] - z['gt'][None]) for z in zs])          # seeds x conditions x images
                cond = cae.mean(axis=2)                                                   # seeds x conditions
                clean = ae.mean(axis=1)                                                   # seeds
                kinds = {k: [float(cond[:, C.CONDITIONS.index('%s_%d' % (k, s))].mean()) for s in C.SEVERITIES] for k in C.CORRUPTIONS}
                S['corruption'].setdefault(train, {})[cfg] = {
                    'clean_mae': float(clean.mean()), 'mc_mae': ms(cond.mean(axis=1)),
                    'rd': ms(100 * (cond.mean(axis=1) - clean) / clean),               # relative degradation in percent, per seed
                    'by_condition': {c_: float(cond[:, i].mean()) for i, c_ in enumerate(C.CONDITIONS)},
                    'by_kind': {k: float(np.mean(v)) for k, v in kinds.items()}, 'by_kind_severity': kinds,
                    # per run, then the mean (and the median) over seeds, as for 'rd' (changed 2026-12-04 after the review: the ratio of means
                    # was used before, a different rule from 'rd')
                    'rd_by_kind': {k: float(np.mean(100 * (cond[:, [C.CONDITIONS.index('%s_%d' % (k, s_)) for s_ in C.SEVERITIES]].mean(axis=1) - clean) / clean))
                                   for k in C.CORRUPTIONS},
                    'rd_by_kind_median': {k: float(np.median(100 * (cond[:, [C.CONDITIONS.index('%s_%d' % (k, s_)) for s_ in C.SEVERITIES]].mean(axis=1) - clean) / clean))
                                          for k in C.CORRUPTIONS},
                    'rd_median': float(np.median(100 * (cond.mean(axis=1) - clean) / clean)),
                    'by_severity': [float(np.mean([kinds[k][i] for k in C.CORRUPTIONS])) for i in range(len(C.SEVERITIES))],
                    'median_ratio': float(np.median(cond.mean(axis=0) / clean.mean())),
                    'worst': C.CONDITIONS[int(cond.mean(axis=0).argmax())]}
                PER_IMAGE[(train, 'corrupt', cfg)] = cae.mean(axis=(0, 1))
            # checkpoint selection: the reported test MAE (weights after the last step) next to what three selection rules
            # would have reported: lowest validation MAE over all checkpoints, the same over the second half of the run, and
            # lowest test MAE (a choice on the test set)
            if all(os.path.exists(os.path.join(d, 'trace_test.npz')) for d in dirs):
                final, vsel, vlate, orc, steps_o, steps_v, val_sd = [], [], [], [], [], [], []
                for d, info in zip(dirs, infos):
                    z = np.load(os.path.join(d, 'trace_test.npz'))
                    steps = list(z['steps'])
                    curve = np.abs(z['pred'] - z['gt'][None]).mean(axis=1)
                    val = np.array([h['val_mae'] for h in info['history']])
                    assert steps == [h['step'] for h in info['history']]
                    half = len(steps) // 2
                    final.append(curve[-1])
                    vsel.append(curve[int(val.argmin())])
                    vlate.append(curve[half + int(val[half:].argmin())])
                    orc.append(curve.min())
                    steps_o.append(int(steps[int(curve.argmin())]))
                    steps_v.append(int(steps[int(val.argmin())]))
                    val_sd.append(float(val[half:].std(ddof=1)))
                final, vsel, vlate, orc = np.array(final), np.array(vsel), np.array(vlate), np.array(orc)
                S['selection'].setdefault(train, {})[cfg] = {
                    'final': ms(final), 'val_selected': ms(vsel), 'val_selected_late': ms(vlate), 'oracle': ms(orc),
                    'final_minus_oracle': ms(final - orc), 'final_minus_oracle_percent': ms(100 * (final - orc) / final),
                    'val_selected_minus_final': ms(vsel - final), 'val_selected_late_minus_final': ms(vlate - final),
                    'oracle_step': steps_o, 'val_selected_step': steps_v, 'n_checkpoints': int(len(curve)),
                    'val_sd_second_half': float(np.mean(val_sd)), 'n_val': infos[0]['n_val']}
    # dependence on batch statistics (bn_gap.py): first-seed model of each configuration that has the measurement
    S['bn_gap'] = {}
    for train in TRAIN_SETS:
        for f in sorted(glob.glob(os.path.join(C.RESULTS, train, '*', 's0', 'bn_gap.json'))):
            cfg = os.path.basename(os.path.dirname(os.path.dirname(f)))
            S['bn_gap'].setdefault(train if cfg in C.MODELS else train + '_variants', {})[cfg] = json.load(open(f))
    # the same measurement for every seed of the compared backbones (added 2026-12-03, PROTOCOL.md), with the last-step test MAE
    S['bn_gap_seeds'] = {}
    for train in TRAIN_SETS:
        for m in C.CORE + [k + '_fbn' for k in C.CORE]:
            for seed in range(5):
                run = os.path.join(C.RESULTS, train, m, 's%d' % seed)
                f, p = os.path.join(run, 'bn_gap.json'), os.path.join(run, 'pred_%s.npz' % train)
                if os.path.exists(f) and os.path.exists(p):
                    g, z = json.load(open(f)), np.load(p)
                    g['test_mae'] = float(np.abs(z['pred'] - z['gt']).mean())
                    g['test_bias'] = float((z['pred'] - z['gt']).mean())
                    S['bn_gap_seeds'].setdefault(train, {}).setdefault(m, {})[str(seed)] = g
    # test-time statistics modes (bn_modes.py, added 2026-12-03): every seed of the compared backbones
    S['bn_modes'] = {}
    for train in TRAIN_SETS:
        for m in C.CORE:
            for seed in range(5):
                f = os.path.join(C.RESULTS, train, m, 's%d' % seed, 'bn_modes.json')
                if os.path.exists(f):
                    S['bn_modes'].setdefault(train, {}).setdefault(m, {})[str(seed)] = json.load(open(f))
    # paired tests against the best core backbone, per training set and per test condition
    for (train, target) in sorted({(a, b) for a, b, _ in PER_IMAGE}):
        ms_ = {m: PER_IMAGE[(train, target, m)] for m in C.CORE if (train, target, m) in PER_IMAGE}
        if len(ms_) < 2:
            continue
        best = min(ms_, key=lambda m: ms_[m].mean())
        comp = {m: paired(ms_[m], ms_[best], rng) for m in ms_ if m != best}
        adj = holm({m: c['p'] for m, c in comp.items()})
        for m in comp:
            comp[m]['p_holm'] = adj[m]
        fam = {}
        for f in ('CNN', 'Hybrid'):
            ks = [m for m in ms_ if C.MODELS[m]['family'] == f]
            if ks:
                fam[f] = {'mean_mae': float(np.mean([ms_[m].mean() for m in ks])), 'models': ks}
        S['tests'].setdefault(train, {})[target] = {'best': best, 'vs_best': comp, 'family': fam,
                                                    'order': sorted(ms_, key=lambda m: ms_[m].mean()),
                                                    'not_separable_from_best': [m for m in comp if adj[m] >= 0.05]}
        if len(ms_) >= 2 and 'CNN' in fam and 'Hybrid' in fam:
            a = np.mean([ms_[m] for m in fam['CNN']['models']], axis=0)
            b = np.mean([ms_[m] for m in fam['Hybrid']['models']], axis=0)
            S['tests'][train][target]['family_test'] = paired(a, b, rng)       # diff = CNN - Hybrid
    # does the in-dataset ranking predict the ranking under shift? (core backbones with complete results)
    for train in S['main']:
        base = {m: S['main'][train][m]['mae']['mean'] for m in C.CORE if m in S['main'][train]}
        r = {}
        for t in S['cross'].get(train, {}):
            ks = [m for m in base if m in S['cross'][train][t]]
            if len(ks) >= 5:
                r['cross_' + t] = dict(spearman_exact([base[m] for m in ks], [S['cross'][train][t][m]['mae']['mean'] for m in ks]), models=ks)
        ks = [m for m in base if m in S['corruption'].get(train, {})]
        if len(ks) >= 5:
            r['corruption'] = dict(spearman_exact([base[m] for m in ks], [S['corruption'][train][m]['mc_mae']['mean'] for m in ks]), models=ks)
            r['corruption_rd'] = dict(spearman_exact([base[m] for m in ks], [S['corruption'][train][m]['rd']['mean'] for m in ks]), models=ks)
        S['ranks'][train] = r
    # one seed-spread figure: the mean over configurations of the seed standard deviation of the test MAE
    for train in S['main']:
        sds = [S['main'][train][m]['mae']['std'] for m in C.CORE if m in S['main'][train] and S['main'][train][m]['n_seeds'] >= 2]
        if sds:
            S['main'][train]['_seed_spread'] = {'mean_std': float(np.mean(sds)), 'max_std': float(np.max(sds))}
    # collapsed runs (rule of PROTOCOL.md 2026-12-03 17:20: own-test MAE above twice the median over the seeds of its
    # configuration), the median, and the mean over the first three seeds, which were planned before seeds 3 and 4 were added
    S['collapse'] = {}
    for train in S['main']:
        for m in C.CORE + ['vgg19']:
            e = S['main'][train].get(m)
            if not e or m.startswith('_'):
                continue
            v = np.array(e['mae']['per_seed'], float)
            med = float(np.median(v))
            col = [i for i, x in enumerate(v) if len(v) > 1 and x > 2 * med]
            S['collapse'].setdefault(train, {})[m] = {
                'per_seed': v.tolist(), 'median': med, 'collapsed_seeds': col,
                'mean_first3': float(v[:3].mean()), 'std_first3': float(v[:3].std(ddof=1)) if len(v) >= 3 else 0.0,
                'mean_without_collapsed': float(np.delete(v, col).mean()) if col else float(v.mean()),
                'bias_per_seed': e['bias'].get('per_seed', []),
                'final_train_loss': [json.load(open(os.path.join(C.RESULTS, train, m, 's%d' % i, 'run.json')))['history'][-1]['train_loss']
                                     for i in range(len(v))]}
    # --- added after the internal review (PROTOCOL.md 2026-12-04 06:20) ---
    # (a) hierarchical bootstrap over seeds and images of the MAE difference to the best backbone on the own test set
    rng_h = np.random.default_rng(2026)
    S['tests_hier'] = {}
    for train in ('sha', 'shb'):
        best = S['tests'].get(train, {}).get(train, {}).get('best')
        if not best:
            continue
        A = {}
        for m in C.CORE:
            dirs = sorted(glob.glob(os.path.join(C.RESULTS, train, m, 's[0-9]')))
            if dirs:
                A[m] = errors(dirs, train)[0]
        out = {}
        nb, ni = A[best].shape
        for m in A:
            if m == best:
                continue
            ns = A[m].shape[0]
            d = np.empty(BOOT)
            for b in range(BOOT):
                im = rng_h.integers(0, ni, ni)
                sm, sb = rng_h.integers(0, ns, ns), rng_h.integers(0, nb, nb)
                d[b] = A[m][sm][:, im].mean() - A[best][sb][:, im].mean()
            obs = float(A[m].mean() - A[best].mean())
            out[m] = {'diff': obs, 'ci_low': float(np.percentile(d, 2.5)), 'ci_high': float(np.percentile(d, 97.5)),
                      'p_two_sided': float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
        out_nf = {}
        keep = {m: [i for i in range(A[m].shape[0]) if i not in S['collapse'][train][m]['collapsed_seeds']] for m in A}
        Ab = A[best][keep[best]]
        for m in A:
            if m == best:
                continue
            Am = A[m][keep[m]]
            d = np.empty(BOOT)
            for b_ in range(BOOT):
                im = rng_h.integers(0, ni, ni)
                d[b_] = Am[rng_h.integers(0, len(Am), len(Am))][:, im].mean() - Ab[rng_h.integers(0, len(Ab), len(Ab))][:, im].mean()
            out_nf[m] = {'diff': float(Am.mean() - Ab.mean()), 'ci_low': float(np.percentile(d, 2.5)), 'ci_high': float(np.percentile(d, 97.5)),
                         'n_seeds': len(Am)}
        S['tests_hier'][train] = {'best': best, 'vs_best': out, 'vs_best_without_failed': out_nf}
        f3 = {m: float(A[m][:3].mean()) for m in A}
        f5 = {m: float(A[m].mean()) for m in A}
        S['tests_hier'][train]['first3'] = {'best': min(f3, key=f3.get), 'mae': f3,
                                            'rank_rho_vs_five': spearman_exact([f3[m] for m in C.CORE], [f5[m] for m in C.CORE])['rho']}
    # (b) rank agreement with medians over seeds instead of means (robust to failed runs)
    S['ranks_median'] = {}
    for train in S['cross']:
        base = {m: float(np.median(S['main'][train][m]['mae']['per_seed'])) for m in C.CORE if m in S['main'].get(train, {})}
        r = {}
        for t in S['cross'][train]:
            ks = [m for m in base if m in S['cross'][train][t]]
            if len(ks) >= 5:
                r['cross_' + t] = dict(spearman_exact([base[m] for m in ks], [float(np.median(S['cross'][train][t][m]['mae']['per_seed'])) for m in ks]), models=ks)
        ks = [m for m in base if 'game3' in S['main'][train][m]]
        if len(ks) >= 5:
            r['game3'] = dict(spearman_exact([base[m] for m in ks], [float(np.median(S['main'][train][m]['game3']['per_seed'])) for m in ks]), models=ks)
        S['ranks_median'][train] = r
    # (c) sensitivity of the failure rule: other thresholds, a validation-only criterion, a CI for the rate, Part A against Part B
    sens = {}
    for train in ('sha', 'shb'):
        e = {}
        for thr in (1.5, 2.0, 3.0):
            e['x%.1f' % thr] = sum(1 for m in C.CORE for x in S['collapse'][train][m]['per_seed'] if x > thr * S['collapse'][train][m]['median'])
        nval = 0
        for m in C.CORE:
            for i in range(len(S['collapse'][train][m]['per_seed'])):
                h = json.load(open(os.path.join(C.RESULTS, train, m, 's%d' % i, 'run.json')))['history']
                v = [x['val_mae'] for x in h]
                nval += v[-1] > 2 * min(v)
        e['val_rule'] = nval
        e['n_runs'] = sum(len(S['collapse'][train][m]['per_seed']) for m in C.CORE)
        k, n = e['x2.0'], e['n_runs']
        e['rate_ci95'] = [float(stats.beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0, float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]
        sens[train] = e
    sens['fisher_p'] = float(stats.fisher_exact([[sens['sha']['x2.0'], sens['sha']['n_runs'] - sens['sha']['x2.0']],
                                                 [sens['shb']['x2.0'], sens['shb']['n_runs'] - sens['shb']['x2.0']]])[1])
    S['collapse_sensitivity'] = sens
    # (d) re-estimated statistics (bn_recal.py) for every main run
    S['bn_recal'] = {}
    for train in ('sha', 'shb'):
        for m in C.CORE:
            for i in range(5):
                f = os.path.join(C.RESULTS, train, m, 's%d' % i, 'bn_recal.json')
                if os.path.exists(f):
                    S['bn_recal'].setdefault(train, {}).setdefault(m, {})[str(i)] = json.load(open(f))
    # the frozen-statistics pilot (stopped after 11 runs, PROTOCOL.md 2026-12-03 18:48) and its diagnostic repetitions
    S['fbn_pilot'] = {'queue': [], 'diagnostic': []}
    for f in sorted(glob.glob(os.path.join(C.RESULTS, '*', '*_fbn', 's*', 'run.json'))):
        r = json.load(open(f))
        run = os.path.dirname(f)
        main_run = os.path.join(C.RESULTS, r['data'], r['model'], 's%d' % r['seed'], 'run.json')
        mv = json.load(open(main_run))['final_val_mae'] if os.path.exists(main_run) else None
        pr = os.path.join(run, 'pred_%s.npz' % r['data'])
        tm = None
        if os.path.exists(pr):
            z = np.load(pr)
            tm = float(np.abs(z['pred'] - z['gt']).mean())
        S['fbn_pilot']['queue'].append({'data': r['data'], 'model': r['model'], 'seed': r['seed'], 'lr': r['args']['lr'],
                                        'precision': r['args'].get('precision', 'fp16'), 'diverged': bool(r.get('diverged')),
                                        'diverged_at_step': r.get('diverged_at_step'), 'final_val_mae': r.get('final_val_mae'),
                                        'test_mae': tm, 'main_final_val_mae': mv})
    for f in sorted(glob.glob(os.path.join(C.ROOT, 'logs', 'diag_fbn', 'runs', '*', 's*', 'run.json'))):
        r = json.load(open(f))
        main_run = os.path.join(C.RESULTS, r['data'], r['model'], 's%d' % r['seed'], 'run.json')
        mv = json.load(open(main_run))['final_val_mae'] if os.path.exists(main_run) else None
        S['fbn_pilot']['diagnostic'].append({'data': r['data'], 'model': r['model'], 'seed': r['seed'], 'lr': r['args']['lr'],
                                             'precision': r['args'].get('precision', 'fp16'), 'diverged': bool(r.get('diverged')),
                                             'diverged_at_step': r.get('diverged_at_step'), 'final_val_mae': r.get('final_val_mae'),
                                             'main_final_val_mae': mv})
    # repetitions of the failed runs (run_review_extras.py): test MAE and the validation rule, per failed run and arithmetic
    S['repeats'] = {}
    for train in ('sha', 'shb'):
        for m in C.CORE:
            for sd in S['collapse'].get(train, {}).get(m, {}).get('collapsed_seeds', []):
                for tag in ('fp32', 'rerun'):
                    run = os.path.join(C.RESULTS, train, '%s_%s' % (m, tag), 's%d' % sd)
                    pr, rj = os.path.join(run, 'pred_%s.npz' % train), os.path.join(run, 'run.json')
                    if os.path.exists(pr) and os.path.exists(rj):
                        z = np.load(pr)
                        v = [h['val_mae'] for h in json.load(open(rj))['history']]
                        S['repeats'].setdefault(train, {}).setdefault(m, {}).setdefault(str(sd), {})[tag] = {
                            'test_mae': float(np.abs(z['pred'] - z['gt']).mean()), 'test_bias': float((z['pred'] - z['gt']).mean()),
                            'last_val': v[-1], 'min_val': min(v), 'val_flag': bool(v[-1] > 2 * min(v))}
    # the three times longer schedule (run_review_extras.py, tag long30k): test MAE, bias and the validation rule
    S['long_runs'] = {}
    for train in ('sha', 'shb'):
        for m in C.CORE:
            run = os.path.join(C.RESULTS, train, '%s_long30k' % m, 's0')
            pr, rj = os.path.join(run, 'pred_%s.npz' % train), os.path.join(run, 'run.json')
            if os.path.exists(pr) and os.path.exists(rj):
                z = np.load(pr)
                v = [h['val_mae'] for h in json.load(open(rj))['history']]
                S['long_runs'].setdefault(train, {})[m] = {'test_mae': float(np.abs(z['pred'] - z['gt']).mean()),
                                                         'test_bias': float((z['pred'] - z['gt']).mean()), 'last_val': v[-1], 'min_val': min(v),
                                                         'val_flag': bool(v[-1] > 2 * min(v))}
    # statistics-consistent fine-tuning (bn_finetune.py, rule of PROTOCOL.md 2026-12-04): every main run, before and after
    S['bnft'] = {}
    for train in ('sha', 'shb'):
        for m in C.CORE:
            vals = []
            for i in range(5):
                f = os.path.join(C.RESULTS, train, m, 's%d' % i, 'bnft_f32.json')
                if os.path.exists(f):
                    r = json.load(open(f))
                    S['bnft'].setdefault(train, {}).setdefault(m, {})[str(i)] = r
                    vals.append(r['test_mae'])
            if len(vals) == 5:
                S['bnft'][train][m]['_after'] = ms(vals)
    # review round 3 (PROTOCOL.md 2026-12-04 19:35): the control (normalization layers in training mode, tag ctrl) on every main
    # run, and the unchanged recipe (tag f32) on every held-out run that the pilot never saw; failed = test MAE above twice the
    # median of the five main seeds of the backbone on the same part
    S['bnft_ctrl'], S['bnft_heldout'] = {}, []
    for train in ('sha', 'shb'):
        for m in C.CORE:
            for i in range(5):
                f = os.path.join(C.RESULTS, train, m, 's%d' % i, 'bnft_ctrl.json')
                if os.path.exists(f):
                    S['bnft_ctrl'].setdefault(train, {}).setdefault(m, {})[str(i)] = json.load(open(f))
        for name in sorted(os.listdir(os.path.join(C.RESULTS, train))):
            m = next((c for c in sorted(C.CORE, key=len, reverse=True) if name.startswith(c + '_')), None)
            kind = name[len(m) + 1:] if m else ''
            if not kind.startswith(('grid', 'rerun', 'fp32', 'long30k')):
                continue
            for sd in sorted(os.listdir(os.path.join(C.RESULTS, train, name))):
                f = os.path.join(C.RESULTS, train, name, sd, 'bnft_f32.json')
                if os.path.exists(f):
                    r = json.load(open(f))
                    thr = 2 * S['collapse'][train][m]['median']
                    S['bnft_heldout'].append({'data': train, 'model': m, 'kind': kind, 'seed': int(sd[1:]), 'before': r['test_mae_before'],
                                              'after': r['test_mae'], 'val_before': r['val_mae_before'], 'val_after': r['val_mae'],
                                              'threshold': thr, 'failed_before': r['test_mae_before'] > thr, 'failed_after': r['test_mae'] > thr,
                                              'completed_steps': r['completed_steps'], 'bias_after': r['test_bias'],
                                              'near_zero': bool(kind.startswith('grid') and S['lr_grid'].get(train, {}).get(m, {}).get(kind[4:], {}).get('collapsed'))})
    # latency on the old laptop (EDGE_BENCH_FOR_LAPTOP/edge_bench.py, run by the researcher; copied to results/edge_laptop.json)
    f = os.path.join(C.RESULTS, 'edge_laptop.json')
    if os.path.exists(f):
        S['edge_laptop'] = json.load(open(f))
    # two further 8-bit recipes (int8_variants.py, added after the internal review)
    f = os.path.join(C.RESULTS, 'int8_variants.json')
    if os.path.exists(f):
        S['int8_variants'] = json.load(open(f))
    f = os.path.join(C.ROOT, 'logs', 'int8_variants_calib64_partial.json')       # the same recipes with 64 frames, where memory allowed
    if os.path.exists(f):
        S['int8_variants_calib64'] = json.load(open(f))
    # the laptop repetition (November 2026, other GPU and PyTorch build; record only, never mixed into the tables above)
    lap = os.path.join(C.ROOT, 'results_laptop_2026_11')
    if os.path.exists(os.path.join(lap, 'lr_choice.json')):
        lc, nc = json.load(open(os.path.join(lap, 'lr_choice.json'))), S['lr_choice'].get('sha', {})
        rep = {}
        for m in C.CORE + ['vgg19']:
            p_l, p_n = os.path.join(lap, 'sha', m, 's0', 'pred_sha.npz'), os.path.join(C.RESULTS, 'sha', m, 's0', 'pred_sha.npz')
            if m in lc and m in nc and os.path.exists(p_l) and os.path.exists(p_n):
                zl, zn = np.load(p_l), np.load(p_n)
                rep[m] = {'lr_laptop': lc[m]['lr'], 'lr_new': nc[m]['lr'], 'test_mae_laptop': float(np.abs(zl['pred'] - zl['gt']).mean()),
                          'test_mae_new': float(np.abs(zn['pred'] - zn['gt']).mean())}
        dev_l = None
        for m in rep:
            rj = os.path.join(lap, 'sha', m, 's0', 'run.json')
            if os.path.exists(rj):
                dev_l = json.load(open(rj)).get('device')
                break
        S['laptop_repeat'] = {'sha_seed0': rep, 'device': dev_l}
    try:
        import torch
        S['machine'] ={'torch': torch.__version__, 'python': platform.python_version(), 'os': platform.platform(),
                        'gpu': next((S['main'][t][m]['device'] for t in S['main'] for m in S['main'][t] if not m.startswith('_')), None)}
    except Exception:  # noqa: BLE001
        pass
    json.dump(S, open(os.path.join(C.RESULTS, 'summary.json'), 'w'), indent=1)
    for train in S['main']:
        print('== trained on', train)
        for m in ORDER:
            if m in S['main'][train]:
                e = S['main'][train][m]
                line = '  %-16s seeds %d  MAE %7.2f +- %5.2f  RMSE %7.2f' % (C.MODELS[m]['name'], e['n_seeds'], e['mae']['mean'], e['mae']['std'], e['rmse']['mean'])
                for t in S['cross'].get(train, {}):
                    if m in S['cross'][train][t]:
                        line += ' | %s %7.2f' % (t, S['cross'][train][t][m]['mae']['mean'])
                if m in S['corruption'].get(train, {}):
                    line += ' | corrupted %7.2f (RD %+.0f%%)' % (S['corruption'][train][m]['mc_mae']['mean'], S['corruption'][train][m]['rd']['mean'])
                if m in S['selection'].get(train, {}):
                    line += ' | val-selected %7.2f, test-selected %7.2f' % (S['selection'][train][m]['val_selected']['mean'],
                                                                            S['selection'][train][m]['oracle']['mean'])
                print(line)
    print('summary written')


if __name__ == '__main__':
    main()
