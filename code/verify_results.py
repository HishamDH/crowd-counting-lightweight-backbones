"""Independent checks of the data and the result files (does not import analyze.py).

1. Data: split sizes and head totals equal the published ones; train, validation and test images are disjoint; the validation
   images are the documented random 10% of the official training images; byte-identical images shared by a training set and a
   test set are listed.
2. Every final run: the tests use the weights after the last step; the stored test predictions cover the test images once and
   in order; the predictions recorded during training at the last step equal the ones of the reloaded weights; the step with the
   lowest validation MAE is recorded correctly.
3. The numbers in summary.json equal the ones recomputed here from the prediction files.
4. The learning rates follow the validation error.
Prints PASS or FAIL per check and exits with code 1 on any failure.
"""
import glob
import json
import os
import sys

import numpy as np

import common as C

fails = 0
PUBLISHED = {'sha': (300, 182, 241677), 'shb': (400, 316, 88488), 'qnrf': (1201, 334, 1251642), 'cc50': (0, 50, 63974)}


def check(name, ok, detail=''):
    global fails
    print('%-4s %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)
    fails += 0 if ok else 1


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ------------------------------------------------------------------ 1. data
man = {}
for name in ('sha', 'shb', 'qnrf', 'jhu', 'mall', 'cc50', 'hajj'):
    p = os.path.join(C.DATA, name, 'manifest.json')
    if os.path.exists(p):
        man[name] = json.load(open(p, encoding='utf-8'))['items']
for name, recs in man.items():
    ids = [r['id'] for r in recs]
    split = {s: [r for r in recs if r['split'] == s] for s in {r['split'] for r in recs}}
    check('%-5s ids are unique' % name, len(set(ids)) == len(ids), '%d images' % len(ids))
    if name in PUBLISHED:
        n_tr, n_te, heads = PUBLISHED[name]
        got = (len(split.get('train', [])) + len(split.get('val', [])), len(split.get('test', [])), sum(r['n'] for r in recs))
        check('%-5s official split sizes and head total' % name, got == (n_tr, n_te, heads), str(got))
    if 'val' in split:
        tr = sorted(r['id'] for r in recs if r['split'] in ('train', 'val'))
        rng = np.random.default_rng(C.SPLIT_SEED)
        want = set(np.array(tr)[rng.permutation(len(tr))[:int(round(C.VAL_FRACTION * len(tr)))]].tolist())
        check('%-5s validation images are the documented random draw' % name, want == {r['id'] for r in split['val']}, '%d of %d' % (len(want), len(tr)))
        check('%-5s test ids come from the official test folder only' % name, all(r['id'].startswith('test_') for r in split['test'])
              and not any(r['id'].startswith('test_') for r in split['train'] + split['val']))
    for r in recs[:: max(1, len(recs) // 25)]:          # spot check of stored points against the manifest
        pts = np.load(os.path.join(C.DATA, name, 'points', r['id'] + '.npy'))
        if not r.get('count_only') and len(pts) != r['n']:
            check('%-5s stored points match the manifest (%s)' % (name, r['id']), False)
            break
    else:
        check('%-5s stored points match the manifest (spot check)' % name, True)
for a in [n for n in man if any(r['split'] == 'train' for r in man[n])]:
    tr = {r['sha1']: r['id'] for r in man[a] if r['split'] in ('train', 'val')}
    for b in man:
        te = {r['sha1']: r['id'] for r in man[b] if r['split'] == 'test'}
        both = sorted(set(tr) & set(te))
        print('INFO byte-identical images, %s train/val vs %s test: %d %s' % (a, b, len(both), [(tr[s], te[s]) for s in both][:5]))

# ------------------------------------------------------------------ 2. runs
S = json.load(open(os.path.join(C.RESULTS, 'summary.json')))
RUNS = {}
for train in ('sha', 'shb', 'qnrf'):
    for d in sorted(glob.glob(os.path.join(C.RESULTS, train, '*', 's[0-9]'))):
        cfg = os.path.basename(os.path.dirname(d))
        if not (os.path.exists(os.path.join(d, 'run.json')) and os.path.exists(os.path.join(d, 'pred_%s.npz' % train))):
            continue
        info = json.load(open(os.path.join(d, 'run.json')))
        ok = True
        h = info['history']
        pick = min(h, key=lambda e: (e['val_mae'], e['val_rmse']))
        ok &= pick['step'] == info['best_step'] and close(pick['val_mae'], info['best_val_mae'])
        test = [r for r in man[train] if r['split'] == 'test'][:C.LIMIT or None]          # C.LIMIT is set in dry runs only
        z = np.load(os.path.join(d, 'pred_%s.npz' % train))
        ok &= list(z['ids']) == [r['id'] for r in test] and np.array_equal(z['gt'], np.array([r['n'] for r in test], float))
        detail = ''
        ok &= info['final_step'] == h[-1]['step'] == info['args']['steps'] and close(info['final_val_mae'], h[-1]['val_mae'])
        if os.path.exists(os.path.join(d, 'trace_test.npz')):
            t = np.load(os.path.join(d, 'trace_test.npz'))
            row = t['pred'][-1]          # the tests use the weights after the last step
            dmax = float(np.abs(row - z['pred']).max())
            ok &= list(t['ids']) == list(z['ids']) and int(t['steps'][-1]) == info['final_step'] and dmax <= 0.05 + 1e-3 * float(np.abs(z['pred']).max())
            detail = 'largest difference between the prediction recorded at the last step and that of the reloaded weights %.4f' % dmax
        for f in glob.glob(os.path.join(d, 'pred_*.npz')):
            tname = os.path.basename(f)[5:-4]
            if tname in man:
                q = np.load(f)
                tt = [r for r in man[tname] if r['split'] == 'test'][:C.LIMIT or None]
                ok &= list(q['ids']) == [r['id'] for r in tt] and bool(np.all(np.isfinite(q['pred'])))
                if 'pred_cells' in q.files:          # cell counts for GAME: they must add up to the image counts
                    ok &= np.array_equal(q['gt_cells'].sum(axis=(1, 2)), q['gt'].astype(np.int64))
                    ok &= float(np.abs(q['pred_cells'].sum(axis=(1, 2)) - q['pred']).max()) <= 0.05 + 1e-3 * float(np.abs(q['pred']).max())
        check('run %-28s last-step weights tested, predictions complete' % os.path.relpath(d, C.RESULTS), ok, detail)
        RUNS.setdefault((train, cfg), []).append(d)

# ------------------------------------------------------------------ 3. summary numbers
for (train, cfg), dirs in sorted(RUNS.items()):
    sec = S['main'] if cfg in C.MODELS else S['variants']
    e = sec.get(train, {}).get(cfg)
    if e is None:
        check('summary has %s/%s' % (train, cfg), False)
        continue
    mae, rmse = [], []
    for d in dirs:
        z = np.load(os.path.join(d, 'pred_%s.npz' % train))
        mae.append(np.abs(z['pred'] - z['gt']).mean())
        rmse.append(np.sqrt(((z['pred'] - z['gt']) ** 2).mean()))
    ok = close(np.mean(mae), e['mae']['mean']) and close(np.mean(rmse), e['rmse']['mean']) and e['n_seeds'] == len(dirs)
    ok &= len(dirs) < 2 or close(np.std(mae, ddof=1), e['mae']['std'])
    detail = 'MAE %.2f +- %.2f over %d seeds' % (np.mean(mae), np.std(mae, ddof=1) if len(mae) > 1 else 0, len(dirs))
    if 'game1' in e:          # GAME(1) recomputed image by image from the cells; GAME can only grow with the level, and GAME(0) is the MAE
        g1 = []
        for d in dirs:
            z = np.load(os.path.join(d, 'pred_%s.npz' % train))
            pc, gc = z['pred_cells'].astype(float), z['gt_cells'].astype(float)
            g1.append(np.mean([np.abs(pc[i].reshape(2, 4, 2, 4).sum(axis=(1, 3)) - gc[i].reshape(2, 4, 2, 4).sum(axis=(1, 3))).sum() for i in range(len(pc))]))
        ok &= close(np.mean(g1), e['game1']['mean'], 1e-5) and e['mae']['mean'] - 0.06 <= e['game1']['mean'] <= e['game2']['mean'] <= e['game3']['mean']
        detail += '; GAME(1) %.2f' % np.mean(g1)
    for t, tab in S['cross'].get(train, {}).items():
        if cfg in tab:
            v = [np.abs(np.load(os.path.join(d, 'pred_%s.npz' % t))['pred'] - np.load(os.path.join(d, 'pred_%s.npz' % t))['gt']).mean() for d in dirs]
            ok &= close(np.mean(v), tab[cfg]['mae']['mean'])
    c = S['corruption'].get(train, {}).get(cfg)
    if c is not None:
        v, rd = [], []
        for d, m in zip(dirs, mae):
            z = np.load(os.path.join(d, 'corrupt_%s.npz' % train))
            v.append(np.abs(z['pred'] - z['gt'][None]).mean())
            rd.append(100 * (v[-1] - m) / m)
            ok &= z['pred'].shape == (len(C.CONDITIONS), len(z['gt']))
        ok &= close(np.mean(v), c['mc_mae']['mean']) and close(np.mean(rd), c['rd']['mean'])
        detail += '; corrupted %.2f' % np.mean(v)
    s = S['selection'].get(train, {}).get(cfg)
    if s is not None:
        orc, vs = [], []
        for d in dirs:
            t = np.load(os.path.join(d, 'trace_test.npz'))
            curve = np.abs(t['pred'] - t['gt'][None]).mean(axis=1)
            val = [e['val_mae'] for e in json.load(open(os.path.join(d, 'run.json')))['history']]
            orc.append(curve.min())
            vs.append(curve[int(np.argmin(val))])
        ok &= close(np.mean(orc), s['oracle']['mean']) and close(np.mean(vs), s['val_selected']['mean']) and np.mean(orc) <= np.mean(mae) + 0.05
        ok &= abs(s['final']['mean'] - np.mean(mae)) <= 0.05 + 1e-3 * np.mean(mae)
        detail += '; validation-selected checkpoint %.2f; lowest test MAE over checkpoints %.2f' % (np.mean(vs), np.mean(orc))
    check('summary %-5s %-18s' % (train, cfg), ok, detail)

# ------------------------------------------------------------------ 4. learning rates
# One choice per training dataset (PROTOCOL.md, 2026-11-17): results/lr_choice.json for Part A, results/lr_choice_shb.json for Part B.
GRID_RATES = ['3e-5', '1e-4', '3e-4', '1e-3', '3e-3', '1e-2']
for data, fname in (('sha', 'lr_choice.json'), ('shb', 'lr_choice_shb.json')):
    p = os.path.join(C.RESULTS, fname)
    if not os.path.exists(p):
        continue
    for m, v in json.load(open(p)).items():
        # recomputed here from the validation histories: mean validation MAE of the last three validation steps of each run.
        # Core backbones: full-length runs on the dataset itself (the main run for its own rate, results/<dataset>/<model>_grid<rate>/s0
        # for the others); VGG-19 (reference): its short runs on Part A, for both datasets.
        end = {}
        for k in v['candidates']:
            if v['rule'] == 'full-length runs':
                main = os.path.join(C.RESULTS, data, m, 's0', 'run.json')
                jm = json.load(open(main)) if os.path.exists(main) else None
                src = main if jm is not None and abs(float(jm['args']['lr']) - float(k)) < 1e-12 else os.path.join(C.RESULTS, data, '%s_grid%s' % (m, k), 's0', 'run.json')
            else:
                src = os.path.join(C.RESULTS, 'sha', '%s_lr%s' % (m, k), 's0', 'run.json')
            j = json.load(open(src))
            hh = j['history']
            full = j['args']['steps'] == (10000 if v['rule'] == 'full-length runs' else 2000)
            end[k] = float(np.mean([e['val_mae'] for e in hh[-3:]])) if (len(hh) >= 3 and not j.get('diverged') and full) else float('nan')
        finite = {k: e for k, e in end.items() if np.isfinite(e)}
        pick = min(finite, key=finite.get)
        stored = all(close(end[k], c['val_mae']) for k, c in v['candidates'].items() if np.isfinite(end[k]))
        whole_grid = v['rule'] != 'full-length runs' or sorted(v['candidates'], key=float) == GRID_RATES
        used = all(abs(float(json.load(open(os.path.join(d, 'run.json')))['args']['lr']) - float(v['lr'])) < 1e-12
                   for (tr, cfg), dirs in RUNS.items() if cfg == m and tr == data for d in dirs)
        check('learning rate of %-8s on %s follows the validation error (%s) and is the one used in its runs' % (m, data, v['rule']),
              pick == v['lr'] and stored and used and whole_grid, '%s %s' % (v['lr'], {k: round(e, 1) for k, e in end.items()}))
# ------------------------------------------------------------------ 5. collapsed runs and the statistics diagnosis (added 2026-12-04)
# Recomputed here from the prediction files and the per-run json files, not from the analysis code.
if 'collapse' in S:
    for train in ('sha', 'shb'):
        for m, e in S['collapse'].get(train, {}).items():
            maes = []
            for i in range(len(e['per_seed'])):
                z = np.load(os.path.join(C.RESULTS, train, m, 's%d' % i, 'pred_%s.npz' % train))
                maes.append(float(np.abs(z['pred'] - z['gt']).mean()))
            med = float(np.median(maes))
            col = [i for i, x in enumerate(maes) if x > 2 * med]
            check('collapse %-3s %-8s per-seed MAE, median and collapsed seeds recomputed' % (train, m),
                  all(close(a, b, 1e-6) for a, b in zip(maes, e['per_seed'])) and close(med, e['median']) and col == e['collapsed_seeds'],
                  '%s collapsed %s' % (['%.1f' % x for x in maes], [i + 1 for i in col]))
if 'bn_modes' in S:
    n = bad = 0
    for train in ('sha', 'shb'):
        for m in S['bn_modes'].get(train, {}):
            for s, e in S['bn_modes'][train][m].items():
                z = np.load(os.path.join(C.RESULTS, train, m, 's%s' % s, 'pred_%s.npz' % train))
                rep = float(np.abs(z['pred'] - z['gt']).mean())
                n += 1
                bad += abs(e['stored']['mae'] - rep) >= 0.05
    check('bn_modes: the "stored" mode reproduces the reported test MAE of every run (within 0.05 people)', bad == 0, '%d runs, %d differ' % (n, bad))
if 'bn_recal' in S:
    n = bad = 0
    for train in ('sha', 'shb'):
        for m in S['bn_recal'].get(train, {}):
            for s, e in S['bn_recal'][train][m].items():
                z = np.load(os.path.join(C.RESULTS, train, m, 's%s' % s, 'pred_%s.npz' % train))
                n += 1
                bad += abs(e['stored']['test_mae'] - float(np.abs(z['pred'] - z['gt']).mean())) >= 0.05
    check('bn_recal: the stored-statistics score reproduces the reported test MAE of every run (within 0.05 people)', bad == 0, '%d runs, %d differ' % (n, bad))
if 'collapse_sensitivity' in S:
    for train in ('sha', 'shb'):
        nval = 0
        for m, e in S['collapse'][train].items():
            if m not in C.CORE:
                continue
            for i in range(len(e['per_seed'])):
                v = [h['val_mae'] for h in json.load(open(os.path.join(C.RESULTS, train, m, 's%d' % i, 'run.json')))['history']]
                nval += v[-1] > 2 * min(v)
        check('failure rule on validation images only, %s: count recomputed' % train, nval == S['collapse_sensitivity'][train]['val_rule'], str(nval))
if 'fbn_pilot' in S:
    runs = sorted(glob.glob(os.path.join(C.RESULTS, '*', '*_fbn', 's*', 'run.json')))
    div = sum(1 for f in runs if json.load(open(f)).get('diverged'))
    q = S['fbn_pilot']['queue']
    check('frozen-statistics pilot: number of runs and of diverged runs', len(q) == len(runs) and sum(r['diverged'] for r in q) == div,
          '%d runs, %d diverged' % (len(runs), div))

# review round 3: the fine-tuning on held-out runs, recomputed from its stored predictions and the main-seed medians
if S.get('bnft_heldout'):
    ok, n, nfb, nfa = True, 0, 0, 0
    for e in S['bnft_heldout']:
        d = glob.glob(os.path.join(C.RESULTS, e['data'], e['model'] + '_' + e['kind'], 's%d' % e['seed'], 'pred_%s_bnft_f32.npz' % e['data']))
        if len(d) != 1:
            ok = False
            continue
        z = np.load(d[0])
        after = float(np.abs(z['pred'] - z['gt']).mean())
        main = [float(np.abs(np.load(os.path.join(C.RESULTS, e['data'], e['model'], 's%d' % i, 'pred_%s.npz' % e['data']))['pred']
                             - np.load(os.path.join(C.RESULTS, e['data'], e['model'], 's%d' % i, 'pred_%s.npz' % e['data']))['gt']).mean()) for i in range(5)]
        thr = 2 * float(np.median(main))
        ok &= close(after, e['after'], 1e-6) and close(thr, e['threshold'], 1e-6) and (after > thr) == e['failed_after'] and (e['before'] > thr) == e['failed_before']
        n += 1
        nfb += e['failed_before']
        nfa += e['failed_after']
    check('fine-tuning of the held-out runs: test MAE after, thresholds and failure flags recomputed', ok, '%d runs, %d failed before, %d after' % (n, nfb, nfa))
if S.get('bnft_ctrl'):
    ok, n = True, 0
    for tr, ms_ in S['bnft_ctrl'].items():
        for m, seeds in ms_.items():
            for sd, r in seeds.items():
                z = np.load(os.path.join(C.RESULTS, tr, m, 's%s' % sd, 'pred_%s_bnft_ctrl.npz' % tr))
                ok &= close(float(np.abs(z['pred'] - z['gt']).mean()), r['test_mae'], 1e-6)
                n += 1
    check('control of the fine-tuning: test MAE recomputed from the stored predictions', ok, '%d runs' % n)

print('RESULT:', 'ALL CHECKS PASSED' if fails == 0 else '%d CHECK(S) FAILED' % fails)
sys.exit(1 if fails else 0)
