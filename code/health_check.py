"""Health check of every finished training run (added 2026-12-03). Changes no result file; prints one line per suspicious run.

A run finishes "ok" in the queue even when the model it leaves is useless, so the queue log alone cannot show it. This script
reads run.json (and pred_<own>.npz when present) of every run under results/ and flags:
  - a last-step validation MAE more than twice the lowest validation MAE of the same run (unstable end of training);
  - a last-step own-test MAE more than twice the median over the seeds of the same configuration;
  - a signed own-test bias larger than half the mean annotated count;
  - a non-finite value.
Usage: python health_check.py            (exit code 0 always; the lines are for the person who monitors the queue)
"""
import glob
import json
import os

import numpy as np

import common as C

rows, flags = [], []
for f in sorted(glob.glob(os.path.join(C.RESULTS, '*', '*', 's*', 'run.json'))):
    run = os.path.dirname(f)
    train, cfg, seed = run.split(os.sep)[-3:]
    r = json.load(open(f))
    h = r.get('history') or []
    vals = [e['val_mae'] for e in h if 'val_mae' in e]
    last_val = r.get('final_val_mae', vals[-1] if vals else float('nan'))
    p = os.path.join(run, 'pred_%s.npz' % train)
    mae = bias = gt = None
    if os.path.exists(p):
        z = np.load(p)
        mae, bias, gt = float(np.abs(z['pred'] - z['gt']).mean()), float((z['pred'] - z['gt']).mean()), float(z['gt'].mean())
    rows.append(dict(run=os.path.join(train, cfg, seed), train=train, cfg=cfg, last_val=last_val, min_val=min(vals) if vals else None,
                     mae=mae, bias=bias, gt=gt))
groups = {}
for x in rows:
    if x['mae'] is not None:
        groups.setdefault((x['train'], x['cfg']), []).append(x['mae'])
for x in rows:
    why = []
    if not np.isfinite(x['last_val']):
        why.append('validation MAE not finite')
    elif x['min_val'] and x['last_val'] > 2 * x['min_val']:
        why.append('last validation MAE %.1f > 2 x lowest %.1f' % (x['last_val'], x['min_val']))
    if x['mae'] is not None:
        g = groups[(x['train'], x['cfg'])]
        if len(g) > 1 and x['mae'] > 2 * float(np.median(g)):
            why.append('test MAE %.1f > 2 x median of its seeds %.1f' % (x['mae'], float(np.median(g))))
        if abs(x['bias']) > 0.5 * x['gt']:
            why.append('bias %+.1f vs mean count %.1f' % (x['bias'], x['gt']))
    if why:
        flags.append('NOTICE %-28s %s' % (x['run'], '; '.join(why)))
print('%d runs checked, %d flagged' % (len(rows), len(flags)))
for l in flags:
    print(l)
