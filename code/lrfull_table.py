"""Check of the short learning-rate runs: validation error at the end of full-length runs, chosen rate against its neighbours.

Prints, per backbone, the mean validation MAE over the last three validation steps of each full-length run on Part A (seed 0),
and writes results/lrfull.json. Validation images only.
"""
import glob
import json
import os

import numpy as np

import common as C
import plan

out = {}
choice = json.load(open(plan.LR_CHOICE))
for m in C.MODELS:
    rows = {}
    main = os.path.join(plan.rd(plan.LR_SET, m, '', 0), 'run.json')
    if os.path.exists(main):
        h = json.load(open(main))['history']
        rows[choice[m]['lr']] = {'end_val_mae': float(np.mean([e['val_mae'] for e in h[-3:]])), 'last_half_val_mae': float(np.mean([e['val_mae'] for e in h[len(h) // 2:]])),
                                 'chosen': True}
    for p in sorted(glob.glob(os.path.join(C.RESULTS, plan.LR_SET, m + '_lrfull*', 's0', 'run.json'))):
        d = json.load(open(p))
        h = d['history']
        lr = d['tag'].replace('lrfull', '')
        rows[lr] = {'end_val_mae': float(np.mean([e['val_mae'] for e in h[-3:]])), 'last_half_val_mae': float(np.mean([e['val_mae'] for e in h[len(h) // 2:]])),
                    'chosen': False}
    if len(rows) > 1:
        best = min(rows, key=lambda k: rows[k]['end_val_mae'])
        out[m] = {'rates': rows, 'chosen': choice[m]['lr'], 'best_full_length': best, 'short_check_confirmed': best == choice[m]['lr']}
        print('%-8s chosen %s | %s | best at full length: %s %s' % (
            m, choice[m]['lr'], '  '.join('%s: %.1f (2nd half %.1f)' % (k, v['end_val_mae'], v['last_half_val_mae']) for k, v in sorted(rows.items(), key=lambda kv: float(kv[0]))),
            best, 'CONFIRMED' if best == choice[m]['lr'] else 'NOT CONFIRMED'))
json.dump(out, open(os.path.join(C.RESULTS, 'lrfull.json'), 'w'), indent=1)
