"""Table of the learning-rate checks: lowest validation MAE of a run, and the mean of its last three validation steps."""
import json
import os

import numpy as np

import common as C
import plan

for m in plan.ALL:
    row = []
    for lr in plan.LRS:
        p = os.path.join(plan.rd(plan.LR_SET, m, 'lr' + lr, 0), 'run.json')
        if not os.path.exists(p):
            row.append('%s: -' % lr)
            continue
        h = json.load(open(p))['history']
        v = np.array([e['val_mae'] for e in h])
        row.append('%s: min %6.1f @%4d | last3 %6.1f | sd(last5) %5.1f' % (lr, v.min(), h[int(v.argmin())]['step'], v[-3:].mean(), v[-5:].std()))
    print('%-8s %s' % (m, '   '.join(row)))
