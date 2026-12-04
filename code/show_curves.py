"""Print, for every finished run of one training set, the validation MAE and the test MAE (trace) at each validation step, with the signed test error.

Usage: python show_curves.py shb [seed]
"""
import glob
import json
import os
import sys

import numpy as np

import common as C

train = sys.argv[1]
seed = sys.argv[2] if len(sys.argv) > 2 else '0'
for d in sorted(glob.glob(os.path.join(C.RESULTS, train, '*', 's' + seed))):
    p = os.path.join(d, 'run.json')
    if not os.path.exists(p):
        continue
    j = json.load(open(p))
    h = j['history']
    line = '%-22s lr %-5s%s' % (os.path.basename(os.path.dirname(d)), j['args']['lr'], ' DIVERGED' if j.get('diverged') else '')
    print(line)
    print('   step      ' + ' '.join('%6d' % (e['step'] // 100) for e in h))
    print('   val MAE   ' + ' '.join('%6.1f' % e['val_mae'] for e in h))
    if 'loss' in h[0]:
        print('   loss      ' + ' '.join('%6.2f' % e['loss'] for e in h))
    t = os.path.join(d, 'trace_test.npz')
    if os.path.exists(t):
        z = np.load(t)
        err = z['pred'] - z['gt'][None]
        print('   test MAE  ' + ' '.join('%6.1f' % v for v in np.abs(err).mean(axis=1)))
        print('   test bias ' + ' '.join('%6.1f' % v for v in err.mean(axis=1)))
        print('   mean pred ' + ' '.join('%6.1f' % v for v in z['pred'].mean(axis=1)), '| mean gt %.1f' % z['gt'].mean())
