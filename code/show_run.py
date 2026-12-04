"""Print the history of runs. Usage: python show_run.py results/sha/mnv2/s0 [...]"""
import json
import os
import sys

import common as C

for run in sys.argv[1:]:
    d = json.load(open(os.path.join(run if os.path.isabs(run) else os.path.join(C.ROOT, run), 'run.json')))
    print('==', run, '| lr', d['args']['lr'], '| best step', d['best_step'], '| best val MAE %.2f' % d['best_val_mae'], '| %.1f min' % (d['train_seconds'] / 60))
    for h in d['history']:
        print('  step %6d  loss %8.2f  val %7.2f / %7.2f' % (h['step'], h['train_loss'], h['val_mae'], h['val_rmse'])
              + ('   test %7.2f / %7.2f' % (h['test_mae'], h['test_rmse']) if 'test_mae' in h else ''))
