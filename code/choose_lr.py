"""Write the learning-rate choice of one training dataset from its full-length grid (validation images only; see plan.choose_lr).

Usage: python choose_lr.py [sha|shb]      -> results/lr_choice.json (Part A) or results/lr_choice_<dataset>.json
"""
import json
import sys

import plan

data = sys.argv[1] if len(sys.argv) > 1 else plan.LR_SET
assert data in plan.LR_SETS, data
choice, missing = plan.choose_lr(data)
if missing:
    raise SystemExit('the full-length grid on %s is incomplete for: %s' % (data, missing))
json.dump(choice, open(plan.lr_choice_file(data), 'w'), indent=1)
for m, v in choice.items():
    print('%-4s %-8s lr %s (short check on Part A: %s)   %s' % (data, m, v['lr'], v['short_check_pick'], {k: round(c['val_mae'], 1) for k, c in v['candidates'].items()}))
