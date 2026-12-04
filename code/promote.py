"""After the learning-rate choice on one training dataset: make the full-length run with the chosen rate the main run of each core backbone (seed 0).

Usage: python promote.py [sha|shb]

For a backbone whose chosen rate differs from the rate of its present main run, the present main run is moved to its place in the
grid (results/<dataset>/<model>_grid<rate>/s0, with the tests it already has) and the grid run with the chosen rate is copied to
results/<dataset>/<model>/s0. No run is deleted. Writes results/promoted.json (Part A) or results/promoted_<dataset>.json.
"""
import json
import os
import shutil
import sys

import common as C
import plan

data = sys.argv[1] if len(sys.argv) > 1 else plan.LR_SET
assert data in plan.LR_SETS, data
choice = json.load(open(plan.lr_choice_file(data)))
log = {}
for m in C.CORE:
    lr = choice[m]['lr']
    main = plan.rd(data, m, '', 0)
    info = json.load(open(os.path.join(main, 'run.json'))) if os.path.exists(os.path.join(main, 'run.json')) else None
    if info is not None and plan.same_lr(info['args']['lr'], lr):
        log[m] = {'lr': lr, 'action': 'the main run already has the chosen rate'}
        continue
    src = plan.rd(data, m, 'grid' + lr, 0)
    assert os.path.exists(os.path.join(src, 'last.pt')) and os.path.exists(os.path.join(src, 'trace_test.npz')), src
    if info is not None:
        old = next(k for k in plan.LRS if plan.same_lr(k, info['args']['lr']))
        dst_old = plan.rd(data, m, 'grid' + old, 0)
        if os.path.exists(os.path.join(dst_old, 'run.json')):
            # the present main run is itself a copy of that grid run (an earlier promotion): keep the tests it has gained, drop the copy
            for f in os.listdir(main):
                if not os.path.exists(os.path.join(dst_old, f)):
                    shutil.copy2(os.path.join(main, f), os.path.join(dst_old, f))
            shutil.rmtree(main)
        else:
            os.makedirs(os.path.dirname(dst_old), exist_ok=True)
            shutil.move(main, dst_old)
            j = json.load(open(os.path.join(dst_old, 'run.json')))
            j['tag'], j['note'] = 'grid' + old, 'earlier main run, moved to the grid after the full-length choice'
            json.dump(j, open(os.path.join(dst_old, 'run.json'), 'w'), indent=1)
    elif os.path.isdir(main):
        assert not os.listdir(main), 'unfinished main run folder is not empty: %s' % main
        os.rmdir(main)
    shutil.copytree(src, main)
    j = json.load(open(os.path.join(main, 'run.json')))
    j['tag'], j['promoted_from'] = '', os.path.relpath(src, C.RESULTS)
    j['args']['tag'] = ''
    json.dump(j, open(os.path.join(main, 'run.json'), 'w'), indent=1)
    log[m] = {'lr': lr, 'action': 'grid run copied to the main run', 'previous_main_rate': None if info is None else old}
    print('%-4s %-8s main run is now the grid run with rate %s' % (data, m, lr), flush=True)
json.dump(log, open(plan.promoted_file(data), 'w'), indent=1)
print('PROMOTION DONE', data, json.dumps({m: v['action'] for m, v in log.items()}, indent=1))
