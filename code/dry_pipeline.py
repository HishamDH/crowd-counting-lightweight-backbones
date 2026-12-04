"""Dry run of the whole pipeline on the CPU with real images: a few steps, a few images, a scratch results folder.

It checks that train, evaluate, analyze and verify_results work together before the GPU hours are spent. Not an experiment:
the numbers it prints are meaningless. Output folder: _dry/results (deleted at the start).
"""
import os
import shutil
import subprocess
import sys

import common as C

scratch = os.path.join(C.ROOT, '_dry', 'results')
shutil.rmtree(scratch, ignore_errors=True)
env = dict(os.environ, CROWD_RESULTS=scratch, CROWD_DRY_LIMIT='5')
py = sys.executable
steps = []
for m in ('mnv2', 'mnv4', 'evit_b1'):
    for seed in (0, 1):
        run = os.path.join(scratch, 'sha', m, 's%d' % seed)
        steps.append([py, 'train.py', '--data', 'sha', '--model', m, '--seed', str(seed), '--steps', '8', '--val-every', '4', '--bs', '2', '--warmup', '2',
                      '--cpu', '--trace-test'])
        steps.append([py, 'evaluate.py', '--run', run, '--targets', 'sha,shb,mall,cc50', '--corrupt', 'sha', '--cpu'])
steps += [[py, 'analyze.py'], [py, 'verify_results.py']]
for s in steps:
    print('>>', ' '.join(a if not os.path.isabs(a) else os.path.relpath(a, C.ROOT) for a in s[1:]), flush=True)
    r = subprocess.run(s, cwd=C.HERE, env=env)
    if r.returncode:
        print('STEP FAILED (exit %d)' % r.returncode, flush=True)
        sys.exit(1)
print('DRY PIPELINE OK', flush=True)
