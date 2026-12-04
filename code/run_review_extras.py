"""Runs added after the internal review of 2026-12-04 (PROTOCOL.md): one after another, each with a test on its own test set.

1. The four silently failed Part B runs repeated with the same seed and rate, once in 32-bit floating point (--precision fp32,
   tag fp32) and once again in 16-bit (tag rerun): is the failure tied to the arithmetic, to the seed, or to chance?
2. Three backbones trained three times longer (30,000 steps, validation every 1,500 steps, tag long30k) on both parts, first
   seed, at the rate of the main runs: does the ranking hold under a longer schedule?
"""
import json
import os
import subprocess
import sys

import common as C

LR = {d: json.load(open(os.path.join(C.RESULTS, 'lr_choice.json' if d == 'sha' else 'lr_choice_%s.json' % d))) for d in ('sha', 'shb')}
jobs = []
for m, seed in (('mnv4', 1), ('mnv3', 2), ('evit_b1', 3), ('evit_b1', 4)):
    for tag, extra in (('fp32', ['--precision', 'fp32']), ('rerun', [])):
        jobs.append(('shb', m, seed, tag, ['--steps', '10000', '--val-every', '500'] + extra))
for data in ('sha', 'shb'):
    for m in ('mnv2', 'fastvit', 'evit_b1'):
        jobs.append((data, m, 0, 'long30k', ['--steps', '30000', '--val-every', '1500']))
for data, m, seed, tag, extra in jobs:
    run = os.path.join(C.RESULTS, data, '%s_%s' % (m, tag), 's%d' % seed)
    if not os.path.exists(os.path.join(run, 'run.json')):
        print('>> train', data, m, seed, tag, flush=True)
        subprocess.run([sys.executable, 'train.py', '--data', data, '--model', m, '--seed', str(seed), '--lr', LR[data][m]['lr'], '--trace-test',
                        '--tag', tag] + extra, check=False)
    rj = os.path.join(run, 'run.json')
    if os.path.exists(rj) and not json.load(open(rj)).get('diverged') and not os.path.exists(os.path.join(run, 'pred_%s.npz' % data)):
        print('>> test', run, flush=True)
        subprocess.run([sys.executable, 'evaluate.py', '--run', run, '--targets', data], check=False)
print('REVIEW EXTRAS DONE', flush=True)
