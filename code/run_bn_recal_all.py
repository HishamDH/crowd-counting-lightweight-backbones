"""Run bn_recal.py on every main run (eight backbones, both parts, five seeds), one after another (2026-12-04)."""
import os
import subprocess
import sys

import common as C

for seed in range(5):
    for data in ('sha', 'shb'):
        for m in C.CORE:
            run = os.path.join(C.RESULTS, data, m, 's%d' % seed)
            if not os.path.exists(os.path.join(run, 'bn_recal.json')):
                subprocess.run([sys.executable, 'bn_recal.py', '--run', run], check=False)
print('BN_RECAL ALL DONE', flush=True)
