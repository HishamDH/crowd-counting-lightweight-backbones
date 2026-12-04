"""Statistics-consistent fine-tuning (bn_finetune.py, 1,000 steps, 32-bit, rate x 0.1) on every main run (2026-12-04)."""
import os
import subprocess
import sys

import common as C

for seed in range(5):
    for data in ('sha', 'shb'):
        for m in C.CORE:
            run = os.path.join(C.RESULTS, data, m, 's%d' % seed)
            if not os.path.exists(os.path.join(run, 'bnft_f32.json')):
                subprocess.run([sys.executable, 'bn_finetune.py', '--run', run, '--fp32', '--tag', 'f32'], check=False)
print('BNFT ALL DONE', flush=True)
