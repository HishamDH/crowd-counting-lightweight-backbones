"""End-to-end dry run on the CPU with the synthetic dataset: train briefly, test, corrupt, measure cost. Not an experiment.

The synthetic task (count bright blobs) is easy, so the run must end with a small validation error; a large one means a bug.
"""
import json
import os
import shutil
import subprocess
import sys

import common as C

py = sys.executable
shutil.rmtree(os.path.join(C.RESULTS, 'synth'), ignore_errors=True)
run = os.path.join(C.RESULTS, 'synth', 'mnv3_dry', 's0')
steps = [
    [py, 'selftest.py', 'synth-only'],
    [py, 'train.py', '--data', 'synth', '--model', 'mnv3', '--steps', '300', '--val-every', '50', '--bs', '4', '--lr', '3e-4', '--warmup', '20', '--cpu', '--tag', 'dry'],
    [py, 'train.py', '--data', 'synth', '--model', 'mnv3', '--steps', '100', '--val-every', '50', '--bs', '4', '--lr', '3e-4', '--loss', 'mse', '--aug', 'robust', '--cpu',
     '--tag', 'dry_mse', '--warmup', '10'],
    [py, 'evaluate.py', '--run', run, '--targets', 'synth', '--corrupt', 'synth', '--cpu'],
    [py, 'efficiency.py', '--data', 'synth', '--height', '480', '--width', '640', '--models', 'mnv3', '--quick', '--calib', '8'],
]
for s in steps:
    print('>>', ' '.join(s[1:]), flush=True)
    if s[1] == 'efficiency.py':      # the cost script reads results/<data>/<model>/s0
        dst = os.path.join(C.RESULTS, 'synth', 'mnv3', 's0')
        shutil.copytree(run, dst, dirs_exist_ok=True)
    r = subprocess.run(s, cwd=C.HERE)
    if r.returncode:
        print('STEP FAILED', flush=True)
        sys.exit(1)
best = json.load(open(os.path.join(run, 'run.json')))['best_val_mae']
print('DRY RUN OK' if best < 10 else 'DRY RUN SUSPICIOUS', 'best validation MAE %.2f' % best, flush=True)
