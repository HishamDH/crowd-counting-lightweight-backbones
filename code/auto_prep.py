"""Wait for each remaining download to finish, then unpack and prepare it, and write the sanity report. Runs unattended."""
import glob
import os
import subprocess
import sys
import time

import common as C

GIVES = {'qnrf': 'qnrf', 'jhu': 'jhu', 'hajjv2': 'hajj'}
for arc, ds in GIVES.items():
    d = os.path.join(C.RAW, arc)
    t0 = time.time()
    while not [f for f in glob.glob(os.path.join(d, '*')) if f.endswith(('.zip', '.rar'))]:
        if time.time() - t0 > 8 * 3600:
            print('gave up waiting for', arc, flush=True)
            break
        time.sleep(30)
    else:
        print(time.strftime('%H:%M'), 'archive of', arc, 'is complete', flush=True)
        r = subprocess.run([sys.executable, 'prep.py', arc], cwd=C.HERE)
        if r.returncode == 0:
            subprocess.run([sys.executable, 'check_data.py', ds], cwd=C.HERE)
        else:
            print('PREP FAILED for', arc, flush=True)
print('AUTO PREP DONE', flush=True)
