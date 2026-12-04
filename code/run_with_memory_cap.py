"""Run a command and stop it if its private memory passes a cap (added 2026-12-04 after a calibration run took over 100 GB).
Usage: python run_with_memory_cap.py <cap GB> <command ...>"""
import subprocess
import sys
import time

import psutil

cap = float(sys.argv[1]) * 2 ** 30
p = subprocess.Popen(sys.argv[2:])
ps = psutil.Process(p.pid)
while p.poll() is None:
    try:
        mem = sum(c.memory_info().private for c in [ps] + ps.children(recursive=True))
    except psutil.Error:
        mem = 0
    if mem > cap:
        for c in ps.children(recursive=True) + [ps]:
            try:
                c.kill()
            except psutil.Error:
                pass
        print('MEMORY CAP: stopped at %.1f GB' % (mem / 2 ** 30), flush=True)
        sys.exit(3)
    time.sleep(3)
sys.exit(p.returncode)
