"""Unpack downloaded archives and convert them to the common layout. Usage: python prep.py <archive name> [...]

Archive names (folders of _data/) and the datasets they give: sht -> sha, shb; mall; cc50; qnrf; jhu; hajjv2 -> hajj.
"""
import os
import subprocess
import sys

import common as C

GIVES = {'sht': ['sha', 'shb'], 'mall': ['mall'], 'cc50': ['cc50'], 'qnrf': ['qnrf'], 'jhu': ['jhu'], 'hajjv2': ['hajj']}
for arc in sys.argv[1:]:
    steps = [[sys.executable, 'unpack.py', arc]]
    for ds in GIVES[arc]:
        if not os.path.exists(os.path.join(C.DATA, ds, 'manifest.json')):
            steps.append([sys.executable, 'prepare_data.py', ds, os.path.join(C.RAW, arc, 'x')])
    for s in steps:
        print('>>', ' '.join(s[1:]), flush=True)
        if subprocess.run(s, cwd=C.HERE).returncode:
            print('STEP FAILED', flush=True)
            sys.exit(1)
print('PREP DONE', ' '.join(sys.argv[1:]), flush=True)
