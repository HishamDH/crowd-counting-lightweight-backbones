"""Extract a downloaded archive next to itself, into <archive folder>/x. Usage: python unpack.py <name> [<name> ...]

Names are the folders of _data/ (sht, mall, cc50, qnrf, jhu, hajjv2). zip files use Python; rar files use the tar program of Windows.
Archive members are written only inside the target folder.
"""
import glob
import os
import subprocess
import sys
import zipfile

import common as C

for name in sys.argv[1:]:
    d = os.path.join(C.RAW, name)
    out = os.path.join(d, 'x')
    if os.path.exists(os.path.join(out, 'UNPACKED')):
        print(name, 'already unpacked')
        continue
    os.makedirs(out, exist_ok=True)
    for arc in sorted(glob.glob(os.path.join(d, '*.zip')) + glob.glob(os.path.join(d, '*.rar'))):
        print('extracting', arc, flush=True)
        if arc.endswith('.zip'):
            with zipfile.ZipFile(arc) as z:
                root = os.path.realpath(out)
                for m in z.infolist():
                    target = os.path.realpath(os.path.join(out, m.filename))
                    assert target == root or target.startswith(root + os.sep), 'unsafe path in archive: ' + m.filename
                z.extractall(out)
        else:
            r = subprocess.run(['tar', '-xf', arc, '-C', out])
            assert r.returncode == 0, 'tar failed on ' + arc
    n = sum(len(f) for _, _, f in os.walk(out))
    open(os.path.join(out, 'UNPACKED'), 'w').write('%d files\n' % n)
    print(name, 'unpacked:', n, 'files', flush=True)
