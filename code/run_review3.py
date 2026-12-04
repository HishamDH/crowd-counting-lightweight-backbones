"""Review round 3 (2026-12-04, PROTOCOL.md 19:35): the remedy on held-out runs, and the control with normalization in training mode."""
import os
import subprocess
import sys

import json

import common as C


def promoted(data):
    """Grid rate whose seed-1 run was copied to the main run: that grid run is a main run, not a held-out one."""
    f = os.path.join(C.RESULTS, 'promoted_shb.json' if data == 'shb' else 'promoted.json')
    return {m: v['lr'] for m, v in json.load(open(f)).items()} if os.path.exists(f) else {}


def held_out(data):
    out, prom = [], promoted(data)
    for name in sorted(os.listdir(os.path.join(C.RESULTS, data))):
        base = next((m for m in sorted(C.CORE, key=len, reverse=True) if name.startswith(m + '_')), None)
        kind = name[len(base) + 1:] if base else ''
        if not kind.startswith(('grid', 'rerun', 'fp32', 'long30k')):
            continue
        if kind == 'grid' + prom.get(base, '-'):
            continue
        for s in sorted(os.listdir(os.path.join(C.RESULTS, data, name))):
            if os.path.exists(os.path.join(C.RESULTS, data, name, s, 'last.pt')):
                out.append(os.path.join(C.RESULTS, data, name, s))
    return out


def main_runs(data):
    return [os.path.join(C.RESULTS, data, m, 's%d' % s) for s in range(5) for m in C.CORE]


def go(run, tag, extra):
    if not os.path.exists(os.path.join(run, 'bnft_%s.json' % tag)):
        subprocess.run([sys.executable, 'bn_finetune.py', '--run', run, '--fp32', '--tag', tag] + extra, check=False)


if __name__ == '__main__':
    for run in held_out('shb'):
        go(run, 'f32', [])
    for data in ('shb', 'sha'):
        for run in main_runs(data):
            go(run, 'ctrl', ['--bn-train'])
    for run in held_out('sha'):
        go(run, 'f32', [])
    print('REVIEW3 DONE', flush=True)
