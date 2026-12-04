"""Estimate when the queue ends, from the durations measured so far (logs/queue.log) and the remaining steps of plan.py.

A step that has not run yet for a backbone and dataset takes the measured time of the same backbone on the other dataset
(evaluations on Part B are scaled by the larger corrupted test set), or else a rough estimate from its learning-rate check.
"""
import datetime
import os
import re

import common as C
import plan

dur = {}          # (script, data, model, tag) -> minutes, the last measured value
cur = None
for ln in open(os.path.join(C.LOGS, 'queue.log'), encoding='utf-8', errors='ignore'):
    m = re.match(r'\d\d:\d\d >> (\S+) (.*)', ln)
    if m:
        cur = (m.group(1), m.group(2))
    k = re.match(r'\s+ok, ([\d.]+) min', ln)
    if k and cur:
        a = cur[1].split()

        def opt(name, a=a):
            return a[a.index(name) + 1] if name in a else ''
        if cur[0] == 'train.py':
            key = ('train', opt('--data'), opt('--model'), opt('--tag'), opt('--steps'))
        elif cur[0] == 'evaluate.py':
            p = opt('--run').replace('/', '\\').split('\\')
            key = ('eval', p[-3], p[-2], '', '')
        else:
            key = (cur[0], '', '', '', '')
        dur[key] = float(k.group(1))
        cur = None
ROUGH_TRAIN = {'mvit_s': 54, 'evit_b1': 30, 'fastvit': 33, 'vgg19': 80}      # minutes for 10,000 steps, from five times the 2,000-step check
ROUGH_EVAL = {'mvit_s': 45, 'evit_b1': 20, 'fastvit': 22, 'vgg19': 60}


def estimate(args):
    s = args[0]
    a = args

    def opt(name):
        return a[a.index(name) + 1] if name in a else ''
    if s == 'train.py':
        m, d = opt('--model'), opt('--data')
        for dd in (d, 'sha', 'shb'):
            for key, v in dur.items():
                if key[0] == 'train' and key[1] == dd and key[2] == m and key[4] == opt('--steps') and (('lr' in key[3] and 'full' not in key[3]) == False):
                    return v, dd == d
        return ROUGH_TRAIN.get(m, 25), False
    if s == 'evaluate.py':
        p = opt('--run').replace('/', '\\').split('\\')
        d, m = p[-3], p[-2].split('_')[0] if p[-2] not in C.MODELS else p[-2]
        if ('eval', d, m, '', '') in dur:
            return dur[('eval', d, m, '', '')] * (0.6 if '--corrupt' not in a else 1.0), True
        other = dur.get(('eval', 'sha', m, '', '')) or dur.get(('eval', 'shb', m, '', ''))
        if other:
            return other * (1.15 if d == 'shb' else 1.0) * (0.6 if '--corrupt' not in a else 1.0), False
        return ROUGH_EVAL.get(m, 15) * (1.15 if d == 'shb' else 1.0), False
    if s == 'efficiency.py':
        return 45, False
    return 1, False


def is_done(mark):
    return all(os.path.exists(p) for p in ([mark] if isinstance(mark, str) else mark))


def phase(args):
    a = ' '.join(args)
    seed = re.search(r'--seed (\d)', a) or re.search(r's(\d)(?:\s|$)', a.replace('\\', ' ').replace('/', ' ') + ' ')
    seed = seed.group(1) if seed else '0'
    if 'efficiency.py' in a:
        return 'cost measurements'
    if 'lrfull' in a:
        return 'full-length learning-rate check'
    if 'w64' in a:
        return 'decoder width 64'
    if 'vgg19' in a:
        return 'VGG-19, seed %s' % seed
    if 'lr' in a and '--tag' in a:
        return 'learning-rate checks'
    return 'eight backbones, seed %s (Parts A and B)' % seed


now = datetime.datetime.now()
t = now
phases, n_done, n_todo = {}, {}, {}
for args, mark, log in plan.steps():
    ph = phase(args)
    if is_done(mark):
        n_done[ph] = n_done.get(ph, 0) + 1
        continue
    mins, measured = estimate(args)
    t += datetime.timedelta(minutes=mins)
    n_todo[ph] = n_todo.get(ph, 0) + 1
    phases[ph] = (t, phases.get(ph, (None, 0, 0))[1] + mins, phases.get(ph, (None, 0, 0))[2] + (0 if measured else 1))
print('now', now.strftime('%a %H:%M'))
print('measured minutes per step:')
for k, v in sorted(dur.items()):
    if k[0] in ('train', 'eval') and 'lr' not in k[3]:
        print('   %-5s %-4s %-8s %5.1f' % (k[0], k[1], k[2], v))
print('%-34s %5s %5s %8s  %s' % ('phase', 'done', 'todo', 'hours', 'expected end'))
for ph in list(dict.fromkeys(list(n_done) + list(n_todo))):
    if ph in phases:
        end, mins, est = phases[ph]
        print('%-34s %5d %5d %8.1f  %s%s' % (ph, n_done.get(ph, 0), n_todo.get(ph, 0), mins / 60, end.strftime('%a %d %b %H:%M'),
                                            '  (%d step(s) estimated, not measured)' % est if est else ''))
    else:
        print('%-34s %5d %5d %8s  finished' % (ph, n_done.get(ph, 0), 0, '-'))
print('queue ends about', t.strftime('%a %d %b %H:%M'), '(the step that is running now is counted in full)')
