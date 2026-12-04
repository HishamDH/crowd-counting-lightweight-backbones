"""The list of experiments, in the order in which the queue runs them. Each step names the file that proves it is finished.

crowd_queue.py reloads this module after every step, so the plan can be extended while the queue is running.
The history of the changes of this plan, with their reasons, is in PROTOCOL.md.
"""
import json
import os

import common as C

STEPS = 10000               # optimiser steps of the final runs (batch 8, crop 384)
VAL_EVERY = 500             # validation interval of the final runs (20 recorded steps)
LR_STEPS = 2000             # optimiser steps of a short learning-rate check
# 3e-3 added on 2026-11-16 14:55 (five of eight choices were at 1e-3); 1e-2 added at 19:55 by the stopping rule written at 14:55
# (three choices at 3e-3). The grid is closed with 1e-2 (PROTOCOL.md).
LRS = ['3e-5', '1e-4', '3e-4', '1e-3', '3e-3', '1e-2']
SEEDS = (0, 1, 2, 3, 4)     # seeds 3 and 4 added on 2026-12-03 (PROTOCOL.md), after the collapses on Part B
FIRST_SEEDS = SEEDS[:3]     # the seeds planned from the start; they run first
TRAIN_SETS = ['sha', 'shb']
LR_SET = 'sha'              # the dataset of the first learning-rate grid (kept as the default of the functions below)
# Since 2026-11-17 07:05 the rate of a backbone is chosen for each training dataset on that dataset's own validation images
# (PROTOCOL.md): two backbones collapsed on Part B with the rate chosen on Part A.
LR_SETS = ['sha', 'shb']
LR_SHORT = os.path.join(C.RESULTS, 'lr_choice_short.json')      # table of the short checks (superseded as the rule, kept as a record)
ALL = C.CORE + ['vgg19']


def lr_choice_file(data=LR_SET):
    """The rates in use for one training dataset: chosen from full-length runs on its validation images."""
    return os.path.join(C.RESULTS, 'lr_choice.json' if data == 'sha' else 'lr_choice_%s.json' % data)


def promoted_file(data=LR_SET):
    return os.path.join(C.RESULTS, 'promoted.json' if data == 'sha' else 'promoted_%s.json' % data)


LR_CHOICE = lr_choice_file('sha')
PROMOTED = promoted_file('sha')


def prepared():
    """Datasets that exist in data/ and have test images (targets of the tests)."""
    return [n for n in ('sha', 'shb', 'qnrf', 'jhu', 'mall', 'cc50', 'hajj') if os.path.exists(os.path.join(C.DATA, n, 'manifest.json'))]


def rd(data, model, tag, seed):
    return os.path.join(C.RESULTS, data, model + ('_' + tag if tag else ''), 's%d' % seed)


def same_lr(a, b):
    return abs(float(a) - float(b)) < 1e-12


def grid_run(m, lr, data=LR_SET):
    """Folder of the full-length run of backbone m with rate lr on one dataset (seed 0): the main run if it has this rate, else the grid run."""
    main = rd(data, m, '', 0)
    p = os.path.join(main, 'run.json')
    if os.path.exists(p) and same_lr(json.load(open(p))['args']['lr'], lr):
        return main
    return rd(data, m, 'grid' + lr, 0)


def end_val(run):
    """Validation error at the end of a run: mean MAE (and RMSE) over the last three validation steps; NaN for a diverged run."""
    d = json.load(open(os.path.join(run, 'run.json')))
    if d.get('diverged') or len(d['history']) < 3:
        return float('nan'), float('nan')
    h = d['history'][-3:]
    return sum(e['val_mae'] for e in h) / 3, sum(e['val_rmse'] for e in h) / 3


def choose_lr(data=LR_SET):
    """Rate of each core backbone on one training dataset: lowest validation error at the end of its full-length runs (seed 0), over the six rates.

    VGG-19, the heavy reference outside the comparison, keeps the rate of its short check (made on Part A) on every dataset.
    Returns (table, backbones whose grid is incomplete).
    """
    short = json.load(open(LR_SHORT))
    choice, missing = {}, []
    for m in C.CORE:
        cand = {}
        for lr in LRS:
            run = grid_run(m, lr, data)
            if os.path.exists(os.path.join(run, 'run.json')):
                mae, rmse = end_val(run)
                cand[lr] = {'val_mae': mae, 'val_rmse': rmse}
        if len(cand) < len(LRS):
            missing.append(m)
            continue
        ok = {k: v for k, v in cand.items() if v['val_mae'] == v['val_mae']}
        pick = min(ok, key=lambda k: (ok[k]['val_mae'], ok[k]['val_rmse']))
        choice[m] = {'lr': pick, 'rule': 'full-length runs', 'dataset': data, 'candidates': cand, 'short_check_pick': short[m]['lr']}
    if 'vgg19' in short:
        choice['vgg19'] = {'lr': short['vgg19']['lr'], 'rule': 'short check (reference model, no full-length grid)', 'dataset': 'sha',
                           'candidates': short['vgg19']['candidates'], 'short_check_pick': short['vgg19']['lr']}
    return choice, missing


def have_lr(m, data=LR_SET):
    p = lr_choice_file(data)
    return os.path.exists(p) and m in json.load(open(p))


def lr_of(m, data=LR_SET):
    if m not in C.CORE:          # the reference model has one rate, from its short check on Part A, for every dataset
        data = LR_SET
    return json.load(open(lr_choice_file(data)))[m]['lr']


def train_eval(data, m, seed, tag='', extra=(), corrupt=True):
    """Two steps: train, then test on every prepared dataset and on the corrupted copies of the own test set."""
    out = rd(data, m, tag, seed)
    steps = [(['train.py', '--data', data, '--model', m, '--seed', str(seed), '--lr', lr_of(m, data), '--steps', str(STEPS), '--val-every', str(VAL_EVERY),
               '--trace-test'] + (['--tag', tag] if tag else []) + list(extra), os.path.join(out, 'run.json'), 'train.log')]
    rj = os.path.join(out, 'run.json')
    if os.path.exists(rj) and json.load(open(rj)).get('diverged'):
        return steps
    targets = prepared()
    need = [os.path.join(out, 'pred_%s.npz' % t) for t in targets] + ([os.path.join(out, 'corrupt_%s.npz' % data)] if corrupt else [])
    steps.append((['evaluate.py', '--run', out, '--targets', ','.join(targets)] + (['--corrupt', data] if corrupt else []), need, 'evaluate.log'))
    return steps


def grid_steps(data=LR_SET):
    """Full-length runs of every core backbone with the rates it has not been run with yet (one dataset, seed 0, weights and test trace kept)."""
    for m in C.CORE:
        for lr in LRS:
            run = grid_run(m, lr, data)
            # The run (mvit_s, 3e-3) on Part A stopped once at step 3,000 with a CUDA library error (cuBLAS execution failed, logs/grid.log,
            # 2026-11-16 17:34), not with a diverged loss. The explicit default --warmup below only makes the command line differ, so
            # that the queue that was running at the time offers the step again.
            retry = ['--warmup', '300'] if (data, m, lr) == ('sha', 'mvit_s', '3e-3') else []
            yield (['train.py', '--data', data, '--model', m, '--seed', '0', '--lr', lr, '--steps', str(STEPS), '--val-every', str(VAL_EVERY),
                    '--trace-test', '--tag', 'grid' + lr] + retry, os.path.join(run, 'run.json'), 'grid.log')


def steps():
    """Yield (arguments, file or files that mark the step as done, log name)."""
    # 1. Part A: learning-rate grid at full length, then the choice and the promotion of the chosen runs to main runs
    if not os.path.exists(LR_CHOICE):
        yield from grid_steps('sha')
        yield (['choose_lr.py'], LR_CHOICE, 'grid.log')
        return
    yield (['promote.py'], PROMOTED, 'grid.log')
    if not os.path.exists(PROMOTED):
        return
    core = [m for m in C.CORE if have_lr(m)]
    ref = [m for m in ('vgg19',) if have_lr(m)]
    # 2. first seed on Part A, and the heavy reference (its rate does not depend on the grids)
    for m in core:
        yield from train_eval('sha', m, 0)
    for m in ref:
        yield from train_eval('sha', m, 0)
    # 3. Part B: its own learning-rate grid (the first-seed runs made with the rates of Part A are grid points), choice, promotion
    if not os.path.exists(lr_choice_file('shb')):
        yield from grid_steps('shb')
        yield (['choose_lr.py', 'shb'], lr_choice_file('shb'), 'grid.log')
        return
    yield (['promote.py', 'shb'], promoted_file('shb'), 'grid.log')
    if not os.path.exists(promoted_file('shb')):
        return
    for m in core:
        yield from train_eval('shb', m, 0)
    # 4. cost measurements (they use the first-seed models of Part B, the reference included: it is trained here and tested at the
    #    end of the plan, because one test pass of VGG-19 takes about three hours on this GPU), then the two further seeds
    for m in ref:
        yield train_eval('shb', m, 0)[0]
    yield (['efficiency.py'], os.path.join(C.RESULTS, 'efficiency_done.txt'), 'efficiency.log')
    for seed in FIRST_SEEDS[1:]:
        for data in TRAIN_SETS:
            for m in core:
                yield from train_eval(data, m, seed)
    # 5. decoder sensitivity: 64 instead of 128 channels, one CNN and two hybrids, Part A, first seed (no corruption test)
    for m in ('mnv3', 'mvit_xs', 'evit_b1'):
        if have_lr(m):
            yield from train_eval('sha', m, 0, tag='w64', extra=['--width', '64'], corrupt=False)
    # 6. the heavy reference: the tests of its first-seed model of Part B, then its further planned seeds
    for m in ref:
        yield from train_eval('shb', m, 0)
    for seed in FIRST_SEEDS[1:]:
        for data in TRAIN_SETS:
            for m in ref:
                yield from train_eval(data, m, seed)
    # 7. added on 2026-12-03 (PROTOCOL.md): seeds 3 and 4 of the compared backbones on both parts and of the reference
    for seed in SEEDS[3:]:
        for data in TRAIN_SETS:
            for m in core:
                yield from train_eval(data, m, seed)
    for seed in SEEDS[3:]:
        for data in TRAIN_SETS:
            for m in ref:
                yield from train_eval(data, m, seed)
    # 8. sensitivity to the batch-normalisation statistics (PROTOCOL.md, 2026-11-17 and 2026-12-03): the batch-normalisation layers
    #    of the backbone keep their pretrained statistics (--freeze-bn). Moved behind the main runs on 2026-12-03 18:30 while the
    #    divergence of half of its first runs is examined; a diverged run leaves no weights and gets no test.
    first = [m for m in ('mnv2', 'mvit_xs', 'evit_b1') if have_lr(m, 'shb')]
    frozen = first + [m for m in core if m not in first and have_lr(m, 'shb')]
    for seed in FIRST_SEEDS:
        for m in frozen:
            yield from train_eval('shb', m, seed, tag='fbn', extra=['--freeze-bn'])
    for seed in SEEDS[3:]:
        for m in frozen:
            yield from train_eval('shb', m, seed, tag='fbn', extra=['--freeze-bn'])
    for seed in SEEDS:
        for m in frozen:
            yield from train_eval('sha', m, seed, tag='fbn', extra=['--freeze-bn'])
    # 9. bn_gap.py, last because it needs the runs above: every seed of every compared backbone on both parts, with trainable and
    #    with frozen statistics, and the Part B runs made with the rates of Part A
    gap = [rd(data, m, tag, s) for tag in ('', 'fbn') for s in SEEDS for data in TRAIN_SETS for m in core]
    gap += [grid_run(m, lr_of(m, 'sha'), 'shb') for m in core]
    for run in dict.fromkeys(gap):
        if os.path.exists(os.path.join(run, 'run.json')) and json.load(open(os.path.join(run, 'run.json'))).get('diverged'):
            continue
        yield (['bn_gap.py', '--run', run], os.path.join(run, 'bn_gap.json'), 'bn_gap.log')
