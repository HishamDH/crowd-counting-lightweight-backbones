"""Statistics-consistent fine-tuning: a candidate remedy for the silent failures (added 2026-12-04; changes no reported run).

The failed runs count correctly with the statistics of each image but not with the stored running statistics (PROTOCOL.md,
2026-12-03/04). This script starts from the weights after the last step of a run and trains a short further phase in which every
batch-normalization layer is in test mode: it normalizes with its stored statistics, which no longer change, while all weights,
including the scale and shift of the normalization layers, keep learning. The weights thus adapt to the very statistics that every
test uses. Same loss, crops and arithmetic as the main runs; the learning rate starts at a fraction of the run's rate and decays to
zero with a cosine. Scores the validation and test images and writes <run>/bnft[_<tag>].json and the weights bnft[_<tag>].pt.

Usage: python bn_finetune.py --run results/shb/mnv4/s1 [--steps 1000] [--lr-factor 0.1] [--tag x] [--fp32] [--bn-train]
--bn-train is the control added 2026-12-04 after review: the same phase with the normalization layers in training mode.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import common as C
from evaluate import load_run
from train import TrainSet, predict_counts

BN = torch.nn.modules.batchnorm._BatchNorm


def bn_test_mode(model):
    model.train()
    for m in model.modules():
        if isinstance(m, BN):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--lr-factor', type=float, default=0.1)
    ap.add_argument('--tag', default='')
    ap.add_argument('--fp32', action='store_true', help='32-bit arithmetic instead of 16-bit with loss scaling')
    ap.add_argument('--reestimate', action='store_true', help='first re-estimate the running statistics on 40 batches of training crops')
    ap.add_argument('--bn-train', action='store_true', help='control: identical phase, but the normalization layers stay in training mode')
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(C.ROOT, args.run)
    name = 'bnft' + ('_' + args.tag if args.tag else '')
    out = os.path.join(run, name + '.json')
    if os.path.exists(out):
        print('already done:', out)
        return
    dev = C.device()
    torch.backends.cudnn.benchmark = False
    model, info = load_run(run, dev)
    data, seed = info['data'], 5000 + 100 * info['seed']
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lr = float(info['args']['lr']) * args.lr_factor
    ts = TrainSet(data, dev)
    val, test = C.items(data, 'val'), C.items(data, 'test')
    gv = np.array([r['n'] for r in val], float)
    gt = np.array([len(C.load_points(data, r)) for r in test], float)
    test_mae_before = None
    if not os.path.exists(os.path.join(run, 'pred_%s.npz' % data)):
        test_mae_before = float(np.abs(predict_counts(model, data, test, dev) - gt).mean())
    if args.reestimate:
        from bn_recal import reestimate
        from bn_gap import crops
        model = reestimate(model, (x for x, _ in crops(ts, 11, 40)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(info['args'].get('wd', 1e-4)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + np.cos(np.pi * s / args.steps)))
    amp = dev.type == 'cuda' and not args.fp32
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    bayes = C.BayesianLoss(device=dev)
    order, pos, t0, losses = rng.permutation(len(ts)), 0, time.time(), []
    if args.bn_train:
        model.train()
    else:
        bn_test_mode(model)
    for step in range(1, args.steps + 1):
        xs, ps, ws = [], [], []
        for _ in range(8):
            if pos == len(order):
                order, pos = rng.permutation(len(ts)), 0
            x, p, w = ts.sample(int(order[pos]), rng)
            pos += 1
            xs.append(x)
            ps.append(p)
            ws.append(w)
        with torch.autocast('cuda', enabled=amp):
            den = model(C.normalise(torch.stack(xs), model.mean, model.std))
        loss = bayes(den.float(), ps, ws)
        if not torch.isfinite(loss):
            print('not finite at step', step, flush=True)
            break
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
    model.eval()
    pv, pt = predict_counts(model, data, val, dev), predict_counts(model, data, test, dev)
    pred_file = os.path.join(run, 'pred_%s.npz' % data)
    before = float(np.abs(np.load(pred_file)['pred'] - gt).mean()) if os.path.exists(pred_file) else test_mae_before
    res = {'run': os.path.relpath(run, C.RESULTS), 'steps': args.steps, 'lr': lr, 'lr_factor': args.lr_factor, 'reestimate': args.reestimate, 'fp32': args.fp32, 'bn_train': args.bn_train,
           'completed_steps': len(losses),
           'val_mae_before': float(info['final_val_mae']), 'test_mae_before': before,
           'val_mae': float(np.abs(pv - gv).mean()), 'test_mae': float(np.abs(pt - gt).mean()), 'test_bias': float((pt - gt).mean()),
           'final_loss': float(np.mean(losses[-100:])) if losses else None, 'seconds': time.time() - t0}
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(run, name + '.pt'))
    np.savez_compressed(os.path.join(run, 'pred_%s_%s.npz' % (data, name)), ids=np.array([r['id'] for r in test]), gt=gt, pred=pt)
    json.dump(res, open(out, 'w'), indent=1)
    print('%s: test MAE %.1f -> %.1f | validation MAE %.1f -> %.1f (%.0f s)' % (
        res['run'], res['test_mae_before'], res['test_mae'], res['val_mae_before'], res['val_mae'], res['seconds']), flush=True)


if __name__ == '__main__':
    main()
