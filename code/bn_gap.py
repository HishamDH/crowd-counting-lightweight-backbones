"""How much does a trained model depend on the statistics of the training batch? (analysis; changes no run)

For one trained run, on the same 320 random training crops (40 batches of 8, fixed seed), the predicted count is summed
  - with the batch-normalisation layers in training mode (statistics of the batch, as the loss saw the model), and
  - with the layers in test mode (stored statistics, as every test uses the model),
and divided by the target of the loss. The stored statistics are then re-estimated three times as a plain average over
40 batches of other crops (weights unchanged) and the validation images are scored each time; the spread of these three
validation errors shows how much of the reported error hangs on the sample behind the stored statistics.
Writes <run>/bn_gap.json.

Usage: python bn_gap.py --run results/shb/evit_b1/s0 [--cpu]
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

import common as C
from train import TrainSet, predict_counts

BN = torch.nn.modules.batchnorm._BatchNorm


def crops(ts, seed, n_batches):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        xs, ws = [], []
        for _ in range(8):
            x, _, w = ts.sample(int(rng.integers(0, len(ts))), rng)
            xs.append(x)
            ws.append(float(w.sum()))
        yield torch.stack(xs), np.array(ws)


@torch.no_grad()
def crop_counts(model, ts, batch_stats, seed=7, n_batches=40):
    m = copy.deepcopy(model)
    if batch_stats:
        m.train()
        for mod in m.modules():
            if isinstance(mod, BN):
                mod.momentum = 0.0          # the batch statistics are used; the stored ones are not changed
    else:
        m.eval()
    pred, tgt = [], []
    for x, w in crops(ts, seed, n_batches):
        pred.append(m(C.normalise(x, m.mean, m.std)).float().sum(dim=(1, 2, 3)).cpu().numpy())
        tgt.append(w)
    pred, tgt = np.concatenate(pred), np.concatenate(tgt)
    return float(pred.sum() / tgt.sum()), float(np.abs(pred - tgt).mean())


@torch.no_grad()
def reestimated(model, ts, seed, n_batches=40):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, BN):
            mod.reset_running_stats()
            mod.momentum = None             # plain average over the batches
    m.train()
    for x, _ in crops(ts, seed, n_batches):
        m(C.normalise(x, m.mean, m.std))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(C.ROOT, args.run)
    out = os.path.join(run, 'bn_gap.json')
    if os.path.exists(out):
        print('already done:', out)
        return
    info = json.load(open(os.path.join(run, 'run.json')))
    dev = C.device(args.cpu)
    model = C.Counter(info['model'], pretrained=False, width=info['args']['width'])
    model.load_state_dict(torch.load(os.path.join(run, 'last.pt'), map_location='cpu'))
    model = model.to(dev).eval()
    ts = TrainSet(info['data'], dev)
    val = C.items(info['data'], 'val')
    gt = np.array([r['n'] for r in val], float)
    r_batch, e_batch = crop_counts(model, ts, True)
    r_stored, e_stored = crop_counts(model, ts, False)
    pv = predict_counts(model, info['data'], val, dev)
    res = {'run': os.path.relpath(run, C.RESULTS), 'n_bn_layers': sum(isinstance(mod, BN) for mod in model.modules()), 'n_crops': 320,
           'crop_ratio_batch_stats': r_batch, 'crop_mae_batch_stats': e_batch, 'crop_ratio_stored_stats': r_stored, 'crop_mae_stored_stats': e_stored,
           'val_mae_stored_stats': float(np.abs(pv - gt).mean()), 'val_ratio_stored_stats': float(pv.sum() / gt.sum()),
           'val_mae_reestimated': [], 'val_ratio_reestimated': []}
    for seed in (11, 12, 13):
        pr = predict_counts(reestimated(model, ts, seed), info['data'], val, dev)
        res['val_mae_reestimated'].append(float(np.abs(pr - gt).mean()))
        res['val_ratio_reestimated'].append(float(pr.sum() / gt.sum()))
    json.dump(res, open(out, 'w'), indent=1)
    print('%s: crops, batch statistics %.3f | crops, stored statistics %.3f | validation MAE %.1f, after re-estimation %s' % (
        res['run'], r_batch, r_stored, res['val_mae_stored_stats'], ['%.1f' % v for v in res['val_mae_reestimated']]), flush=True)


if __name__ == '__main__':
    main()
