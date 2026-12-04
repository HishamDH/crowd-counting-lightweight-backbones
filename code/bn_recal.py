"""Can the stored normalization statistics be repaired without retraining? (analysis added 2026-12-04; changes no run)

For one trained run, with the weights after the last step left untouched, the running statistics of every batch-normalization
layer are reset and re-estimated as a plain average (momentum None) over
  crops   40 batches of 8 random training crops of 384 x 384 (the input the model was trained on, fixed seed 11);
  images  every training image once, whole, one image per pass (the input the model is tested on).
The validation images and the test images are then scored with the stored statistics and with each re-estimate. The validation
error is what a user could look at before deployment; the test error is reported, not used for any choice.
Writes <run>/bn_recal.json.

Usage: python bn_recal.py --run results/shb/mnv4/s1 [--cpu]
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

import common as C
from bn_gap import BN, crops
from evaluate import load_run
from train import TrainSet, predict_counts


@torch.no_grad()
def reestimate(model, batches):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, BN):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    for x in batches:
        m(C.normalise(x, m.mean, m.std))
    return m.eval()


def whole_images(name, recs, dev):
    for r in recs:
        yield torch.from_numpy(C.load_image(name, r)).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(C.ROOT, args.run)
    out = os.path.join(run, 'bn_recal.json')
    if os.path.exists(out):
        print('already done:', out)
        return
    dev = C.device(args.cpu)
    torch.backends.cudnn.benchmark = False
    model, info = load_run(run, dev)
    data = info['data']
    val, test = C.items(data, 'val'), C.items(data, 'test')
    gv = np.array([r['n'] for r in val], float)
    gt = np.array([len(C.load_points(data, r)) for r in test], float)

    def score(m):
        pv, pt = predict_counts(m, data, val, dev), predict_counts(m, data, test, dev)
        return {'val_mae': float(np.abs(pv - gv).mean()), 'test_mae': float(np.abs(pt - gt).mean()), 'test_bias': float((pt - gt).mean())}

    res = {'run': os.path.relpath(run, C.RESULTS), 'stored': score(model)}
    ts = TrainSet(data, dev)
    res['crops'] = score(reestimate(model, (x for x, _ in crops(ts, 11, 40))))
    res['images'] = score(reestimate(model, whole_images(data, C.items(data, 'train'), dev)))
    z = np.load(os.path.join(run, 'pred_%s.npz' % data))
    res['stored_matches_reported'] = bool(abs(res['stored']['test_mae'] - float(np.abs(z['pred'] - z['gt']).mean())) < 0.05)
    json.dump(res, open(out, 'w'), indent=1)
    print('%s: test MAE stored %.1f | re-estimated on crops %.1f | on whole images %.1f (validation %.1f / %.1f / %.1f)' % (
        res['run'], res['stored']['test_mae'], res['crops']['test_mae'], res['images']['test_mae'],
        res['stored']['val_mae'], res['crops']['val_mae'], res['images']['val_mae']), flush=True)


if __name__ == '__main__':
    main()
