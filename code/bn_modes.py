"""Where does a model's dependence on batch statistics sit? (analysis added 2026-12-03; changes no run and no reported number)

For one trained run, the own test set is scored four times with the weights after the last step:
  stored    every batch-normalisation layer uses its stored statistics (as in every reported test);
  image     every layer uses the statistics of the test image itself (one whole image per pass, nothing stored is changed);
  backbone  only the layers of the backbone use the statistics of the image, the decoder keeps its stored ones;
  decoder   only the layers of the decoder use the statistics of the image, the backbone keeps its stored ones.
If a collapsed run counts well in `image` but not in `stored`, its weights are sound and the stored statistics are the cause;
`backbone` and `decoder` show in which part. Writes <run>/bn_modes.json (MAE, signed bias, ratio of predicted to annotated
total for each mode).

Usage: python bn_modes.py --run results/shb/mnv4/s1 [--cpu]
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

import common as C
from evaluate import load_run

BN = torch.nn.modules.batchnorm._BatchNorm
MODES = ('stored', 'image', 'backbone', 'decoder')


def set_mode(model, mode):
    m = copy.deepcopy(model).eval()
    if mode == 'stored':
        return m
    back = {id(x) for x in m.backbone.modules()}
    for mod in m.modules():
        if isinstance(mod, BN):
            in_back = id(mod) in back
            if mode == 'image' or (mode == 'backbone' and in_back) or (mode == 'decoder' and not in_back):
                mod.train()
                mod.momentum = 0.0          # statistics of the image are used; the stored ones stay as they are
    return m


@torch.no_grad()
def counts(model, name, recs, dev):
    pred = np.zeros(len(recs))
    for k, r in enumerate(recs):
        x = torch.from_numpy(C.load_image(name, r)).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255
        pred[k] = float(model(C.normalise(x, model.mean, model.std)).sum())
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(C.ROOT, args.run)
    dev = C.device(args.cpu)
    torch.backends.cudnn.benchmark = False
    model, info = load_run(run, dev)
    data = info['data']
    recs = C.items(data, 'test')
    gt = np.array([len(C.load_points(data, r)) for r in recs], float)
    res = {'run': os.path.relpath(run, C.RESULTS), 'n_test': len(recs), 'n_bn_layers': sum(isinstance(x, BN) for x in model.modules())}
    for mode in MODES:
        pr = counts(set_mode(model, mode), data, recs, dev)
        res[mode] = {'mae': float(np.abs(pr - gt).mean()), 'bias': float((pr - gt).mean()), 'ratio': float(pr.sum() / gt.sum())}
    stored = np.load(os.path.join(run, 'pred_%s.npz' % data))
    res['stored_matches_reported'] = bool(abs(res['stored']['mae'] - float(np.abs(stored['pred'] - stored['gt']).mean())) < 0.05)
    json.dump(res, open(os.path.join(run, 'bn_modes.json'), 'w'), indent=1)
    print('%s: ' % res['run'] + ' | '.join('%s MAE %.1f (x%.2f)' % (m, res[m]['mae'], res[m]['ratio']) for m in MODES)
          + ' | stored = reported: %s' % res['stored_matches_reported'], flush=True)


if __name__ == '__main__':
    main()
