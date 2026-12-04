"""Diagnosis of the systematic undercount on Part B (2026-11-17). Runs on the CPU; changes no result file.

For one trained run (weights after the last step) it measures the signed count error
  1. on random training crops, with the batch-normalisation layers in test mode (stored statistics);
  2. on the same crops with the layers in training mode (statistics of the batch of 8), as the loss saw them;
  3. on whole training images and whole test images (test mode), and on the same test images cut into four tiles;
  4. on the whole test images after the stored statistics have been re-estimated on training crops (weights unchanged),
     three times with different crops, to see how much of the error is carried by the stored statistics alone.

Usage: python diag_bias.py <train set> <model> [n_images]
"""
import copy
import os
import sys

import numpy as np
import torch

import common as C
from train import TrainSet

data, key = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 60
dev = torch.device('cpu')
torch.set_num_threads(4)
run = os.path.join(C.RESULTS, data, key, 's0')
model = C.Counter(key, pretrained=False)
model.load_state_dict(torch.load(os.path.join(run, 'last.pt'), map_location='cpu'))
model.eval()
ts = TrainSet(data, dev)


def crops(seed, n_batches):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        xs, ws, inside = [], [], []
        for _ in range(8):
            x, p, w = ts.sample(int(rng.integers(0, len(ts))), rng)
            xs.append(x)
            ws.append(float(w.sum()))
            inside.append(int(((p[:, 0] >= 0) & (p[:, 0] < C.CROP) & (p[:, 1] >= 0) & (p[:, 1] < C.CROP)).sum()))
        yield torch.stack(xs), np.array(ws), np.array(inside)


@torch.no_grad()
def crop_bias(m, train_mode, seed=7, n_batches=20):
    mm = copy.deepcopy(m)
    if train_mode:
        mm.train()
        for mod in mm.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.momentum = 0.0          # batch statistics are used; the stored ones are not changed
    else:
        mm.eval()
    pred, tgt, ins = [], [], []
    for x, w, i in crops(seed, n_batches):
        pred.append(mm(C.normalise(x, mm.mean, mm.std)).sum(dim=(1, 2, 3)).numpy())
        tgt.append(w)
        ins.append(i)
    pred, tgt, ins = np.concatenate(pred), np.concatenate(tgt), np.concatenate(ins)
    return pred.sum(), tgt.sum(), ins.sum(), np.abs(pred - tgt).mean()


@torch.no_grad()
def whole(m, recs, tiles=False):
    m.eval()
    out = []
    for r in recs:
        x = torch.from_numpy(C.load_image(data, r)).permute(2, 0, 1).unsqueeze(0).float() / 255
        x = C.normalise(x, m.mean, m.std)
        if tiles:
            h, w = x.shape[-2:]
            hh, ww = (h // 2 // 32) * 32, (w // 2 // 32) * 32
            s = 0.0
            for a in (slice(0, hh), slice(hh, h)):
                for b in (slice(0, ww), slice(ww, w)):
                    s += float(m(x[:, :, a, b]).sum())
            out.append(s)
        else:
            out.append(float(m(x).sum()))
    return np.array(out)


@torch.no_grad()
def recalibrated(m, seed, n_batches=40):
    mm = copy.deepcopy(m)
    for mod in mm.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None             # plain average over the batches
    mm.train()
    for x, _, _ in crops(seed, n_batches):
        mm(C.normalise(x, mm.mean, mm.std))
    return mm.eval()


n_bn = sum(isinstance(mod, torch.nn.modules.batchnorm._BatchNorm) for mod in model.modules())
print('%s / %s: %d batch-normalisation layers' % (data, key, n_bn), flush=True)
p, t, i, e = crop_bias(model, False)
print('crops, test mode : predicted %.0f | loss target %.0f | points inside %d | ratio to target %.3f | MAE per crop %.2f' % (p, t, i, p / t, e), flush=True)
p, t, i, e = crop_bias(model, True)
print('crops, train mode: predicted %.0f | loss target %.0f | points inside %d | ratio to target %.3f | MAE per crop %.2f' % (p, t, i, p / t, e), flush=True)
rng = np.random.default_rng(1)
tr = C.items(data, 'train')
te = C.items(data, 'test')
tr = [tr[k] for k in rng.choice(len(tr), min(N, len(tr)), replace=False)]
te = [te[k] for k in rng.choice(len(te), min(N, len(te)), replace=False)]
gtr, gte = np.array([r['n'] for r in tr], float), np.array([r['n'] for r in te], float)
a = whole(model, tr)
print('whole training images (%d): MAE %.1f bias %.1f | sum ratio %.3f' % (len(tr), np.abs(a - gtr).mean(), (a - gtr).mean(), a.sum() / gtr.sum()), flush=True)
b = whole(model, te)
print('whole test images (%d)    : MAE %.1f bias %.1f | sum ratio %.3f' % (len(te), np.abs(b - gte).mean(), (b - gte).mean(), b.sum() / gte.sum()), flush=True)
c = whole(model, te, tiles=True)
print('same test images, 4 tiles : MAE %.1f bias %.1f | sum ratio %.3f' % (np.abs(c - gte).mean(), (c - gte).mean(), c.sum() / gte.sum()), flush=True)
for s in (11, 12, 13):
    d = whole(recalibrated(model, s), te)
    print('statistics re-estimated (crops %d): MAE %.1f bias %.1f | sum ratio %.3f' % (s, np.abs(d - gte).mean(), (d - gte).mean(), d.sum() / gte.sum()), flush=True)
