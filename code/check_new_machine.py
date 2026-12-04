"""Check of a new machine before the study is run on it (2026-12-02). Changes no result file.

A model trained on the laptop (results_laptop_2026_11) is loaded and tested here on its own test set:
  1. the predicted counts are compared with the ones stored by the laptop (same weights, other GPU and PyTorch build);
  2. the new cell counts for GAME are checked: they add up to the predicted and to the annotated count of each image;
  3. the time per test image is printed.
Usage: python check_new_machine.py [dataset] [backbone]      (default: shb mnv2)
"""
import os
import sys
import time

import numpy as np
import torch

import common as C
import evaluate as E

data = sys.argv[1] if len(sys.argv) > 1 else 'shb'
key = sys.argv[2] if len(sys.argv) > 2 else 'mnv2'
run = os.path.join(C.ROOT, 'results_laptop_2026_11', data, key, 's0')
dev = C.device()
print('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', '| torch', torch.__version__, flush=True)
model, info = E.load_run(run, dev)
recs = C.items(data, 'test')
t0 = time.time()
pred, pc, gc = E.predict_with_cells(model, data, recs, dev)
dt = time.time() - t0
old = np.load(os.path.join(run, 'pred_%s.npz' % data))
gt = old['gt']
d = np.abs(pred - old['pred'])
print('%s / %s (trained on the laptop, %d test images, %.2f s per image here)' % (data, key, len(recs), dt / len(recs)))
print('MAE here %.3f | MAE stored by the laptop %.3f' % (np.abs(pred - gt).mean(), np.abs(old['pred'] - gt).mean()))
print('predicted count, this machine against the laptop: largest difference %.4f, mean %.5f people' % (d.max(), d.mean()))
print('cells add up to the predicted count: largest gap %.5f' % np.abs(pc.sum(axis=(1, 2)) - pred).max())
print('cells add up to the annotated count:', bool(np.array_equal(gc.sum(axis=(1, 2)), gt.astype(np.int64))))
for L in (0, 1, 2, 3):
    k = 2 ** L
    b = E.GRID // k
    n = len(recs)
    e = np.abs(pc.astype(float).reshape(n, k, b, k, b).sum(axis=(2, 4)) - gc.reshape(n, k, b, k, b).sum(axis=(2, 4))).sum(axis=(1, 2))
    print('GAME(%d) %.2f' % (L, e.mean()))
