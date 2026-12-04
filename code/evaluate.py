"""Test a trained model: its own test set, other datasets (no adaptation), and corrupted copies of a test set.

Usage:
    python evaluate.py --run results/sha/mnv2/s0 --targets sha,shb,qnrf --corrupt sha

Writes into the run folder:
    pred_<target>.npz            ids, gt, pred (one predicted count per test image, whole image, 32-bit floats)
    corrupt_<target>.npz         ids, gt, conditions, pred (conditions x images)
Existing files are kept, so the script can be repeated with more targets.
"""
import argparse
import json
import os
import zlib

import numpy as np
import torch

import common as C
from train import predict_counts


def load_run(run, dev):
    """The trained model with the weights after the last training step (no checkpoint selection)."""
    info = json.load(open(os.path.join(run, 'run.json')))
    model = C.Counter(info['model'], pretrained=False, width=info['args'].get('width', 128))
    model.load_state_dict(torch.load(os.path.join(run, 'last.pt'), map_location='cpu'))
    return model.to(dev).eval(), info


GRID = 8          # the image is cut into GRID x GRID cells; GAME(L) for L = 0..3 is computed from them (2^L x 2^L regions)


def cell_index(coord, size):
    """Cell (0..GRID-1) of a pixel coordinate along one axis of an image of `size` pixels; positions outside the image go to the border cell."""
    return np.clip(np.floor(np.asarray(coord, np.float64) * GRID / size), 0, GRID - 1).astype(np.int64)


@torch.no_grad()
def predict_with_cells(model, name, recs, dev):
    """Predicted count per image, as train.predict_counts gives it, plus the predicted and the annotated count in each of GRID x GRID cells.

    A cell of the density map (stride C.STRIDE) belongs to the image cell that contains its centre. The cell counts of an
    image add up to its predicted count and to its number of annotated points; they exist for the localisation metric GAME
    (PROTOCOL.md, 2026-12-02) and change no other number.
    """
    model.eval()
    pred = np.zeros(len(recs))
    pc = np.zeros((len(recs), GRID, GRID), np.float32)
    gc = np.zeros((len(recs), GRID, GRID), np.int32)
    for k, r in enumerate(recs):
        x = torch.from_numpy(C.load_image(name, r)).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255
        hh, ww = x.shape[-2:]
        den = model(C.normalise(x, model.mean, model.std))[0, 0]
        pred[k] = float(den.sum())
        iy = torch.from_numpy(cell_index((np.arange(den.shape[0]) + 0.5) * C.STRIDE, hh)).to(dev)
        ix = torch.from_numpy(cell_index((np.arange(den.shape[1]) + 0.5) * C.STRIDE, ww)).to(dev)
        flat = (iy[:, None] * GRID + ix[None, :]).reshape(-1)
        pc[k] = torch.zeros(GRID * GRID, device=dev, dtype=torch.float64).index_add_(0, flat, den.reshape(-1).double()).reshape(GRID, GRID).cpu().numpy()
        pts = C.load_points(name, r)
        if len(pts):
            np.add.at(gc[k], (cell_index(pts[:, 1], hh), cell_index(pts[:, 0], ww)), 1)
    return pred, pc, gc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--targets', default='')
    ap.add_argument('--corrupt', default='')
    ap.add_argument('--split', default='test')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(C.ROOT, args.run)
    dev = C.device(args.cpu)
    torch.backends.cudnn.benchmark = False
    model = None
    for t in [v for v in args.targets.split(',') if v]:
        path = os.path.join(run, 'pred_%s.npz' % t)
        if os.path.exists(path):
            continue
        if model is None:
            model, info = load_run(run, dev)
        recs = C.items(t, args.split)
        gt = np.array([r['n'] for r in recs], float)
        if any(r.get('count_only') for r in recs):          # totals only (HAJJv2 frames): no head positions, no cells
            pred = predict_counts(model, t, recs, dev)
            np.savez_compressed(path, ids=np.array([r['id'] for r in recs]), gt=gt, pred=pred)
        else:
            pred, pc, gc = predict_with_cells(model, t, recs, dev)
            assert np.array_equal(gc.sum(axis=(1, 2)), gt.astype(np.int64)), 'cell counts of the annotations do not add up to the image counts'
            np.savez_compressed(path, ids=np.array([r['id'] for r in recs]), gt=gt, pred=pred, pred_cells=pc, gt_cells=gc)
        print('%s -> %-5s MAE %7.2f RMSE %7.2f (%d images)' % (os.path.relpath(run, C.RESULTS), t, *C.mae_rmse(gt, pred), len(recs)), flush=True)
    for t in [v for v in args.corrupt.split(',') if v]:
        path = os.path.join(run, 'corrupt_%s.npz' % t)
        if os.path.exists(path):
            continue
        if model is None:
            model, info = load_run(run, dev)
        recs = C.items(t, args.split)
        gt = np.array([r['n'] for r in recs], float)
        pred = np.zeros((len(C.CONDITIONS), len(recs)))
        for ci, cond in enumerate(C.CONDITIONS):
            kind, sev = cond.rsplit('_', 1)

            def tf(x, k, kind=kind, sev=int(sev)):
                # the noise of an image depends on the image and the condition only, never on the model
                g = torch.Generator().manual_seed(zlib.crc32(('%s|%s|%s' % (t, recs[k]['id'], cond)).encode()))
                return C.corrupt(x, kind, sev, gen=g)

            pred[ci] = predict_counts(model, t, recs, dev, transform=tf)
        np.savez_compressed(path, ids=np.array([r['id'] for r in recs]), gt=gt, conditions=np.array(C.CONDITIONS), pred=pred)
        mae = np.abs(pred - gt[None]).mean(axis=1)
        print('%s corrupted %-5s mean MAE over %d conditions %7.2f (worst %s %.2f)' % (
            os.path.relpath(run, C.RESULTS), t, len(C.CONDITIONS), mae.mean(), C.CONDITIONS[int(mae.argmax())], mae.max()), flush=True)


if __name__ == '__main__':
    main()
