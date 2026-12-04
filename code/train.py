"""Train one counting model on one dataset with one seed; the checkpoint is chosen on the held-out validation images.

Usage:
    python train.py --data sha --model mnv2 --seed 0
    python train.py --data sha --model mnv2 --lr 3e-4 --steps 3000 --tag lr3e-4      # learning-rate check (validation only)
    python train.py --data sha --model mnv2 --loss mse --tag mse                    # ablation

Writes results/<data>/<model>[_<tag>]/s<seed>/run.json (settings, validation history), last.pt (weights after the last step,
used by every test) and best.pt (weights with the lowest validation MAE, for the analysis of checkpoint selection).
With --trace-test the test images are also scored at every validation step and the predictions are stored in
trace_test.npz; they are recorded for the analysis of selection (what a choice by validation or on the test set would have
reported) and never enter any decision of the run.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C


def run_dir(data, model, tag, seed):
    return os.path.join(C.RESULTS, data, model + ('_' + tag if tag else ''), 's%d' % seed)


class TrainSet:
    """Random square crops with horizontal flip (and optional photometric changes), built on the GPU."""

    def __init__(self, name, dev, crop=C.CROP):
        self.recs = C.items(name, 'train')
        self.imgs = [C.cached_array(name, r) for r in self.recs]
        self.pts = [C.load_points(name, r) for r in self.recs]
        self.dev, self.crop = dev, crop

    def __len__(self):
        return len(self.recs)

    def sample(self, i, rng):
        """One crop: image tensor 3 x c x c in [0, 1], head points (x, y) inside the crop, and their loss weights."""
        img, pts, c = self.imgs[i], self.pts[i], self.crop
        h, w = img.shape[:2]
        if min(h, w) < c:                               # small image: enlarge so that a full crop fits (training only)
            r = c / min(h, w)
            nh, nw = max(c, int(round(h * r))), max(c, int(round(w * r)))
            x = torch.from_numpy(np.array(img)).to(self.dev).permute(2, 0, 1).unsqueeze(0).float() / 255
            x = F.interpolate(x, size=(nh, nw), mode='bicubic', align_corners=False).clamp(0, 1)[0]
            pts = pts * np.array([nw / w, nh / h, r], np.float32)
            h, w = nh, nw
            top, left = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
            x = x[:, top:top + c, left:left + c]
        else:
            top, left = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
            x = torch.from_numpy(np.array(img[top:top + c, left:left + c])).to(self.dev).permute(2, 0, 1).float() / 255
        # loss weight of a head = share of its box (side = distance to its nearest neighbours) that lies inside the crop;
        # heads with less than 30% of the box inside are dropped (as in the Bayesian-loss reference code)
        if len(pts):
            nd = np.clip(pts[:, 2], 4.0, 128.0)
            x0, y0 = pts[:, 0] - nd / 2 - left, pts[:, 1] - nd / 2 - top
            x1, y1 = x0 + nd, y0 + nd
            iw = np.clip(np.minimum(x1, c) - np.maximum(x0, 0), 0, None)
            ih = np.clip(np.minimum(y1, c) - np.maximum(y0, 0), 0, None)
            ratio = np.clip(iw * ih / (nd * nd), 0.0, 1.0)
            keep = ratio >= 0.3
            xy = pts[keep, :2] - np.array([left, top], np.float32)
            wgt = ratio[keep].astype(np.float32)
        else:
            xy, wgt = np.zeros((0, 2), np.float32), np.zeros((0,), np.float32)
        if rng.random() < 0.5:
            x = x.flip(-1)
            xy = xy.copy()
            xy[:, 0] = c - xy[:, 0]
        return x, torch.from_numpy(xy).to(self.dev), torch.from_numpy(wgt).to(self.dev)


def photometric(x, rng):
    """Robust-training recipe: random brightness, contrast, saturation, blur and noise on a batch in [0, 1]."""
    n, dev = x.shape[0], x.device

    def u(lo, hi):
        return torch.from_numpy(rng.uniform(lo, hi, size=(n, 1, 1, 1)).astype(np.float32)).to(dev)

    x = x * u(0.4, 1.6)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * u(0.5, 1.5) + m
    g = x.mean(dim=1, keepdim=True)
    x = (g + (x - g) * u(0.0, 1.5)).clamp(0, 1)
    for i in range(n):
        if rng.random() < 0.3:
            x[i:i + 1] = C._gauss_blur(x[i:i + 1], float(rng.uniform(0.5, 2.5)))
        if rng.random() < 0.3:
            x[i:i + 1] = x[i:i + 1] + torch.randn_like(x[i:i + 1]) * float(rng.uniform(0.01, 0.08))
    return x.clamp(0, 1)


@torch.no_grad()
def predict_counts(model, name, recs, dev, transform=None, max_side=None):
    """Predicted count per image (whole image, 32-bit floats). transform(x, k) may corrupt image k before normalisation."""
    model.eval()
    out = np.zeros(len(recs))
    for k, r in enumerate(recs):
        if k % 200 == 199:
            C.battery_pause(15, 60, 'testing')
        x = torch.from_numpy(C.load_image(name, r)).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255
        if transform is not None:
            x = transform(x, k)
        out[k] = float(model(C.normalise(x, model.mean, model.std)).sum())
    return out


def train_mode(model, freeze_bn=False):
    """Training mode. With freeze_bn (sensitivity run only) the batch-normalisation layers of the backbone keep their pretrained
    statistics and use them in training as in testing; their scale and shift are still trained."""
    model.train()
    if freeze_bn:
        for mod in model.backbone.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True, choices=list(C.MODELS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--val-every', type=int, default=400)
    ap.add_argument('--loss', default='bayes', choices=['bayes', 'mse'])
    ap.add_argument('--aug', default='std', choices=['std', 'robust'])
    ap.add_argument('--width', type=int, default=128)
    ap.add_argument('--scratch', action='store_true')
    ap.add_argument('--freeze-bn', action='store_true', help='sensitivity run: the backbone keeps its pretrained batch-normalisation statistics')
    ap.add_argument('--precision', default='fp16', choices=['fp16', 'bf16', 'fp32'],
                    help='arithmetic of the forward pass on the GPU (fp16 with loss scaling for every run up to 2026-12-03)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--no-ckpt', action='store_true', help='do not keep the weights (learning-rate checks)')
    ap.add_argument('--trace-test', action='store_true', help='also record the test predictions at every validation step (analysis only)')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    out = run_dir(args.data, args.model, args.tag, args.seed)
    if os.path.exists(os.path.join(out, 'run.json')):
        print('already done:', out)
        return
    os.makedirs(out, exist_ok=True)
    dev = C.device(args.cpu)
    torch.backends.cudnn.benchmark = False
    seed = 1000 + 100 * args.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = C.Counter(args.model, pretrained=not args.scratch, width=args.width).to(dev)
    train = TrainSet(args.data, dev)
    val = C.items(args.data, 'val')
    val_gt = np.array([r['n'] for r in val], float)
    test = C.items(args.data, 'test') if args.trace_test else []
    test_gt = np.array([r['n'] for r in test], float)
    trace = []
    print('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', '| train', len(train), '| val', len(val),
          '| parameters %.2fM' % (C.count_parameters(model) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_at(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        return 0.5 * (1 + np.cos(np.pi * (s - args.warmup) / max(1, args.steps - args.warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    amp = dev.type == 'cuda' and args.precision != 'fp32'
    amp_dtype = torch.bfloat16 if args.precision == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp and args.precision == 'fp16')
    bayes = C.BayesianLoss(device=dev)
    hist, best = [], (float('inf'), float('inf'), None, -1)
    order, pos = rng.permutation(len(train)), 0
    run_loss, run_n, t0 = 0.0, 0, time.time()
    diverged = False
    paused = 0.0
    train_mode(model, args.freeze_bn)
    for step in range(1, args.steps + 1):
        xs, ps, ws = [], [], []
        for _ in range(args.bs):
            if pos == len(order):
                order, pos = rng.permutation(len(train)), 0
            x, p, w = train.sample(int(order[pos]), rng)
            pos += 1
            xs.append(x)
            ps.append(p)
            ws.append(w)
        x = torch.stack(xs)
        if args.aug == 'robust':
            x = photometric(x, rng)
        with torch.autocast('cuda', enabled=amp, dtype=amp_dtype):
            den = model(C.normalise(x, model.mean, model.std))
        den = den.float()
        if args.loss == 'bayes':
            loss = bayes(den, ps, ws)
        else:   # pixel-wise loss on a fixed-kernel density map plus a count term
            h, w = den.shape[-2:]
            gt = torch.stack([C.density_from_points(p / C.STRIDE, h, w, device=dev) for p in ps])
            loss = ((den - gt) ** 2).sum(dim=(1, 2, 3)).mean() + 0.1 * (den.sum(dim=(1, 2, 3)) - gt.sum(dim=(1, 2, 3))).abs().mean()
        if not torch.isfinite(loss):          # the run has diverged (seen for VGG-19 at the highest rate): stop and record it
            diverged = True
            print('  step %6d  the loss is not finite: run stopped as diverged' % step, flush=True)
            break
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()
        run_n += 1
        if step % 200 == 0:
            paused += C.battery_pause(15, 60, 'training')      # a pause changes no number; its length is recorded
        if step % args.val_every == 0 or step == args.steps:
            pv = predict_counts(model, args.data, val, dev)
            mae, rmse = C.mae_rmse(val_gt, pv)
            hist.append({'step': step, 'train_loss': run_loss / run_n, 'val_mae': mae, 'val_rmse': rmse, 'seconds': time.time() - t0})
            if (mae, rmse) < best[:2]:
                best = (mae, rmse, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}), step)
            if args.trace_test:          # recorded after the choice above; not used by it
                trace.append(predict_counts(model, args.data, test, dev))
                hist[-1]['test_mae'], hist[-1]['test_rmse'] = C.mae_rmse(test_gt, trace[-1])
            print('  step %6d  loss %9.3f  val MAE %7.2f RMSE %7.2f  best %7.2f @%d  (%.0fs)' % (
                step, run_loss / run_n, mae, rmse, best[0], best[3], time.time() - t0), flush=True)
            run_loss, run_n = 0.0, 0
            train_mode(model, args.freeze_bn)
    if diverged:
        json.dump({'data': args.data, 'model': args.model, 'tag': args.tag, 'seed': args.seed, 'args': vars(args), 'diverged': True, 'diverged_at_step': step,
                   'history': hist, 'best_val_mae': float('nan'), 'final_val_mae': float('nan'), 'train_seconds': time.time() - t0},
                  open(os.path.join(out, 'run.json'), 'w'), indent=1)
        print('DONE %s  DIVERGED at step %d' % (out, step), flush=True)
        return
    res = {'data': args.data, 'model': args.model, 'tag': args.tag, 'seed': args.seed, 'args': vars(args), 'n_train': len(train), 'n_val': len(val),
           'parameters': C.count_parameters(model), 'best_step': best[3], 'best_val_mae': best[0], 'best_val_rmse': best[1],
           'final_step': hist[-1]['step'], 'final_val_mae': hist[-1]['val_mae'], 'final_val_rmse': hist[-1]['val_rmse'],
           'train_seconds': time.time() - t0 - paused, 'paused_seconds': paused, 'history': hist,
           'device': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}
    if not args.no_ckpt:
        # last.pt: the weights after the last step, which every test uses (PROTOCOL.md, change of 2026-11-15 12:40);
        # best.pt: the weights with the lowest validation MAE, kept for the analysis of checkpoint selection
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(out, 'last.pt'))
        if best[2] is not None:
            torch.save(best[2], os.path.join(out, 'best.pt'))
    if args.trace_test:
        np.savez_compressed(os.path.join(out, 'trace_test.npz'), steps=np.array([h['step'] for h in hist]), ids=np.array([r['id'] for r in test]),
                            gt=test_gt, pred=np.array(trace))
    json.dump(res, open(os.path.join(out, 'run.json'), 'w'), indent=1)
    print('DONE %s  final val MAE %.2f | lowest val MAE %.2f at step %d  (%.1f min)' % (out, hist[-1]['val_mae'], best[0], best[3], (time.time() - t0) / 60),
          flush=True)


if __name__ == '__main__':
    main()
