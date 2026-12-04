"""CPU checks of the building blocks, and a small synthetic dataset for an end-to-end dry run.

python selftest.py            unit checks (models, loss, density maps, corruptions); downloads the pretrained weights once
python selftest.py synth      also writes data/synth (bright blobs on a noisy background, one point per blob)
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

import common as C

fails = 0


def check(name, ok, detail=''):
    global fails
    print('%-4s %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)
    fails += 0 if ok else 1


def make_synth():
    rng = np.random.default_rng(0)
    out = os.path.join(C.DATA, 'synth')
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out, 'points'), exist_ok=True)
    from prepare_data import nearest_dis
    recs = []
    for split, n_img in (('train', 24), ('val', 6), ('test', 8)):
        for i in range(n_img):
            h, w = (480, 640) if i % 3 else (360, 500)
            n = int(rng.integers(5, 120))
            xy = np.stack([rng.uniform(6, w - 6, n), rng.uniform(6, h - 6, n)], 1).astype(np.float32)
            yy, xx = np.mgrid[0:h, 0:w]
            img = rng.normal(70, 12, (h, w, 3))
            for x, y in xy:
                img += 150 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 3.0 ** 2))[..., None]
            rid = '%s_%03d' % (split, i)
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(out, 'images', rid + '.jpg'), quality=95)
            np.save(os.path.join(out, 'points', rid + '.npy'), np.concatenate([xy, nearest_dis(xy)[:, None]], 1).astype(np.float32))
            recs.append({'id': rid, 'file': 'images/%s.jpg' % rid, 'split': split, 'n': n, 'w': w, 'h': h})
    json.dump({'name': 'synth', 'items': recs}, open(os.path.join(out, 'manifest.json'), 'w'))
    print('synthetic dataset written:', out)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if 'synth-only' in sys.argv:
        make_synth()
        return
    # 1. every backbone builds with its pretrained weights and gives a stride-8 map for odd image sizes
    for key in C.MODELS:
        try:
            m = C.Counter(key, pretrained=True).eval()
            with torch.no_grad():
                a = m(torch.rand(1, 3, 384, 384))
                b = m(torch.rand(1, 3, 411, 683))
            n_dec = sum(p.numel() for p in m.decoder_parameters())
            # odd sizes: networks with padded strided convolutions round the map size up, VGG (pooling) rounds it down
            check('model %-8s' % key, a.shape == (1, 1, 48, 48) and tuple(b.shape) in ((1, 1, 52, 86), (1, 1, 51, 85)) and bool((a >= 0).all()),
                  '%.2fM parameters (%.3fM outside the backbone)' % (C.count_parameters(m) / 1e6, n_dec / 1e6))
        except Exception as e:  # noqa: BLE001
            check('model %-8s' % key, False, repr(e)[:200])
    # 2. Bayesian loss: zero for the ideal map of well separated heads; equal to the count for an empty prediction; has a gradient
    loss = C.BayesianLoss()
    pts = torch.tensor([[60.0, 60.0], [200.0, 300.0], [330.0, 100.0]])
    w = torch.ones(3)
    ideal = torch.zeros(1, 1, 48, 48)
    for x, y in pts:
        ideal[0, 0, int(y // 8), int(x // 8)] = 1.0
    check('Bayesian loss of the ideal map is near zero', float(loss(ideal, [pts], [w])) < 1e-3, '%.2e' % float(loss(ideal, [pts], [w])))
    check('Bayesian loss of an empty map equals the count', abs(float(loss(torch.zeros(1, 1, 48, 48), [pts], [w])) - 3.0) < 1e-5)
    far = torch.zeros(1, 1, 48, 48)
    far[0, 0, 47, 47] = 5.0          # mass far from every head goes to the background term
    v = float(loss(far, [pts], [w]))
    check('mass far from every head is penalised', v > 7.0, '%.3f (3 missed heads + about 5 background)' % v)
    d = torch.rand(2, 1, 48, 48, requires_grad=True)
    lv = loss(d, [pts, torch.zeros(0, 2)], [w, torch.zeros(0)])
    lv.backward()
    check('Bayesian loss has a finite gradient, also for an empty crop', bool(torch.isfinite(d.grad).all()) and float(d.grad.abs().sum()) > 0)
    # brute-force reference: unit mass in one cell that lies between two heads and nearer to the first (posteriors about 0.73 and 0.27)
    cood = torch.arange(0, C.CROP, C.STRIDE).float() + C.STRIDE / 2
    p2 = torch.tensor([[60.0, 60.0], [84.0, 60.0], [300.0, 300.0]])
    cy, cx = cood[7], cood[8]                                   # cell centre (68, 60)
    dis = ((p2[:, 0] - cx) ** 2 + (p2[:, 1] - cy) ** 2)
    bg = C.CROP ** 2 / (dis.min() + 1e-5)
    ref = torch.softmax(-torch.cat([dis, bg.view(1)]) / (2 * 8.0 ** 2), 0)
    one = torch.zeros(1, 1, 48, 48)
    one[0, 0, 7, 8] = 1.0
    w2 = torch.tensor([0.2, 1.0, 1.0])                          # unequal weights, so that the value depends on the posteriors themselves
    got = float(loss(one, [p2], [w2]))
    want = float((w2 - ref[:3]).abs().sum() + ref[3])
    check('Bayesian loss matches a brute-force computation for one cell', abs(got - want) < 1e-4 and 0.6 < float(ref[0]) < 0.9,
          '%.5f vs %.5f (posteriors %.3f, %.3f)' % (got, want, float(ref[0]), float(ref[1])))
    # 3. fixed-kernel density map sums to the number of heads (away from the border)
    den = C.density_from_points(torch.tensor([[10.0, 10.0], [30.0, 20.0], [24.0, 24.0]]), 48, 48)
    check('density map sums to the count', abs(float(den.sum()) - 3.0) < 0.02, '%.4f' % float(den.sum()))
    # 4. corruptions: shape, range, determinism, and they change the image
    x = torch.rand(1, 3, 120, 160)
    ok, same = True, True
    for cond in C.CONDITIONS:
        kind, sev = cond.rsplit('_', 1)
        a = C.corrupt(x, kind, int(sev), gen=torch.Generator().manual_seed(5))
        b = C.corrupt(x, kind, int(sev), gen=torch.Generator().manual_seed(5))
        ok &= a.shape == x.shape and float(a.min()) >= 0 and float(a.max()) <= 1 and float((a - x).abs().mean()) > 1e-3
        same &= bool(torch.equal(a, b))
    check('%d corruption conditions keep shape and range and change the image' % len(C.CONDITIONS), ok)
    check('corruptions are deterministic for a fixed generator', same)
    sev = [float((C.corrupt(x, k, s, gen=torch.Generator().manual_seed(5)) - x).abs().mean()) for k in C.CORRUPTIONS for s in C.SEVERITIES]
    mono = all(sev[i] < sev[i + 1] < sev[i + 2] for i in range(0, len(sev), 3))
    check('the change grows with the severity for every corruption', mono)
    if 'synth' in sys.argv:
        make_synth()
    print('RESULT:', 'ALL CHECKS PASSED' if fails == 0 else '%d CHECK(S) FAILED' % fails)
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
