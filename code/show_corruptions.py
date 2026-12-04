"""Contact sheet of the corruptions (CPU): one test image under every corruption and severity. Usage: python show_corruptions.py [dataset] [index]

Writes logs/corruptions_<dataset>.jpg (all severities, for checking) and figures/fig_corruptions.png (severity 2, for the paper).
"""
import os
import sys
import zlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

import common as C

NAMES = {'noise': 'Sensor noise', 'low_light': 'Low light', 'overexposure': 'Over-exposure', 'low_contrast': 'Low contrast', 'haze': 'Haze',
         'defocus': 'Defocus', 'motion': 'Motion blur', 'jpeg': 'JPEG', 'low_res': 'Low resolution'}
name = sys.argv[1] if len(sys.argv) > 1 else 'shb'
recs = C.items(name, 'test')
# default: the test image with the most people, where heads are small (no close-up face in the figure)
rec = recs[int(sys.argv[2])] if len(sys.argv) > 2 else max(recs, key=lambda r: r['n'])
x = torch.from_numpy(C.load_image(name, rec)).permute(2, 0, 1).unsqueeze(0).float() / 255


def apply(kind, sev):
    g = torch.Generator().manual_seed(zlib.crc32(('%s|%s|%s_%d' % (name, rec['id'], kind, sev)).encode()))
    return (C.corrupt(x, kind, sev, gen=g)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


h, w = x.shape[-2:]
# a 400 x 300 detail at full resolution: the window that holds the most annotated heads (the far, dense part of the scene)
pts = C.load_points(name, rec)[:, :2]
best = (-1, 0, 0)
for top in range(0, h - 300 + 1, 20):
    for left in range(0, w - 400 + 1, 20):
        n_in = int(((pts[:, 0] >= left) & (pts[:, 0] < left + 400) & (pts[:, 1] >= top) & (pts[:, 1] < top + 300)).sum())
        best = max(best, (n_in, top, left))
box = (best[2], best[1], best[2] + 400, best[1] + 300)
print('detail with', best[0], 'heads at', box)
tiles = []
for kind in C.CORRUPTIONS:
    for sev in C.SEVERITIES:
        t = Image.fromarray(apply(kind, sev)).crop(box)
        ImageDraw.Draw(t).text((4, 3), '%s %d' % (kind, sev), fill=(255, 255, 0))
        tiles.append(t)
sheet = Image.new('RGB', (400 * 6, 300 * 5), 'white')
clean = Image.fromarray(C.load_image(name, rec)).crop(box)
sheet.paste(clean, (0, 0))
for i, t in enumerate(tiles):
    sheet.paste(t, (400 * ((i + 1) % 6), 300 * ((i + 1) // 6)))
sheet.save(os.path.join(C.LOGS, 'corruptions_%s.jpg' % name), quality=90)

# drawn at its printed width (6.2 in, the full text width), so the 8.5 pt sans-serif titles print at 8.5 pt as Springer asks
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8.5})
fig, ax = plt.subplots(2, 5, figsize=(6.2, 2.16))
items = [('Clean', np.asarray(clean))] + [(NAMES[k], np.asarray(Image.fromarray(apply(k, 2)).crop(box))) for k in C.CORRUPTIONS]
for a, (title, im) in zip(ax.ravel(), items):
    a.imshow(im)
    a.set_title(title, fontsize=8.5, pad=2.5)
    a.axis('off')
fig.subplots_adjust(left=0.004, right=0.996, top=0.918, bottom=0.004, wspace=0.03, hspace=0.2)
os.makedirs(os.path.join(C.ROOT, 'figures'), exist_ok=True)
fig.savefig(os.path.join(C.ROOT, 'figures', 'fig_corruptions.png'), dpi=400)
print('written; image', rec['id'], 'count', rec['n'])
