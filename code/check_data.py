"""Sanity report of a prepared dataset and a contact sheet with the head points drawn. Usage: python check_data.py <name> [...]

Writes logs/check_<name>.txt and logs/check_<name>.jpg.
"""
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

import common as C

for name in sys.argv[1:]:
    man = C.manifest(name)
    recs = man['items']
    lines = ['dataset %s: %d images' % (name, len(recs))]
    for s in sorted({r['split'] for r in recs}):
        rs = [r for r in recs if r['split'] == s]
        n = np.array([r['n'] for r in rs])
        lines.append('  %-12s %5d images  %8d heads  count min %d median %d mean %.1f max %d' % (s, len(rs), n.sum(), n.min(), np.median(n), n.mean(), n.max()))
    sizes = Counter((r['w'], r['h']) for r in recs)
    lines.append('  distinct sizes %d; most common %s' % (len(sizes), sizes.most_common(4)))
    lines.append('  min side %d, max side %d; images with a side below %d: %d; resized %d' % (
        min(min(r['w'], r['h']) for r in recs), max(max(r['w'], r['h']) for r in recs), C.CROP, sum(min(r['w'], r['h']) < C.CROP for r in recs),
        sum(r.get('scale', 1.0) != 1.0 for r in recs)))
    lines.append('  colour modes %s' % dict(Counter(r.get('mode', '?') for r in recs)))
    if not recs[0].get('count_only'):
        out = sum(r['n'] - r['points_inside'] for r in recs)
        lines.append('  head points outside the image: %d of %d' % (out, sum(r['n'] for r in recs)))
    by = {}
    for r in recs:
        by.setdefault(r['sha1'], []).append(r)
    for g in [g for g in by.values() if len(g) > 1]:
        lines.append('  identical files: ' + ', '.join('%s (%s, n=%d)' % (r['id'], r['split'], r['n']) for r in g))
    for k in ('weather', 'partition', 'video'):
        if k in recs[0]:
            lines.append('  %s: %s' % (k, dict(sorted(Counter(r[k] for r in recs).items(), key=lambda kv: str(kv[0])))))
    open(os.path.join(C.LOGS, 'check_%s.txt' % name), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    rng = np.random.default_rng(1)
    pick = [recs[i] for i in rng.permutation(len(recs))[:6]]
    tiles = []
    for r in pick:
        im = Image.fromarray(C.load_image(name, r))
        d = ImageDraw.Draw(im)
        rad = max(2, im.size[0] // 300)
        for x, y, _ in C.load_points(name, r):
            d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=(255, 0, 0), width=max(1, rad // 2))
        im.thumbnail((640, 480))
        t = Image.new('RGB', (640, 500), 'white')
        t.paste(im, ((640 - im.size[0]) // 2, 20 + (480 - im.size[1]) // 2))
        ImageDraw.Draw(t).text((4, 3), '%s  %s  n=%d  %dx%d' % (r['id'], r['split'], r['n'], r['w'], r['h']), fill=(0, 0, 0))
        tiles.append(t)
    sheet = Image.new('RGB', (1920, 1000), 'white')
    for i, t in enumerate(tiles):
        sheet.paste(t, (640 * (i % 3), 500 * (i // 3)))
    sheet.save(os.path.join(C.LOGS, 'check_%s.jpg' % name), quality=88)
