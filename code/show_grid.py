"""Print the learning-rate grids from results/summary.json: validation error at the end of each run / test MAE of the same weights."""
import json
import os

import common as C

S = json.load(open(os.path.join(C.RESULTS, 'summary.json')))
rates = S['lr_rates']
for data, grid in S['lr_grid'].items():
    ch = S['lr_choice'].get(data, {})
    print('== %s   %-9s' % (data, 'val / test') + ''.join('%16s' % r for r in rates) + '   chosen | best on test')
    for m, rows in grid.items():
        line = '%-16s' % C.MODELS[m]['name']
        for r in rates:
            v = rows.get(r)
            line += '%16s' % ('-' if v is None else ('diverged' if v['diverged'] else '%.1f / %.1f%s' % (
                v['end_val_mae'], v.get('test_mae', float('nan')), '*' if v.get('collapsed') else '')))
        ok = {r: v['test_mae'] for r, v in rows.items() if not v['diverged'] and 'test_mae' in v}
        print(line + '   %s | %s' % (ch.get(m, {}).get('lr', '?'), min(ok, key=ok.get) if ok else '?'))
print('* collapsed: mean predicted count below 5% of the mean annotated count')
