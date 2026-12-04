"""Build the presentation (PPTX + PDF) from the result files.

Usage: python build_slides.py [--final]
Every number on the slides is read from ../results/summary.json at build time. While results are incomplete the builder writes
a draft and lists what is missing; with --final it exits with code 1 if anything is missing.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper'))
from build_paper import AUTHORS, CNAME, CORE, DS, REF, SCENE, TITLE, f1, num, pm  # noqa: E402
from deck import ACCENT, Deck  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, 'figures')
RES = os.path.join(ROOT, 'results')
OUT = os.environ.get('CROWD_DRY_OUT_SLIDES') or os.path.join(ROOT, 'Crowd_Density_Presentation.pptx')
TRAIN = ('sha', 'shb')
PART = {'sha': 'Part A', 'shb': 'Part B'}
MISSING = []


def need(cond, what):
    if not cond and what not in MISSING:
        MISSING.append(what)
    return cond


def fig(name):
    return os.path.join(FIG, name)


def word(n):
    return ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][n]


def main():
    S = json.load(open(os.environ.get('CROWD_DRY_SUMMARY') or os.path.join(RES, 'summary.json')))
    M, X, CO, SEL, G, CH = S['main'], S['cross'], S['corruption'], S['selection'], S.get('lr_grid', {}), S.get('lr_choice', {})
    D = S['datasets']
    nm = {k: S['models'][k]['name'] for k in S['models']}
    full = {tr: all(k in M.get(tr, {}) and M[tr][k]['n_seeds'] == 3 for k in CORE) for tr in TRAIN}
    have = {tr: all(k in M.get(tr, {}) for k in CORE) for tr in TRAIN}
    for tr in TRAIN:
        need(full[tr], 'three seeds for the eight backbones trained on %s' % PART[tr])
    d = Deck('Crowd density estimation with lightweight backbones: a controlled study')

    d.title_slide(TITLE, 'A controlled study on public data, made on one consumer GPU',
                  '   |   '.join('%s %s' % (a['name'], '¹²'[i]) for i, a in enumerate(AUTHORS)),
                  '¹ Department of Computer Science, Taibah University, Madinah\n'
                  '² Department of Information Technology, Islamic University of Madinah',
                  notes='One sentence: we do not propose a new counter; we ask which standard lightweight backbone to put under a counter, '
                        'and how far such a comparison can be trusted.', size=30)

    s = d.new('Motivation and question', notes='About one minute. The practical question is the choice of a backbone from a model library.')
    d.bullets(s, [
        'Crowd counting: estimate the number of people in an image from a predicted density map',
        'Local motivation: crowd management during Hajj and Umrah',
        'The most accurate published counters of their time use heavy backbones (VGG-19)',
        'A camera network calls for processing at the edge: response time, bandwidth, privacy',
        'Recent lightweight counters place a standard pretrained mobile backbone under a new head',
        '**Question: which backbone should a team pick, and does the answer survive a change of dataset, degraded images and CPU deployment?**',
    ], size=21)

    s = d.new('What published comparisons leave open', notes='Each point is documented in the related-work section with the source that was read.')
    d.bullets(s, [
        '**The backbone changes together with the head and the training recipe**',
        '- among the lightweight papers we cite, the backbone is varied under one recipe in two, on two and on three backbones',
        '**Speed is reported on different hardware in each paper**',
        '- a GTX 1080, a Jetson TX1, an A100: the latencies cannot be compared',
        '**ShanghaiTech and UCF-QNRF have no validation split**',
        '- a public code base states that its validation is directly on the test set',
        '**One run per model**',
        '- in the two closest papers we found no mention of repeated runs',
    ], size=20)

    s = d.new('Design of the study', notes='Walk through the figure: one decoder, one loss, one budget; the backbone and its learning rate are the only things that change.')
    d.picture_fit(s, fig('fig_model.png'), 0.5, 1.3, 7.4, 5.3)
    d.bullets(s, [
        'Eight backbones, one decoder, one loss, 10,000 steps',
        'Three seeds per backbone and dataset',
        '10% of the training images held out for validation',
        'The test set takes no part in any choice',
        'Weights after the last step are tested',
        'Protocol written before the first run; later changes are dated',
    ], x=8.1, w=4.8, size=17)

    s = d.new('Datasets', notes='Training on the two parts of ShanghaiTech; the other five are test-only, each for a condition ShanghaiTech does not cover.')
    rows = []
    for k in ('sha', 'shb', 'qnrf', 'jhu', 'cc50', 'mall', 'hajj'):
        if k not in D:
            need(False, 'dataset %s' % k)
            continue
        e = D[k]
        if k in TRAIN:
            rows.append([DS[k], 'train + test', '%d / %d / %d' % (e['images']['train'], e['images']['val'], e['images']['test']),
                         '%s / %s / %s' % (num(e['count_all']['min']), num(round(e['count_all']['mean'])), num(e['count_all']['max'])), SCENE[k]])
        else:
            rows.append([DS[k], 'test only', num(e['images']['test']), '%s / %s / %s' % (num(e['count_min']['test']), num(round(e['count_mean']['test'])),
                                                                                         num(e['count_max']['test'])), SCENE[k]])
    d.table(s, ['Dataset', 'Used for', 'Images', 'People per image: min / mean / max', 'Scene'], rows, 0.5, 1.4, 12.3, col_w=[2.3, 1.3, 1.7, 2.7, 3.4], size=15,
            row_h=0.5, left_cols=(0, 4))
    d.note(s, 'ShanghaiTech images: train / validation / test as used here. HAJJv2 frames come with a total per frame only (count-level test).', y=5.75)

    s = d.new('Backbones and training recipe', notes='All weights are ImageNet-1k without distillation. The learning rate is chosen per backbone and per dataset on validation images.')
    eff = S.get('efficiency', {}).get('models', {})
    need(all(k in eff for k in CORE + [REF]), 'cost measurements')
    rows = [[nm[k], S['models'][k]['family'], '%.2f' % (eff[k]['parameters'] / 1e6) if k in eff else '–', f1(eff[k]['gmacs']) if k in eff else '–',
             CH.get('sha', {}).get(k, {}).get('lr', '–'), CH.get('shb', {}).get(k, {}).get('lr', '–')] for k in CORE + [REF]]
    need('shb' in CH, 'learning-rate choice on Part B')
    d.table(s, ['Backbone', 'Type', 'Params (M)', 'GMACs', 'Rate, A', 'Rate, B'], rows, 0.5, 1.35, 7.6, col_w=[2.2, 1.0, 1.2, 1.0, 1.1, 1.1], size=14, row_h=0.42)
    d.bullets(s, [
        'Bayesian loss with background, supervised by head points',
        'AdamW, batch of 8 crops of 384 × 384, 10,000 steps, cosine decay',
        'Rate: six full-length runs per backbone and dataset; lowest validation error at the end of the run',
        'VGG-19: heavy reference, outside the comparison',
    ], x=8.4, w=4.5, size=16)

    # ---------------------------------------------------------------- result 1
    s = d.new('Result 1: accuracy on the own test set', notes='Read the spread between backbones against the spread between seeds.')
    rows = []
    best = {tr: min(CORE, key=lambda k: M[tr][k]['mae']['mean']) if have[tr] else None for tr in TRAIN}
    for k in CORE + [REF]:
        row = [nm[k]]
        for tr in TRAIN:
            e = M.get(tr, {}).get(k)
            row += ['–', '–'] if e is None else [pm(e['mae']), '%+.1f' % e['bias']['mean']]
        rows.append(row)
    d.table(s, ['Backbone', 'Part A: MAE', 'A: bias', 'Part B: MAE', 'B: bias'], rows, 0.5, 1.35, 7.8, col_w=[2.2, 1.7, 1.0, 1.7, 1.0], size=14, row_h=0.42,
            bold_rows=tuple(i for i, k in enumerate(CORE) if k in best.values()))
    msg = []
    for tr in TRAIN:
        if not have[tr]:
            continue
        E, T = M[tr], S['tests'][tr][tr]
        v = [E[k]['mae']['mean'] for k in CORE]
        nsep = len(T['not_separable_from_best'])
        line = '%s: best %s (%s); the eight means span %.1f people' % (PART[tr], nm[best[tr]], pm(E[best[tr]]['mae']), max(v) - min(v))
        msg.append(line)
        if '_seed_spread' in E:
            msg.append('- standard deviation over seeds: %.1f on average' % E['_seed_spread']['mean_std'])
        msg.append('- paired test (Holm): %s of the other seven cannot be separated from the best' % word(nsep))
    d.bullets(s, msg or ['DRAFT'], x=8.6, w=4.3, size=16)
    d.note(s, 'Mean ± standard deviation over seeds; bias = mean signed error in people (negative: undercount). Bold: lowest MAE.', y=6.35, size=12)

    # ---------------------------------------------------------------- result 2
    s = d.new('Result 2: the learning rate moves the error as much as the backbone', notes='One run per cell. The point is the size of the effect, not a ranking of rates.')
    rates = S['lr_rates']
    done = [tr for tr in TRAIN if tr in CH and all(k in G.get(tr, {}) and len(G[tr][k]) == len(rates) for k in CORE)]
    for tr in TRAIN:
        need(tr in done, 'learning-rate grid on %s' % PART[tr])
    if done:
        tr = done[-1] if len(done) == 2 else done[0]
        rows, rng, agree = [], {}, 0
        for k in CORE:
            g, ch = G[tr][k], CH[tr][k]['lr']
            ok = {r: g[r]['test_mae'] for r in rates if not g[r]['diverged'] and not g[r].get('collapsed')}
            rows.append([nm[k]] + [('div.' if g[r]['diverged'] else ('%s%s%s' % (f1(g[r]['test_mae']), ' (c)' if g[r].get('collapsed') else '', ' *' if r == ch else '')))
                                   for r in rates])
            rng[k] = max(ok.values()) - min(ok.values())
            agree += ch == min(ok, key=ok.get)
        d.table(s, ['Test MAE, %s' % PART[tr]] + rates, rows, 0.5, 1.35, 8.4, col_w=[2.3] + [1.0] * len(rates), size=14, row_h=0.42)
        chosen = [G[tr][k][CH[tr][k]['lr']]['test_mae'] for k in CORE]
        d.bullets(s, [
            'Rate alone: %.1f to %.1f people for one backbone' % (min(rng.values()), max(rng.values())),
            'Between backbones at their chosen rates: %.1f' % (max(chosen) - min(chosen)),
            'Validation picks the test-best rate for %s of eight' % word(agree),
            '**A comparison at one untuned rate measures the fit of the rate as much as the backbone**',
        ], x=9.1, w=3.9, size=16)
        d.note(s, '* rate chosen on the validation images. (c) collapsed model. div.: the loss diverged. First seed, one run per cell.', y=6.35, size=12)

    # ---------------------------------------------------------------- result 3
    s = d.new('Result 3: what the choice of the checkpoint is worth', notes='Choosing the checkpoint on the test set makes every model look better without changing it.')
    hv = [tr for tr in TRAIN if all(k in SEL.get(tr, {}) for k in CORE)]
    need(len(hv) == 2, 'checkpoint traces on both parts')
    items = []
    for tr in hv:
        E = SEL[tr]
        opt = [E[k]['final_minus_oracle_percent']['mean'] for k in CORE]
        worse = sum(E[k]['val_selected_minus_final']['mean'] > 0 for k in CORE)
        items += ['%s: selecting on the test set lowers the reported MAE by %.1f%% on average (up to %.1f%%)' % (PART[tr], sum(opt) / len(opt), max(opt)),
                  '- selecting on the %d validation images is worse than the last checkpoint for %s of eight backbones' % (E[CORE[0]]['n_val'], word(worse))]
    items.append('**Errors reported with and without selection on the test set are not comparable**')
    d.bullets(s, items, w=6.3, size=18)
    if need(os.path.exists(fig('fig_trace.png')), 'figure fig_trace.png'):
        d.picture_fit(s, fig('fig_trace.png'), 7.1, 1.5, 5.8, 4.6)

    # ---------------------------------------------------------------- result 4
    s = d.new('Result 4: transfer to other datasets, no adaptation', notes='The ranking on the own test set does not carry over.')
    cols = [(a, b) for a in TRAIN for b in ('sha', 'shb', 'qnrf', 'jhu', 'mall', 'hajj') if a != b and all(k in X.get(a, {}).get(b, {}) for k in CORE)]
    need(any(a == 'shb' for a, _ in cols), 'cross-dataset tests of the models trained on Part B')
    cols = [c for c in cols if c[0] == 'sha'][:5] + [c for c in cols if c[0] == 'shb'][:3]
    if cols:
        lab = {'sha': 'A', 'shb': 'B', 'qnrf': 'QNRF', 'jhu': 'JHU', 'mall': 'Mall', 'hajj': 'Hajj'}
        rows = [[nm[k]] + [f1(X[a][b][k]['mae']['mean']) for a, b in cols] for k in CORE]
        rows.append(['Rank agreement ρ'] + [('%+.2f' % S['ranks'][a]['cross_' + b]['rho']) if 'cross_' + b in S['ranks'].get(a, {}) else '–' for a, b in cols])
        d.table(s, ['MAE'] + ['%s→%s' % (lab[a], lab[b]) for a, b in cols], rows, 0.5, 1.35, 12.3, col_w=[2.4] + [1.2] * len(cols), size=14, row_h=0.42,
                bold_rows=(len(rows) - 1,))
        sig = sum(1 for a, b in cols if S['ranks'].get(a, {}).get('cross_' + b, {'p': 1})['p'] < 0.05)
        d.note(s, 'ρ: Spearman correlation between the MAE on the own test set and on the other dataset over the eight backbones; significant at 5%% for %s of %d columns.'
               % (word(sig), len(cols)), y=5.6)

    # ---------------------------------------------------------------- result 5
    s = d.new('Result 5: nine corruptions at three severities', notes='Models were trained without photometric augmentation; this describes the backbones, not a robust recipe.')
    hc = [tr for tr in TRAIN if all(k in CO.get(tr, {}) for k in CORE)]
    need(len(hc) == 2, 'corruption tests on both parts')
    if need(os.path.exists(fig('fig_corruption.png')), 'figure fig_corruption.png'):
        d.picture_fit(s, fig('fig_corruption.png'), 0.5, 1.3, 12.3, 3.4)
        y0 = 4.85
    else:
        d.picture_fit(s, fig('fig_corruptions.png'), 6.9, 1.4, 6.0, 4.2)
        y0 = 1.45
    items = []
    for tr in hc:
        rd = {k: CO[tr][k]['rd']['mean'] for k in CORE}
        kinds = {c: sum(CO[tr][k]['rd_by_kind'][c] for k in CORE) / len(CORE) for c in S['corruptions']}
        hard = max(kinds, key=kinds.get)
        items.append('%s: MAE rises by %.0f%% (%s) to %.0f%% (%s); largest effect: %s (%+.0f%%)'
                     % (PART[tr], min(rd.values()), nm[min(rd, key=rd.get)], max(rd.values()), nm[max(rd, key=rd.get)], CNAME[hard].lower(), kinds[hard]))
    d.bullets(s, items or ['DRAFT'], y=y0, w=12.3 if y0 > 2 else 6.1, size=17)

    # ---------------------------------------------------------------- result 6
    s = d.new('Result 6: deployment on a CPU', notes='The error is measured again after export and after quantization.')
    if need(all(k in eff for k in CORE), 'CPU deployment measurements'):
        rows = [[nm[k], '%.0f' % eff[k]['cpu_fp32_4t']['median_ms'] if 'cpu_fp32_4t' in eff[k] else '–',
                 '%.0f' % eff[k]['cpu_int8_4t']['median_ms'] if 'cpu_int8_4t' in eff[k] else '–',
                 f1(eff[k]['mae_onnx_fp32']) if 'mae_onnx_fp32' in eff[k] else '–', f1(eff[k]['mae_onnx_int8']) if 'mae_onnx_int8' in eff[k] else '–'] for k in CORE]
        d.table(s, ['Backbone', 'FP32 (ms)', 'INT8 (ms)', 'MAE, FP32', 'MAE, INT8'], rows, 0.5, 1.35, 7.0, col_w=[2.2, 1.1, 1.1, 1.2, 1.2], size=14, row_h=0.42)
        if os.path.exists(fig('fig_tradeoff.png')):
            d.picture_fit(s, fig('fig_tradeoff.png'), 7.8, 1.4, 5.1, 4.4)
        d.note(s, 'One 768 × 1024 frame, four threads, ONNX Runtime; MAE on the test frames of Part B.', y=6.35, size=12)
    else:
        d.bullets(s, ['DRAFT: the deployment measurements are not available yet'])

    # ---------------------------------------------------------------- failures
    s = d.new('Where the failures come from', notes='Two different causes: an undercount that is in the weights, and a dependence on batch statistics.')
    BG = S.get('bn_gap', {})
    if need(all(k in BG.get(tr, {}) for tr in TRAIN for k in CORE), 'measurement of the dependence on batch statistics'):
        rows = [[nm[k]] + [v for tr in TRAIN for v in ('%.2f' % BG[tr][k]['crop_ratio_batch_stats'], '%.2f' % BG[tr][k]['crop_ratio_stored_stats'])] for k in CORE]
        d.table(s, ['Predicted / target', 'A: batch', 'A: stored', 'B: batch', 'B: stored'], rows, 0.5, 1.35, 7.0, col_w=[2.2, 1.1, 1.1, 1.1, 1.1], size=14, row_h=0.42)
        d.bullets(s, [
            'Count on training crops divided by the target of the loss',
            'batch: normalization with batch statistics, as in training',
            'stored: with stored statistics, as in every test',
            '**A ratio below 1 in both modes: the undercount is in the weights**',
            '**A gap between the modes: the model depends on its training batch**',
        ], x=7.8, w=5.1, size=16)
    else:
        d.bullets(s, ['DRAFT: the measurement is not available yet'])

    s = d.new('Limitations', notes='Say these before the audience does.')
    d.bullets(s, [
        'One decoder, one loss and one budget: the ranking may change under another recipe',
        'Errors are above those of the best published lightweight counters; the study is about the comparison',
        'Validation sets of %d and %d images: the choice of the rate is itself noisy' % (D['sha']['images']['val'], D['shb']['images']['val']),
        'The learning-rate rule was changed during the study, on validation evidence; each change is dated in the protocol',
        'Synthetic corruptions are not real conditions; JHU-CROWD++ weather labels are an observation, not a controlled test',
        'A desktop CPU stands in for an edge computer; no embedded board was measured',
        'HAJJv2: count-level test on %s frames, licence of the videos to be confirmed' % num(D['hajj']['images']['test']) if 'hajj' in D else '',
    ], size=19)

    s = d.new('Conclusion', notes='Finish with what a practitioner can take away, then invite questions.')
    need(False, 'conclusion slide (written when the three seeds are complete)')
    d.bullets(s, ['DRAFT: written when the experiments are complete'])
    d._text(s, 0.6, 6.25, 12.1, 0.4, 'Thank you. Questions?', size=20, bold=True, color=ACCENT)

    props = d.prs.core_properties
    props.title = TITLE
    props.author = props.last_modified_by = '; '.join(a['name'] for a in AUTHORS)
    props.subject, props.keywords, props.comments, props.category = 'Crowd density estimation', 'crowd counting; lightweight neural networks', '', ''
    assert 'python' not in ('%s %s' % (props.author, props.last_modified_by)).lower()
    d.save(OUT)
    print('saved', OUT, '| slides', d.n)
    import win32com.client as win32
    app = win32.DispatchEx('PowerPoint.Application')
    try:
        pres = app.Presentations.Open(OUT, True, False, False)
        pres.SaveAs(OUT[:-5] + '.pdf', 32)
        pres.Close()
        print('exported PDF')
    finally:
        app.Quit()
    import fitz
    png = os.path.join(HERE, '_render')
    os.makedirs(png, exist_ok=True)
    for f in os.listdir(png):
        os.remove(os.path.join(png, f))
    doc = fitz.open(OUT[:-5] + '.pdf')
    for i, page in enumerate(doc, 1):
        page.get_pixmap(dpi=70).save(os.path.join(png, 'slide%02d.png' % i))
    print('rendered', len(doc), 'slides')
    if MISSING:
        print('DRAFT: %d part(s) missing' % len(MISSING))
        for m in MISSING:
            print('   -', m)
        if '--final' in sys.argv:
            sys.exit(1)
    else:
        print('COMPLETE: no part is missing')


if __name__ == '__main__':
    main()
