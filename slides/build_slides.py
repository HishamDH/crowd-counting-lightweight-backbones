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
    return ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][n] if n < 10 else str(n)


def remedy_line(S, bad):
    """Result 7: the repair, its control and the held-out runs, from the summary (review round 3)."""
    CL, BF, BC, HO = S['collapse'], S.get('bnft', {}), S.get('bnft_ctrl', {}), S.get('bnft_heldout', [])
    thr = lambda tr, k: 2 * CL[tr][k]['median']
    rep = sum(1 for tr, k, i in bad if BF[tr][k][str(i)]['test_mae'] <= thr(tr, k))
    txt = '**Repair: 1,000 steps with BN in test mode bring %s of %s below the threshold' % (word(rep), word(len(bad)))
    if all(str(i) in BC.get(tr, {}).get(k, {}) for tr, k, i in bad):
        txt += '; in training mode: %s' % word(sum(1 for tr, k, i in bad if BC[tr][k][str(i)]['test_mae'] <= thr(tr, k)))
    fb = [e for e in HO if e['failed_before'] and not e['near_zero'] and e['kind'] != 'grid' + S['lr_rates'][0]]
    if fb:
        txt += '; held-out failures: %s of %s' % (word(sum(1 for e in fb if not e['failed_after'])), word(len(fb)))
    return txt + '**'


def main():
    S = json.load(open(os.environ.get('CROWD_DRY_SUMMARY') or os.path.join(RES, 'summary.json')))
    M, X, CO, SEL, G, CH = S['main'], S['cross'], S['corruption'], S['selection'], S.get('lr_grid', {}), S.get('lr_choice', {})
    D = S['datasets']
    nm = {k: S['models'][k]['name'] for k in S['models']}
    full = {tr: all(k in M.get(tr, {}) and M[tr][k]['n_seeds'] == 5 for k in CORE) for tr in TRAIN}
    CL = S.get('collapse', {})
    have = {tr: all(k in M.get(tr, {}) for k in CORE) for tr in TRAIN}
    for tr in TRAIN:
        need(full[tr], 'five seeds for the eight backbones trained on %s' % PART[tr])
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
        'Five seeds per backbone and dataset (three planned, two added)',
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
        hv = S.get('tests_hier', {}).get(tr, {}).get('vs_best', {})
        ps = sorted(hv[k]['p_two_sided'] for k in hv)
        nh = next((i for i, pv in enumerate(ps) if pv * (len(ps) - i) >= 0.05), len(ps))
        msg.append('- separated from the best after Holm correction: %s of seven (Wilcoxon, pre-specified), %s (bootstrap over seeds and images)'
                   % (word(7 - nsep), word(nh)))
        ncol = sum(len(CL.get(tr, {}).get(k, {}).get('collapsed_seeds', [])) for k in CORE)
        if ncol:
            msg.append('- %s of %d runs failed silently and inflate some means (Result 7)' % (word(ncol).capitalize(), sum(len(CL[tr][k]['per_seed']) for k in CORE)))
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
            rows.append([nm[k]] + [('div.' if g[r]['diverged'] else ('%s%s%s' % (f1(g[r]['test_mae']), ' (z)' if g[r].get('collapsed') else '', ' *' if r == ch else '')))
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
        d.note(s, '* rate chosen on the validation images. (z) near-zero output. div.: the loss diverged. First seed, one run per cell.', y=6.35, size=12)

    # ---------------------------------------------------------------- result 3
    s = d.new('Result 3: what the choice of the checkpoint is worth', notes='Choosing the checkpoint on the test set makes every model look better without changing it.')
    hv = [tr for tr in TRAIN if all(k in SEL.get(tr, {}) for k in CORE)]
    need(len(hv) == 2, 'checkpoint traces on both parts')
    items = []
    for tr in hv:
        E = SEL[tr]
        col = {k: CL.get(tr, {}).get(k, {}).get('collapsed_seeds', []) for k in CORE}
        opt = [x for k in CORE for i, x in enumerate(E[k]['final_minus_oracle_percent']['per_seed']) if i not in col[k]]
        dv = [x for k in CORE for i, x in enumerate(E[k]['val_selected_minus_final']['per_seed']) if i not in col[k]]
        nf = sum(len(c) for c in col.values())
        items += ['%s: selecting on the test set lowers the reported MAE by %.1f%%%s' % (PART[tr], sum(opt) / len(opt), ' (failed runs left out)' if nf else ''),
                  '- selecting on the %d validation images changes the test MAE by %+.1f people on average%s'
                  % (E[CORE[0]]['n_val'], sum(dv) / len(dv), '; it avoids the silent failures' if nf else '')]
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
        EL = S.get('edge_laptop', {}).get('models', {})
        if EL:
            fk = min((k for k in CORE if 'cpu_fp32_4t' in EL.get(k, {})), key=lambda k: EL[k]['cpu_fp32_4t']['median_ms'])
            d.note(s, 'One 768 × 1024 frame, four threads, ONNX Runtime; MAE on the test frames of Part B. On a laptop CPU (i7-12650H) the '
                      'fastest model, %s, takes %.0f ms.' % (nm[fk], EL[fk]['cpu_fp32_4t']['median_ms']), y=6.35, size=12)
        else:
            d.note(s, 'One 768 × 1024 frame, four threads, ONNX Runtime; MAE on the test frames of Part B.', y=6.35, size=12)
    else:
        d.bullets(s, ['DRAFT: the deployment measurements are not available yet'])

    # ---------------------------------------------------------------- silently failed runs
    s = d.new('Result 7: silent failures, where they sit and a repair', notes='Training loss looks normal; the validation error and per-image statistics expose the failure.')
    BM, RC, V = S.get('bn_modes', {}), S.get('bn_recal', {}), S.get('variants', {})
    SN = S.get('collapse_sensitivity', {})
    bad = [(tr, k, i) for tr in TRAIN for k in CORE for i in CL.get(tr, {}).get(k, {}).get('collapsed_seeds', [])]
    if need(bad and SN and all(str(i) in BM.get(tr, {}).get(k, {}) and str(i) in RC.get(tr, {}).get(k, {}) for tr, k, i in bad), 'diagnosis of the failed runs'):
        rows = []
        for tr, k, i in bad:
            sib = [BM[tr][k][x]['backbone']['mae'] for x in BM[tr][k] if int(x) not in CL[tr][k]['collapsed_seeds']]
            rows.append(['%s, seed %d' % (nm[k], i + 1), f1(BM[tr][k][str(i)]['stored']['mae']), f1(BM[tr][k][str(i)]['backbone']['mae']),
                         '%.0f–%.0f' % (min(sib), max(sib)), f1(RC[tr][k][str(i)]['crops']['test_mae']), f1(RC[tr][k][str(i)]['images']['test_mae'])])
        d.table(s, ['Part B run', 'Stored', 'Image stats', 'Other seeds', 'Re-est. crops', 'Re-est. images'], rows, 0.5, 1.35, 8.0,
                col_w=[2.4, 1.0, 1.1, 1.1, 1.2, 1.2], size=13, row_h=0.45)
        n_b = sum(1 for b in bad if b[0] == 'shb')
        RP = S.get('repeats', {})
        reps = [RP.get(tr, {}).get(k, {}).get(str(i), {}) for tr, k, i in bad]
        rep_fail = sum(1 for (tr, k, i), r in zip(bad, reps) for t in ('fp32', 'rerun') if t in r and r[t]['test_mae'] > 2 * CL[tr][k]['median'])
        n_rep = sum(1 for r in reps for t in ('fp32', 'rerun') if t in r)
        d.bullets(s, [
            '%s of %d Part B runs, none of %d on Part A' % (word(n_b).capitalize(), SN['shb']['n_runs'], SN['sha']['n_runs']),
            'Normal training loss; the validation error flags all of them',
            'Image statistics in the backbone: like the other seeds treated alike',
            'Re-estimated population statistics: repair only %s of %s' % (word(sum(1 for tr, k, i in bad if RC[tr][k][str(i)]['crops']['test_mae'] < 2 * CL[tr][k]['median'])), word(len(bad))),
            'Repeated with the same seed: %s of %d repetitions fail' % (word(rep_fail), n_rep) if n_rep else 'Repetitions pending',
            remedy_line(S, bad),
        ], x=8.7, w=4.3, size=14)
        d.note(s, 'Image stats: each test image normalized with its own statistics in the backbone. Other seeds: same score for the seeds that did not fail. Nothing retrained.', y=6.35, size=11)
    else:
        d.bullets(s, ['DRAFT: the diagnosis is not available yet'])

    s = d.new('Limitations', notes='Say these before the audience does.')
    d.bullets(s, [
        'One decoder, one loss, one budget, 16-bit arithmetic: the ranking and the failures may change under another recipe',
        'Errors are above those of the best published lightweight counters; the study is about the comparison',
        'Validation sets of %d and %d images: the choice of the rate is itself noisy (a second GPU chose other rates)' % (D['sha']['images']['val'], D['shb']['images']['val']),
        'Seeds 4 and 5 and the failure rule came after the first two silent failures; the repair settings and the extra 8-bit recipes after test errors were seen; every change is dated in the protocol',
        'The failures are repaired after training, not prevented; tests concern these trained models (5 seeds, 8 backbones)',
        'Synthetic corruptions; latency on a desktop and a laptop x86 CPU only; no embedded board',
        'HAJJv2: count-level test on %s frames, licence of the videos to be confirmed' % num(D['hajj']['images']['test']) if 'hajj' in D else '',
    ], size=18)

    s = d.new('Conclusion', notes='Finish with what a practitioner can take away, then invite questions.')
    if need(full['sha'] and full['shb'] and bool(CL), 'conclusion slide (all five seeds complete)'):
        A = M['sha']
        span = max(A[k]['mae']['mean'] for k in CORE) - min(A[k]['mae']['mean'] for k in CORE)
        rmax = 0.0
        for k in CORE:
            ok = [G['sha'][k][r]['test_mae'] for r in S['lr_rates'] if not G['sha'][k][r]['diverged'] and not G['sha'][k][r].get('collapsed')]
            rmax = max(rmax, max(ok) - G['sha'][k][CH['sha'][k]['lr']]['test_mae'])
        nsig = sum(1 for tr in TRAIN for key, r in S['ranks'][tr].items() if key.startswith('cross_') and r['p'] < 0.05 and r['rho'] > 0)
        ntg = sum(1 for tr in TRAIN for key in S['ranks'][tr] if key.startswith('cross_'))
        n_b = sum(len(CL['shb'][k]['collapsed_seeds']) for k in CORE)
        d.bullets(s, [
            'On Part A the eight backbones span %.1f people; a poor rate costs a single backbone up to %.1f over its tuned rate' % (span, rmax),
            'Away from the training data, the rank correlation with the home ranking is significant for %s of %d targets (before correction)' % (word(nsig), ntg),
            '**Practice 1:** choose the rate per backbone and per part on held-out training images',
            '**Practice 2:** fix the checkpoint rule in advance; never choose on the test set',
            '**Practice 3:** at least five seeds; report the median and the failures next to the mean',
            '**Practice 4:** check the validation error of the final weights; if it betrays a failure, consider a short phase with BN in test mode (%s of %d Part B runs failed)'
            % (word(n_b), sum(len(CL['shb'][k]['per_seed']) for k in CORE)),
        ], size=18)
    else:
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
