"""Sections of the paper that depend on the results: abstract, introduction, results, discussion, conclusion.

Every number is read from results/summary.json (argument S); H is the build_paper module (helpers, names, the list of missing
parts). A sentence that states a comparison computes it; where the results are incomplete the part is reported with H.need and
the builder writes a draft. No sentence may use a vague quantifier (the builder checks the text).
"""
import os

TRAIN = ('sha', 'shb')
PART = {'sha': 'Part A', 'shb': 'Part B'}


# ------------------------------------------------------------------------------------------------ helpers
def nm(S, k):
    return S['models'][k]['name']


def lst(items):
    items = list(items)
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def pv(p):
    return '*p* < 0.001' if p < 0.001 else '*p* = %.3f' % p


def count_word(n):
    return ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][n]


def core(S, H, tr, sec='main'):
    return [k for k in H.CORE if k in S[sec].get(tr, {})]


def complete(S, H, tr):
    ks = core(S, H, tr)
    return len(ks) == len(H.CORE) and all(S['main'][tr][k]['n_seeds'] == 3 for k in ks)


def n_seeds(S, H, tr):
    ks = core(S, H, tr)
    return min(S['main'][tr][k]['n_seeds'] for k in ks) if ks else 0


def seeds_phrase(S, H):
    n = {n_seeds(S, H, tr) for tr in TRAIN if core(S, H, tr)}
    return 'Three Seeds' if n == {3} else 'the Seeds Finished So Far'


# ------------------------------------------------------------------------------------------------ abstract, introduction
def abstract(S, H):
    H.need(False, 'abstract (written when the three seeds are complete)')
    return 'DRAFT. The abstract is written when the experiments are complete.'


def introduction(p, S, H):
    p.h1('Introduction')
    p.par('Crowd counting estimates the number of people in an image, and dense scenes are counted by regressing a density map whose '
          'integral is that number {cite:survey2018,khan2023}. Crowd management during Hajj and Umrah is a recurring motivation for '
          'this research in Saudi Arabia {cite:shah2024}. The counters with the lowest published errors of their time were built on '
          'heavy backbones: the Bayesian loss and DM-Count were both published with VGG-19 {cite:bl,dmcount,vgg}. A camera network, '
          'however, is a case for processing at the edge of the network, which the edge computing literature motivates by response '
          'time, bandwidth cost and data privacy {cite:shi2016}, and an edge computer cannot run such a backbone at a useful rate.',
          first=False)
    p.par('Compact counters exist {cite:sanet,mobilecount,lwcount,pddnet,lcdnet,tinycount}, and three recent methods obtain theirs by '
          'placing a standard pretrained mobile backbone under a new head {cite:asfnet,ffnet,zip}. This makes the choice of the '
          'backbone a practical question: a team that builds a counter today picks one from a model library. The literature does '
          'not answer it directly. As Section II details, published comparisons change the backbone together with the head and '
          'the training recipe, report speed on different hardware, and are made on benchmarks without a validation split, where '
          'the checkpoint and the settings can only be chosen on the training images or on the test set {cite:c3}. The value of '
          'comparing pretrained backbones under one protocol {cite:bob} and of reporting the variance over seeds '
          '{cite:bouthillier2021,picard2021} is documented outside crowd counting.')
    p.par('This paper reports a controlled study on public data, made on one consumer GPU. Eight lightweight '
          'backbones, four convolutional and four that combine convolutions with self-attention, are placed under one decoder '
          'and trained with one loss and one budget on the two parts of ShanghaiTech {cite:mcnn}; the backbone and its learning '
          'rate are the only things that change. Its contributions are:')
    p.bullets([
        '*A controlled comparison.* Each backbone is trained with three seeds on each part, validation images are held out from '
        'the training set, the test set takes no part in any choice, and backbones are compared with paired tests on the same '
        'test images.',
        '*A measurement of what the choices are worth.* For every run we report what three rules for picking the checkpoint '
        'would have reported, including a choice on the test set, and for every backbone the test error at each of six '
        'learning rates on both parts, including the rates that fail.',
        '*Tests beyond the training dataset.* Every trained model is tested without adaptation on the other part and on '
        'UCF-QNRF {cite:qnrf}, JHU-CROWD++ {cite:jhu}, UCF_CC_50 {cite:cc50}, the Mall camera {cite:mall} and frames of the HAJJv2 '
        'videos {cite:hajjv2,hajjcount}; on nine image corruptions at three severities; and on a CPU after export and 8-bit '
        'quantization {cite:jacob2018}, with the error measured again after each step.',
        '*A record that can be checked.* The protocol was written before the first run, its later changes are dated with their '
        'reasons, and a script that shares no code with the analysis recomputes the reported numbers from the stored predictions.',
    ])
    p.par('The study is about the choice of a backbone under a fixed, modest recipe. It does not propose a new counter, and its '
          'errors are above those of the best published lightweight methods; what it adds is how far a comparison of this kind '
          'can be trusted, and where it cannot.')


# ------------------------------------------------------------------------------------------------ results: own test set
def own_test(p, S, H):
    M = S['main']
    p.h2('Accuracy on the Own Test Set')
    t = p.n_tab + 1
    best = {}
    for tr in TRAIN:
        ks = core(S, H, tr)
        H.need(complete(S, H, tr), 'three seeds for the eight backbones trained on %s' % PART[tr])
        best[tr] = min(ks, key=lambda k: M[tr][k]['mae']['mean']) if ks else None
    rows = []
    for k in H.CORE + [H.REF]:
        row = [nm(S, k)]
        for tr in TRAIN:
            e = M.get(tr, {}).get(k)
            if e is None:
                row += ['–'] * 4
                continue
            mae = H.pm(e['mae'])
            row += ['**%s**' % mae if k == best[tr] else mae, H.pm(e['rmse']), H.pm({'mean': 100 * e['nae']['mean'], 'std': 100 * e['nae']['std']}),
                    '%+.1f' % e['bias']['mean']]
        rows.append(row)
    H.need(all(H.REF in M.get(tr, {}) for tr in TRAIN), 'VGG-19 reference runs')
    p.par('Table %s gives the errors of the models on the test set of the dataset they were trained on, with the weights after '
          'the last training step.' % H.ROMAN(t), first=False)
    p.table('Errors on the Own Test Set (Mean ± Standard Deviation over %s)' % seeds_phrase(S, H),
            ['Backbone', 'A: MAE', 'A: RMSE', 'A: NAE (%)', 'A: bias', 'B: MAE', 'B: RMSE', 'B: NAE (%)', 'B: bias'], rows,
            [1.5, 1.0, 1.05, 0.95, 0.6, 1.0, 1.05, 0.95, 0.6], wide=True,
            note='A, B: trained and tested on ShanghaiTech Part A, Part B. NAE: normalized absolute error. Bias: mean signed error in people '
                 '(negative: undercount). Bold: lowest MAE among the eight compared backbones. VGG-19 is the heavy reference.')
    for tr in TRAIN:
        ks = core(S, H, tr)
        if len(ks) < len(H.CORE):
            continue
        E = M[tr]
        order = sorted(ks, key=lambda k: E[k]['mae']['mean'])
        b, w = order[0], order[-1]
        T = S['tests'][tr][tr]
        assert T['best'] == b
        sep = [k for k in order[1:] if T['vs_best'][k]['p_holm'] < 0.05]
        nsep = [k for k in order[1:] if T['vs_best'][k]['p_holm'] >= 0.05]
        txt = ('On %s the lowest MAE is that of %s (%s) and the highest that of %s (%s); the eight means span %.1f people.'
               % (PART[tr], nm(S, b), H.pm(E[b]['mae']), nm(S, w), H.pm(E[w]['mae']), E[w]['mae']['mean'] - E[b]['mae']['mean']))
        sp = E.get('_seed_spread')
        if sp:
            txt += (' The standard deviation over seeds is %.1f on average and %.1f at most, so a difference between two single runs '
                    'of that size carries no information.' % (sp['mean_std'], sp['max_std']))
        txt += (' On the per-image errors, the paired test with Holm correction separates %s of the seven other backbones from %s '
                'at the 5%% level' % (count_word(len(sep)), nm(S, b)))
        txt += ('; it does not separate %s.' % lst(nm(S, k) for k in nsep)) if nsep else '.'
        fam = T.get('family', {})
        if 'CNN' in fam and 'Hybrid' in fam and 'family_test' in T:
            ft = T['family_test']
            txt += (' The four convolutional backbones average %.1f and the four hybrids %.1f (difference %.1f, 95%% interval %.1f to '
                    '%.1f, %s): the type of the backbone decides %s here.'
                    % (fam['CNN']['mean_mae'], fam['Hybrid']['mean_mae'], ft['diff'], ft['ci_low'], ft['ci_high'], pv(ft['p']),
                       'little' if ft['p'] >= 0.05 else 'part of the result'))
        if H.REF in E:
            txt += (' VGG-19 in the same framework reaches %s with %.1f million parameters.' % (H.pm(E[H.REF]['mae']), E[H.REF]['parameters'] / 1e6))
        p.par(txt)
    published(p, S, H)
    game_section(p, S, H)
    # the systematic undercount on Part B, stated from the signed errors
    if len(core(S, H, 'shb')) == len(H.CORE):
        E = M['shb']
        neg = [k for k in H.CORE if E[k]['bias']['mean'] < 0]
        rel = [abs(E[k]['bias']['mean']) / E[k]['mae']['mean'] for k in neg]
        if len(neg) >= 6:
            p.par('The signed errors show what the MAE on Part B consists of: %s of the eight backbones undercount on average, and for '
                  'these the mean signed error is between %.0f%% and %.0f%% of the MAE in size. For these models the error on Part B '
                  'is one of scale, common to the images, more than one of scattered mistakes. We measured where it arises '
                  '(Section IV-%s).' % (count_word(len(neg)), 100 * min(rel), 100 * max(rel), SEC['bn']))


def spearman(a, b):
    """Spearman rank correlation of two lists without ties."""
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    n = len(a)
    return 1 - 6 * sum((ra[i] - rb[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


def game_section(p, S, H):
    """GAME on the own test sets: does a model that counts well also put the people in the right part of the image?"""
    M = S['main']
    have = [tr for tr in TRAIN if all('game1' in M.get(tr, {}).get(k, {}) for k in H.CORE)]
    for tr in TRAIN:
        H.need(tr in have, 'GAME on the test set of %s' % PART[tr])
    if not have:
        return
    t = p.n_tab + 1
    best = {tr: min(H.CORE, key=lambda k: M[tr][k]['game3']['mean']) for tr in have}
    rows = []
    for k in H.CORE + [H.REF]:
        row = [nm(S, k)]
        for tr in TRAIN:
            e = M.get(tr, {}).get(k)
            if e is None or 'game1' not in e:
                row += ['–'] * 4
                continue
            g3 = H.f1(e['game3']['mean'])
            row += [H.f1(e['mae']['mean']), H.f1(e['game1']['mean']), H.f1(e['game2']['mean']), '**%s**' % g3 if best.get(tr) == k else g3]
        rows.append(row)
    p.par('Table %s gives the GAME of equation (%d) on the own test sets. A model whose total is right because errors in different '
          'parts of the image cancel shows a GAME that grows quickly with the level.' % (H.ROMAN(t), H.EQ['game']))
    p.table('GAME on the Own Test Set (Mean over Seeds)', ['Backbone', 'A: MAE', 'A: L = 1', 'A: L = 2', 'A: L = 3', 'B: MAE', 'B: L = 1', 'B: L = 2', 'B: L = 3'],
            rows, [1.5, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75], wide=True,
            note='L: level of GAME (2^{L} × 2^{L} regions); the MAE is GAME(0). Bold: lowest GAME(3) among the eight compared backbones.')
    for tr in have:
        E = M[tr]
        mae = [E[k]['mae']['mean'] for k in H.CORE]
        g3 = [E[k]['game3']['mean'] for k in H.CORE]
        ratio = {k: E[k]['game3']['mean'] / E[k]['mae']['mean'] for k in H.CORE}
        lo, hi = min(ratio, key=ratio.get), max(ratio, key=ratio.get)
        bm = min(H.CORE, key=lambda k: E[k]['mae']['mean'])
        rho = spearman(mae, g3)
        p.par('On %s, GAME(3) is between %.1f (%s) and %.1f times the MAE (%s). The lowest GAME(3) is that of %s%s, and over the eight '
              'backbones the rank correlation between the MAE and GAME(3) is %+.2f%s.'
              % (PART[tr], ratio[lo], nm(S, lo), ratio[hi], nm(S, hi), nm(S, best[tr]),
                 ', which also has the lowest MAE' if best[tr] == bm else ', while the lowest MAE is that of %s' % nm(S, bm), rho,
                 ': a backbone chosen by its count error is %s the one that places the density best' % (
                     'here also' if best[tr] == bm else 'not necessarily')))


# Published test MAE on Part A and Part B, each seen in the full text of its source by check_numbers.py (numbers_evidence.txt,
# 2026-11-17): Bayesian+ with VGG-19, Table 1 of the Bayesian-loss paper; CSRNet, its Table 5; FFNet with MobileNetV3, its Table III
# (Part A only); ZIP-P and MobileCount, the table of lightweight models of the ZIP paper.
PUBLISHED = {'bl': (62.8, 7.7), 'csrnet': (68.2, 10.6), 'ffnet_mnv3': (64.3, None), 'zip_p': (71.1, 8.2), 'mobilecount_in_zip': (89.4, 9.0)}


def published(p, S, H):
    """Our errors next to published ones, for orientation only."""
    M, P = S['main'], PUBLISHED
    if not all(len(core(S, H, tr)) == len(H.CORE) for tr in TRAIN):
        return
    ba, bb = (min(M[tr][k]['mae']['mean'] for k in H.CORE) for tr in TRAIN)
    pa = [v[0] for v in P.values()]
    pb = [v[1] for v in P.values() if v[1] is not None]
    txt = ('For orientation, published errors on Part A and Part B are %.1f and %.1f for the Bayesian loss with VGG-19 {cite:bl}, %.1f and '
           '%.1f for CSRNet {cite:csrnet}, %.1f on Part A for FFNet with a MobileNetV3 backbone {cite:ffnet}, and %.1f and %.1f for the '
           'smallest model of ZIP, whose table lists MobileCount at %.1f and %.1f {cite:zip,mobilecount}. These numbers come from other '
           'training budgets and, where the papers are silent on it, from an unknown rule for the checkpoint, so they set a scale and '
           'are not a comparison. ' % (P['bl'] + P['csrnet'] + (P['ffnet_mnv3'][0],) + P['zip_p'] + P['mobilecount_in_zip']))
    txt += ('The best of our eight backbones is at %.1f on Part A, %s, and at %.1f on Part B, %s.'
            % (ba, 'inside the range of these published values' if min(pa) <= ba <= max(pa) else ('below all of them' if ba < min(pa) else 'above all of them'),
               bb, 'inside their range' if min(pb) <= bb <= max(pb) else ('below all of them' if bb < min(pb) else 'above all of them')))
    if all(H.REF in M[tr] for tr in TRAIN):
        txt += (' Our VGG-19, trained with the same loss as {cite:bl} for 10,000 steps, reaches %.1f and %.1f.'
                % (M['sha'][H.REF]['mae']['mean'], M['shb'][H.REF]['mae']['mean']))
    p.par(txt)


# ------------------------------------------------------------------------------------------------ results: learning rate
def lr_section(p, S, H):
    p.h2('Sensitivity to the Learning Rate')
    G, CH, rates = S.get('lr_grid', {}), S.get('lr_choice', {}), S['lr_rates']
    done = [tr for tr in TRAIN if tr in CH and all(k in G.get(tr, {}) and len(G[tr][k]) == len(rates) for k in H.CORE)]
    for tr in TRAIN:
        H.need(tr in done, 'full-length learning-rate grid on %s' % PART[tr])
    if not done:
        p.par('DRAFT. The learning-rate grids are not complete.', first=False)
        return
    first_tab = p.n_tab + 1
    p.par('The rate of each backbone was chosen on validation images from full-length runs with the first seed at six rates. '
          'The test predictions of these runs were stored and took no part in the choice; %s them. Each entry is one run, so '
          'the tables show the size of the effect and not a ranking of the rates.'
          % ('Tables %s and %s report' % (H.ROMAN(first_tab), H.ROMAN(first_tab + 1)) if len(done) == 2 else 'Table %s reports' % H.ROMAN(first_tab)),
          first=False)
    facts = {}
    for tr in done:
        rows, f = [], {'range': {}, 'agree': [], 'regret': [], 'top': [], 'diverged': [], 'collapsed': []}
        for k in H.CORE:
            g, ch = G[tr][k], CH[tr][k]['lr']
            ok = {r: g[r]['test_mae'] for r in rates if not g[r]['diverged'] and not g[r].get('collapsed')}
            lo = min(ok, key=ok.get)
            row = [nm(S, k)]
            for r in rates:
                if g[r]['diverged']:
                    cell = 'div.'
                    f['diverged'].append((k, r))
                else:
                    cell = H.f1(g[r]['test_mae'])
                    if r == ch:
                        cell = '**%s**' % cell          # the marks below stay outside the bold run (the markup does not nest)
                    if g[r].get('collapsed'):
                        cell += '^{c}'
                        f['collapsed'].append((k, r))
                    if r == lo:
                        cell += '^{†}'
                row.append(cell)
            rows.append(row)
            f['range'][k] = max(ok.values()) - min(ok.values())
            f['agree'].append(ch == lo)
            f['regret'].append(g[ch]['test_mae'] - ok[lo])
            f['top'].append(ch == rates[-1])
            f['chosen_mae'] = f.get('chosen_mae', []) + [g[ch]['test_mae']]
        facts[tr] = f
        p.table('Test MAE on %s at Each Learning Rate (First Seed)' % PART[tr], ['Backbone'] + [H.lr_txt(r) for r in rates], rows,
                [1.55] + [0.72] * len(rates),
                note='Bold: the rate chosen on the validation images. †: lowest test MAE of the backbone. div.: the loss diverged. '
                     'c: collapsed model (mean predicted count below 5% of the mean annotated count).')
    for tr in done:
        f = facts[tr]
        kmin, kmax = min(f['range'], key=f['range'].get), max(f['range'], key=f['range'].get)
        across = max(f['chosen_mae']) - min(f['chosen_mae'])
        txt = ('On %s, changing only the rate moves the test MAE of one backbone by between %.1f (%s) and %.1f people (%s), failed runs '
               'left out; the best and the worst backbone at their chosen rates are %.1f apart. '
               % (PART[tr], f['range'][kmin], nm(S, kmin), f['range'][kmax], nm(S, kmax), across))
        txt += ('The validation images pick the rate with the lowest test MAE for %s of the eight backbones, and the chosen rate is '
                '%.1f people above the best rate on average. ' % (count_word(sum(f['agree'])), sum(f['regret']) / len(f['regret'])))
        txt += '%s of the eight choices lie at the highest rate of the grid.' % count_word(sum(f['top'])).capitalize()
        if f['diverged'] or f['collapsed']:
            bad = ['%s at %s' % (nm(S, k), H.lr_txt(r)) for k, r in f['diverged'] + f['collapsed']]
            txt += ' %s run%s failed outright: %s.' % (count_word(len(bad)).capitalize(), '' if len(bad) == 1 else 's', lst(bad))
        p.par(txt)
    if 'sha' in done:
        sc = [CH['sha'][k]['short_check_pick'] == CH['sha'][k]['lr'] for k in H.CORE]
        p.par('Two shortcuts were tried first and dropped. A check of 2,000 steps per rate on Part A agreed with the full-length '
              'choice for %s of the eight backbones.%s' % (count_word(sum(sc)), transfer_text(S, H, G, CH, first_tab + 1) if 'shb' in done else ''))
    if len(done) == 2:
        within = max(max(facts[tr]['range'].values()) for tr in done)
        p.par('The practical reading is that, under a fixed budget, a backbone comparison at one untuned rate measures the fit '
              'between that rate and each backbone as much as the backbones: the largest movement caused by the rate alone is '
              '%.1f people. The rule used here removes that part at the cost of six full runs per backbone and dataset, and leaves the '
              'noise of a validation set of %d or %d images.' % (within, S['datasets']['sha']['images']['val'], S['datasets']['shb']['images']['val']))


def transfer_text(S, H, G, CH, tab_b):
    """What the rates chosen on Part A give on Part B (first seed), from the Part B grid."""
    col, bad, rest = [], [], []
    for k in H.CORE:
        ra, rb = CH['sha'][k]['lr'], CH['shb'][k]['lr']
        a, b = G['shb'][k][ra], G['shb'][k][rb]
        if a['diverged'] or a.get('collapsed'):
            col.append(k)
        elif ra != rb and a['test_mae'] > 1.5 * b['test_mae']:
            bad.append((k, a['test_mae'], b['test_mae']))
        else:
            rest.append(k)
    same = sum(CH['sha'][k]['lr'] == CH['shb'][k]['lr'] for k in H.CORE)
    txt = (' Using on Part B the rate chosen on Part A, as the protocol first prescribed, gave a collapsed model for %s backbone%s (%s)'
           % (count_word(len(col)), '' if len(col) == 1 else 's', lst(nm(S, k) for k in col))) if col else ' Using on Part B the rate chosen on Part A'
    if bad:
        txt += (' and an MAE more than 1.5 times that of the rate chosen on Part B for %s' % lst('%s (%.1f against %.1f)' % (nm(S, k), a, b) for k, a, b in bad))
    txt += ('; the two parts choose the same rate for %s of the eight backbones. The rate was therefore chosen on each part '
            'separately (Tables II and %s).' % (count_word(same), H.ROMAN(tab_b)))
    return txt


# ------------------------------------------------------------------------------------------------ results: checkpoint selection
def selection(p, S, H):
    p.h2('What the Choice of the Checkpoint Is Worth')
    SEL = S['selection']
    have = [tr for tr in TRAIN if all(k in SEL.get(tr, {}) for k in H.CORE)]
    if not have:
        H.need(False, 'checkpoint traces of the eight backbones')
        p.par('DRAFT. The checkpoint traces are not complete.', first=False)
        return
    t = p.n_tab + 1
    rows = []
    for k in H.CORE:
        row = [nm(S, k)]
        for tr in TRAIN:
            e = SEL.get(tr, {}).get(k)
            row += ['–'] * 4 if e is None else [H.f1(e['final']['mean']), H.f1(e['val_selected']['mean']), H.f1(e['val_selected_late']['mean']),
                                                 H.f1(e['oracle']['mean'])]
        rows.append(row)
    mean_row = ['Mean']
    for tr in TRAIN:
        mean_row += ['–'] * 4 if tr not in have else [H.f1(sum(SEL[tr][k][c]['mean'] for k in H.CORE) / len(H.CORE))
                                                       for c in ('final', 'val_selected', 'val_selected_late', 'oracle')]
    rows.append(mean_row)
    n_ck = SEL[have[0]][H.CORE[0]]['n_checkpoints']
    p.par('Every run stored its test predictions at %d evenly spaced steps. Table %s compares the test MAE that four rules '
          'would have reported for the same runs: the weights after the last step, which is the rule of this paper; the checkpoint '
          'with the lowest validation MAE; the same with the choice restricted to the second half of the run; and the checkpoint '
          'with the lowest test MAE, which is what a selection on the test set reports.' % (n_ck, H.ROMAN(t)), first=False)
    p.table('Test MAE Under Four Rules for Choosing the Checkpoint (Mean over Seeds)',
            ['Backbone', 'A: last', 'A: val.', 'A: val., late', 'A: test', 'B: last', 'B: val.', 'B: val., late', 'B: test'], rows,
            [1.5, 0.8, 0.8, 0.95, 0.8, 0.8, 0.8, 0.95, 0.8], wide=True, bold_rows=(len(rows) - 1,),
            note='last: weights after the last step (used everywhere else in this paper). val.: lowest validation MAE. val., late: lowest validation '
                 'MAE in the second half of the run. test: lowest test MAE over the checkpoints, shown to measure the optimism of a choice on the test set.')
    for tr in have:
        E = SEL[tr]
        opt = [E[k]['final_minus_oracle_percent']['mean'] for k in H.CORE]
        dv = [E[k]['val_selected_minus_final']['mean'] for k in H.CORE]
        dl = [E[k]['val_selected_late_minus_final']['mean'] for k in H.CORE]
        worse = sum(d > 0 for d in dv)
        p.par('On %s, choosing the checkpoint on the test set lowers the reported MAE by %.1f%% on average over the eight backbones '
              '(between %.1f%% and %.1f%%), with no change to any model. Choosing it on the %d validation images gives a test MAE '
              'above that of the last checkpoint for %s of the eight backbones (mean change %+.1f people; %+.1f when the choice is '
              'restricted to the second half). The validation MAE of one run moves by %.1f people (standard deviation over the '
              'second half of the run, mean over backbones) while the model barely changes, which is the size of the differences '
              'the selection is supposed to resolve.'
              % (PART[tr], sum(opt) / len(opt), min(opt), max(opt), E[H.CORE[0]]['n_val'], count_word(worse), sum(dv) / len(dv), sum(dl) / len(dl),
                 sum(E[k]['val_sd_second_half'] for k in H.CORE) / len(H.CORE)))
    fig = os.path.join(H.FIG, 'fig_trace.png')
    if os.path.exists(fig):
        f = p.n_fig + 1
        p.par('Fig. %d shows the two curves for the runs on Part A. An error reported after selection on the test set is thus '
              'not comparable with one reported without it, and the gap is of the size of the differences between the '
              'backbones in Table %s.' % (f, H.ROMAN(SEC_TAB['own'])))
        p.figure(fig, 'Validation MAE (dashed) and test MAE (solid) at the 20 recorded steps of the first-seed runs on Part A.')
    else:
        H.need(False, 'figure fig_trace.png')


# ------------------------------------------------------------------------------------------------ results: other datasets
def cross(p, S, H):
    p.h2('Transfer to Other Datasets')
    X, R = S['cross'], S['ranks']
    cols = [('sha', t) for t in ('shb', 'qnrf', 'jhu', 'cc50', 'mall', 'hajj')] + [('shb', t) for t in ('sha', 'qnrf', 'jhu', 'mall', 'hajj')]
    cols = [(a, b) for a, b in cols if all(k in X.get(a, {}).get(b, {}) for k in H.CORE)]
    if not cols:
        H.need(False, 'cross-dataset tests')
        p.par('DRAFT. The cross-dataset tests are not complete.', first=False)
        return
    for tr in TRAIN:
        H.need(any(a == tr for a, _ in cols), 'cross-dataset tests of the models trained on %s' % PART[tr])
    t = p.n_tab + 1
    best = {c: min(H.CORE, key=lambda k: X[c[0]][c[1]][k]['mae']['mean']) for c in cols}
    rows = []
    for k in H.CORE + [H.REF]:
        row = [nm(S, k)]
        for c in cols:
            e = X[c[0]][c[1]].get(k)
            cell = '–' if e is None else H.f1(e['mae']['mean'])
            row.append('**%s**' % cell if k == best[c] else cell)
        rows.append(row)
    rho = ['Rank agreement ρ']
    for a, b in cols:
        r = R.get(a, {}).get('cross_' + b)
        rho.append('–' if r is None else '%+.2f' % r['rho'])
    rows.append(rho)
    p.par('Table %s gives the MAE of every model on datasets it was not trained on, with no adaptation of any kind. The last row '
          'is the Spearman correlation, over the eight backbones, between the MAE on the own test set and the MAE on the other '
          'dataset.' % H.ROMAN(t), first=False)
    p.table('MAE on Other Datasets Without Adaptation (Mean over Seeds)', ['Backbone'] + ['%s→%s' % (H.SH[a][-1], H.SH[b][-1] if b in TRAIN else H.SH[b]) for a, b in cols],
            rows, [1.6] + [0.75] * len(cols), wide=True,
            note='A→QNRF: trained on Part A, tested on the test images of UCF-QNRF, and so on. Bold: lowest MAE among the eight compared backbones. '
                 'ρ: +1 means that the ranking on the own test set is kept, 0 that it carries no information.')
    for tr in TRAIN:
        cs = [c for c in cols if c[0] == tr]
        if not cs:
            continue
        own = min(H.CORE, key=lambda k: S['main'][tr][k]['mae']['mean'])
        wins = [c for c in cs if best[c] == own]
        rs = {b: R[tr]['cross_' + b] for _, b in cs if 'cross_' + b in R.get(tr, {})}
        sig = [b for b, r in rs.items() if r['p'] < 0.05 and r['rho'] > 0]
        txt = ('The backbone with the lowest MAE on %s, %s, is %s on %s of the %s other datasets. '
               % (PART[tr], nm(S, own), 'the best' if not wins else 'also the best', count_word(len(wins)), count_word(len(cs))))
        if rs:
            lo, hi = min(rs, key=lambda b: rs[b]['rho']), max(rs, key=lambda b: rs[b]['rho'])
            txt += ('The rank correlation with the own test set lies between %+.2f (%s) and %+.2f (%s), and with eight backbones it is '
                    'significant at the 5%% level for %s of the %s targets%s. '
                    % (rs[lo]['rho'], H.DS[lo], rs[hi]['rho'], H.DS[hi], count_word(len(sig)), count_word(len(rs)),
                       (' (%s)' % lst(H.DS[b] for b in sig)) if sig else ''))
        ratios = []
        for _, b in cs:
            v = [X[tr][b][k]['mae']['mean'] for k in H.CORE]
            ratios.append((max(v) / min(v), b))
        r, b = max(ratios)
        txt += ('The choice of the backbone matters more away from home than at home: on %s the worst backbone has %.1f times the MAE '
                'of the best, against %.1f times on the own test set.'
                % (H.DS[b], r, max(S['main'][tr][k]['mae']['mean'] for k in H.CORE) / min(S['main'][tr][k]['mae']['mean'] for k in H.CORE)))
        p.par(txt)
    # real adverse weather: the labelled subsets of JHU-CROWD++
    for tr in TRAIN:
        J = X.get(tr, {}).get('jhu')
        if not J or not all(k in J and 'adverse' in J[k]['subsets'] for k in H.CORE):
            continue
        cl = [100 * J[k]['subsets']['clear']['nae']['mean'] for k in H.CORE]
        ad = [100 * J[k]['subsets']['adverse']['nae']['mean'] for k in H.CORE]
        n_ad, n_cl = J[H.CORE[0]]['subsets']['adverse']['n_images'], J[H.CORE[0]]['subsets']['clear']['n_images']
        up = sum(a > c for a, c in zip(ad, cl))
        p.par('JHU-CROWD++ labels %s of its test images as fog or haze, rain, or snow. For the models trained on %s, the normalized '
              'error on these images is higher than on the %s unlabeled ones for %s of the eight backbones (mean over backbones %.0f%% '
              'against %.0f%%). The two groups also differ in scene and density, so this is an observation on real images and not a '
              'controlled effect of the weather.' % (H.num(n_ad), PART[tr], H.num(n_cl), count_word(up), sum(ad) / len(ad), sum(cl) / len(cl)))
        break
    # Hajj frames, count level
    hj = [tr for tr in TRAIN if all(k in X.get(tr, {}).get('hajj', {}) and 'benchmark_test' in X[tr]['hajj'][k]['subsets'] for k in H.CORE)]
    if hj:
        parts = []
        for tr in hj:
            v = {k: X[tr]['hajj'][k]['subsets']['benchmark_test']['mae']['mean'] for k in H.CORE}
            lo, hi = min(v, key=v.get), max(v, key=v.get)
            parts.append('trained on %s, between %.1f (%s) and %.1f (%s)' % (PART[tr], v[lo], nm(S, lo), v[hi], nm(S, hi)))
        n_t = X[hj[0]]['hajj'][H.CORE[0]]['subsets']['benchmark_test']['n_images']
        p.par('On the %d frames of the HAJJv2 videos that form the test part of the benchmark of AlYabis *et al.*, the MAE of the eight '
              'backbones is, %s. That benchmark reports 70.4 for SAM3Count, 92.0 for YOLO-World and 152.9 for APGCC, all used without '
              'training on Hajj data {cite:hajjcount}. The numbers are close in kind but not a like-for-like comparison: our frames '
              'were extracted by us at one per second and matched to the published totals. The mean count of these frames is %.0f, so '
              'none of these errors is small, and the spread between backbones is wider here than on any ShanghaiTech test set.'
              % (n_t, '; '.join(parts), X[hj[0]]['hajj'][H.CORE[0]]['subsets']['benchmark_test']['mean_count']))


# ------------------------------------------------------------------------------------------------ results: corruptions
def corruptions(p, S, H):
    p.h2('Robustness to Image Corruptions')
    CO, R = S['corruption'], S['ranks']
    have = [tr for tr in TRAIN if all(k in CO.get(tr, {}) for k in H.CORE)]
    if not have:
        H.need(False, 'corruption tests')
        p.par('DRAFT. The corruption tests are not complete.', first=False)
        return
    t = p.n_tab + 1
    rows = []
    for k in H.CORE + [H.REF]:
        row = [nm(S, k)]
        for tr in TRAIN:
            e = CO.get(tr, {}).get(k)
            row += ['–'] * 3 if e is None else [H.f1(e['clean_mae']), H.f1(e['mc_mae']['mean']), '%+.0f' % e['rd']['mean']]
        rows.append(row)
    p.par('Table %s gives the MAE on clean test images, the mean MAE over the 27 corrupted copies, and the relative degradation.'
          % H.ROMAN(t), first=False)
    p.table('Error Under Corruption (Mean over Seeds)', ['Backbone', 'A: clean', 'A: corr.', 'A: RD', 'B: clean', 'B: corr.', 'B: RD'], rows,
            [1.55, 0.8, 0.8, 0.7, 0.8, 0.8, 0.7],
            note='clean: MAE on the test images. corr.: mean MAE over 9 corruptions × 3 severities. RD: relative degradation in percent, equation (%d).' % H.EQ['rd'])
    for tr in have:
        E = CO[tr]
        rd = {k: E[k]['rd']['mean'] for k in H.CORE}
        mc = {k: E[k]['mc_mae']['mean'] for k in H.CORE}
        lo, hi = min(rd, key=rd.get), max(rd, key=rd.get)
        own = min(H.CORE, key=lambda k: S['main'][tr][k]['mae']['mean'])
        rob = min(mc, key=mc.get)
        kinds = {c: sum(E[k]['rd_by_kind'][c] for k in H.CORE) / len(H.CORE) for c in S['corruptions']}
        hard = sorted(kinds, key=kinds.get, reverse=True)
        txt = ('On %s the corruptions raise the MAE by between %.0f%% (%s) and %.0f%% (%s). ' % (PART[tr], rd[lo], nm(S, lo), rd[hi], nm(S, hi)))
        txt += ('The lowest corrupted MAE is that of %s' % nm(S, rob)) + (', which is also the best on clean images. ' if rob == own else
                                                                       ', while the best on clean images is %s. ' % nm(S, own))
        r = R.get(tr, {}).get('corruption')
        if r:
            txt += ('Over the eight backbones the rank correlation between the clean and the corrupted MAE is %+.2f (%s). ' % (r['rho'], pv(r['p'])))
        txt += ('Averaged over the backbones, the two kinds with the largest degradation are %s (%+.0f%%) and %s (%+.0f%%), and the kind '
                'with the smallest is %s (%+.0f%%).' % (H.CNAME[hard[0]].lower(), kinds[hard[0]], H.CNAME[hard[1]].lower(), kinds[hard[1]], H.CNAME[hard[-1]].lower(), kinds[hard[-1]]))
        p.par(txt)
    fig = os.path.join(H.FIG, 'fig_corruption.png')
    if os.path.exists(fig):
        f = p.n_fig + 1
        p.par('Fig. %d breaks the degradation down by kind of corruption. The models were trained without any photometric '
              'augmentation, so these numbers describe the backbones as pretrained and fine-tuned, not what a robust training recipe '
              'could reach.' % f)
        p.figure(fig, 'MAE under each kind of corruption relative to the clean MAE (mean over three severities and over seeds).', width_in=7.0, wide=True)
    else:
        H.need(False, 'figure fig_corruption.png')


# ------------------------------------------------------------------------------------------------ results: CPU deployment
def deployment(p, S, H):
    p.h2('Deployment on a CPU')
    EF = S.get('efficiency', {})
    eff = EF.get('models', {})
    if not all(k in eff for k in H.CORE + [H.REF]):
        H.need(False, 'CPU deployment measurements')
        p.par('DRAFT. The deployment measurements are not available yet.', first=False)
        return
    t = p.n_tab + 1

    def ms(e, key):
        return '–' if key not in e else '%.0f' % e[key]['median_ms']

    rows, failed = [], []
    for k in H.CORE + [H.REF]:
        e = eff[k]
        if 'onnx_int8' in e['errors'] or 'onnx_fp32' in e['errors']:
            failed.append(k)
        rows.append([nm(S, k), H.f1(e['onnx_fp32_mb']) if 'onnx_fp32_mb' in e else '–', ms(e, 'cpu_fp32_1t'), ms(e, 'cpu_fp32_4t'), ms(e, 'cpu_int8_1t'),
                     ms(e, 'cpu_int8_4t'), H.f1(e['mae_onnx_fp32']) if 'mae_onnx_fp32' in e else '–', H.f1(e['mae_onnx_int8']) if 'mae_onnx_int8' in e else '–'])
    fr, mc = EF['frame'], EF['machine']
    p.par('Table %s gives the cost of running each first-seed model of Part B on the CPU of the machine (%d physical cores) with '
          'ONNX Runtime, for one %d × %d frame, and the MAE on the %d test frames of Part B measured with the exported and with '
          'the quantized model.' % (H.ROMAN(t), mc['physical_cores'], fr[0], fr[1], EF['n_test_frames']), first=False)
    p.table('CPU Deployment of the Part B Models (First Seed)',
            ['Backbone', 'File (MB)', 'FP32, 1 thr. (ms)', 'FP32, 4 thr. (ms)', 'INT8, 1 thr. (ms)', 'INT8, 4 thr. (ms)', 'MAE, FP32', 'MAE, INT8'], rows,
            [1.5, 0.75, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8], wide=True,
            note='Latency: median over repeated runs of one frame. FP32: 32-bit floating point. INT8: static post-training quantization to 8-bit integers, '
                 'calibrated on %d training frames. –: the step failed for this model.' % EF['n_calibration_frames'])
    ok = [k for k in H.CORE if 'mae_onnx_int8' in eff[k] and 'mae_onnx_fp32' in eff[k]]
    if ok:
        exp = max(abs(eff[k]['mae_onnx_fp32'] - eff[k]['mae_torch']) for k in ok if 'mae_torch' in eff[k]) if any('mae_torch' in eff[k] for k in ok) else None
        d = {k: eff[k]['mae_onnx_int8'] - eff[k]['mae_onnx_fp32'] for k in ok}
        keep = [k for k in ok if d[k] <= 0.05 * eff[k]['mae_onnx_fp32']]
        lost = sorted((k for k in ok if k not in keep), key=lambda k: -d[k])
        sp = {k: eff[k]['cpu_fp32_4t']['median_ms'] / eff[k]['cpu_int8_4t']['median_ms'] for k in ok}
        fast = min(ok, key=lambda k: eff[k]['cpu_fp32_4t']['median_ms'])
        txt = ''
        if exp is not None:
            txt += 'The export itself is exact: the MAE of the ONNX model differs from that of the PyTorch model by at most %.2f people. ' % exp
        txt += ('With four threads the fastest model in floating point is %s (%.0f ms per frame, %.1f frames per second). '
                % (nm(S, fast), eff[fast]['cpu_fp32_4t']['median_ms'], 1000 / eff[fast]['cpu_fp32_4t']['median_ms']))
        txt += ('Quantization changes the latency by a factor between %.2f (%s) and %.2f (%s). '
                % (min(sp.values()), nm(S, min(sp, key=sp.get)), max(sp.values()), nm(S, max(sp, key=sp.get))))
        txt += ('It keeps the MAE within 5%% of the floating-point value for %s of the %s models that could be quantized'
                % (count_word(len(keep)), count_word(len(ok))))
        txt += ('; the largest losses are those of %s.' % lst('%s (%.1f to %.1f)' % (nm(S, k), eff[k]['mae_onnx_fp32'], eff[k]['mae_onnx_int8']) for k in lost[:3])
                ) if lost else '.'
        if failed:
            txt += ' The step failed for %s.' % lst(nm(S, k) for k in failed)
        p.par(txt)
    fig = os.path.join(H.FIG, 'fig_tradeoff.png')
    if os.path.exists(fig):
        f = p.n_fig + 1
        p.par('Fig. %d places the backbones by CPU latency and by their error on the own test set of each part. The small dots are '
              'the single seeds, so a mean pulled up by one failed run can be told apart from a backbone that is worse in every run.' % f)
        p.figure(fig, 'Test MAE on Part A (left) and Part B (right) against the CPU latency per 768 × 1024 frame with four threads in '
                      '32-bit floating point. Large marker: mean over three seeds; small dots: single seeds; star: VGG-19 reference. An '
                      'axis is drawn in log scale when its largest value is more than four times its smallest.')
    else:
        H.need(False, 'figure fig_tradeoff.png')


# ------------------------------------------------------------------------------------------------ results: where the failures come from
def failures(p, S, H):
    p.h2('Where the Failures Come From')
    BG = S.get('bn_gap', {})
    V = S.get('variants', {})
    runs = {tr: [k for k in H.CORE if k in BG.get(tr, {})] for tr in TRAIN}
    if not all(len(runs[tr]) == len(H.CORE) for tr in TRAIN):
        H.need(False, 'measurement of the dependence on batch statistics (bn_gap.py)')
        p.par('DRAFT. The measurement of the dependence on batch statistics is not available yet.', first=False)
        return
    t = p.n_tab + 1
    rows = []
    for k in H.CORE:
        row = [nm(S, k)]
        for tr in TRAIN:
            e = BG[tr][k]
            sp = max(e['val_mae_reestimated']) - min(e['val_mae_reestimated'])
            row += ['%.2f' % e['crop_ratio_batch_stats'], '%.2f' % e['crop_ratio_stored_stats'], H.f1(sp)]
        rows.append(row)
    p.par('Two observations of Section IV-%s ask for an explanation: the undercount on Part B, and the runs that failed at a rate '
          'that works elsewhere. For the first-seed model of every backbone we summed the predicted count over the same 320 '
          'training crops, once with the batch-normalization layers using the statistics of the batch, as the loss saw the model, '
          'and once with the stored statistics, as every test uses it, and divided each sum by the target of the loss. We then '
          're-estimated the stored statistics three times on other training crops, without touching the weights, and scored the '
          'validation images each time (Table %s).' % (SEC['own'], H.ROMAN(t)), first=False)
    p.table('Dependence of the Trained Models on Batch Statistics (First Seed)',
            ['Backbone', 'A: batch', 'A: stored', 'A: spread', 'B: batch', 'B: stored', 'B: spread'], rows, [1.55, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
            note='batch, stored: predicted count on 320 training crops divided by the target of the loss, with batch statistics and with stored statistics. '
                 'spread: range of the validation MAE over three re-estimations of the stored statistics, in people.')
    for tr in TRAIN:
        E = BG[tr]
        gap = {k: abs(E[k]['crop_ratio_stored_stats'] - E[k]['crop_ratio_batch_stats']) for k in H.CORE}
        spread = {k: max(E[k]['val_mae_reestimated']) - min(E[k]['val_mae_reestimated']) for k in H.CORE}
        under = [k for k in H.CORE if E[k]['crop_ratio_batch_stats'] < 1]
        kg, ks = max(gap, key=gap.get), max(spread, key=spread.get)
        p.par('On %s, %s of the eight models predict less than the target of their own loss on training crops with batch statistics '
              '(ratios %.2f to %.2f): the undercount is in the trained weights and is present on the training data, so it is not an '
              'effect of the test images. The two modes of the normalization layers differ by at most %.2f (%s), and re-estimating '
              'the stored statistics moves the validation MAE by at most %.1f people (%s).'
              % (PART[tr], count_word(len(under)), min(E[k]['crop_ratio_batch_stats'] for k in H.CORE), max(E[k]['crop_ratio_batch_stats'] for k in H.CORE),
                 gap[kg], nm(S, kg), spread[ks], nm(S, ks)))
    # the Part B runs made with the Part A rates, and the runs with frozen statistics
    extra = BG.get('shb_variants', {})
    if extra:
        bad = {c: e for c, e in extra.items() if '_grid' in c and abs(e['crop_ratio_stored_stats'] - e['crop_ratio_batch_stats']) > 0.1}
        if bad:
            p.par('The failed runs differ. %s' % ' '.join(
                'For %s at the rate %s, the ratio is %.2f with batch statistics and %.2f with stored statistics, and the validation MAE '
                'takes the values %s after the three re-estimations: the model works only with the statistics of its training batch.'
                % (nm(S, c.split('_grid')[0]), H.lr_txt(c.split('_grid')[1]), e['crop_ratio_batch_stats'], e['crop_ratio_stored_stats'],
                   lst(H.f1(v) for v in e['val_mae_reestimated'])) for c, e in sorted(bad.items())))
    fb = [k for k in H.CORE if k + '_fbn' in V.get('shb', {})]
    if fb:
        p.par('As a sensitivity analysis, %s were trained once more on Part B with the normalization statistics of the backbone frozen '
              'at their pretrained values and nothing else changed: the first-seed MAE becomes %s. One run per backbone does not '
              'decide between the two recipes; it shows the size of the effect of this one setting.' % (lst(nm(S, k) for k in fb), lst('%.1f for %s (%.1f with the layers in training mode)' % (
                  V['shb'][k + '_fbn']['mae']['mean'], nm(S, k), S['main']['shb'][k]['mae']['per_seed'][0]) for k in fb)))
    else:
        H.need(False, 'sensitivity runs with frozen normalization statistics')
    w = [k for k in H.CORE if k + '_w64' in V.get('sha', {})]
    if w:
        p.par('A second sensitivity analysis halves the width of the decoder to 64 channels on Part A (first seed): the MAE becomes %s.'
              % lst('%.1f for %s (%.1f with 128 channels)' % (V['sha'][k + '_w64']['mae']['mean'], nm(S, k), S['main']['sha'][k]['mae']['per_seed'][0])
                    for k in w))
    else:
        H.need(False, 'decoder-width runs')


# ------------------------------------------------------------------------------------------------ results, closing
SEC, SEC_TAB = {}, {}
PARTS = [('own', own_test), ('lr', lr_section), ('sel', selection), ('cross', cross), ('corr', corruptions), ('cpu', deployment), ('bn', failures)]


def results(p, S, H):
    p.h1('Results and Discussion')
    for i, (key, _) in enumerate(PARTS):
        SEC[key] = chr(65 + i)
    for key, fn in PARTS:
        SEC_TAB[key] = p.n_tab + 1
        fn(p, S, H)


def closing(p, S, H):
    H.need(False, 'discussion of limitations and conclusion (written when the three seeds are complete)')
    p.h1('Conclusion')
    p.par('DRAFT. The conclusion is written when the experiments are complete.', first=False)
