"""Sections of the paper that depend on the results: abstract, introduction, results, discussion, conclusion.

Every number is read from results/summary.json (argument S); H is the build_paper module (helpers, names, the list of missing
parts). A sentence that states a comparison computes it; where the results are incomplete the part is reported with H.need and
the builder writes a draft. No sentence may use a vague quantifier (the builder checks the text).
"""
import os

import numpy as np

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
    return ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][n] if n < 10 else str(n)


def core(S, H, tr, sec='main'):
    return [k for k in H.CORE if k in S[sec].get(tr, {})]


N_SEEDS = 5        # three planned, two added on 2026-12-03 after the first collapses (PROTOCOL.md)


def complete(S, H, tr):
    ks = core(S, H, tr)
    return len(ks) == len(H.CORE) and all(S['main'][tr][k]['n_seeds'] == N_SEEDS for k in ks)


def n_seeds(S, H, tr):
    ks = core(S, H, tr)
    return min(S['main'][tr][k]['n_seeds'] for k in ks) if ks else 0


def seeds_phrase(S, H):
    n = {n_seeds(S, H, tr) for tr in TRAIN if core(S, H, tr)}
    return 'Five Seeds' if n == {N_SEEDS} else 'the Seeds Finished So Far'


# ------------------------------------------------------------------------------------------------ abstract, introduction
def introduction(p, S, H):
    p.h1('Introduction')
    # Doctor's round (2026-12-20): the introduction follows the course instructor's articles: context and motivation, the
    # development of the methods, deployment, the lightweight counters, and evaluation practice. Every statement about a cited
    # paper rests on its abstract (abstracts.txt, abstracts_round2.txt); the pilgrim total is from the GASTAT publication.
    p.par('Crowd counting estimates the number of people in an image or a video frame, and it serves public safety, crowd '
          'management and urban planning {cite:survey2018,khan2023,gao2025}. Crowd safety is a practical concern. A database of '
          'crowd accidents built from press reports for 1900 to 2019 shows that their reported frequency rose over those 120 years '
          'and that religious gatherings became more present in the records {cite:feliciani2023}, and in the mass gatherings '
          'reviewed by Memish *et al.*, the influx of people and the degree of crowd interaction imposed substantial burdens on the '
          'health systems of the host countries {cite:memish2019}. In Saudi Arabia, the Hajj of 2025 (1446H) counted 1,673,230 '
          'pilgrims {cite:gastat2025}. Video recordings of the crowd disaster in Mina in 2006 revealed sudden transitions from '
          'laminar to stop-and-go and then to turbulent flow {cite:helbing2007}, and video measurements at the former Jamarat '
          'Bridge found that the average speed of the pilgrims does not reach zero even at local densities of 10 persons per square '
          'meter {cite:johansson2008}. Surveys of technology for the Hajj and Umrah list computer vision among the means of crowd '
          'management {cite:felemban2020,shah2024}, and crowd counting is one of its basic tasks.', first=False)
    p.par('The methods of crowd counting have changed with the available tools. Early systems detected each pedestrian, but an '
          'evaluation of sixteen pretrained detectors on six datasets found detection disappointing at low resolution and for '
          'partially occluded pedestrians {cite:dollar2012}, which are the conditions of a dense crowd. Regression methods map '
          'image features of a crowd segment to a count, for example with Gaussian process regression {cite:chan2008,ryan2015}. '
          'Lempitsky and Zisserman recast counting as the estimation of an image density whose integral over any region gives the '
          'number of objects in that region {cite:lempitsky2010}, and convolutional networks adopted this formulation '
          '{cite:zhang2015,mcnn,csrnet}. Later work improved the training objective {cite:bl,dmcount,wan2021} and the architecture, '
          'with attention {cite:lin2022}, transformers {cite:cctrans,liang2022cltr}, point queries {cite:p2pnet,pet} and selective '
          'learning across scales {cite:han2023}. Recent surveys evaluate more than 100 methods of the preceding five years '
          '{cite:deng2023} and review more than 300 works {cite:gao2025}.')
    p.par('The counters with the lowest published errors of their time were built on heavy backbones such as VGG-19 {cite:vgg}. '
          'A camera network, however, needs processing at the network edge, which the edge-computing literature motivates by '
          'response time, bandwidth cost and data privacy {cite:shi2016}. Edge intelligence moves the computing of AI models from '
          'the network core to the network edge {cite:zhou2019}, where edge computing meets the computation and latency '
          'requirements of deep learning on end devices and adds privacy, bandwidth efficiency and scalability {cite:chen2019}. '
          'Efficient networks make this possible. MobileNets build light networks from depthwise-separable convolutions, with two '
          'hyper-parameters that trade latency against accuracy {cite:howard2017}, and compression by pruning, trained quantization '
          'and Huffman coding {cite:han2016} or integer-arithmetic inference {cite:jacob2018} reduces the cost further. At the edge, '
          'a heavy backbone costs far more than a light one: on the desktop CPU of this study, a counter on VGG-19 takes %.0f ms per '
          'frame, against %.0f to %.0f ms for the lightweight backbones (Section IV-F).' % vgg_ms(S, H))
    p.par('Compact counters exist {cite:sanet,mobilecount,lwcount,pddnet,lcdnet,tinycount}. Knowledge distillation trains small '
          'students, such as ShuffleCount, reported 15% more accurate than MobileCount on ShanghaiTech Part A {cite:jiang2021}, or a '
          'student with about 6% of the parameters and computations of its teacher {cite:wang2024dkd}, and recent edge counters '
          'build their encoder from MobileNetV2 blocks {cite:li2025} or from a MobileOne backbone deployed on a Jetson Nano '
          '{cite:hu2025}. Three recent methods build their counter by placing a standard pretrained mobile backbone under a new head '
          '{cite:asfnet,ffnet,zip}. The choice of the backbone has thus become a practical decision. A team that builds a counter '
          'today picks one from a model library, and it needs to know which one to pick.')
    p.par('How such comparisons are made matters as much as what they compare. Across machine learning, careful re-evaluation has '
          'reduced reported progress: properly regularized standard LSTM language models outperformed more recent architectures '
          '{cite:melis2018}, the tested generative adversarial networks reached similar scores with enough hyper-parameter search '
          'and random restarts {cite:lucic2018}, and the progress reported in metric learning was found to be marginal under one '
          'protocol {cite:musgrave2020}. Results also vary between training runs, so that without significance tests it is '
          'difficult to judge whether an improvement is meaningful {cite:henderson2018,bouthillier2021,picard2021}, and test-set '
          'scores alone are insufficient to decide which model performs best {cite:dodge2019}. A survey of 400 papers found that '
          'none documented all the variables needed to reproduce it {cite:gundersen2018}, and data leakage was found in 17 fields, '
          'affecting 294 papers {cite:kapoor2023}. Lipton and Steinhardt argue that such flaws can mislead the public and stymie '
          'future research {cite:lipton2019}. Crowd counting has not been examined in this way for lightweight backbones.')
    p.h2('Problem Statement')
    p.par('From one published lightweight counter to the next, the head, the training recipe and the hardware on which speed is '
          'measured change together with the backbone. Among the lightweight counters reviewed in Section II, two vary the backbone under '
          'one recipe, ASFNet on two backbones and FFNet on three {cite:asfnet,ffnet}. The two benchmarks used for these comparisons, '
          'ShanghaiTech and UCF-QNRF, have no validation split, so the checkpoint and the settings must be chosen either on held-out '
          'training images or on the test set; the public C^{3} Framework code chooses them on the test set {cite:c3}. As a result, '
          'two questions remain open: which lightweight backbone to choose for a counter that runs at the edge, and how far a '
          'comparison of backbones on these benchmarks can be trusted.', first=False)
    p.par('These gaps matter in practice. A team that equips a camera network, for example for crowd management during the Hajj '
          'and Umrah {cite:felemban2020,shah2024}, chooses one backbone, trains it and deploys it. If that choice rests on '
          'comparisons that change several components at once, on settings tuned on the test set or on a single training run, the '
          'deployed counter may be neither the most accurate nor the fastest of the available options, and a run that failed during '
          'training may reach deployment unnoticed.')
    p.h2('Research Objectives')
    p.par('*Research aim.* The aim of this study is to compare standard ImageNet-pretrained lightweight backbones as feature '
          'extractors for crowd density estimation under one controlled protocol, and to measure how far the resulting comparison '
          'holds beyond the training dataset and after deployment on a CPU. The aim follows from the two open questions above: its '
          'first half answers which backbone to choose, and its second half how far the comparison can be trusted.', first=False)
    p.par('We trained eight lightweight backbones, four convolutional and four hybrids of convolutional and transformer designs, under '
          'one decoder, one loss and one training budget on the two parts of ShanghaiTech {cite:mcnn}. Only the backbone and its '
          'learning rate changed. The study had five objectives, each tied to a research question (RQ):', first=False)
    p.bullets([
        '*O1.* Compare the eight backbones under one protocol. RQ1: which backbone counts best on the test set of its training '
        'dataset, and is its lead larger than the variation between seeds?',
        '*O2.* Measure how much the learning rate and the rule that picks the checkpoint change the reported error. RQ2: are these '
        'effects small next to the differences between backbones?',
        '*O3.* Test transfer without adaptation to six other datasets (the other part, UCF-QNRF {cite:qnrf}, JHU-CROWD++ {cite:jhu}, '
        'UCF_CC_50 {cite:cc50}, Mall {cite:mall} and frames of the HAJJv2 videos {cite:hajjv2,hajjcount}) and robustness to nine '
        'image corruptions. RQ3: does the ranking of the backbones hold away from the training data?',
        '*O4.* Measure CPU latency after ONNX export and 8-bit quantization {cite:jacob2018}, with the error measured again after '
        'each step. RQ4: what does each backbone cost on a CPU, and does its accuracy survive quantization?',
        '*O5.* Find the cause of the runs that failed silently and test a repair. RQ5: where does the failure sit, and can a short '
        'phase after training repair it?',
    ])
    p.par('Objectives O1 and O2 answer the first open question and O3 to O5 the second. Section IV answers the research questions '
          'in this order, and the last table of Section IV collects the answers.')
    p.h2('Contributions')
    CL = S.get('collapse', {})
    cnt = {tr: (sum(len(e['collapsed_seeds']) for k, e in CL.get(tr, {}).items() if k in H.CORE),
                sum(len(e['per_seed']) for k, e in CL.get(tr, {}).items() if k in H.CORE)) for tr in TRAIN}
    H.need(all(cnt[tr][1] == N_SEEDS * len(H.CORE) for tr in TRAIN), 'collapse counts over all seeds (introduction)')
    ncol = (count_word(cnt['shb'][0]).capitalize(), cnt['shb'][1], count_word(cnt['sha'][0]), cnt['sha'][1])
    p.bullets([
        '*A controlled comparison.* Five seeds per backbone and part, validation images held out from the training set, no '
        'checkpoint, learning rate or reported run chosen on the test set, and paired tests on the same test images.',
        '*The cost of the surrounding choices.* The test error of every run under four rules for picking the checkpoint, one of them '
        'a choice on the test set, and of every backbone at six learning rates on both parts, failed rates included.',
        '*A silent failure mode located.* %s of the %d runs on Part B and %s of the %d on Part A finished with a normal training '
        'loss but a test error more than twice the five-seed median of their backbone. With the statistics of each image in the '
        'normalization layers of the backbone, they score within or below the range of the other seeds under the same treatment, '
        'and their validation error flags them before any test.' % ncol,
        remedy_bullet(S, H),
        '*A record that can be checked.* The protocol was written before the first run, its later changes are dated with their '
        'reasons, and a script that shares no code with the analysis recomputes the reported numbers from the stored predictions.',
    ])
    p.par('The remainder of this paper is organized as follows. Section II reviews related work on density-map counting, '
          'lightweight counters, generalization and evaluation practice, and summarizes the reviewed studies in a table. Section III '
          'describes the datasets, the counting model, the eight backbones, the training setup, the metrics and the testing strategy. '
          'Section IV reports and discusses the results in the order of the research questions and ends with a table that answers '
          'each of them. Section V states the limitations of the study, and Section VI concludes. Appendix A gives the detailed result '
          'tables and the settings needed to repeat the study.')


# ------------------------------------------------------------------------------------------------ results: in-domain test set
def own_test(p, S, H):
    M = S['main']
    p.h2('Accuracy on the In-Domain Test Set')
    t = p.n_tab + 1
    best = {}
    for tr in TRAIN:
        ks = core(S, H, tr)
        H.need(complete(S, H, tr), 'five seeds for the eight backbones trained on %s' % PART[tr])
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
    p.par('Table %s lists the errors of every backbone on the test set of its training dataset, with the weights after the last '
          'training step.' % H.ROMAN(t), first=False)
    p.table('Errors on the In-Domain Test Set (Mean ± Standard Deviation over %s)' % seeds_phrase(S, H),
            ['Backbone', 'A: MAE', 'A: RMSE', 'A: NAE (%)', 'A: bias', 'B: MAE', 'B: RMSE', 'B: NAE (%)', 'B: bias'], rows,
            [1.5, 1.0, 1.05, 0.95, 0.6, 1.0, 1.05, 0.95, 0.6], wide=True,
            note='A, B: trained and tested on ShanghaiTech Part A, Part B. NAE: normalized absolute error. Bias: mean signed error in people '
                 '(negative: undercount). Bold: lowest MAE among the eight compared backbones. VGG-19 is the heavy reference.')
    HT = S.get('tests_hier', {})
    CLall = S.get('collapse', {})
    for tr in TRAIN:
        ks = core(S, H, tr)
        if len(ks) < len(H.CORE):
            continue
        E, T, CLt = M[tr], S['tests'][tr][tr], CLall.get(tr, {})
        order = sorted(ks, key=lambda k: E[k]['mae']['mean'])
        b, w = order[0], order[-1]
        assert T['best'] == b
        sep = [k for k in order[1:] if T['vs_best'][k]['p_holm'] < 0.05]
        hv = HT.get(tr, {}).get('vs_best', {})
        hsep = [k for k in order[1:] if k in hv and hv[k]['ci_low'] > 0]
        colk = [k for k in H.CORE if CLt.get(k, {}).get('collapsed_seeds')]
        sds = []
        for k in ks:
            v = [x for i, x in enumerate(CLt.get(k, {}).get('per_seed', [])) if i not in CLt.get(k, {}).get('collapsed_seeds', [])]
            if len(v) > 1:
                mu = sum(v) / len(v)
                sds.append((sum((x - mu) ** 2 for x in v) / (len(v) - 1)) ** 0.5)
        if tr == 'sha':
            txt = ('On Part A, %s has the lowest MAE (%s) and %s the highest (%s). The eight means span %.1f people. The standard '
                   'deviation over seeds is %.1f on average and %.1f at most, so two single runs that differ by this much are within seed '
                   'noise.' % (nm(S, b), H.pm(E[b]['mae']), nm(S, w), H.pm(E[w]['mae']), E[w]['mae']['mean'] - E[b]['mae']['mean'],
                               sum(sds) / len(sds), max(sds)))
            nsep_a = len(H.CORE) - 1 - len(set(sep) | set(holm_sep(hv)))
            txt += (' The pre-specified Wilcoxon test on the per-image errors, averaged over seeds and Holm-corrected, separates %s of the '
                    'seven other backbones from %s. A bootstrap over seeds and images, which also resamples the trained models, gives an '
                    'unadjusted 95%% interval of the difference in MAE that excludes zero for %s of them%s; after Holm correction of its '
                    'p-values, %s %s%s. The Wilcoxon test concerns the location of the per-image differences, and the bootstrap concerns '
                    'the mean error, which the densest images dominate. On Part A, neither test separates %s from %s of the other seven.'
                    % (count_word(len(sep)), nm(S, b), count_word(len(hsep)), (' (%s)' % lst(nm(S, k) for k in hsep)) if hsep else '',
                       count_word(len(holm_sep(hv))), 'remains' if len(holm_sep(hv)) == 1 else 'remain',
                       (' (%s)' % lst(nm(S, k) for k in holm_sep(hv))) if holm_sep(hv) else '', nm(S, b), count_word(nsep_a)))
            fam = T.get('family', {})
            if 'CNN' in fam and 'Hybrid' in fam:
                txt += (' The four convolutional backbones average %.1f and the four hybrids %.1f.' % (fam['CNN']['mean_mae'], fam['Hybrid']['mean_mae']))
        else:
            med = {k: CLt[k]['median'] for k in colk}
            hn = HT.get(tr, {}).get('vs_best_without_failed', {})
            hnsep = [k for k in order[1:] if k in hn and hn[k]['ci_low'] > 0]
            nsep_all = [k for k in H.CORE if k != b and k not in hnsep]
            assert len(sep) >= 5, 'the sentence below says that the tests separate the backbones on Part B'
            txt = ('On Part B, %s again has the lowest MAE (%s). %s %s silently failed runs (Section IV-%s) that dominate %s mean; their '
                   'median over seeds is %s. Without the failed runs, the standard deviation over seeds is %.1f on average and %.1f at most. '
                   'On this part the tests do separate the backbones. The Wilcoxon test separates %s of the seven from %s, and the bootstrap '
                   'over seeds and images separates %s with all runs (%s after Holm correction) and %s without the failed ones; %s is not '
                   'separated by either.'
                   % (nm(S, b), H.pm(E[b]['mae']), lst(nm(S, k) for k in colk), 'has' if len(colk) == 1 else 'have', SEC['bn'],
                      'its' if len(colk) == 1 else 'their', lst('%.1f for %s' % (med[k], nm(S, k)) for k in colk), sum(sds) / len(sds), max(sds),
                      count_word(len(sep)), nm(S, b), count_word(len(hsep)), count_word(len(holm_sep(hv))), count_word(len(hnsep)),
                      lst(nm(S, k) for k in nsep_all)))
        p.par(txt)
    f3 = {tr: HT.get(tr, {}).get('first3') for tr in TRAIN}
    if all(f3.values()):
        p.par('With only the three seeds planned from the start, %s again has the lowest mean on both parts, and the rank correlation '
              'between the three-seed and the five-seed means of the eight backbones is %s. VGG-19, trained in the same framework, '
              'reaches %s and %s with %.1f million parameters.'
              % (lst(sorted({nm(S, f3[tr]['best']) for tr in TRAIN})),
                 ('%+.2f on both parts' % f3['sha']['rank_rho_vs_five']) if round(f3['sha']['rank_rho_vs_five'], 2) == round(f3['shb']['rank_rho_vs_five'], 2)
                 else '%+.2f on Part A and %+.2f on Part B' % (f3['sha']['rank_rho_vs_five'], f3['shb']['rank_rho_vs_five']),
                 H.pm(M['sha'][H.REF]['mae']), H.pm(M['shb'][H.REF]['mae']), M['sha'][H.REF]['parameters'] / 1e6))
    V = S.get('variants', {})
    LR_ = S.get('long_runs', {})
    LONG = ('mnv2', 'fastvit', 'evit_b1')
    have_long = all(k in LR_.get(tr, {}) for tr in TRAIN for k in LONG)
    H.need(have_long, 'runs with the three times longer schedule')
    if have_long:
        parts, flagged = [], []
        for tr in TRAIN:
            parts.append('on %s %s (10,000 steps: %s)' % (PART[tr], lst('%.1f for %s' % (LR_[tr][k]['test_mae'], nm(S, k)) for k in LONG),
                                                          ', '.join('%.1f' % M[tr][k]['mae']['per_seed'][0] for k in LONG)))
            flagged += [(tr, k) for k in LONG if LR_[tr][k]['val_flag']]
        better = [(tr, k) for tr in TRAIN for k in LONG if LR_[tr][k]['test_mae'] < M[tr][k]['mae']['per_seed'][0] and (tr, k) not in flagged]
        failed = [(tr, k) for tr, k in flagged if LR_[tr][k]['test_mae'] > 2 * CLall[tr][k]['median']]
        txt = ('To check whether the ranking reflects the short schedule, we trained three backbones three times longer (30,000 steps, '
               'first seed, same rate). Their test MAE is %s. The longer schedule lowers the error in %s of the six runs%s. ' %
               ('; '.join(parts), count_word(len(better)), (' (%s)' % lst('%s on %s' % (nm(S, k), PART[tr]) for tr, k in better)) if better else ''))
        if flagged:
            txt += ('The validation rule of Section IV-%s flags %s (%s)%s. In these runs the longer schedule did not prevent the '
                    'failures.'
                    % (SEC['bn'], count_word(len(flagged)), lst('%s on %s' % (nm(S, k), PART[tr]) for tr, k in flagged),
                       (', and %s fail%s by the test rule as well (signed error %s)' % (lst('%s on %s' % (nm(S, k), PART[tr]) for tr, k in failed),
                                                                                   's' if len(failed) == 1 else '',
                                                                                   lst('%+.0f' % LR_[tr][k]['test_bias'] for tr, k in failed))) if failed else ''))
        p.par(txt)
    w = [k for k in H.CORE if k + '_w64' in V.get('sha', {})]
    if w:
        p.par('Halving the width of the decoder to 64 channels on Part A (first seed, one run each) gives an MAE of %s. The order of '
              'the three backbones is kept, and the changes are of the size of the standard deviation over seeds.'
              % lst('%.1f for %s (%.1f with 128 channels)' % (V['sha'][k + '_w64']['mae']['mean'], nm(S, k), S['main']['sha'][k]['mae']['per_seed'][0])
                    for k in w))
    else:
        H.need(False, 'decoder-width runs')
    published(p, S, H)
    game_section(p, S, H)
    # the undercount on Part B, from the signed errors of the runs that did not fail
    if len(core(S, H, 'shb')) == len(H.CORE):
        CLb = CLall.get('shb', {})
        runs = [(CLb[k]['bias_per_seed'][i], CLb[k]['per_seed'][i]) for k in H.CORE for i in range(len(CLb[k]['per_seed'])) if i not in CLb[k]['collapsed_seeds']]
        neg = [(bi, ma) for bi, ma in runs if bi < 0]
        rel = [abs(bi) / ma for bi, ma in neg]
        rel = sorted(rel)
        p.par('The signed errors show what the MAE on Part B consists of. On this part, %s of the %d runs that did not fail undercount, '
              'and for the median run the mean signed error is %.0f%% of the MAE in size. The error on Part B is therefore largely a '
              'scale error shared by the images rather than a set of scattered mistakes. Section IV-%s traces where it arises.'
              % ('all' if len(neg) == len(runs) else count_word(len(neg)), len(runs), 100 * rel[len(rel) // 2], SEC['bn']))


def spearman(a, b):
    """Spearman rank correlation of two lists without ties."""
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    n = len(a)
    return 1 - 6 * sum((ra[i] - rb[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


def game_section(p, S, H):
    """GAME on the in-domain test sets: does a model that counts well also put the people in the right part of the image?"""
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
    p.par('Table %s gives the GAME of equation (%d) on the in-domain test sets. When a total is right only because errors in '
          'different parts of the image cancel, GAME rises steeply from L = 0 to L = 3.' % (H.ROMAN(t), H.EQ['game']))
    p.table('GAME on the In-Domain Test Set (Mean over Seeds)', ['Backbone', 'A: MAE', 'A: L = 1', 'A: L = 2', 'A: L = 3', 'B: MAE', 'B: L = 1', 'B: L = 2', 'B: L = 3'],
            rows, [1.5, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75], wide=True,
            note='L: level of GAME (2^{L} × 2^{L} regions); the MAE is GAME(0). Bold: lowest GAME(3) among the eight compared backbones.')
    RM = S.get('ranks_median', {})
    parts = []
    for tr in have:
        E = M[tr]
        med = lambda v: sorted(v)[len(v) // 2]
        ratio = {k: med(E[k]['game3']['per_seed']) / med(E[k]['mae']['per_seed']) for k in H.CORE}
        r = RM.get(tr, {}).get('game3')
        parts.append((PART[tr], min(ratio.values()), max(ratio.values()), r))
    bests = {tr: best[tr] for tr in have}
    gap = {tr: sorted(M[tr][k]['game3']['mean'] for k in H.CORE)[1] - M[tr][best[tr]]['game3']['mean'] for tr in have}
    txt = 'On the medians over seeds, GAME(3) is ' + ' and '.join('%.1f to %.1f times the MAE on %s' % (lo, hi, pt) for pt, lo, hi, r in parts)
    if all(r for pt, lo, hi, r in parts):
        txt += (', and its rank correlation with the MAE over the eight backbones is ' +
                ' and '.join('%+.2f (%s)' % (r['rho'], pv(r['p'])) for pt, lo, hi, r in parts))
    p.par(txt + '. A backbone that counts better also tends to place the density better. %s has the lowest mean GAME(3)%s; its '
          'margin over the next backbone (%s) was not tested.'
          % (lst(sorted({nm(S, k) for k in bests.values()})), ' on both parts' if len(set(bests.values())) == 1 else '',
             ' and '.join('%.1f on %s' % (gap[tr], PART[tr]) for tr in have)))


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
    txt = ('Published errors give the scale, although they come from other training budgets and, where a paper does not state it, '
           'from an unknown checkpoint rule. On Part A and Part B they are %.1f and %.1f for the Bayesian loss with VGG-19 {cite:bl}, '
           '%.1f and %.1f for CSRNet {cite:csrnet}, %.1f on Part A for FFNet with a MobileNetV3 backbone {cite:ffnet}, and %.1f and '
           '%.1f for the smallest model of ZIP, whose table lists MobileCount at %.1f and %.1f {cite:zip,mobilecount}. '
           % (P['bl'] + P['csrnet'] + (P['ffnet_mnv3'][0],) + P['zip_p'] + P['mobilecount_in_zip']))
    txt += ('The best of our eight backbones is at %.1f on Part A, %s, and at %.1f on Part B, %s.'
            % (ba, 'inside the range of these published values' if min(pa) <= ba <= max(pa) else ('below all of them' if ba < min(pa) else 'above all of them'),
               bb, 'inside their range' if min(pb) <= bb <= max(pb) else ('below all of them' if bb < min(pb) else 'above all of them')))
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
    labs = [p.next_appx(i) for i in range(len(done))]          # the grids are detail tables of Appendix A
    p.par('We chose the rate of each backbone on validation images, from full-length runs with the first seed at six rates. The '
          'test predictions of these runs were stored and took no part in the choice; %s them. Each entry is one run, so the tables '
          'show the size of the effect rather than a ranking of the rates.'
          % ('Tables %s and %s in Appendix A report' % tuple(labs) if len(done) == 2 else 'Table %s in Appendix A reports' % labs[0]),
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
                        cell += '^{z}'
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
                note='Bold: the rate chosen on the validation images. †: lowest test MAE of the backbone. div.: the loss diverged.'
                     + (' z: near-zero output (mean predicted count below 5% of the mean annotated count).' if f['collapsed'] else ''),
                appendix=True)
    fa, fb = facts.get('sha'), facts.get('shb')
    if fa and fb:
        KF = key_facts(S, H)
        ka = max(fa['range'], key=fa['range'].get)
        txt = ('Changing only the rate moves the test MAE of one backbone by up to %.1f people on Part A (%s, whose smallest rate, %s, '
               'is far from its best) and %.1f on Part B, leaving out runs that diverged or gave near-zero output. Against the chosen '
               'rate, the largest cost of a poor rate is %.1f people on Part A (%s) and %.1f on Part B (%s). On Part B this range '
               'includes single runs that overcount at one rate between two good neighbors, the signature of the silent failures of '
               'Section IV-%s, so the rate alone does not explain it. The quantity that matters for the protocol is smaller. The rate '
               'chosen on the validation images is, on average, %.1f people above the best rate of the grid on Part A and %.1f on Part '
               'B, and it is the best rate for %s of the eight backbones on Part A and %s on Part B. For comparison, the best and the '
               'worst backbone at their chosen rates are %.1f people apart on Part A and %.1f on Part B. %s of the eight choices %s at '
               'the highest rate of the grid on Part A, and %s on Part B.'
               % (fa['range'][ka], nm(S, ka), H.lr_txt(rates[0]), max(fb['range'].values()), KF['sha']['lr_cost'], nm(S, KF['sha']['lr_cost_k']),
                  KF['shb']['lr_cost'], nm(S, KF['shb']['lr_cost_k']), SEC['bn'], sum(fa['regret']) / len(fa['regret']),
                  sum(fb['regret']) / len(fb['regret']), count_word(sum(fa['agree'])), count_word(sum(fb['agree'])),
                  max(fa['chosen_mae']) - min(fa['chosen_mae']), max(fb['chosen_mae']) - min(fb['chosen_mae']),
                  count_word(sum(fa['top'])).capitalize(), 'lies' if sum(fa['top']) in (0, 1) else 'lie', count_word(sum(fb['top']))))
        bad = {tr: ['%s at %s' % (nm(S, k), H.lr_txt(r)) for k, r in facts[tr]['diverged'] + facts[tr]['collapsed']] for tr in ('sha', 'shb')}
        txt += (' Of the %d runs per part, %s diverged or gave near-zero output on Part A (%s) and %s on Part B, all at the two highest rates.'
                % (len(H.CORE) * len(rates), count_word(len(bad['sha'])), lst(bad['sha']), count_word(len(bad['shb']))))
        hi2 = set(rates[-2:])
        assert all(r in hi2 for k, r in facts['shb']['diverged'] + facts['shb']['collapsed'])
        p.par(txt)
    if 'sha' in done:
        sc = [CH['sha'][k]['short_check_pick'] == CH['sha'][k]['lr'] for k in H.CORE]
        p.par('We tried two shortcuts first and dropped both. A check of 2,000 steps per rate on Part A agreed with the full-length '
              'choice for %s of the eight backbones.%s' % (count_word(sum(sc)), transfer_text(S, H, G, CH, labs) if 'shb' in done else ''))
    LR = S.get('laptop_repeat', {}).get('sha_seed0', {})
    if len(LR) >= len(H.CORE):
        ks = [k for k in H.CORE if k in LR]
        same = [k for k in ks if LR[k]['lr_laptop'] == LR[k]['lr_new']]
        d = {k: abs(LR[k]['test_mae_new'] - LR[k]['test_mae_laptop']) for k in ks}
        kmax = max(d, key=d.get)
        d_same = [d[k] for k in same]
        p.par('An earlier pass of the study shows how stable this choice is. Before the runs reported here, we ran the same code, data split and '
              'seeds on a laptop GPU (%s): the rate grid and the first seed on Part A, the first-seed runs on Part B at the rates of '
              'Part A, and 28 of the grid runs on Part B. We then repeated the study from the beginning on the machine reported here, '
              'and only the repetition enters the tables. The two runs of the rule on Part A chose the same rate for %s of the eight '
              'backbones. Where the rate agreed, the first-seed test MAE of the two machines differs by at most %.1f people. The '
              'largest difference, %.1f people, is that of %s, chosen at %s on the laptop and %s here. A rate chosen on %d validation '
              'images is therefore itself a source of variation. The rule removes the gross mismatch between a rate and a backbone, at '
              'the cost of six full runs per backbone and part, and leaves this noise.'
              % (S['laptop_repeat'].get('device') or 'another GPU', count_word(len(same)), max(d_same) if d_same else 0.0,
                 d[kmax], nm(S, kmax), H.lr_txt(LR[kmax]['lr_laptop']), H.lr_txt(LR[kmax]['lr_new']), S['datasets']['sha']['images']['val']))
    else:
        H.need(False, 'comparison with the laptop repetition')


def transfer_text(S, H, G, CH, labs):
    """What the rates chosen on Part A give on Part B (first seed), from the Part B grid of this machine."""
    worse, rest = [], []
    for k in H.CORE:
        ra, rb = CH['sha'][k]['lr'], CH['shb'][k]['lr']
        a, b = G['shb'][k][ra], G['shb'][k][rb]
        if a['diverged'] or a.get('collapsed') or a['test_mae'] > 1.2 * b['test_mae']:
            worse.append((k, a, b))
        else:
            rest.append(k)
    same = sum(CH['sha'][k]['lr'] == CH['shb'][k]['lr'] for k in H.CORE)
    txt = (' The protocol first prescribed the rate chosen on Part A for both parts. We changed it to a choice per part after the '
           'first runs on Part B, on the laptop described below, gave models with near-zero output at the rates of Part A. On the '
           'machine reported here, the two parts choose the same rate for %s of the eight backbones, and the rate of Part A gives a test '
           'MAE on Part B within 20%% of the chosen rate for %s of them' % (count_word(same), count_word(len(rest))))
    if worse:
        txt += ('; it is worse for %s' % lst('%s (%s against %.1f)' % (nm(S, k), 'diverged' if a['diverged'] else '%.1f' % a['test_mae'], b['test_mae'])
                                             for k, a, b in worse))
    txt += ' (Tables %s and %s).' % tuple(labs)
    return txt


# ------------------------------------------------------------------------------------------------ results: checkpoint selection
def selection(p, S, H):
    p.h2('Effect of the Checkpoint-Selection Rule')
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
    p.par('Every run stored its test predictions at %d evenly spaced steps. Table %s compares the test MAE that four rules would '
          'have reported for the same runs. The first is the rule of this paper, the weights after the last step. The second takes the '
          'checkpoint with the lowest validation MAE, and the third does the same within the second half of the run. The fourth takes '
          'the checkpoint with the lowest test MAE, which is what a selection on the test set reports.' % (n_ck, H.ROMAN(t)), first=False)
    p.table('Test MAE Under Four Rules for Choosing the Checkpoint (Mean over Seeds)',
            ['Backbone', 'A: last', 'A: val.', 'A: val., late', 'A: test', 'B: last', 'B: val.', 'B: val., late', 'B: test'], rows,
            [1.5, 0.8, 0.8, 0.95, 0.8, 0.8, 0.8, 0.95, 0.8], wide=True, bold_rows=(len(rows) - 1,),
            note='last: weights after the last step (used everywhere else in this paper). val.: lowest validation MAE. val., late: lowest validation '
                 'MAE in the second half of the run. test: lowest test MAE over the checkpoints, shown to measure the optimism of a choice on the test set.')
    CLs = S.get('collapse', {})
    F = {}
    for tr in have:
        E = SEL[tr]
        col = {k: CLs.get(tr, {}).get(k, {}).get('collapsed_seeds', []) for k in H.CORE}
        opt_runs = [x for k in H.CORE for x in E[k]['final_minus_oracle_percent']['per_seed']]
        opt_ok = [x for k in H.CORE for i, x in enumerate(E[k]['final_minus_oracle_percent']['per_seed']) if i not in col[k]]
        dv = [x for k in H.CORE for x in E[k]['val_selected_minus_final']['per_seed']]
        dv_ok = [x for k in H.CORE for i, x in enumerate(E[k]['val_selected_minus_final']['per_seed']) if i not in col[k]]
        dv_col = [x for k in H.CORE for i, x in enumerate(E[k]['val_selected_minus_final']['per_seed']) if i in col[k]]
        ppl = [x for k in H.CORE for x in E[k]['final_minus_oracle']['per_seed']]
        F[tr] = dict(opt=sum(opt_runs) / len(opt_runs), opt_ok=sum(opt_ok) / len(opt_ok), ppl=sum(ppl) / len(ppl), n=len(opt_runs), n_ok=len(opt_ok),
                     worse=sum(1 for x in dv if x > 0), dv=sum(dv) / len(dv), dv_ok=sum(dv_ok) / len(dv_ok), dv_col=dv_col,
                     sd=sum(E[k]['val_sd_second_half'] for k in H.CORE) / len(H.CORE), nval=E[H.CORE[0]]['n_val'])
    if len(F) == 2:
        A, B = F['sha'], F['shb']
        gaps = sorted(S['main']['sha'][k]['mae']['mean'] for k in H.CORE)
        med_gap = sorted(b - a for a, b in zip(gaps, gaps[1:]))[3]
        p.par('Choosing the checkpoint on the test set lowers the reported MAE, averaged over the runs, by %.1f%% on Part A (%.1f '
              'people, more than twice the median gap of %.1f people between neighboring backbones in Table %s) and by %.1f%% on Part B '
              '(%.1f%% without the silently failed runs), with no change to any model. A choice on the validation images behaves '
              'differently on the two parts. On Part A it gives a higher test MAE than the last step for %d of the %d runs (mean change '
              '%+.1f people), because the validation MAE of a run fluctuates over the second half of training (standard deviation %.1f '
              'people on average, on %d validation images). On Part B it lowers the test MAE on average (%+.1f people over all runs, '
              '%+.1f over the %d runs that did not fail). For the failed runs it lowers the error by %s people, because the chosen '
              'checkpoint lies before the failure. A choice on validation images thus guards against a failure at the last step, at '
              'the price of the noise measured on Part A. An error reported after a selection on the test set is not comparable with '
              'one reported without it.'
              % (A['opt'], A['ppl'], med_gap, H.ROMAN(SEC_TAB['own']), B['opt'], B['opt_ok'], A['worse'], A['n'], A['dv'], A['sd'], A['nval'],
                 B['dv'], B['dv_ok'], B['n_ok'], lst('%.1f' % -x for x in B['dv_col'])))
    fig = os.path.join(H.FIG, 'fig_trace.png')
    if os.path.exists(fig):
        f = p.n_fig + 1
        p.par(trace_text(H, f))
        p.figure(fig, 'Validation MAE (dashed) and test MAE (solid) at the 20 recorded steps of one run (MobileNetV2, Part A, first seed).')
    else:
        H.need(False, 'figure fig_trace.png')


def trace_text(H, f):
    """Reading of Fig. 3 from the files the figure is drawn from (run.json and trace_test.npz of MobileNetV2, Part A, first seed)."""
    import json
    import numpy as np
    d = os.path.join(H.RES, 'sha', 'mnv2', 's0')
    info, z = json.load(open(os.path.join(d, 'run.json'))), np.load(os.path.join(d, 'trace_test.npz'))
    test = np.abs(z['pred'] - z['gt'][None]).mean(axis=1)
    val = np.array([h['val_mae'] for h in info['history']])
    st = [int(x) for x in z['steps']]
    assert len(st) == len(val) == 20
    iv, it, half = int(np.argmin(val)), int(np.argmin(test)), len(st) // 2
    settle = next(i for i in range(len(st)) if test[i:].max() < 80)       # first step after which the test curve stays below 80 people
    assert iv < half <= it, 'the text says the lowest validation point is in the first half and the lowest test point in the second'
    return ('Fig. %d shows how this happens in one run (MobileNetV2 on Part A, first seed). The x-axis is the training step and the '
            'y-axis the MAE in people, on the %d validation images (dashed) and the %d test images (solid). The test MAE starts at %.1f '
            'people at step %s, peaks at %.1f at step %s, and stays below 80 from step %s on. In the second half of the run the test MAE '
            'moves between %.1f and %.1f, while the validation MAE has a standard deviation of %.1f people. The lowest validation MAE, '
            '%.1f, falls at step %s, where the test MAE is %.1f. The last step, which we report, gives %.1f, and the lowest test MAE of the '
            'run, %.1f at step %s, is what a choice on the test set would report. On this run, a choice on the validation images would '
            'thus have reported a higher error than the last step.'
            % (f, info['n_val'], len(z['gt']), test[0], H.num(st[0]), test.max(), H.num(st[int(np.argmax(test))]), H.num(st[settle]),
               test[half:].min(), test[half:].max(), val[half:].std(ddof=1), val[iv], H.num(st[iv]), test[iv], test[-1], test[it], H.num(st[it])))


# ------------------------------------------------------------------------------------------------ results: other datasets
def cross(p, S, H):
    p.h2('Transfer to Other Datasets')
    X, R = S['cross'], S['ranks']
    cols = [('sha', t) for t in ('shb', 'qnrf', 'jhu', 'cc50', 'mall', 'hajj')] + [('shb', t) for t in ('sha', 'qnrf', 'jhu', 'cc50', 'mall', 'hajj')]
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
    RMt = S.get('ranks_median', {})
    rows.append(['ρ, medians'] + ['–' if RMt.get(a, {}).get('cross_' + b) is None else '%+.2f' % RMt[a]['cross_' + b]['rho'] for a, b in cols])
    colk = [k for k in H.CORE if S.get('collapse', {}).get('shb', {}).get(k, {}).get('collapsed_seeds')]
    CLb = S.get('collapse', {}).get('shb', {})
    failed = [(k, sd) for k in colk for sd in CLb[k]['collapsed_seeds']]
    fail_on = [b for a, b in cols if a == 'shb' and failed and all(
        X['shb'][b][k]['mae']['per_seed'][sd] > max(x for i, x in enumerate(X['shb'][b][k]['mae']['per_seed']) if i not in CLb[k]['collapsed_seeds'])
        for k, sd in failed)]
    other_b = [b for a, b in cols if a == 'shb' and b not in fail_on]
    p.par('Tables %s and %s give the MAE of every model on datasets it was not trained on, with no adaptation of any kind. The last two '
          'rows give the Spearman correlation over the eight backbones between the in-domain MAE and the MAE on the other dataset, on '
          'the means and on the medians over seeds.%s'
          % (H.ROMAN(t), H.ROMAN(t + 1), (' For the models trained on Part B, the means of %s include their silently failed runs (Section IV-%s), '
                                          'which have a higher error than all their sibling seeds on %s but not on %s.'
                                          % (lst(nm(S, k) for k in colk), SEC['bn'], lst(H.DS[b] for b in fail_on) or 'no other dataset',
                                             ' or '.join(H.DS[b] for b in other_b))) if colk else ''), first=False)
    for tr in TRAIN:                 # one table per training set, so that the column heads stay short
        ci = [i for i, c in enumerate(cols) if c[0] == tr]
        if not ci:
            continue
        sub = [[r[0]] + [r[i + 1] for i in ci] for r in rows]
        p.table('MAE of the Models Trained on %s on Other Datasets Without Adaptation (Mean over Seeds)' % PART[tr],
                ['Backbone'] + [('Part ' + cols[i][1][-1].upper()) if cols[i][1] in TRAIN else H.SH[cols[i][1]] for i in ci],
                sub, [1.6] + [0.8] * len(ci), wide=True,
                note='Columns: the test set used (QNRF: UCF-QNRF; JHU: JHU-CROWD++; CC50: UCF_CC_50; Hajj: HAJJv2 frames). Bold: lowest MAE '
                     'among the eight compared backbones. ρ: Spearman correlation between the in-domain MAE and the MAE on the column dataset '
                     'over the eight backbones, on means and on medians over seeds; +1 means that the ranking is kept, 0 that it carries no '
                     'information.')
    RM = S.get('ranks_median', {})
    med = lambda v: sorted(v)[len(v) // 2]
    txts, info = [], {}
    for tr in TRAIN:
        cs = [c for c in cols if c[0] == tr]
        if not cs:
            continue
        own = min(H.CORE, key=lambda k: S['main'][tr][k]['mae']['mean'])
        wins = [c for c in cs if best[c] == own]
        rs = {b: R[tr]['cross_' + b] for _, b in cs if 'cross_' + b in R.get(tr, {})}
        rm = {b: RM[tr]['cross_' + b] for _, b in cs if 'cross_' + b in RM.get(tr, {})}
        sig = [b for b, r in rs.items() if r['p'] < 0.05 and r['rho'] > 0]
        sigm = [b for b, r in rm.items() if r['p'] < 0.05 and r['rho'] > 0]
        home = max(med(S['main'][tr][k]['mae']['per_seed']) for k in H.CORE) / min(med(S['main'][tr][k]['mae']['per_seed']) for k in H.CORE)
        ratio = {b: max(med(X[tr][b][k]['mae']['per_seed']) for k in H.CORE) / min(med(X[tr][b][k]['mae']['per_seed']) for k in H.CORE) for _, b in cs}
        more = [b for b in ratio if ratio[b] > home]
        lo_v, hi_v = round(min(r['rho'] for r in rs.values()), 2), round(max(r['rho'] for r in rs.values()), 2)
        info[tr] = dict(own=own, wins=wins, n=len(cs), rs=rs, rm=rm, sig=sig, sigm=sigm, home=home, more=more, ratio=ratio,
                        lo=(lo_v, [b for b in rs if round(rs[b]['rho'], 2) == lo_v]), hi=(hi_v, [b for b in rs if round(rs[b]['rho'], 2) == hi_v]))
    if len(info) == 2:
        A_, B_ = info['sha'], info['shb']

        def holm(pairs):
            ks = sorted(pairs, key=lambda x: x[1])
            out = []
            for i, (key, pval) in enumerate(ks):
                if pval * (len(ks) - i) >= 0.05:
                    break
                out.append(key)
            return out
        hm = holm([((tr, b), info[tr]['rs'][b]['p']) for tr in TRAIN for b in info[tr]['rs'] if info[tr]['rs'][b]['rho'] > 0] +
                  [((tr, b), 1.0) for tr in TRAIN for b in info[tr]['rs'] if info[tr]['rs'][b]['rho'] <= 0])
        hmed = holm([((tr, b), info[tr]['rm'][b]['p']) for tr in TRAIN for b in info[tr]['rm'] if info[tr]['rm'][b]['rho'] > 0] +
                    [((tr, b), 1.0) for tr in TRAIN for b in info[tr]['rm'] if info[tr]['rm'][b]['rho'] <= 0])
        ntot = sum(len(info[tr]['rs']) for tr in TRAIN)
        sigtxt = lambda v: count_word(len(v)) + ((' (%s)' % lst(H.DS[b] for b in v)) if v else '')
        holmtxt = lambda v: lst('%s from %s' % (H.DS[b], PART[tr]) for tr, b in v) if v else 'none'
        same_best = A_['own'] == B_['own']
        txt = (('%s, the best in-domain backbone on both parts, is the best on %s of the %s other datasets when trained on Part A and on '
                '%s when trained on Part B. ' % (nm(S, A_['own']), count_word(len(A_['wins'])), count_word(A_['n']), count_word(len(B_['wins']))))
               if same_best else '')
        txt += ('On means over seeds, the rank correlation between the in-domain MAE and the MAE on another dataset lies between %+.2f (%s) '
                'and %+.2f (%s) for the models trained on Part A, and between %+.2f (%s) and %+.2f (%s) for those trained on Part B. Before '
                'correction it is significant at the 5%% level for %s and %s of the six targets. On medians, which keep the failed runs '
                'from producing a shared ranking, the counts are %s and %s. After Holm correction over the %d targets of both parts, %s '
                'remains with means and %s with medians. On medians, the worst '
                'backbone has %.1f times the MAE of the best one in-domain on Part A and %.1f on Part B, and the ratio is larger on %s for '
                'the models of Part A and on %s for those of Part B.'
                % (A_['lo'][0], lst(H.DS[b] for b in A_['lo'][1]), A_['hi'][0], lst(H.DS[b] for b in A_['hi'][1]),
                   B_['lo'][0], lst(H.DS[b] for b in B_['lo'][1]), B_['hi'][0], lst(H.DS[b] for b in B_['hi'][1]),
                   sigtxt(A_['sig']), sigtxt(B_['sig']), sigtxt(A_['sigm']), sigtxt(B_['sigm']), ntot, holmtxt(hm), holmtxt(hmed),
                   A_['home'], B_['home'], lst('%s (%.1f times)' % (H.DS[b], A_['ratio'][b]) for b in A_['more']) or 'none of the targets',
                   lst('%s (%.1f times)' % (H.DS[b], B_['ratio'][b]) for b in B_['more']) or 'none of the targets'))
        p.par(txt + ' With eight backbones, a rank correlation must exceed about 0.74 in size to be significant. A non-significant '
              'value therefore leaves open whether the ranking is kept; it does not show that the ranking is lost.')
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
              'error on these images is higher than on the %s images with the label none for %s of the eight backbones (mean over '
              'backbones %.0f%% against %.0f%%). The two groups also differ in scene and density, so the comparison describes real '
              'images rather than a controlled effect of the weather.' % (H.num(n_ad), PART[tr], H.num(n_cl), count_word(up), sum(ad) / len(ad), sum(cl) / len(cl)))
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
        mc_h = X[hj[0]]['hajj'][H.CORE[0]]['subsets']['benchmark_test']['mean_count']
        lo_h = min(X[tr]['hajj'][k]['subsets']['benchmark_test']['mae']['mean'] for tr in hj for k in H.CORE)
        p.par('Of the %s HAJJv2 frames with published totals, %d form the test part of the benchmark of AlYabis *et al.* On them the '
              'MAE of the eight backbones lies, %s. That benchmark reports 70.4 for SAM3Count, 92.0 for YOLO-World and 152.9 for APGCC, '
              'all used without training on Hajj data {cite:hajjcount}. The errors are of the same order, but we extracted our frames '
              'at one per second and matched them to the published totals, so the two sets of numbers are not computed on identical '
              'images. The mean count of these frames is %.0f, and the lowest of our errors is %.0f%% of it. For the models trained on '
              'Part B, the largest errors come from backbones with silently failed runs.' % (H.num(S['datasets']['hajj']['images']['test']), n_t, '; '.join(parts), mc_h, 100 * lo_h / mc_h))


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
    colk = [k for k in H.CORE if S.get('collapse', {}).get('shb', {}).get(k, {}).get('collapsed_seeds')]
    p.par('Table %s gives the MAE on clean test images, the mean MAE over the 27 corrupted copies, and the relative degradation. '
          'RD is relative to the clean error, so a backbone with a high clean error shows a low RD, and the corrupted MAE is the '
          'fairer comparison between backbones.%s'
          % (H.ROMAN(t), (' On Part B the clean and the corrupted means of %s include their silently failed runs (Section IV-%s), so their '
                          'relative degradation there is not comparable with that of the other backbones and can even be negative for one '
                          'kind of corruption.' % (lst(nm(S, k) for k in colk), SEC['bn'])) if colk else ''), first=False)
    p.table('Error Under Corruption (Mean over Seeds)', ['Backbone', 'A: clean', 'A: corr.', 'A: RD', 'B: clean', 'B: corr.', 'B: RD'], rows,
            [1.55, 0.8, 0.8, 0.7, 0.8, 0.8, 0.7],
            note='clean: MAE on the test images. corr.: mean MAE over 9 corruptions × 3 severities. RD: relative degradation in percent, equation (%d), '
                 'computed per run and averaged over seeds.' % H.EQ['rd'])
    for tr in have:
        E = CO[tr]
        okk = [k for k in H.CORE if not S.get('collapse', {}).get(tr, {}).get(k, {}).get('collapsed_seeds')]
        rd = {k: E[k]['rd']['mean'] for k in okk}
        mc = {k: E[k]['mc_mae']['mean'] for k in okk}
        lo, hi = min(rd, key=rd.get), max(rd, key=rd.get)
        own = min(okk, key=lambda k: S['main'][tr][k]['mae']['mean'])
        rob = min(mc, key=mc.get)
        kinds = {c: sum(E[k]['rd_by_kind'][c] for k in okk) / len(okk) for c in S['corruptions']}
        hard = sorted(kinds, key=kinds.get, reverse=True)
        txt = ('On %s%s, the corruptions raise the MAE by %.0f%% (%s) to %.0f%% (%s). '
               % (PART[tr], (', over the %s backbones without failed runs' % count_word(len(okk))) if len(okk) < len(H.CORE) else '', rd[lo], nm(S, lo), rd[hi], nm(S, hi)))
        txt += ('The lowest corrupted MAE is that of %s' % nm(S, rob)) + (', which is also the best on clean images. ' if rob == own else
                                                                       ', while the best on clean images is %s. ' % nm(S, own))
        r = R.get(tr, {}).get('corruption')
        if r and len(okk) == len(H.CORE):
            txt += ('Over the eight backbones, the rank correlation between the clean and the corrupted MAE is %+.2f (%s), so the clean '
                    'ranking does not predict the corrupted one. ' % (r['rho'], pv(r['p'])))
            assert abs(r['rho']) < 0.3, 'the sentence above says that the clean ranking does not predict the corrupted one'
        txt += ('Averaged over %s, the two kinds with the largest degradation are %s (%+.0f%%) and %s (%+.0f%%), and the kind '
                'with the smallest is %s (%+.0f%%).' % ('the %s backbones without failed runs' % count_word(len(okk)) if len(okk) < len(H.CORE) else 'the backbones',
                                                         H.CNAME[hard[0]].lower(), kinds[hard[0]], H.CNAME[hard[1]].lower(), kinds[hard[1]], H.CNAME[hard[-1]].lower(), kinds[hard[-1]]))
        p.par(txt)
    fig = os.path.join(H.FIG, 'fig_corruption.png')
    if os.path.exists(fig):
        f = p.n_fig + 1
        p.par(heat_text(S, H, f))
        p.figure(fig, 'Relative degradation of the MAE under each kind of corruption, in percent, for models trained and tested on (a) Part A and '
                      '(b) Part B (per run, mean over the three severities, then the median over seeds, which keeps the silently failed runs '
                      'from dominating a cell). The two panels use different color scales; VGG-19 is the heavy reference.', width_in=7.0, wide=True)
    else:
        H.need(False, 'figure fig_corruption.png')


def heat_text(S, H, f):
    """Reading of Fig. 4 from the cells it shows (rd_by_kind_median: per run the mean over the three severities, median over seeds)."""
    C = S['corruption']
    kinds = list(S['corruptions'])
    cell = {tr: {k: C[tr][k]['rd_by_kind_median'] for k in H.CORE + [H.REF]} for tr in TRAIN}
    col = {tr: {c: sum(cell[tr][k][c] for k in H.CORE) / len(H.CORE) for c in kinds} for tr in TRAIN}
    hi = {tr: sorted(kinds, key=col[tr].get, reverse=True) for tr in TRAIN}
    top = {tr: max(((k, c) for k in H.CORE for c in kinds), key=lambda kc: cell[tr][kc[0]][kc[1]]) for tr in TRAIN}
    vgg_worse = {tr: sum(1 for c in kinds if cell[tr][H.REF][c] > col[tr][c]) for tr in TRAIN}
    larger_b = sum(1 for c in kinds if col['shb'][c] > col['sha'][c])
    assert min(vgg_worse.values()) >= 6, 'the last sentence says the heavier backbone did not bring robustness'
    cn = lambda c: H.CNAME[c].lower()
    pc = lambda x: '{:,.0f}'.format(x)
    return ('Fig. %d breaks the degradation down by kind of corruption. Each row is a backbone and each column a kind of corruption; '
            'the number in a cell is the relative degradation of the median run, and darker colors mark a larger loss. Averaged over '
            'the eight lightweight backbones, the darkest columns on Part A are %s (%s%%) and %s (%s%%), and the lightest is %s '
            '(%s%%). On Part B the degradation is larger for %s, with %s (%s%%) and %s (%s%%) as the darkest '
            'columns and %s (%s%%) as the lightest. The largest single cell is that of %s under %s on Part B (%s%%), and on Part A '
            'that of %s under %s (%s%%). The heavy VGG-19 reference degrades more than the mean lightweight backbone under %s of the '
            'nine kinds on Part A and %s on Part B, so the heavy backbone did not bring robustness under this recipe.'
            % (f, cn(hi['sha'][0]), pc(col['sha'][hi['sha'][0]]), cn(hi['sha'][1]), pc(col['sha'][hi['sha'][1]]), cn(hi['sha'][-1]), pc(col['sha'][hi['sha'][-1]]),
               'all nine kinds' if larger_b == len(kinds) else '%s of the nine kinds' % count_word(larger_b),
               cn(hi['shb'][0]), pc(col['shb'][hi['shb'][0]]), cn(hi['shb'][1]), pc(col['shb'][hi['shb'][1]]), cn(hi['shb'][-1]),
               pc(col['shb'][hi['shb'][-1]]), nm(S, top['shb'][0]), cn(top['shb'][1]), pc(cell['shb'][top['shb'][0]][top['shb'][1]]),
               nm(S, top['sha'][0]), cn(top['sha'][1]), pc(cell['sha'][top['sha'][0]][top['sha'][1]]), count_word(vgg_worse['sha']), count_word(vgg_worse['shb'])))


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
    p.par('Table %s gives the cost of running each first-seed model of Part B with ONNX Runtime on the CPU of the machine (%d '
          'physical cores) for one %d × %d frame, and the MAE on the %d test frames of Part B measured with the exported and with the '
          'quantized model.' % (H.ROMAN(t), mc['physical_cores'], fr[0], fr[1], EF['n_test_frames']), first=False)
    p.table('CPU Deployment of the Part B Models (First Seed)',
            ['Backbone', 'File (MB)', 'FP32, 1 thr. (ms)', 'FP32, 4 thr. (ms)', 'INT8, 1 thr. (ms)', 'INT8, 4 thr. (ms)', 'MAE, FP32', 'MAE, INT8'], rows,
            [1.5, 0.75, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8], wide=True,
            note='Latency: median of 30 runs of one frame after 5 warm-up runs. FP32: 32-bit floating point. INT8: static post-training quantization to 8-bit integers, '
                 'calibrated on %d training frames.' % EF['n_calibration_frames'] + (' –: the step failed for this model.' if failed else ''))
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
        txt += ('With four threads the fastest model in floating point is %s (%.1f ms per frame, %.0f frames per second). '
                % (nm(S, fast), eff[fast]['cpu_fp32_4t']['median_ms'], 1000 / eff[fast]['cpu_fp32_4t']['median_ms']))
        kf, ks_ = max(sp, key=sp.get), min(sp, key=sp.get)
        txt += ('The 8-bit model is %.1f times as fast as the floating-point one for %s, but %s for %s (%.0f against %.0f ms). '
                % (sp[kf], nm(S, kf), ('takes %.1f times as long' % (1 / sp[ks_])) if sp[ks_] < 1 else ('is only %.1f times as fast' % sp[ks_]), nm(S, ks_),
                   eff[ks_]['cpu_int8_4t']['median_ms'], eff[ks_]['cpu_fp32_4t']['median_ms']))
        txt += ('Quantization keeps the MAE within 5%% of the floating-point value (no more than 5%% above it) for %s of the %s models'
                % (count_word(len(keep)), count_word(len(ok))))
        txt += ('; the largest losses are those of %s.' % lst('%s (%.1f to %.1f)' % (nm(S, k), eff[k]['mae_onnx_fp32'], eff[k]['mae_onnx_int8']) for k in lost[:3])
                ) if lost else '.'
        if failed:
            txt += ' The step failed for %s.' % lst(nm(S, k) for k in failed)
        p.par(txt)
        slow8 = [k for k in ok if sp[k] < 1]
        txt = ('The quantization was the static recipe of ONNX Runtime in the quantize-dequantize (QDQ) format, with per-channel 8-bit '
               'weights and 8-bit activations calibrated by their minimum and maximum, applied to every layer including the head. The '
               'same kind of recipe keeps classification accuracy within 2%% of floating point for the convolutional networks tested in '
               '{cite:krishnamoorthi2018}, whereas {cite:nagel2019} reports that 8-bit quantization with one range per tensor brings the '
               'ImageNet accuracy of MobileNetV2 close to chance without weight equalization. We did not profile the operators, so the '
               'cause of the slowdown of %s after quantization is not established; operators without a fast 8-bit kernel in the runtime '
               'are one candidate.' % (lst(nm(S, k) for k in slow8) if slow8 else 'no model'))
        IV = S.get('int8_variants', {}).get('models', {})
        have_v = [k for k in ok if all(v in IV.get(k, {}) and 'mae' in IV[k][v] for v in ('percentile', 'percentile_fp_ends'))]
        miss_v = [k for k in ok if k not in have_v]
        H.need(bool(IV) and len(have_v) >= len(ok) - 2, 'the two further 8-bit recipes')
        if have_v:
            kp = [k for k in have_v if IV[k]['percentile']['mae'] - eff[k]['mae_onnx_fp32'] <= 0.05 * eff[k]['mae_onnx_fp32']]
            ke = [k for k in have_v if IV[k]['percentile_fp_ends']['mae'] - eff[k]['mae_onnx_fp32'] <= 0.05 * eff[k]['mae_onnx_fp32']]
            worst = max(have_v, key=lambda k: min(IV[k]['percentile']['mae'], IV[k]['percentile_fp_ends']['mae']) / eff[k]['mae_onnx_fp32'])
            txt += (' We therefore tried two further recipes on the same files and test frames, calibrated on the first %d of the same '
                    'calibration frames because 64 frames needed more memory than the machine has. With the activation ranges calibrated '
                    'at the 99.999th percentile, %s of the %s models that fitted in memory stay within 5%% of the floating-point error. '
                    'With the first and the last convolution also kept in floating point, %s do (values for the %s models: %s). The '
                    'largest remaining loss is that of %s (%.1f in floating point, %.1f and %.1f with the two recipes).%s'
                    % (S['int8_variants'].get('n_calibration_frames', 8), count_word(len(kp)), count_word(len(have_v)), count_word(len(ke)),
                       count_word(len(have_v)), lst('%s %.1f' % (nm(S, k), IV[k]['percentile_fp_ends']['mae']) for k in have_v), nm(S, worst), eff[worst]['mae_onnx_fp32'],
                       IV[worst]['percentile']['mae'], IV[worst]['percentile_fp_ends']['mae'],
                       (' For %s, the percentile calibration needed more than 30 GB of memory even with 8 frames and was not run.'
                        % lst(nm(S, k) for k in miss_v)) if miss_v else ''))
            I64 = S.get('int8_variants_calib64', {}).get('models', {})
            k64 = [k for k in have_v if all('mae' in I64.get(k, {}).get(v, {}) for v in ('percentile', 'percentile_fp_ends'))]
            if k64:
                txt += (' The outcome depends on the calibration set. With all 64 calibration frames, which fitted in memory for %s, the '
                        'two recipes give %s.' % (lst(nm(S, k) for k in k64), lst('%.1f and %.1f for %s (8 frames: %.1f and %.1f)'
                                                                              % (I64[k]['percentile']['mae'], I64[k]['percentile_fp_ends']['mae'], nm(S, k),
                                                                                 IV[k]['percentile']['mae'], IV[k]['percentile_fp_ends']['mae']) for k in k64)))
        p.par(txt)
    EL = S.get('edge_laptop')
    H.need(bool(EL), 'latency on the low-power laptop')
    if EL:
        mc, ML = EL['machine'], EL['models']
        ks = [k for k in H.CORE if 'cpu_fp32_4t' in ML.get(k, {})]
        t4 = {k: ML[k]['cpu_fp32_4t']['median_ms'] for k in ks}
        fast, slow = min(t4, key=t4.get), max(t4, key=t4.get)
        ratio = {k: t4[k] / eff[k]['cpu_fp32_4t']['median_ms'] for k in ks if 'cpu_fp32_4t' in eff.get(k, {})}
        i8 = {k: ML[k]['cpu_int8_4t']['median_ms'] for k in ks if 'cpu_int8_4t' in ML[k]}
        gpu = {k: ML[k]['gpu_fp32']['median_ms'] for k in ks if 'gpu_fp32' in ML[k]}
        txt = ('We also timed the same exported files on the CPU of a laptop (%s, %s physical cores, %s GB of memory%s; on mains power, '
               'Windows balanced power plan), a mobile processor with a smaller power budget than the desktop. With four threads in '
               'floating point, the fastest backbone is %s (%.0f ms per frame, %.1f frames per second) and the slowest %s (%.0f ms). The '
               'laptop takes %.1f to %.1f times as long as the desktop.' % (' '.join(mc.get('cpu_name', 'unknown CPU').replace('(R)', '').replace('(TM)', '').split()), mc.get('physical_cores', '?'), mc.get('memory_gb', '?'),
                                          '', nm(S, fast), t4[fast], 1000 / t4[fast],
                                          nm(S, slow), t4[slow], min(ratio.values()), max(ratio.values())))
        if i8:
            kf = min(i8, key=i8.get)
            txt += (' After 8-bit quantization the fastest is %s (%.0f ms), but only a model that keeps its accuracy after quantization '
                    '(Table %s and the recipes above) is of use.' % (nm(S, kf), i8[kf], H.ROMAN(t)))
        if gpu:
            kg = min(gpu, key=gpu.get)
            txt += (' On the laptop GPU the frame takes between %.0f ms (%s) and %.0f ms (%s).'
                    % (gpu[kg], nm(S, kg), max(gpu.values()), nm(S, max(gpu, key=gpu.get))))
        p.par(txt)
    fig = os.path.join(H.FIG, 'fig_tradeoff.png')
    if os.path.exists(fig):
        f = p.n_fig + 1
        p.par('Fig. %d places the backbones by CPU latency and by their in-domain error on each part. The small dots are the single '
              'seeds, which tell a mean pulled up by one failed run apart from a backbone that is worse in every run.' % f)
        logs = [PART[tr] for tr in TRAIN if max(x for k in H.CORE + [H.REF] if k in S['main'][tr] for x in S['main'][tr][k]['mae']['per_seed'])
                > 4 * min(x for k in H.CORE + [H.REF] if k in S['main'][tr] for x in S['main'][tr][k]['mae']['per_seed'])]
        p.figure(fig, 'Test MAE on Part A (left) and Part B (right) against the CPU latency per 768 × 1024 frame with four threads in '
                      '32-bit floating point. Large marker: mean over five seeds; small dots: single seeds; star: VGG-19 reference. The '
                      'latency axes%s are in log scale.' % ((' and the MAE axis of ' + lst(logs)) if logs else ''), width_in=7.0, wide=True)
    else:
        H.need(False, 'figure fig_tradeoff.png')


# ------------------------------------------------------------------------------------------------ results: where the failures come from
def collapse_traits(S, bad):
    """What the collapsed runs have in common, stated only where the summary shows it for every one of them."""
    CL = S['collapse']
    if not bad:
        return ''
    out = []
    bias_c = [CL[tr][k]['bias_per_seed'][s] for tr, k, s in bad]
    bias_o = [b for tr, k, _ in set((t, k, 0) for t, k, s in bad) for i, b in enumerate(CL[tr][k]['bias_per_seed']) if i not in CL[tr][k]['collapsed_seeds']]
    if all(b > 0 for b in bias_c):
        out.append('All failed runs overcount (mean signed errors of %s people)%s.'
                   % (lst('%+.0f' % b for b in bias_c), ', while every other run of the same backbones undercounts' if all(b < 0 for b in bias_o) else ''))
    rel = []
    for tr, k, s in bad:
        L = CL[tr][k]['final_train_loss']
        other = [x for i, x in enumerate(L) if i not in CL[tr][k]['collapsed_seeds']]
        rel.append(100 * (L[s] - sum(other) / len(other)) / (sum(other) / len(other)))
    out.append('Their training loss does not show the failure: at the last step it lies between %.0f%% below and %.0f%% above the mean '
               'of the other seeds of the backbone. Their validation error does show it.' % (-min(rel), max(rel)) if min(rel) < 0 else
               'Their final training loss is between %.0f%% and %.0f%% above the mean of the other seeds of its backbone; their validation error '
               'shows the failure.' % (min(rel), max(rel)))
    return ' '.join(out) + ' '


def remedy_checks(p, S, H, bad):
    """The control and the held-out test of the fine-tuning (PROTOCOL.md, 2026-12-04 19:35; reading fixed before the runs)."""
    CL, BC, HO = S['collapse'], S.get('bnft_ctrl', {}), S.get('bnft_heldout', [])
    have_c = all(str(i) in BC.get(tr, {}).get(k, {}) for tr in TRAIN for k in H.CORE for i in range(5))
    H.need(have_c, 'control of the fine-tuning (normalization layers in training mode) on every main run')
    H.need(len(HO) >= 91, 'fine-tuning of the 91 held-out runs')
    if not have_c or not HO:
        return
    thr = lambda tr, k: 2 * CL[tr][k]['median']
    cfix = [(tr, k, s_, BC[tr][k][str(s_)]['test_mae']) for tr, k, s_ in bad]
    crep = [x for x in cfix if x[3] <= thr(x[0], x[1])]
    cd = {tr: [BC[tr][k][str(i)]['test_mae'] - BC[tr][k][str(i)]['test_mae_before'] for k in H.CORE for i in range(5)
               if i not in CL[tr][k]['collapsed_seeds']] for tr in TRAIN}
    if len(crep) == len(cfix):
        reading = ('The repair therefore comes from a short low-rate phase in 32-bit arithmetic, not from the test mode of the '
                   'normalization layers.')
    elif not crep:
        reading = ('In these runs, the test mode of the normalization layers is what repairs them; a restarted low rate in 32-bit '
                   'arithmetic alone does not.')
    else:
        reading = ('The test mode of the normalization layers is therefore needed for %s of the four repairs, and a short low-rate '
                   '32-bit phase alone suffices for the rest.' % count_word(len(cfix) - len(crep)))
    txt = ('We added two checks after an internal review and fixed their reading before running them. First, a control repeats the '
           'phase with the same weights, seeds, crops, rate and arithmetic, but with the normalization layers in training mode, as '
           'during training. It brings %s of the four failed runs below the threshold (%s) and changes the test MAE of the other runs by '
           '%+.2f people on average on Part A and %+.2f on Part B. %s '
           % (count_word(len(crep)), lst('%s, seed %d: %.1f' % (nm(S, k), s_ + 1, v) for tr, k, s_, v in cfix),
              sum(cd['sha']) / len(cd['sha']), sum(cd['shb']) / len(cd['shb']), reading))
    kinds = lambda e: ('grid run at %s' % H.lr_txt(e['kind'][4:]) if e['kind'].startswith('grid') else
                       {'rerun': '16-bit repetition', 'fp32': '32-bit repetition', 'long30k': 'run of 30,000 steps'}[e['kind']])
    low = 'grid' + S['lr_rates'][0]
    fb = [e for e in HO if e['failed_before']]
    fb_zero = [e for e in fb if e['near_zero']]
    fb_low = [e for e in fb if not e['near_zero'] and e['kind'] == low]
    fb_sil = [e for e in fb if not e['near_zero'] and e['kind'] != low]
    rep = [e for e in fb_sil if not e['failed_after']]
    rep_low = [e for e in fb_low if not e['failed_after']]
    nf = [e for e in HO if not e['failed_before']]
    d = [e['after'] - e['before'] for e in nf]
    newf = [e for e in nf if e['failed_after']]
    txt += ('Second, we applied the unchanged recipe to the %d runs with saved weights that the pilot never saw: the grid runs at the '
            'rates not chosen, the eight repetitions above and the runs of 30,000 steps, on both parts. Before the phase, %s of them fail by '
            'the same rule, %s. %s of these gave near-zero output at a high rate, which the phase leaves as it is. %s are runs at the '
            'lowest rate, %s, whose high error is under-training rather than a silent failure; the extra steps bring %s of them below the '
            'threshold. The remaining %s have the signature of the silent failures, a high error at a rate where the neighboring rates or '
            'the sibling runs count well, and %s come back below the threshold (%s). '
            % (len(HO), count_word(len(fb)), 'all on Part B' if all(e['data'] == 'shb' for e in fb) else 'on both parts',
               count_word(len(fb_zero)).capitalize(), count_word(len(fb_low)).capitalize(), H.lr_txt(S['lr_rates'][0]),
               count_word(len(rep_low)), count_word(len(fb_sil)), 'all' if len(rep) == len(fb_sil) else count_word(len(rep)),
               lst('%s, %s: %.1f to %.1f' % (nm(S, e['model']), kinds(e), e['before'], e['after']) for e in fb_sil)))
    txt += ('For the %d held-out runs that had not failed, the test MAE changes by %+.2f people on average (single runs from %+.1f to '
            '%+.1f), and %s of them fail%s after the phase.'
            % (len(nf), sum(d) / len(d), min(d), max(d), count_word(len(newf)),
               (' (%s)' % lst('%s on %s, %s: %.1f to %.1f' % (nm(S, e['model']), PART[e['data']], kinds(e), e['before'], e['after']) for e in newf))
               if newf else ''))
    p.par(txt)


def failures(p, S, H):
    p.h2('Silently Failed Runs: Where They Come From and a Remedy')
    CL, BM, BG, V, RC = S.get('collapse', {}), S.get('bn_modes', {}), S.get('bn_gap_seeds', {}), S.get('variants', {}), S.get('bn_recal', {})
    SN = S.get('collapse_sensitivity', {})
    if not all(len(CL.get(tr, {})) >= len(H.CORE) for tr in TRAIN) or not SN:
        H.need(False, 'failure summary of the five seeds')
        p.par('DRAFT. The failure summary is not available yet.', first=False)
        return
    bad = [(tr, k, s) for tr in TRAIN for k in H.CORE for s in CL[tr][k]['collapsed_seeds']]
    n_runs = {tr: sum(len(CL[tr][k]['per_seed']) for k in H.CORE) for tr in TRAIN}
    nb = {tr: sum(1 for b in bad if b[0] == tr) for tr in TRAIN}
    thr = {tr: 2 * CL[tr][k]['median'] for tr, k, s in bad}
    edge = min(bad, key=lambda b: CL[b[0]][b[1]]['per_seed'][b[2]] / (2 * CL[b[0]][b[1]]['median']))
    t = p.next_appx()          # detail table of Appendix A
    rows = []
    for k in H.CORE:
        e = CL['shb'][k]
        cells = [H.f1(v) + ('^{f}' if i in e['collapsed_seeds'] else '') for i, v in enumerate(e['per_seed'])]
        rows.append([nm(S, k)] + cells + [H.f1(e['median']), H.f1(e['mean_first3'])])
    p.par('We call a run silently failed when it finishes normally but its test MAE is more than twice the median over the five seeds '
          'of its backbone and dataset. %s of the %d runs on Part A and %s of the %d runs on Part B failed: %s (Table %s; seeds are '
          'numbered 1 to 5). %s'
          'With thresholds of 1.5 and 3 times the median, the count on Part B is %s and %s; the failure of %s, seed %d, lies just above '
          'the threshold (%.1f against %.1f). A rule that uses the validation images only (last validation MAE more than twice the lowest '
          'one of the same run) flags %s runs on Part B, the same ones, and %s on Part A, so the failures can be detected without the '
          'test set. Outside the 80 main runs, however, it also flags runs that the test rule passes (the repetitions below and %s), so '
          'it is a sensitive but not a specific warning. With 4 of 40 runs, the failure rate on Part B has a 95%% interval of %.0f%% to '
          '%.0f%%, and the difference to Part A is not significant (Fisher\'s exact test, two-sided, %s). All reported numbers keep '
          'these runs.'
          % (count_word(nb['sha']).capitalize(), n_runs['sha'], count_word(nb['shb']), n_runs['shb'],
             lst('%s (seed %d)' % (nm(S, k), s + 1) for tr, k, s in bad), H.ROMAN(t), collapse_traits(S, bad),
             count_word(SN['shb']['x1.5']), count_word(SN['shb']['x3.0']), nm(S, edge[1]), edge[2] + 1, CL[edge[0]][edge[1]]['per_seed'][edge[2]], 2 * CL[edge[0]][edge[1]]['median'],
             count_word(SN['shb']['val_rule']), count_word(SN['sha']['val_rule']),
             lst('%s on %s with 30,000 steps' % (nm(S, k), PART[tr]) for tr in TRAIN for k in S.get('long_runs', {}).get(tr, {})
                 if S['long_runs'][tr][k]['val_flag'] and S['long_runs'][tr][k]['test_mae'] <= 2 * CL[tr][k]['median']) or 'no other run',
             100 * SN['shb']['rate_ci95'][0], 100 * SN['shb']['rate_ci95'][1], pv(SN['fisher_p'])),
          first=False)
    p.table('Test MAE of Every Run on Part B', ['Backbone', 'Seed 1', 'Seed 2', 'Seed 3', 'Seed 4', 'Seed 5', 'Median', 'Mean, seeds 1–3'], rows,
            [1.45, 0.62, 0.62, 0.62, 0.62, 0.62, 0.78, 0.9],
            note='f: silently failed run (test MAE more than twice the median of its five seeds). The last column gives the mean '
                 'over the three seeds planned from the start. Seed k is run s(k − 1) '
                 'in the record.', appendix=True)
    # diagnosis: statistics of the image in the backbone, with the other seeds as control; re-estimated population statistics
    have = [(tr, k, s) for tr, k, s in bad if str(s) in BM.get(tr, {}).get(k, {}) and str(s) in RC.get(tr, {}).get(k, {})]
    H.need(len(have) == len(bad), 'bn_modes.py and bn_recal.py on every failed run')
    if have:
        t2 = p.next_appx()          # detail table of Appendix A
        rows, ok_ctrl = [], 0
        for tr, k, s in have:
            e, r = BM[tr][k][str(s)], RC[tr][k][str(s)]
            sib = [BM[tr][k][x]['backbone']['mae'] for x in BM[tr][k] if int(x) not in CL[tr][k]['collapsed_seeds']]
            ok_ctrl += e['backbone']['mae'] <= max(sib)
            rows.append(['%s, seed %d' % (nm(S, k), s + 1), H.f1(e['stored']['mae']), H.f1(e['backbone']['mae']), '%.1f–%.1f' % (min(sib), max(sib)),
                         H.f1(r['crops']['test_mae']), H.f1(r['images']['test_mae'])])
        norm_b = [(BM['shb'][k][x], RC['shb'][k][x]) for k in H.CORE for x in BM.get('shb', {}).get(k, {})
                  if int(x) not in CL['shb'][k]['collapsed_seeds'] and x in RC.get('shb', {}).get(k, {})]
        if norm_b:
            rows.append(['Other runs on Part B (mean of %d)' % len(norm_b), H.f1(sum(a['stored']['mae'] for a, _ in norm_b) / len(norm_b)),
                         H.f1(sum(a['backbone']['mae'] for a, _ in norm_b) / len(norm_b)), '',
                         H.f1(sum(b['crops']['test_mae'] for _, b in norm_b) / len(norm_b)), H.f1(sum(b['images']['test_mae'] for _, b in norm_b) / len(norm_b))])
        n_all = sum(len(CL[tr][k]['per_seed']) for tr in TRAIN for k in H.CORE)
        n_bm = sum(len(BM.get(tr, {}).get(k, {})) for tr in TRAIN for k in H.CORE)
        n_rc = sum(len(RC.get(tr, {}).get(k, {})) for tr in TRAIN for k in H.CORE)
        H.need(n_bm == n_all and n_rc == n_all, 'bn_modes.py and bn_recal.py on every main run')
        p.par('To locate the failure, we scored the test set of every run again with its final weights and changed only the '
              'statistics used by the batch-normalization layers (Table %s). In one treatment, each test image is normalized with its '
              'own statistics in the layers of the backbone, while the decoder keeps the stored statistics. In the other, population '
              'statistics are re-estimated as a plain average, either on 320 training crops like those of training or on every training '
              'image once, whole, like the test images. Nothing is retrained.' % H.ROMAN(t2))
        p.table('Test MAE of the Failed Runs Under Other Normalization Statistics (Part B)',
                ['Run', 'Stored', 'Image stats, backbone', 'Same, other seeds', 'Re-est., crops', 'Re-est., images'],
                rows, [1.9, 0.62, 0.85, 0.85, 0.75, 0.75], bold_rows=(len(rows) - 1,) if norm_b else (),
                note='Stored: the statistics kept from training (as reported). Image stats, backbone: each test image normalized with its own '
                     'statistics in the backbone, stored statistics in the decoder; other seeds: the range of the same score over the seeds of '
                     'the backbone that did not fail. Re-est.: running statistics re-estimated on training crops or whole training images.',
                appendix=True)
        rep = {m: sum(1 for tr, k, s in have if RC[tr][k][str(s)][m]['test_mae'] < 2 * CL[tr][k]['median']) for m in ('crops', 'images')}
        rep_crops = [(k, s) for tr, k, s in have if RC[tr][k][str(s)]['crops']['test_mae'] < 2 * CL[tr][k]['median']]
        ndec = [BM['shb'][k][x]['decoder']['mae'] for k in H.CORE for x in BM.get('shb', {}).get(k, {}) if int(x) not in CL['shb'][k]['collapsed_seeds']]
        img_norm = [b['images']['test_mae'] for _, b in norm_b] if norm_b else []
        txt = ('With the statistics of each image in the backbone, %s of the %s failed runs score within or below the range of the other '
               'seeds of their backbone under the same treatment. The trained weights of the failed runs therefore count like those of '
               'their sibling seeds when every image is normalized with its own statistics. Population statistics do not fit them. '
               'Re-estimated on training crops, they bring only %s of the %s failed runs back below the failure threshold (%s), and '
               're-estimated on whole training images also only %s. The re-estimation on whole images also raises the error of the runs '
               'that did not fail (mean %.1f on Part B), so only the one on crops is informative. ' % (count_word(ok_ctrl) if ok_ctrl < len(have) else 'all', count_word(len(have)), count_word(rep['crops']),
                                count_word(len(have)), lst('%s, seed %d' % (nm(S, k), s + 1) for k, s in rep_crops), count_word(rep['images']),
                                sum(img_norm) / len(img_norm) if img_norm else float('nan')))
        if norm_b:
            a_st = sum(a['stored']['mae'] for a, _ in norm_b) / len(norm_b)
            a_bb = sum(a['backbone']['mae'] for a, _ in norm_b) / len(norm_b)
            txt += ('For the runs that did not fail, the statistics of the image raise the error (mean %.1f against %.1f on Part B), and '
                    'scoring the decoder with the statistics of the image instead gives errors of failure size even for normal runs on '
                    'Part B (up to %.0f people). These treatments are therefore a diagnosis, not a remedy. The failure is an interaction '
                    'between the trained weights and batch normalization in the backbone: the weights rely on statistics close to those of '
                    'the input at hand, which no fixed set of statistics provides for every image.' % (a_bb, a_st, max(ndec)))
        p.par(txt)
    # repetitions of the failed runs: arithmetic, seed or chance
    RP = S.get('repeats', {})
    reps = [(tr, k, s, RP[tr][k][str(s)]) for tr, k, s in bad if all(t in RP.get(tr, {}).get(k, {}).get(str(s), {}) for t in ('fp32', 'rerun'))]
    H.need(len(reps) == len(bad), 'repetitions of the failed runs in 32-bit and 16-bit arithmetic')
    if reps:
        thr2 = lambda tr, k: 2 * CL[tr][k]['median']
        f = {t: [r for r in reps if r[3][t]['test_mae'] > thr2(r[0], r[1])] for t in ('fp32', 'rerun')}
        fl = {t: [r for r in reps if r[3][t]['val_flag']] for t in ('fp32', 'rerun')}
        near = [(t, r[3][t]['test_mae'], thr2(r[0], r[1])) for r in reps for t in ('fp32', 'rerun') if 0 < thr2(r[0], r[1]) - r[3][t]['test_mae'] <= 1.5]
        near_txt = ('%s %s' % (count_word(len(near)), 'repetition lies' if len(near) == 1 else 'repetitions lie')) if near else 'no repetition lies'
        near_txt += ' within 1.5 people of the test threshold' + ((' (%s)' % lst('%.1f in %s against %.1f' % (v, '32-bit' if t == 'fp32' else '16-bit', th)
                                                                              for t, v, th in near)) if near else '')
        p.par('Every run used 16-bit floating point with loss scaling. We repeated each failed run with the same seed and rate, once in '
              '32-bit floating point and once again in 16-bit. GPU training is not bit-reproducible, so a repetition is a new draw from '
              'the same setting. By the test rule, %s of the four repetitions in 32-bit %s, and %s of the four in 16-bit %s (test MAE %s '
              'in 32-bit and %s in 16-bit, against thresholds of %s); the validation rule flags %s in 32-bit and %s in 16-bit, and %s. '
              'The same setting thus ends well or badly from one draw to the next, and four repetitions per arithmetic cannot separate '
              'a role of 16-bit arithmetic from chance.'
              % (count_word(len(f['fp32'])), 'fails' if len(f['fp32']) == 1 else 'fail', count_word(len(f['rerun'])),
                 'does' if len(f['rerun']) == 1 else 'do', lst('%.1f' % r[3]['fp32']['test_mae'] for r in reps),
                 lst('%.1f' % r[3]['rerun']['test_mae'] for r in reps), lst('%.1f' % thr2(r[0], r[1]) for r in reps),
                 count_word(len(fl['fp32'])), count_word(len(fl['rerun'])), near_txt))
    # the remedy: statistics-consistent fine-tuning (bn_finetune.py)
    BF = S.get('bnft', {})
    have_bf = all('_after' in BF.get(tr, {}).get(k, {}) for tr in TRAIN for k in H.CORE)
    H.need(have_bf, 'statistics-consistent fine-tuning of every main run')
    if have_bf:
        t3 = p.n_tab + 1
        rows = []
        for k in H.CORE:
            row = [nm(S, k)]
            for tr in TRAIN:
                row += [H.pm(S['main'][tr][k]['mae']), H.pm(BF[tr][k]['_after'])]
            rows.append(row)
        fix = [(tr, k, s_, BF[tr][k][str(s_)]) for tr, k, s_ in bad]
        still = [x for x in fix if x[3]['test_mae'] > 2 * CL[x[0]][x[1]]['median']]
        new_fail = [(tr, k, i) for tr in TRAIN for k in H.CORE for i in range(5)
                    if i not in CL[tr][k]['collapsed_seeds'] and BF[tr][k][str(i)]['test_mae'] > 2 * CL[tr][k]['median']]
        dd = {tr: [BF[tr][k][str(i)]['test_mae'] - BF[tr][k][str(i)]['test_mae_before'] for k in H.CORE for i in range(5)
                   if i not in CL[tr][k]['collapsed_seeds']] for tr in TRAIN}
        worse = [(tr, k) for tr in TRAIN for k in H.CORE if not CL[tr][k]['collapsed_seeds']
                 and BF[tr][k]['_after']['mean'] > S['main'][tr][k]['mae']['mean'] + S['main'][tr][k]['mae']['std']]
        secs = [BF[tr][k][str(i)]['seconds'] for tr in TRAIN for k in H.CORE for i in range(5)]
        p.par('The diagnosis points to a short repair phase. Starting from the weights after the last step, we trained every run for %s '
              'more steps, a tenth of the training budget, with every batch-normalization layer in test mode. Each layer then normalizes '
              'with its stored statistics, which no longer change, while all weights, including the scale and shift of these layers, '
              'keep learning. The loss and the crops are those of training, the rate is a tenth of the rate of the run with cosine '
              'decay, and the arithmetic is 32-bit. We call this statistics-consistent fine-tuning. We chose its settings on the test '
              'errors of a pilot of eight runs of Part B, four of which had failed. In 16-bit arithmetic the phase diverged within 12 '
              'steps for the run with the largest failure (MobileNetV4-S, seed 2), so it runs in 32-bit. We then applied it unchanged to '
              'all %d runs (Table %s). %s of the %s failed runs come back below the failure threshold (%s), no other run fails after it, '
              'and for the runs that had not failed the test MAE changes by %+.2f people on average on Part A and %+.2f on Part B '
              '(medians %+.2f and %+.2f; single runs on Part B from %+.1f to %+.1f).%s Because the pilot contained these four failures, '
              'the two checks below test the phase on runs it was not tuned on. The fine-tuning takes %.0f to %.0f s per model on the '
              'GPU used here.'
              % (H.num(BF['shb'][H.CORE[0]]['0']['steps']), sum(len(CL[tr][k]['per_seed']) for tr in TRAIN for k in H.CORE), H.ROMAN(t3),
                 'All' if not still else count_word(len(fix) - len(still)).capitalize(), count_word(len(fix)),
                 lst('%s, seed %d: %.1f to %.1f' % (nm(S, k), s_ + 1, r['test_mae_before'], r['test_mae']) for tr, k, s_, r in fix),
                 sum(dd['sha']) / len(dd['sha']), sum(dd['shb']) / len(dd['shb']), float(np.median(dd['sha'])), float(np.median(dd['shb'])),
                 min(dd['shb']), max(dd['shb']),
                 (' Among the backbones without failed runs, the mean error rises by more than one standard deviation for %s.'
                  % lst('%s on %s' % (nm(S, k), PART[tr]) for tr, k in worse)) if worse else '', min(secs), max(secs)))
        remedy_checks(p, S, H, bad)
        if new_fail:
            H.need(False, 'runs that fail after the fine-tuning: %s' % new_fail)
        p.table('Test MAE Before and After Statistics-Consistent Fine-Tuning (Mean ± Standard Deviation over Five Seeds)',
                ['Backbone', 'A: before', 'A: after', 'B: before', 'B: after'], rows, [1.6, 1.0, 1.0, 1.0, 1.0],
                note='before: weights after the last training step (the reported numbers). after: the same runs after %s steps with the '
                     'normalization layers in test mode.' % H.num(BF['shb'][H.CORE[0]]['0']['steps']))
    # the undercount: present on training crops with batch statistics (bn_gap.py, every seed)
    g = [(tr, k, s, BG[tr][k][s]) for tr in TRAIN for k in H.CORE for s in BG.get(tr, {}).get(k, {})]
    H.need(len(g) == sum(len(CL[tr][k]['per_seed']) for tr in TRAIN for k in H.CORE), 'bn_gap.py on every main run')
    if g:
        rr = {tr: [e['crop_ratio_batch_stats'] for t_, k, s_, e in g if t_ == tr] for tr in TRAIN}
        under = sum(1 for t_, k, s_, e in g if e['crop_ratio_batch_stats'] < 1)
        p.par('A separate measurement explains the undercount. On 320 training crops, %s of the %d runs predict less than the target of '
              'their own loss when the normalization layers use the statistics of the batch, as during training (ratios %.2f to %.2f on '
              'Part A and %.2f to %.2f on Part B). Training thus ends below its own target, more so on Part B, where the same undercount '
              'appears on the test images (Section IV-%s). The undercount lies in the trained weights, not in the test images.'
              % ('all' if under == len(g) else count_word(under), len(g), min(rr['sha']), max(rr['sha']), min(rr['shb']), max(rr['shb']), SEC['own']))
    # the frozen-statistics pilot
    FP = S.get('fbn_pilot', {})
    q, dg = FP.get('queue', []), FP.get('diagnostic', [])
    if q:
        div = [r for r in q if r['diverged']]
        fin = [r for r in q if not r['diverged'] and r['test_mae'] is not None]
        better = [r for r in fin if r['test_mae'] < S['main'][r['data']][r['model']]['mae']['per_seed'][r['seed']]]
        untested = len(q) - len(div) - len(fin)
        txt = ('Before the fine-tuning, we tried another remedy: keeping the pretrained statistics of the backbone fixed during the whole '
               'training. In a pilot of %d runs on Part B at the rates of the main runs, %s diverged within the first %s steps%s, and %s '
               'of the %s that were tested reached a lower test MAE than the main run of the same backbone and seed (%s). '
               % (len(q), count_word(len(div)), H.num(max(r['diverged_at_step'] for r in div)) if div else '0',
                  (', %s finished training but was not tested before the pilot was stopped' % count_word(untested)) if untested else '',
                  count_word(len(better)), count_word(len(fin)),
                  lst('%s %.1f against %.1f' % (nm(S, r['model']), r['test_mae'], S['main'][r['data']][r['model']]['mae']['per_seed'][r['seed']]) for r in fin)))
        if dg:
            dwide = [r for r in dg if r['precision'] != 'fp16']
            dd = [r for r in dwide if r['diverged']]
            txt += ('We repeated the diverged runs with the same settings. In 16-bit, a diverged run diverged again; of %s repetitions '
                    'in bfloat16 or 32-bit floating point, %s finished, so part of the instability is numerical range and part is not. '
                    % (count_word(len(dwide)), count_word(len(dwide) - len(dd))))
        txt += ('We stopped the pilot there, because at rates tuned for trainable statistics it measures the rate and the arithmetic as '
                'much as the statistics. At these rates, fixed statistics did not help.')
        p.par(txt)


# ------------------------------------------------------------------------------------------------ results: objectives and findings
def objectives(p, S, H):
    """One table that answers the five research questions of the introduction, every number read from the summary."""
    p.h2('Objectives and Findings')
    if not ready_all(S, H) or 'bnft' not in S:
        H.need(False, 'objectives table (all results complete)')
        p.par('DRAFT. The objectives table is written when the experiments are complete.', first=False)
        return
    F = key_facts(S, H)
    A, B = F['sha'], F['shb']
    assert A['best'] == B['best'], 'the table names one backbone as the best on both parts'
    nwil = {tr: sum(1 for v in S['tests'][tr][tr]['vs_best'].values() if v['p_holm'] < 0.05) for tr in TRAIN}
    R = S['ranks']
    rhos = [r['rho'] for tr in TRAIN for key, r in R[tr].items() if key.startswith('cross_')]
    nsig = sum(1 for tr in TRAIN for key, r in R[tr].items() if key.startswith('cross_') and r['p'] < 0.05 and r['rho'] > 0)
    rd = {k: S['corruption']['sha'][k]['rd']['mean'] for k in H.CORE}
    eff = S['efficiency']['models']
    fast = min(H.CORE, key=lambda k: eff[k]['cpu_fp32_4t']['median_ms'])
    IV = S.get('int8_variants', {}).get('models', {})
    ok = [k for k in H.CORE if 'mae_onnx_int8' in eff[k] and 'mae_onnx_fp32' in eff[k]]
    hv = [k for k in ok if all(v in IV.get(k, {}) and 'mae' in IV[k][v] for v in ('percentile', 'percentile_fp_ends'))]
    ke = [k for k in hv if IV[k]['percentile_fp_ends']['mae'] - eff[k]['mae_onnx_fp32'] <= 0.05 * eff[k]['mae_onnx_fp32']]
    CL, BM = S['collapse'], S['bn_modes']
    bad = F['collapsed']
    ncb = sum(1 for c in bad if c[0] == 'shb')
    like = sum(1 for tr, k, s in bad if BM[tr][k][str(s)]['backbone']['mae'] <= max(
        BM[tr][k][x]['backbone']['mae'] for x in BM[tr][k] if int(x) not in CL[tr][k]['collapsed_seeds']))
    RF = remedy_facts(S, H, F)
    allw = lambda n, of: ('all %s' % count_word(n)) if n == of else '%s of %s' % (count_word(n), count_word(of))
    sec = lambda *ks: '; '.join('Section IV-%s' % SEC[k] for k in ks)
    rows = [
        ['O1. Compare eight backbones under one protocol',
         '%s has the lowest MAE on both parts (%s on Part A, %s on Part B). On Part A the eight means span %.1f people, and the '
         'Holm-corrected Wilcoxon test separates the best backbone from %s of the other seven (bootstrap over seeds and images: %s). '
         'On Part B the Wilcoxon test separates it from %s.'
         % (nm(S, A['best']), H.pm(A['best_mae']), H.pm(B['best_mae']), A['span'], count_word(nwil['sha']), count_word(len(A['hholm'])),
            count_word(nwil['shb'])), sec('own')],
        ['O2. Measure the effect of the learning rate and of the checkpoint rule',
         'A poor rate costs one backbone up to %.1f people on Part A, and the rate chosen on validation images is %.1f people above '
         'the best rate of the grid on average. A checkpoint chosen on the test set lowers the reported MAE by %.1f%% on Part A and '
         '%.1f%% on Part B (failed runs left out).' % (A['lr_cost'], A['lr_regret'], A['opt'], B['opt_ok']), sec('lr', 'sel')],
        ['O3. Test transfer to six datasets and robustness to nine corruptions',
         'The rank correlation with the in-domain MAE ranges from %+.2f to %+.2f and is significant before correction for %s of the '
         '%d targets. On Part A the corruptions raise the MAE by %.0f%% to %.0f%%, and the clean and the corrupted ranking correlate '
         'at %+.2f.' % (min(rhos), max(rhos), count_word(nsig), len(rhos), min(rd.values()), max(rd.values()), R['sha']['corruption']['rho']),
         sec('cross', 'corr')],
        ['O4. Measure CPU cost after export and 8-bit quantization',
         '%s is the fastest in floating point (%.1f ms per frame with four threads). Static 8-bit quantization keeps the error within '
         '5%% for %s of %s models, and percentile calibration with the first and last layers in floating point for %s of %s.'
         % (nm(S, fast), eff[fast]['cpu_fp32_4t']['median_ms'], count_word(len(F['int8_keep'])), count_word(F['int8_n']),
            count_word(len(ke)), count_word(len(hv))), sec('cpu')],
        ['O5. Find the cause of the silent failures and test a repair',
         '%s of the %d runs on Part B fail silently. With the statistics of each image in the backbone, %s score within or below the '
         'range of their sibling seeds. A phase of %s steps with the normalization layers in test mode repairs %s failed runs, and '
         '%s failures among runs it was not tuned on; the same steps in training mode repair %s.'
         % (count_word(ncb).capitalize(), F['n_runs']['shb'], allw(like, len(bad)), H.num(S['bnft']['shb'][H.CORE[0]]['0']['steps']),
            allw(RF['rep'], RF['n']), allw(RF['ho_rep'], RF['ho_n']), count_word(RF['crep'])), sec('bn')],
    ]
    t = p.n_tab + 1
    p.par('Table %s answers the five research questions of Section I, each with the numbers that carry the answer.' % H.ROMAN(t), first=False)
    p.table('Objectives and Findings', ['Objective', 'Finding', 'Where'], rows, [1.7, 4.6, 0.95], wide=True, left_cols=(0, 1, 2), size=16)


# ------------------------------------------------------------------------------------------------ results, closing
SEC, SEC_TAB = {}, {}
PARTS = [('own', own_test), ('lr', lr_section), ('sel', selection), ('cross', cross), ('corr', corruptions), ('cpu', deployment), ('bn', failures),
         ('sum', objectives)]


def results(p, S, H):
    p.h1('Results and Discussion')
    for i, (key, _) in enumerate(PARTS):
        SEC[key] = chr(65 + i)
    for key, fn in PARTS:
        SEC_TAB[key] = p.n_tab + 1
        fn(p, S, H)


def holm_sep(vs):
    """Backbones separated from the best by the bootstrap over seeds and images after Holm correction of its p-values."""
    ks = sorted(vs, key=lambda k: vs[k]['p_two_sided'])
    out, m = [], len(ks)
    for i, k in enumerate(ks):
        if vs[k]['p_two_sided'] * (m - i) < 0.05:
            out.append(k)
        else:
            break
    return out


def key_facts(S, H):
    """The numbers that the abstract and the conclusion state, computed once from the summary."""
    M, F = S['main'], {}
    CL = S['collapse']
    for tr in TRAIN:
        ks = core(S, H, tr)
        b = min(ks, key=lambda k: M[tr][k]['mae']['mean'])
        hv = S['tests_hier'][tr]['vs_best']
        sel = S['selection'][tr]
        opt = [x for k in ks for x in sel[k]['final_minus_oracle_percent']['per_seed']]
        opt_ok = [x for k in ks for i, x in enumerate(sel[k]['final_minus_oracle_percent']['per_seed']) if i not in CL[tr][k]['collapsed_seeds']]
        F[tr] = {'best': b, 'best_mae': M[tr][b]['mae'], 'span': max(M[tr][k]['mae']['mean'] for k in ks) - M[tr][b]['mae']['mean'],
                 'hsep': [k for k in ks if k != b and hv[k]['ci_low'] > 0], 'hholm': holm_sep(hv), 'opt': sum(opt) / len(opt),
                 'opt_ok': sum(opt_ok) / len(opt_ok)}
        G, rates = S['lr_grid'][tr], S['lr_rates']
        rng, reg = {}, []
        for k in ks:
            ok = {r: G[k][r]['test_mae'] for r in rates if not G[k][r]['diverged'] and not G[k][r].get('collapsed')}
            rng[k] = max(ok.values()) - min(ok.values())
            reg.append(G[k][S['lr_choice'][tr][k]['lr']]['test_mae'] - min(ok.values()))
        F[tr]['lr_range'] = max(rng.values())
        F[tr]['lr_regret'] = sum(reg) / len(reg)
        cost = {k: max(G[k][r]['test_mae'] for r in rates if not G[k][r]['diverged'] and not G[k][r].get('collapsed'))
                   - G[k][S['lr_choice'][tr][k]['lr']]['test_mae'] for k in ks}
        F[tr]['lr_cost'] = max(cost.values())
        F[tr]['lr_cost_k'] = max(cost, key=cost.get)
    F['collapsed'] = [(tr, k, s) for tr in TRAIN for k in H.CORE for s in CL[tr][k]['collapsed_seeds']]
    F['n_runs'] = {tr: sum(len(CL[tr][k]['per_seed']) for k in H.CORE) for tr in TRAIN}
    eff = S['efficiency']['models']
    ok = [k for k in H.CORE if 'mae_onnx_int8' in eff[k] and 'mae_onnx_fp32' in eff[k]]
    F['int8_keep'] = [k for k in ok if eff[k]['mae_onnx_int8'] - eff[k]['mae_onnx_fp32'] <= 0.05 * eff[k]['mae_onnx_fp32']]
    F['int8_n'] = len(ok)
    return F


def ready_all(S, H):
    return (all(complete(S, H, tr) for tr in TRAIN) and all(S.get('collapse', {}).get(tr) for tr in TRAIN) and 'tests_hier' in S
            and all(tr in S['tests_hier'] for tr in TRAIN))


def vgg_ms(S, H):
    """CPU latency (4 threads, 32-bit) of the VGG-19 counter and the range of the eight lightweight ones, for the introduction."""
    eff = S['efficiency']['models']
    v = [eff[k]['cpu_fp32_4t']['median_ms'] for k in H.CORE]
    return eff[H.REF]['cpu_fp32_4t']['median_ms'], min(v), max(v)


def remedy_facts(S, H, F=None):
    """What the fine-tuning, its control and the held-out runs show, in the words of the abstract, the bullet and the conclusion."""
    F = F or key_facts(S, H)
    CL, BF, BC, HO = S['collapse'], S['bnft'], S.get('bnft_ctrl', {}), S.get('bnft_heldout', [])
    bad = F['collapsed']
    thr = lambda tr, k: 2 * CL[tr][k]['median']
    rep = sum(1 for tr, k, s_ in bad if BF[tr][k][str(s_)]['test_mae'] <= thr(tr, k))
    have_c = all(str(s_) in BC.get(tr, {}).get(k, {}) for tr, k, s_ in bad)
    crep = sum(1 for tr, k, s_ in bad if BC[tr][k][str(s_)]['test_mae'] <= thr(tr, k)) if have_c else None
    fb = [e for e in HO if e['failed_before'] and not e['near_zero'] and e['kind'] != 'grid' + S['lr_rates'][0]]
    hrep = sum(1 for e in fb if not e['failed_after'])
    out = {'n': len(bad), 'rep': rep, 'crep': crep, 'ho_n': len(fb), 'ho_rep': hrep}
    if crep is None:
        out['abstract_tail'] = ''
        ctrl = ''
    elif crep == 0:
        out['abstract_tail'] = ', while the same steps in training mode bring none'
        ctrl = 'the same steps in training mode repair none'
    elif crep == len(bad):
        out['abstract_tail'] = ', as do the same steps in training mode'
        ctrl = 'the same steps in training mode repair them as well'
    else:
        out['abstract_tail'] = ', while the same steps in training mode bring %s' % count_word(crep)
        ctrl = 'the same steps in training mode repair %s' % count_word(crep)
    allw = lambda n: 'both' if n == 2 else 'all %s' % count_word(n)
    ho = (('%s failures among runs it was not tuned on' % allw(len(fb))) if hrep == len(fb) else
          ('%s of the %s failures among runs it was not tuned on' % (count_word(hrep), count_word(len(fb))))) if fb else ''
    out['conclusion'] = 'which repaired the %s failures it was tuned on%s' % (count_word(len(bad)), (' and ' + ho) if ho else '')
    out['bullet'] = ('*A short repair phase.* %s further steps, a tenth of the training budget, with the normalization layers in test '
                     'mode bring %s failed runs below the failure threshold%s; the phase also repairs %s and changes the MAE of the other '
                     'runs by %+.1f people on average.'
                     % (H.num(BF['shb'][H.CORE[0]]['0']['steps']), allw(len(bad)) if rep == len(bad) else '%s of the %s' % (count_word(rep), count_word(len(bad))),
                        (', whereas ' + ctrl) if ctrl else '', ho or 'no held-out run', _mean_other_change(S, H)))
    return out


def _mean_other_change(S, H):
    CL, BF = S['collapse'], S['bnft']
    d = [BF[tr][k][str(i)]['test_mae'] - BF[tr][k][str(i)]['test_mae_before'] for tr in TRAIN for k in H.CORE for i in range(5)
         if i not in CL[tr][k]['collapsed_seeds']]
    return sum(d) / len(d)


def remedy_bullet(S, H):
    if not ready_all(S, H) or 'bnft' not in S:
        return '*A short repair phase.* DRAFT.'
    return remedy_facts(S, H)['bullet']


def abstract(S, H):
    if not H.need(ready_all(S, H), 'abstract (all five seeds complete)'):
        return 'DRAFT. The abstract is written when the experiments are complete.'
    F = key_facts(S, H)
    A, B = F['sha'], F['shb']
    ncb = sum(1 for c in F['collapsed'] if c[0] == 'shb')
    RC = S.get('bn_recal', {})
    rep = max(sum(1 for tr, k, sd in F['collapsed'] if RC[tr][k][str(sd)][m]['test_mae'] < 2 * S['collapse'][tr][k]['median']) for m in ('crops', 'images'))
    flag = S['collapse_sensitivity']['shb']['val_rule']
    ratios = [S['collapse'][tr][k]['per_seed'][sd] / S['collapse'][tr][k]['median'] for tr, k, sd in F['collapsed'] if tr == 'shb']
    RF = remedy_facts(S, H, F)
    nsig = sum(1 for tr in TRAIN for key, r in S['ranks'][tr].items() if key.startswith('cross_') and r['p'] < 0.05 and r['rho'] > 0)
    ntgt = sum(1 for tr in TRAIN for key in S['ranks'][tr] if key.startswith('cross_'))
    nwil = sum(1 for k, v in S['tests']['sha']['sha']['vs_best'].items() if v['p_holm'] < 0.05)
    assert ntgt % 2 == 0
    return ('From one published lightweight crowd counter to the next, the head, the training recipe and the hardware change together with the backbone. We trained eight pretrained lightweight backbones under one '
            'decoder, loss and budget on ShanghaiTech Parts A and B, chose the learning rate of each backbone on held-out training '
            'images, ran five seeds, and chose no checkpoint on the test set. %s has the lowest mean absolute error on both parts (%s '
            'and %s). On Part A, however, the eight backbones span %.1f people, and after Holm correction the pre-specified Wilcoxon '
            'test separates the best from %s of the other seven, and a later bootstrap over seeds and images from %s. On Part A a '
            'poor learning rate costs one backbone up to '
            '%.1f people more than its tuned rate, and a checkpoint chosen on the test set would lower the reported error by %.1f%% '
            '(%.1f%% on Part B without failed runs). Rank correlations with %s other datasets are significant before correction for %s '
            'of %s targets, and static 8-bit quantization keeps the error within 5%% for %s of %s models. %s of the %d runs on Part B '
            'fail silently: training ends with a normal loss, but the test error is %.1f to %.1f times the five-seed median of their '
            'backbone. Their validation error flags %s, and %s further training steps with the normalization layers in test mode '
            'bring %s below the failure threshold%s.'
            % (nm(S, A['best']) if A['best'] == B['best'] else '%s and %s' % (nm(S, A['best']), nm(S, B['best'])),
               H.pm(A['best_mae']), H.pm(B['best_mae']), A['span'], count_word(nwil), count_word(len(A['hholm'])), A['lr_cost'],
               A['opt'], B['opt_ok'], count_word(ntgt // 2), count_word(nsig), count_word(ntgt),
               count_word(len(F['int8_keep'])), count_word(F['int8_n']), count_word(ncb).capitalize(), F['n_runs']['shb'],
               min(ratios), max(ratios), 'all %s' % count_word(ncb) if flag == ncb else count_word(flag),
               H.num(S['bnft']['shb'][H.CORE[0]]['0']['steps']),
               'all %s' % count_word(ncb) if RF['rep'] == RF['n'] else count_word(RF['rep']), RF['abstract_tail']))


def closing(p, S, H):
    if not H.need(ready_all(S, H), 'limitations and conclusion (all five seeds complete)'):
        p.h1('Conclusion')
        p.par('DRAFT. The conclusion is written when the experiments are complete.', first=False)
        return
    F = key_facts(S, H)
    A, B = F['sha'], F['shb']
    ncb = sum(1 for c in F['collapsed'] if c[0] == 'shb')
    p.h1('Limitations')
    p.bullets([
        '*One recipe.* All results hold for one modest recipe: a batch of 8 crops, 10,000 steps, the Bayesian loss, batch normalization '
        'in training mode, 16-bit arithmetic and no photometric augmentation. The study compares backbones and does not propose a new '
        'counter, and its errors are above those of the best published lightweight counters. A three times longer schedule, tried for '
        'three backbones with one run each, did not prevent the silent failures. A larger batch or another normalization could change '
        'both the ranking and the failures, and the corruption results describe the backbones as fine-tuned here, not what a recipe '
        'built for robustness could reach.',
        '*Statistical power.* Eight backbones with five seeds each support statements about these trained models. With four '
        'backbones per type and eight per rank correlation, they do not support statements about types of backbone or about whether a '
        'ranking is preserved, and a test that does not separate two backbones does not show that they are equivalent. With five seeds '
        'the bootstrap over seeds is coarse and slightly underestimates the variance between seeds, and the best backbone is selected '
        'on the same test set on which it is compared, which favours it. The failure-rate interval and Fisher\'s test treat the runs as '
        'independent, although the failures cluster within backbones.',
        '*Small validation sets.* The rate is chosen on %d or %d validation images, and a run of the rule on a second GPU chose another '
        'rate for %s of the eight backbones.' % (S['datasets']['sha']['images']['val'], S['datasets']['shb']['images']['val'],
                                                count_word(sum(1 for k in H.CORE if k in S['laptop_repeat']['sha_seed0'] and
                                                               S['laptop_repeat']['sha_seed0'][k]['lr_laptop'] != S['laptop_repeat']['sha_seed0'][k]['lr_new']))),
        '*Rules changed during the study.* The last-step rule was adopted after the test trace of the first run had been seen, the choice '
        'of the rate per part after the first runs on Part B had failed at the rates of Part A, and seeds 4 and 5, the failure rule and '
        'the validation rule after the first two silent failures. The settings of the fine-tuning were chosen on the test errors of an '
        'eight-run pilot, and the two additional 8-bit recipes were added after the test errors of the first were known and calibrated '
        'on 8 instead of 64 frames because of memory. The first two rules were set during the first round of training and were in force '
        'from the start of the reported runs. Each change is dated with its reason in the protocol, and the paper reports what it changed.',
        '*Tuning at the edges.* The rate chosen for %s on Part A is the highest of the grid, so the best backbone may be slightly '
        'under-tuned. The VGG-19 reference was trained at a rate from a 2,000-step pilot, a rule dropped for the compared backbones, '
        'and may be under-tuned as well.' % lst(nm(S, k) for k in H.CORE if S['lr_choice']['sha'][k]['lr'] == S['lr_rates'][-1]),
        '*Fixed split and reproducibility.* The validation split is fixed, so the seeds never vary it; GPU training is not '
        'bit-reproducible, so the reported runs cannot be repeated exactly; and the test-based failure rule needs sibling seeds that a '
        'single deployed model does not have.',
        '*A repair, not a prevention.* The fine-tuning repairs failed runs after training; it does not stop them from occurring, its '
        'settings were chosen on a pilot that included the four main failures, and it was tested on the two parts of ShanghaiTech only. '
        'Group normalization {cite:wu2018gn} or a larger batch, which might prevent the failures, are untested here.',
        '*Hardware and data.* Latency was measured on two x86 CPUs, a desktop and a laptop one. No embedded ARM board was available, '
        'and on such a board the absolute latencies, and possibly the order of the models after quantization, will differ. The '
        'corruptions are synthetic. The HAJJv2 frames carry totals only and were extracted by us. No model was trained on UCF-QNRF or '
        'JHU-CROWD++.',
    ])
    p.h1('Conclusion')
    nsig = sum(1 for tr in TRAIN for key, r in S['ranks'][tr].items() if key.startswith('cross_') and r['p'] < 0.05 and r['rho'] > 0)
    rhos = [r['rho'] for tr in TRAIN for key, r in S['ranks'][tr].items() if key.startswith('cross_')]
    nwil = sum(1 for k, v in S['tests']['sha']['sha']['vs_best'].items() if v['p_holm'] < 0.05)
    assert max(nwil, len(A['hholm'])) == 1, 'the sentence below says "at most one"'
    assert A['best'] == B['best'], 'the sentence below names one backbone as the best on both parts'
    ncol_b = sum(1 for k in H.CORE if S['collapse']['shb'][k]['collapsed_seeds'])
    p.par('Under one decoder, one loss and one budget, %s has the lowest error on both parts of ShanghaiTech. On Part A, however, '
          'five seeds per backbone separate it from at most one of the other seven, although the eight means span %.1f people: the '
          'pre-specified Wilcoxon test separates it from %s and the bootstrap over seeds and images from %s. The settings around the '
          'backbone move the error by amounts of the same order. On Part A a poor rate raises the error of a single backbone by up to '
          '%.1f people over its tuned rate, the tuned rate is %.1f people above the best rate of the grid on average, and a checkpoint '
          'chosen on the test set flatters the error by %.1f%% (%.1f%% on Part B without failed runs). On Part B, silent failures '
          'dominate the means of %s backbones, so medians and failure counts say more than means. Away from the training data, the '
          'rank correlation with the in-domain ranking ranges from %+.2f to %+.2f and is significant before correction for %s of the '
          '%d targets.'
          % (nm(S, A['best']), A['span'], count_word(nwil), count_word(len(A['hholm'])), A['lr_cost'], A['lr_regret'], A['opt'], B['opt_ok'],
             count_word(ncol_b), min(rhos), max(rhos), count_word(nsig), len(rhos)), first=False)
    p.par('Four practices follow for a team that builds a counter from a model library. Choose the learning rate per backbone and '
          'per dataset on held-out training images. Fix the rule for the checkpoint in advance and never choose it on the test set. '
          'Train at least five seeds, as here, and report the median and the failures next to the mean. Before deployment, check the '
          'validation error of the final weights: %s of our %d runs on Part B finished training with a normal loss and failed at test '
          'time. If the check flags a failure, a short phase with the normalization layers in test mode is a remedy, %s (Section IV-%s).'
          % (count_word(ncb), F['n_runs']['shb'], remedy_facts(S, H, F)['conclusion'], SEC['bn']))
    p.par('Future work should test whether the failures can be prevented rather than repaired, for example with group normalization '
          '{cite:wu2018gn} or a larger batch, and should repeat the CPU measurements and the 8-bit export on an embedded ARM board. '
          'The comparison should also be repeated with training on UCF-QNRF {cite:qnrf} and JHU-CROWD++ {cite:jhu}, which this '
          'study used for testing only, and on annotated images from Hajj and Umrah, for which the HAJJv2 frames {cite:hajjv2,hajjcount} '
          'provide totals only. Finally, placing the same backbones under a point-based {cite:p2pnet} or a transformer-based '
          '{cite:cctrans} head would show whether the ranking depends on the head.')


REPO = 'https://github.com/HishamDH/crowd-counting-lightweight-backbones'


def declarations(p, S, H):
    import ieee_docx
    p.h1('Acknowledgements' if ieee_docx.SPRINGER else 'Acknowledgment', numbered=False)
    p.par(H.THANKS + ' ' + H.AI_USE, first=False)
    p.h1('Statements and Declarations', numbered=False)
    for head, text in [
            ('Funding', H.FUNDING),
            ('Competing interests', H.COMPETING),
            ('Ethics approval and consent', 'Not applicable. The study uses only public image datasets released by their authors for '
                                            'research; no new images of people were collected and no person is identified.'),
            ('Data availability', 'All datasets analyzed in this study are public and were obtained from their authors: ShanghaiTech '
                                  '{cite:mcnn}, UCF-QNRF {cite:qnrf}, JHU-CROWD++ {cite:jhu}, UCF_CC_50 {cite:cc50}, the Mall dataset '
                                  '{cite:mall} and the HAJJv2 videos {cite:hajjv2} with the per-second totals of {cite:hajjcount}.'),
            ('Code availability', 'The code, the dated protocol, the per-image predictions of every run and the verification script are '
                                  'available at %s.' % REPO),
            ('Author contributions', H.CONTRIBUTIONS)]:
        p.par(text, lead=head + '.')
