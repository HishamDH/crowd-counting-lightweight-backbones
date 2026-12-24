"""Build the short conference version of the study for IEEE IntelliSecAI 2027 (IEEE conference template, A4, two columns).

Usage: python build_conf.py
Writes ../Crowd_Density_IntelliSecAI2027.docx. The conference asks for at most six A4 pages in the IEEE template, single-blind
review (author names included). Every number is read from ../results/summary.json through the helpers of the journal builder,
so the two versions cannot disagree; assertions stop the build when a sentence no longer matches the numbers.
Decided on 2026-12-22 by the researcher: venue IntelliSecAI 2027 (PMU, Al-Khobar), online presentation.
"""
import json
import os
import sys

os.environ['PAPER_STYLE'] = 'ieee_a4'          # must be set before ieee_docx is imported

import build_paper as H                          # noqa: E402  (names, helpers, authors, AI statement)
import sections_results as XR                    # noqa: E402  (key_facts, remedy_facts, vgg_ms)
from ieee_docx import Paper, mdelim, mfrac, mr, msub, msum   # noqa: E402
from refs import REFS                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# CONF_WITH_SUPERVISOR=1 adds the course instructor as third author (the researcher's request of 2026-12-22, approved by the
# instructor on 2026-12-24); his name as he publishes it (Sci. Rep. 15:42304; Information 17:133).
WITH_SUP = os.environ.get('CONF_WITH_SUPERVISOR') == '1'
SUPERVISOR = {'name': 'Tawfeeq Alsanoosy', 'affil': ['Dept. of Computer Science', 'Taibah University', 'Madinah, Saudi Arabia'],
              'email': 'tsanoosy@taibahu.edu.sa'}
OUT = os.path.join(ROOT, 'Crowd_Density_IntelliSecAI2027%s.docx' % ('_with_supervisor' if WITH_SUP else ''))
TITLE = 'Which Lightweight Backbone Should Count the Crowd? A Controlled Comparison for Edge Deployment'
W8 = XR.count_word
TRAIN = ('sha', 'shb')
PART = {'sha': 'Part A', 'shb': 'Part B'}


def main():
    S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))
    nm = {k: S['models'][k]['name'] for k in S['models']}
    M, E, CL, CO, R, X = S['main'], S['efficiency']['models'], S['collapse'], S['corruption'], S['ranks'], S['cross']
    F = XR.key_facts(S, H)
    RF = XR.remedy_facts(S, H, F)
    A, B = F['sha'], F['shb']
    best = A['best']
    assert best == B['best']
    nwil = sum(1 for v in S['tests']['sha']['sha']['vs_best'].values() if v['p_holm'] < 0.05)
    nsep = max(nwil, len(A['hholm']))
    assert nsep == 1
    cross = [r for tr in TRAIN for key, r in R[tr].items() if key.startswith('cross_')]
    nsig, ntgt = sum(1 for r in cross if r['p'] < 0.05 and r['rho'] > 0), len(cross)
    rlo, rhi = min(r['rho'] for r in cross), max(r['rho'] for r in cross)
    vgg, lo_ms, hi_ms = XR.vgg_ms(S, H)
    fast = min(H.CORE, key=lambda k: E[k]['cpu_fp32_4t']['median_ms'])
    bad = F['collapsed']
    ratios = [CL[tr][k]['per_seed'][sd] / CL[tr][k]['median'] for tr, k, sd in bad]
    BF, BC = S['bnft'], S['bnft_ctrl']
    thr = lambda tr, k: 2 * CL[tr][k]['median']
    rep = sum(1 for tr, k, sd in bad if BF[tr][k][str(sd)]['test_mae'] <= thr(tr, k))
    crep = sum(1 for tr, k, sd in bad if BC[tr][k][str(sd)]['test_mae'] <= thr(tr, k))
    steps = BF['shb'][H.CORE[0]]['0']['steps']
    SN = S['collapse_sensitivity']
    keep8 = F['int8_keep']
    # corruptions: relative degradation over the backbones without failed runs, and the hardest kinds
    okk = {tr: [k for k in H.CORE if not CL[tr][k]['collapsed_seeds']] for tr in TRAIN}
    rd = {tr: {k: CO[tr][k]['rd']['mean'] for k in okk[tr]} for tr in TRAIN}
    kinds = {c: sum(CO['sha'][k]['rd_by_kind'][c] for k in okk['sha']) / len(okk['sha']) for c in S['corruptions']}
    hard = sorted(kinds, key=kinds.get, reverse=True)
    rc = R['sha']['corruption']
    assert abs(rc['rho']) < 0.3
    # Hajj frames
    hv = {k: X['sha']['hajj'][k]['subsets']['benchmark_test']['mae']['mean'] for k in H.CORE}
    hlo, hhi = min(hv, key=hv.get), max(hv, key=hv.get)
    n_hajj = X['sha']['hajj'][H.CORE[0]]['subsets']['benchmark_test']['n_images']
    D = S['datasets']

    p = Paper(dict(REFS,
        c3='J. Gao, W. Lin, B. Zhao, D. Wang, C. Gao, and J. Wen, "C^{3} Framework: An open-source PyTorch code for crowd counting," '
           '2019, *arXiv:1907.02724*. Code: https://github.com/gjy3035/C-3-Framework',
        repo='A. A. Aloufi and H. Alsenani, "Crowd counting with lightweight backbones: code, protocol and '
                                  'per-image predictions," GitHub repository, 2026. [Online]. Available: ' + XR.REPO))
    p.title(TITLE)
    p.authors(H.AUTHORS + ([SUPERVISOR] if WITH_SUP else []))
    p.end_front()
    p.abstract(
        'Choosing a lightweight backbone is the main design decision for a crowd counter that runs on an edge device, but published '
        'comparisons cannot guide this choice. The decoder and the training recipe change from work to work along with the backbone, '
        'and one public framework validates on the test set. A single training run per network cannot separate a real '
        'difference from the variation between runs. In a controlled comparison, eight '
        'ImageNet-pretrained lightweight backbones were trained under one fixed decoder, loss and training budget on ShanghaiTech '
        'Parts A and B. Each was trained with five seeds and a learning rate chosen on held-out training images, '
        'and no choice was made on the test set. %s had the lowest error on both parts (MAE %.1f and %.1f), but on Part A its lead '
        'was significant over at most one of the other seven backbones. The learning rate mattered more. The least '
        'suitable of the six tested rates raised the error of one backbone by %.1f people. Choosing the checkpoint on the test set '
        'would have lowered the reported error by %.1f%%. The best backbone on ShanghaiTech was not reliably the best on six other '
        'datasets, including Hajj video frames, or on images with nine kinds of degradation. On a CPU, the counters took %.0f to '
        '%.0f ms per frame. Four of the %d runs on Part B failed without any warning in the training loss; we traced the '
        'cause to batch normalization and repaired all four with %s further training steps.'
        % (nm[best], M['sha'][best]['mae']['mean'], M['shb'][best]['mae']['mean'], A['lr_cost'], A['opt'], lo_ms, hi_ms,
           F['n_runs']['shb'], H.num(steps)),
        'crowd counting, lightweight neural networks, edge computing, batch normalization, reproducibility, Hajj')
    assert len(bad) == 4 and rep == 4

    # ------------------------------------------------------------------ I. introduction
    p.h1('Introduction')
    p.par('Crowd counting estimates the number of people in an image and supports public safety and urban planning '
          '{cite:survey2018,gao2025}. In Saudi Arabia the need is recurring: the Hajj of 2025 counted 1,673,230 pilgrims '
          '{cite:gastat2025}, video analysis of the crowd disaster in Mina in 2006 revealed sudden transitions to turbulent flow '
          '{cite:helbing2007}, and a survey of Hajj crowd management lists computer vision among its technologies '
          '{cite:felemban2020}. Density-map counters regress a map whose integral is the count {cite:lempitsky2010,mcnn,csrnet}. '
          'Such a counter consists of a backbone, a network pretrained for image classification that extracts visual features from '
          'the image, and a small decoder that turns these features into the density map. Accurate counters such as the one trained with the '
          'Bayesian loss use the heavy VGG-19 backbone {cite:bl,vgg}. A camera network needs processing at the network edge, close to the cameras, '
          'for response time, bandwidth and privacy {cite:shi2016,zhou2019}, and there the backbone dominates the cost of the '
          'counter. For example, on our desktop CPU a counter with a VGG-19 backbone needs %.0f ms to process one video frame, about '
          '%.0f frames per second, whereas counters with lightweight backbones need %.0f to %.0f ms. Counting in real time at the edge '
          'therefore needs a lightweight backbone.' % (vgg, 1000 / vgg, lo_ms, hi_ms), first=False)
    p.par('The problem addressed in this paper is how to choose that backbone. Lightweight counters have been built for real-time '
          'use {cite:mobilecount,lcdnet}, but the published evidence cannot settle which lightweight backbone to choose, for three '
          'reasons. First, ASFNet, FFNet and ZIP each test at most three lightweight backbones or sizes, under their own head '
          '{cite:asfnet,ffnet,zip}. The head and the training recipe differ between these works, so a difference between their errors '
          'cannot be attributed to the backbone. Second, models can be selected on the test set. This is a problem of evaluation '
          'practice in crowd counting, not of one dataset: ShanghaiTech and UCF-QNRF have no validation split, and the code of the '
          'public C^{3} Framework validates directly on the test set {cite:c3}. Using test data during model development is a form of '
          'leakage, which has led to overoptimistic conclusions in other fields {cite:kapoor2023}. Third, ASFNet and FFNet report one '
          'error per model without its variation between training runs. Parameter initialization and data sampling affect benchmark '
          'results markedly {cite:bouthillier2021}, and the best model can change with the computation spent on tuning '
          '{cite:dodge2019}. In addition, a low error on the training dataset does not show how a backbone '
          'behaves on other scenes, on degraded images or on the CPU of the device.', first=False)
    p.par('To address this problem, the objective of this work is to determine which lightweight backbone to choose for a '
          'density-map counter at the edge, with a comparison free of these three limitations. The specific objectives are to (O1) '
          'compare eight standard lightweight backbones with only the backbone changing, five seeds per backbone and statistical '
          'tests over seeds and images, which addresses the first and third limitations; (O2) measure how much the learning rate and '
          'a checkpoint chosen on the test set change the error, which gives the size of the second limitation; (O3) test whether the '
          'ranking holds on six other datasets, under nine image corruptions and on a CPU after export and quantization; and (O4) '
          'detect training runs that fail without warning, find their cause and repair them, so that such failures do not distort '
          'the comparison.', first=False)
    p.par('The results of this research will help engineers choose a backbone for an edge counter, because accuracy, robustness '
          'and CPU cost are reported for the same trained models. They will also help researchers compare counters more reliably, '
          'because the study measures how much the learning rate and the choice of the checkpoint change the error, and shows how to '
          'detect and repair runs that fail without a warning in the training loss. The specific results for each objective are:',
          first=False)
    p.bullets([
        'O1: %s had the lowest mean absolute error (MAE) on both parts (%.1f on Part A, %.1f on Part B), but on Part A it was '
        'separated from at most one of the other seven backbones.' % (nm[best], M['sha'][best]['mae']['mean'],
                                                                     M['shb'][best]['mae']['mean']),
        'O2: The least suitable of the six tested learning rates raised the error of one backbone by up to %.1f people, and a '
        'checkpoint chosen on the test set would have lowered the reported error by %.1f%%.' % (A['lr_cost'], A['opt']),
        'O3: The ranking on ShanghaiTech did not reliably predict the ranking on other datasets, including frames of Hajj video, or '
        'on corrupted images; on the CPU the counters took %.0f to %.0f ms per frame, and 8-bit quantization kept the error of %s of '
        'the eight models within 5%%.' % (lo_ms, hi_ms, W8(len(keep8))),
        'O4: %s of the %d runs on Part B failed silently; the cause lies in the stored batch-normalization statistics, the '
        'validation error flags every failed run, and %s further training steps repair all of them.'
        % (W8(len(bad)).capitalize(), F['n_runs']['shb'], H.num(steps)),
    ])

    # ------------------------------------------------------------------ II. related work
    p.h1('Related Work')
    p.par('Density-map counting was introduced with dot annotations {cite:lempitsky2010} and developed with multi-column and dilated '
          'networks {cite:mcnn,csrnet}, the Bayesian loss {cite:bl} and distribution matching {cite:dmcount}. Compact counters include SANet {cite:sanet}, MobileCount {cite:mobilecount}, distilled '
          'students {cite:skt} and LCDnet {cite:lcdnet}. Three methods place standard pretrained mobile backbones under a new head: ASFNet '
          'uses a MobileNet and a MobileViT {cite:asfnet}, FFNet replaces its backbone by three networks, one of them mobile, on Part '
          'A only {cite:ffnet}, and ZIP uses three sizes of MobileNetV4 in its light variants {cite:zip}. ASFNet and ZIP measure speed '
          'on different hardware. CrowdCC benchmarks 26 counters under '
          'corruptions and TensorRT quantization, each trained with its own recipe {cite:crowdcc}. For the Hajj, a counting model was '
          'trained on images that cannot be released {cite:bhuiyan2022}, and the public HAJJv2 videos {cite:hajjv2} now have '
          'per-second totals with zero-shot baselines {cite:hajjcount}. Batch normalization uses batch statistics in training and '
          'stored statistics at test time {cite:ioffe2015}, and its error grows with small batches {cite:wu2018gn}. No study we found fixes the decoder, loss and budget while varying '
          'standard lightweight backbones over seeds and then tests transfer, corruptions and CPU deployment.', first=False)

    # ------------------------------------------------------------------ III. method
    p.h1('Method')
    p.par('Fig. 1 illustrates the method. Its upper part shows the counting model: an image passes through a pretrained backbone, '
          'the only part that changes between experiments, and through a fixed decoder that turns the features into a density map '
          'whose sum is the count. Its lower part shows the study design: each backbone is trained five times on each part of '
          'ShanghaiTech, and the trained models pass through four tests. This section describes the data, the model, the training '
          'and the tests.', first=False)
    p.figure(os.path.join(H.FIG, 'fig_model.png'), 'The counting model (top) and the study design (bottom). Tests 1–3 are applied to '
             'every trained model; test 4 (CPU deployment) to the first-seed model of each backbone trained on Part B.', width_in=3.15)
    DA, DB = D['sha'], D['shb']
    p.h2('Datasets')
    p.par('We trained on the two parts of ShanghaiTech {cite:mcnn}, the benchmark on which ASFNet, FFNet and ZIP report their '
          'results {cite:asfnet,ffnet,zip}. Part A holds %d images of dense crowds collected from the Internet, with %s to %s heads '
          'per image; Part B holds %d street images of %d × %d pixels with %d to %d heads. The official training images of each part '
          'were split once at random into %d%% for training and %d%% for validation, and the official test images (%d and %d) were '
          'used for testing only. To test transfer, the test images of five further datasets were used without retraining: UCF-QNRF '
          '{cite:qnrf} (%s images, %s to %s heads), JHU-CROWD++ {cite:jhu} (%s images with weather labels), UCF_CC_50 {cite:cc50} '
          '(%d grey-scale images, %s to %s heads), Mall {cite:mall} (%s frames of one surveillance camera) and %d frames of the '
          'HAJJv2 videos {cite:hajjv2} with the per-second totals released by {cite:hajjcount} (167 test and 216 training frames).'
          % (DA['n_images'], H.num(DA['count_all']['min']), H.num(DA['count_all']['max']), DB['n_images'], DB['min_side'],
             DB['max_side'], DB['count_all']['min'], DB['count_all']['max'], 100 - round(100 * S['protocol']['val_fraction']),
             round(100 * S['protocol']['val_fraction']), DA['images']['test'], DB['images']['test'],
             H.num(D['qnrf']['images']['test']), H.num(D['qnrf']['count_min']['test']), H.num(D['qnrf']['count_max']['test']),
             H.num(D['jhu']['images']['test']), D['cc50']['images']['test'], H.num(D['cc50']['count_min']['test']),
             H.num(D['cc50']['count_max']['test']), H.num(D['mall']['images']['test']), D['hajj']['images']['test']), first=False)
    assert D['hajj']['images']['test'] == 167 + 216 and {k: v['n_images'] for k, v in X['sha']['hajj'][H.CORE[0]]['subsets'].items()} == {'benchmark_test': 167, 'benchmark_train': 216}
    assert D['cc50']['grey'] == D['cc50']['images']['test'] and DB['distinct_sizes'] == 1
    p.h2('Problem Formulation')
    p.par('A training image comes with the positions *z*_{1}, …, *z*_{N} of the *N* heads it shows. A density-map counter maps the '
          'image *I* to a non-negative density *D* on a grid of *M* cells *x*_{m}, at 1/8 of the input resolution, and estimates the '
          'count as the integral of the density,', first=False)
    p.equation(mr('ĉ = ') + msum(mr('m=1'), mr('M'), mr('D') + mdelim(msub(mr('x'), mr('m')))) + mr(',   D = g') + mdelim(
        mr('φ') + mdelim(mr('I'))) + mr('.'))
    p.par('The counter is split into a backbone *φ*, pretrained for image classification, and a decoder *g*. The study varies '
          '*φ* and holds *g*, the loss, the data and the training budget fixed, so that a difference in error can be attributed to '
          'the backbone.', first=False)
    p.h2('Counting Model and Backbones')
    pmin = min(E[k]['parameters'] for k in H.CORE) / 1e6
    pmax = max(E[k]['parameters'] for k in H.CORE) / 1e6
    p.par('The backbone returns its last three feature maps (1/8, 1/16 and 1/32 of the input). The decoder, identical for every '
          'backbone, projects them to 128 channels, fuses them from coarse to fine as in a feature pyramid {cite:fpn} and refines '
          'them by depthwise-separable dilated convolutions into the density map *D*. We compared four convolutional backbones, '
          'MobileNetV2 {cite:mnv2}, MobileNetV3-L {cite:mnv3}, EfficientNet-B0 {cite:effnet} and MobileNetV4-S {cite:mnv4}, and four '
          'hybrids of convolutional and transformer designs, MobileViT-XS and -S {cite:mobilevit}, EfficientViT-B1 {cite:efficientvit} and FastViT-T8 '
          '{cite:fastvit}, with VGG-19 {cite:vgg} as a heavy reference.', first=False)
    p.par('The eight backbones were chosen by four criteria. First, each is a published efficient network; the '
          'complete counters have %.1f to %.1f million parameters. Second, each has ImageNet-1k weights in the timm library '
          '{cite:timm,imagenet} trained without distillation or additional data, so no backbone gains an advantage from its '
          'pretraining. Third, together they cover the two families of efficient networks, convolutional and hybrid, and their main '
          'design ideas: inverted residuals (MobileNetV2), architecture search (MobileNetV3, MobileNetV4), compound scaling '
          '(EfficientNet), efficient attention (MobileViT, EfficientViT) and convolutional token mixing (FastViT). Fourth, each accepts an input of '
          'any size, which a counter needs to process whole frames; EfficientFormer {cite:efficientformer} was excluded because its '
          'timm implementation does not.' % (pmin, pmax), first=False)
    p.h2('Training Objective')
    p.par('Every model was trained with the Bayesian loss {cite:bl}, which is supervised by the head positions directly and needs no '
          'ground-truth density map. The expected count of head *n* is', first=False)
    p.equation(msub(mr('c'), mr('n')) + mr(' = ') + msum(mr('m=1'), mr('M'), mr('p') + mdelim(msub(mr('y'), mr('n')) + mr(' | ')
               + msub(mr('x'), mr('m'))) + mr(' D') + mdelim(msub(mr('x'), mr('m')))) + mr(','))
    p.par('where *p*(*y*_{n} | *x*_{m}) is the posterior probability that cell *m* belongs to head *n* under isotropic Gaussian '
          'likelihoods of standard deviation 8 pixels centered on the heads, with one additional background component. The loss is',
          first=False)
    p.equation(mr('L = ') + msum(mr('n=1'), mr('N'), mdelim(msub(mr('w'), mr('n')) + mr(' − ') + msub(mr('c'), mr('n')), '|', '|'))
               + mr(' + ') + msub(mr('c'), mr('0')) + mr(','))
    p.par('where *c*_{0} is the expected count of the background and *w*_{n} is 1 for a head inside the crop and smaller for a head '
          'cut by its border. The constants of the loss do not depend on the backbone, so the loss adds no setting that would have '
          'to be tuned per backbone.', first=False)
    p.h2('Training Protocol')
    p.par('Every model was trained with AdamW {cite:adamw} (weight decay 10^{−4}) on batches of 8 random crops of %d × %d pixels '
          'with random horizontal flipping, in mixed precision, with a linear warm-up of 300 steps and cosine decay, for %s steps on '
          'either part. The weights after the last step were tested; no checkpoint was selected. The only setting chosen per '
          'backbone is the learning rate: each backbone was trained at full length at each of six rates (%s), and the rate with the '
          'lowest error on %d%% of the training images held out for validation (mean of the last three of 20 evaluations) was used '
          'for all its runs on that part. Each configuration was trained with five seeds, which change the initialization of the '
          'decoder and the order and position of the crops; the validation split stays the same. All runs used PyTorch '
          '{cite:pytorch} on one consumer GPU.'
          % (S['protocol']['crop'], S['protocol']['crop'], H.num(10000), ', '.join(S['lr_rates']),
             round(100 * S['protocol']['val_fraction'])), first=False)
    p.h2('Evaluation')
    p.par('Every trained model passed through tests 1 to 3 below, and the first-seed model of each backbone on Part B also '
          'through test 4. Each test image is processed whole at its stored resolution. With *ĉ*_{k} and *c*_{k} the predicted and the annotated '
          'count of image *k* of *K*, the main metric is the mean absolute error', first=False)
    p.equation(mr('MAE', plain=True) + mr(' = ') + mfrac(mr('1'), mr('K')) + msum(mr('k=1'), mr('K'), mdelim(
        msub(mr('ĉ'), mr('k')) + mr(' − ') + msub(mr('c'), mr('k')), '|', '|')) + mr('.'))
    p.par('The tests were (1) the test set of the training part; (2) without adaptation, the six other datasets of Section III-A, '
          'that is, the other part and the five further datasets; and (3) nine corruptions (noise, low light, over-exposure, low '
          'contrast, haze, defocus, motion blur, JPEG compression and low resolution) at three severities, following Hendrycks and '
          'Dietterich {cite:hendrycks2019}, with the relative degradation', first=False)
    p.equation(mr('RD', plain=True) + mr(' = 100 × ') + mfrac(msub(mr('MAE', plain=True), mr('corrupted', plain=True)) + mr(' − ')
               + msub(mr('MAE', plain=True), mr('clean', plain=True)), msub(mr('MAE', plain=True), mr('clean', plain=True))) + mr(','))
    p.par('in percent, with the corrupted error averaged over the 27 conditions. (4) The first-seed model of each backbone on Part B '
          'was exported to ONNX and run with ONNX Runtime {cite:onnxruntime} on an AMD Ryzen 9 9950X3D CPU with four threads, in '
          '32-bit floating point and after static 8-bit quantization {cite:jacob2018}; latency is the median of 30 runs on one '
          '768 × 1024 frame, and the test error was measured again after each step.', first=False)
    p.par('Two backbones were compared on the same test images with the Wilcoxon signed-rank test, with Holm correction over the '
          'seven comparisons with the best backbone {cite:wilcoxon1945,holm1979}, and with a bootstrap that resamples both the seeds '
          'and the images ({cite:efron1979}, %s resamples). Rankings were compared with the Spearman correlation. To measure the '
          'optimism of a checkpoint chosen on the test set, every run stored its test predictions at 20 evenly spaced steps; these '
          'entered no decision, and the lowest of them is what such a selection would have reported.' % H.num(S['protocol']['bootstrap']),
          first=False)
    p.h2('Detection and Repair of Failed Runs')
    p.par('A training run can end with a normal loss and still count badly. Such a run raises the mean error of its backbone and '
          'would distort the comparison of O1, so the protocol must detect it (O4). A run is called a silent failure when its test '
          'MAE exceeds twice the median of the five seeds of its backbone while its training loss is normal; Section IV-E checks '
          'whether a rule on the validation images alone finds the same runs. To locate the cause, the failed runs were tested again '
          'with each image normalized by its own statistics in the backbone. As a repair, every run was trained for %s further steps, '
          'a tenth of the budget, with every batch-normalization layer in test mode, so that it normalizes with its stored '
          'statistics while all weights keep learning, at a tenth of the learning rate of the run with cosine decay and in 32-bit '
          'arithmetic; a control repeated the same steps with the layers in training mode. The code, the protocol and the per-image '
          'predictions of every run are public {cite:repo}.' % H.num(steps), first=False)
    assert S['lr_rates'] == ['3e-5', '1e-4', '3e-4', '1e-3', '3e-3', '1e-2']
    assert all(BF['shb'][k][str(i)]['lr_factor'] == 0.1 and BF['shb'][k][str(i)]['fp32'] for k in H.CORE for i in range(5))
    assert steps == 1000

    # ------------------------------------------------------------------ table I
    rows = []
    for k in H.CORE + [H.REF]:
        e = E[k]
        ma, mb = M['sha'][k]['mae'], M['shb'][k]['mae']
        cell = lambda m, tr: ('**%.1f ± %.1f**' if k == best else '%.1f ± %.1f') % (m['mean'], m['std'])
        rows.append([nm[k], S['models'][k]['family'], H.f2(e['parameters'] / 1e6), H.f1(e['gmacs']),
                     '%.1f' % e['cpu_fp32_4t']['median_ms'], '%.1f' % e['cpu_int8_4t']['median_ms'], cell(ma, 'sha'), cell(mb, 'shb')])
    p.table('Backbones: Cost, CPU Latency and Test Error (MAE, Mean ± SD over Five Seeds)',
            ['Backbone', 'Type', 'Params (M)', 'GMACs', 'CPU FP32 (ms)', 'CPU INT8 (ms)', 'MAE, Part A', 'MAE, Part B'], rows,
            [1.35, 0.6, 0.65, 0.6, 0.7, 0.7, 0.95, 0.95], wide=True, size=15,
            note='Params and GMACs: complete counter, one 768 × 1024 frame. CPU: median of 30 runs, four threads. Bold: lowest MAE. '
                 'The Part B means of MobileNetV3-L, MobileNetV4-S and EfficientViT-B1 include silently failed runs (Section IV-E). '
                 'VGG-19 is the heavy reference.')

    # ------------------------------------------------------------------ IV. results
    p.h1('Results')
    p.h2('Accuracy')
    p.par('Table I lists, for each backbone, its type, the size and computation of the complete counter (parameters and '
          'GMACs), its CPU latency in 32-bit and 8-bit arithmetic, and its test MAE on both parts as mean ± standard deviation '
          'over five seeds. %s had the lowest mean MAE on both parts, %.1f on Part A and %.1f on '
          'Part B. On Part A the differences are small: the means of all eight backbones lie within %.1f people. The statistical '
          'tests confirm this. After Holm correction, the Wilcoxon test finds none of the other seven backbones significantly worse '
          'than %s, and the bootstrap over seeds and images finds one (%s). %s is therefore a safe choice, but not a clearly better '
          'one. On Part B, silently failed runs raise the means of three backbones (Section IV-E), so their medians and failure '
          'counts describe them better than their means.'
          % (nm[best], M['sha'][best]['mae']['mean'], M['shb'][best]['mae']['mean'], A['span'], nm[best],
             ', '.join(nm[k] for k in A['hholm']), nm[best]), first=False)
    assert nwil == 0 and len(A['hholm']) == 1
    p.h2('The Surrounding Choices')
    p.par('The settings around the backbone moved the error by amounts of the same order. On Part A the least suitable of the six '
          'learning rates raised the error of one backbone (%s) by up to %.1f people over its tuned rate, and the rate chosen on validation images was on '
          'average %.1f people above the best rate of the grid. A checkpoint chosen on the test set would have lowered the reported '
          'MAE by %.1f%% on Part A and by %.1f%% on Part B without the failed runs, with no change to any model.'
          % (nm[A['lr_cost_k']], A['lr_cost'], A['lr_regret'], A['opt'], B['opt_ok']), first=False)
    p.h2('Transfer and Corruptions')
    p.par('Away from the training data, the rank correlation between the in-domain ranking and the ranking on another dataset ranged '
          'from %+.2f to %+.2f and was significant before correction for %s of the %d targets. On the %d HAJJv2 test frames, the '
          'models trained on Part A reached MAEs between %.1f (%s) and %.1f (%s). Under corruptions, the MAE on Part A rose by %.0f%% '
          '(%s) to %.0f%% (%s), with %s and %s as the most harmful kinds, and the clean ranking did not predict the corrupted one '
          '(Spearman %+.2f).'
          % (rlo, rhi, W8(nsig), ntgt, n_hajj, hv[hlo], nm[hlo], hv[hhi], nm[hhi], min(rd['sha'].values()),
             nm[min(rd['sha'], key=rd['sha'].get)], max(rd['sha'].values()), nm[max(rd['sha'], key=rd['sha'].get)],
             H.CNAME[hard[0]].lower(), H.CNAME[hard[1]].lower(), rc['rho']), first=False)
    p.h2('CPU Deployment')
    faster8 = sum(1 for k in H.CORE if E[k]['cpu_int8_4t']['median_ms'] < E[k]['cpu_fp32_4t']['median_ms'])
    p.par('On the CPU, the fastest counter was %s at %.1f ms per frame and VGG-19 took %.0f ms (Table I). Static 8-bit quantization '
          'lowered the latency of %s of the eight models, but kept the error within 5%% of the floating-point value for %s of them '
          '(%s, %.1f to %.1f ms); for the other seven the error changed by more than 5%%, so a quantized model has to be checked '
          'before use. Fig. 2 plots the test MAE of every backbone against its CPU latency, for Part A on the left and Part B on the '
          'right; large markers are means over five seeds and small dots single seeds. The dots separate a mean raised by one '
          'failed run from a backbone that is worse in every run.'
          % (nm[fast], E[fast]['cpu_fp32_4t']['median_ms'], vgg, W8(faster8), W8(len(keep8)), ', '.join(nm[k] for k in keep8),
             E[keep8[0]]['cpu_fp32_4t']['median_ms'], E[keep8[0]]['cpu_int8_4t']['median_ms']), first=False)
    p.figure(os.path.join(H.FIG, 'fig_tradeoff.png'), 'Test MAE on Part A (left) and Part B (right) against the CPU latency per '
             '768 × 1024 frame with four threads in 32-bit floating point. Large marker: mean over five seeds; small dots: single '
             'seeds; star: VGG-19. Log-scaled axes.', width_in=3.45)
    p.h2('Silent Failures and Their Repair')
    rows2 = []
    for tr, k, sd in bad:
        rows2.append(['%s, seed %d' % (nm[k], sd + 1), '%.1f' % (2 * CL[tr][k]['median']), '%.1f' % BF[tr][k][str(sd)]['test_mae_before'],
                      '%.1f' % BF[tr][k][str(sd)]['test_mae'], '%.1f' % BC[tr][k][str(sd)]['test_mae']])
    p.par('%s of the %d runs on Part B and none of the %d on Part A failed silently: training ended with a normal loss, but the test '
          'MAE was %.1f to %.1f times the five-seed median of the backbone. A rule on the validation images alone (last validation MAE '
          'above twice the lowest of the run) flagged the same %s runs before any test. When each test image was normalized with its '
          'own statistics in the backbone, the failed runs counted like their sibling seeds, which places the failure in the stored '
          'batch-normalization statistics. Table II lists, for each failed run, the failure threshold and the test MAE before the '
          'repair of Section III-G, after it and after the control. The repair brought %s of the %s below the threshold, the '
          'control in training mode brought %s, and the repair also fixed %s of %s failures among runs not used to tune it.'
          % (W8(len(bad)).capitalize(), F['n_runs']['shb'], F['n_runs']['sha'], min(ratios), max(ratios), W8(SN['shb']['val_rule']),
             W8(rep), W8(len(bad)), W8(crep), RF['ho_rep'], RF['ho_n']), first=False)
    assert SN['shb']['val_rule'] == len(bad) and SN['sha']['val_rule'] == 0
    BM = S['bn_modes']
    for tr, k, sd in bad:      # 'the failed runs counted like their sibling seeds' under per-image statistics
        sib = [BM[tr][k][x]['backbone']['mae'] for x in BM[tr][k] if int(x) not in CL[tr][k]['collapsed_seeds']]
        assert BM[tr][k][str(sd)]['backbone']['mae'] <= max(sib), (k, sd)
    for k in H.CORE:
        if k not in keep8:
            assert abs(E[k]['mae_onnx_int8'] / E[k]['mae_onnx_fp32'] - 1) > 0.05, k
    p.table('Failed Runs on Part B: Test MAE Before and After the Repair',
            ['Run', 'Threshold', 'Before', 'After (test mode)', 'Control (training mode)'], rows2, [1.6, 0.8, 0.7, 0.9, 1.0], size=15,
            note='Threshold: twice the median test MAE of the five seeds of the backbone.')

    # ------------------------------------------------------------------ V. conclusion
    p.h1('Conclusion')
    p.par('This paper addressed the choice of a lightweight backbone for crowd counting at the edge, which published comparisons '
          'cannot settle. We compared eight backbones under one fixed decoder, loss and budget, with five seeds, learning rates chosen '
          'on held-out images and no choice made on the test set, and tested every model on six other datasets, under nine '
          'corruptions and on a CPU. %s had the lowest error on both parts, but its lead was small next to the effect of the '
          'learning rate (up to %.1f people) and of a checkpoint chosen on the test set (%.1f%%). The ranking did not transfer '
          'reliably, the counters took %.0f to %.0f ms per frame, and %s of the %d runs on Part B failed silently because of the '
          'stored batch-normalization statistics; the validation error detected them and a short fine-tuning repaired them. '
          'Practitioners should therefore tune the learning rate per backbone on held-out images, fix the checkpoint rule in '
          'advance, train more than one seed and check the validation error of the final weights. The study used one training '
          'recipe, x86 CPUs and synthetic corruptions; future work should test embedded ARM boards and annotated Hajj data.'
          % (nm[best], A['lr_cost'], A['opt'], lo_ms, hi_ms, W8(len(bad)), F['n_runs']['shb']), first=False)
    p.h1('Acknowledgment', numbered=False)
    p.par('The authors used Claude (Anthropic) to draft and edit the text of all sections of this paper, to write software and to '
          'run analytical checks. The authors reviewed the output, approved the experimental design and the interpretation, and take '
          'full responsibility for the content.', first=False)
    p.references()
    p.save(OUT)
    print('saved', OUT, '| words', p.words, '| tables', p.n_tab, '| figures', p.n_fig, '| references', len(p.order))


if __name__ == '__main__':
    main()
