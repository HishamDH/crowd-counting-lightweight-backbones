"""Build the IEEE-format paper (Word) from the experiment results.

Usage: python build_paper.py
Reads ../results/summary.json and ../figures/*.png and writes ../Crowd_Density_Paper.docx.
Every number in the text and the tables is taken from the result files at build time; assertions stop the build when a
sentence no longer matches the numbers. While results are incomplete the builder writes a draft and lists what is missing.
"""
import json
import os
import sys

import sections_fixed as XF
from ieee_docx import Paper, mdelim, mfrac, mr, msub, msubsup, msum, msup
from refs import REFS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, 'figures')
RES = os.path.join(ROOT, 'results')
OUT = os.environ.get('CROWD_DRY_OUT_PAPER') or os.path.join(ROOT, 'Crowd_Density_Paper_PAA.docx' if os.environ.get('PAPER_STYLE') == 'springer'
                                                               else 'Crowd_Density_Paper.docx')
SUMMARY = os.environ.get('CROWD_DRY_SUMMARY') or os.path.join(RES, 'summary.json')      # the two variables exist for dry runs of the builder only

TITLE = ('Lightweight Backbones for Crowd Counting Under One Protocol: Accuracy, Cross-Dataset Transfer, Robustness, CPU '
         'Deployment and Silent Failures Linked to Batch Normalization')
AUTHORS = [
    {'name': 'Abdullah Ahmed Aloufi', 'affil': ['Dept. of Computer Science', 'Taibah University', 'Madinah, Saudi Arabia'], 'email': 'tu4714396@taibahu.edu.sa'},
    {'name': 'Hesham Alsenani', 'affil': ['Dept. of Information Technology', 'Islamic University of Madinah', 'Madinah, Saudi Arabia'],
     'email': '461021556@stu.iu.edu.sa', 'corresponding': True, 'orcid': '0009-0007-1373-9006'},
]
# Declarations decided by the authors on 2026-12-05 (Hesham Alsenani, in the chat): no funding, no competing interests,
# equal contributions, Hesham Alsenani is the corresponding author.
FUNDING = 'No funding was received for conducting this study.'
COMPETING = 'The authors have no competing interests to declare that are relevant to the content of this article.'
CONTRIBUTIONS = ('Both authors contributed equally to the conception and design of the study, the experiments, the analysis and the '
                 'writing of the manuscript. Both authors read and approved the final manuscript.')
# Statement on the use of AI tools, in the end matter only (authors' wording of 2026-12-09, modeled on the acknowledgments of
# J. Cybersecur. Priv. 2026, 6, 208). It names every kind of help the assistant gave, not language editing alone.
THANKS = 'We thank Allah for the strength and perseverance to complete this work.'
AI_USE = ('During the preparation of this manuscript and the reported experiments, the authors used Claude (Anthropic) as a supervised research-support tool. It assisted with '
          'software engineering, analytical checks, drafting and language editing, and logging of study decisions. The authors '
          'reviewed and edited the output, approved the experimental design, interpretation and final decisions, and take full '
          'responsibility for the content of this publication.')
CORE = ['mnv2', 'mnv3', 'effb0', 'mnv4', 'mvit_xs', 'mvit_s', 'evit_b1', 'fastvit']
REF = 'vgg19'
CITE = {'mnv2': 'mnv2', 'mnv3': 'mnv3', 'effb0': 'effnet', 'mnv4': 'mnv4', 'mvit_xs': 'mobilevit', 'mvit_s': 'mobilevit', 'evit_b1': 'efficientvit',
        'fastvit': 'fastvit', 'vgg19': 'vgg'}
DS = {'sha': 'ShanghaiTech Part A', 'shb': 'ShanghaiTech Part B', 'qnrf': 'UCF-QNRF', 'jhu': 'JHU-CROWD++', 'mall': 'Mall', 'cc50': 'UCF_CC_50',
      'hajj': 'HAJJv2 frames'}
SH = {'sha': 'SHA', 'shb': 'SHB', 'qnrf': 'QNRF', 'jhu': 'JHU', 'mall': 'Mall', 'cc50': 'CC50', 'hajj': 'Hajj'}
DCITE = {'sha': 'mcnn', 'shb': 'mcnn', 'qnrf': 'qnrf', 'jhu': 'jhu', 'mall': 'mall', 'cc50': 'cc50', 'hajj': 'hajjv2,hajjcount'}
CNAME = {'noise': 'Sensor noise', 'low_light': 'Low light', 'overexposure': 'Over-exposure', 'low_contrast': 'Low contrast', 'haze': 'Haze',
         'defocus': 'Defocus', 'motion': 'Motion blur', 'jpeg': 'JPEG', 'low_res': 'Low resolution'}
MISSING = []
EQ = {}          # numbers of the equations that the results sections refer to
GPU_MEMORY_GB = {'NVIDIA GeForce RTX 5080': 16, 'NVIDIA GeForce RTX 2050': 4}


def ROMAN(n):
    """Table number as the layout prints it (Roman for the IEEE layout, Arabic for the Springer manuscript)."""
    import ieee_docx
    return n if isinstance(n, str) else ieee_docx.ROMAN[n]          # appendix tables carry their label ("A1")


def f1(x):
    return '%.1f' % x


def f2(x):
    return '%.2f' % x


def pm(d, fmt='%.1f'):
    return (fmt + ' ± ' + fmt) % (d['mean'], d['std'])


def num(n):
    return '{:,}'.format(int(n))


def lr_txt(s):
    a, b = s.split('e-')
    return ('%s × 10^{−%d}' % (a, int(b))) if a != '1' else '10^{−%d}' % int(b)


def need(cond, what):
    """Record a part that is not available yet; the final build must have none."""
    if not cond:
        MISSING.append(what)
    return cond


# =============================================================================== method
SCENE = {'sha': 'dense crowds, Internet images', 'shb': 'streets of Shanghai', 'qnrf': 'very dense crowds, large images', 'jhu': 'varied scenes, weather labels',
         'cc50': 'extremely dense crowds', 'mall': 'one indoor camera, sparse', 'hajj': 'Hajj surveillance video'}


def datasets(p, S):
    """Section on the data: which datasets, why these, a table that compares them, and the preprocessing steps with their values."""
    D = S['datasets']
    a, b = D['sha'], D['shb']
    p.h2('Datasets')
    t_data = p.n_tab + 1
    dup = a['identical_files']
    assert len(dup) == 1 and {d['split'] for d in dup[0]} == {'train', 'test'} and sorted(d['n'] for d in dup[0]) == [153, 156] and not b['identical_files']
    assert b['distinct_sizes'] == 1 and (b['max_side'], b['min_side']) == (1024, 768)
    for k in ('qnrf', 'jhu', 'cc50', 'mall', 'hajj'):
        need(k in D, 'dataset %s is not prepared' % k)
    p.par('Table %s compares the datasets. We trained on the two parts of ShanghaiTech {cite:mcnn} for three reasons. First, '
          'ASFNet, FFNet and ZIP, among others, report their results on it {cite:asfnet,ffnet,zip}, so our numbers can be set beside '
          'published ones. Second, its two parts are different regimes. Part A holds %d images of dense crowds collected from the '
          'Internet, with %s to %s annotated heads per image; Part B holds %d street images of %d × %d pixels (height × width) with %d '
          'to %d heads. Third, with %d and %d training images, one training run of 10,000 steps takes %.0f to %.0f minutes on a single '
          'consumer GPU, which made six learning rates and five seeds for eight backbones affordable. We split the official training '
          'images of each part once, at random with a fixed seed, into %d%% for validation and the rest for training, and used the '
          'official test images for testing only.'
          % (ROMAN(t_data), a['n_images'], num(a['count_all']['min']), num(a['count_all']['max']), b['n_images'], b['min_side'], b['max_side'],
             b['count_all']['min'], b['count_all']['max'], a['images']['train'] + a['images']['val'], b['images']['train'] + b['images']['val'],
             min(x for t in S['main'] for k in S['main'][t] if not k.startswith('_') for x in S['main'][t][k]['train_minutes']['per_seed']),
             max(x for t in S['main'] for k in S['main'][t] if not k.startswith('_') for x in S['main'][t][k]['train_minutes']['per_seed']),
             round(100 * S['protocol']['val_fraction'])))
    rows = []
    for k in ('sha', 'shb', 'qnrf', 'jhu', 'cc50', 'mall', 'hajj'):
        if k not in D:
            continue
        d = D[k]
        if k in ('sha', 'shb'):
            img, ppl = '%d / %d / %d' % (d['images']['train'], d['images']['val'], d['images']['test']), d['n_heads']
            lo, mean, hi = d['count_all']['min'], d['count_all']['mean'], d['count_all']['max']
            use = 'training, test'
        else:
            img, ppl = '%s (test)' % num(d['images']['test']), d['heads']['test']
            lo, mean, hi = d['count_min']['test'], d['count_mean']['test'], d['count_max']['test']
            use = 'test only'
        rows.append(['%s {cite:%s}' % (DS[k], DCITE[k]), use, img, num(ppl), '%s / %s / %s' % (num(lo), num(round(mean)), num(hi)),
                     '%d × %d' % tuple(round(v) for v in (d['mean_size'] if k in ('sha', 'shb') else d['mean_size_test'])), SCENE[k]])
    p.table('Datasets Used in This Study', ['Dataset', 'Used for', 'Images', 'People', 'Per image: min / mean / max', 'Mean H × W', 'Scene'], rows,
            [2.1, 0.95, 1.25, 0.85, 1.55, 1.15, 2.0], wide=True, left_cols=(0, 6),
            note='Images: training / validation / test as used here for ShanghaiTech; test images for the others. People, the three per-image numbers '
                 'and the mean height × width are computed from the files as used (longer side at most 2,048 pixels) and refer to the listed '
                 'images%s.' % ('; the HAJJv2 frames come with a total per frame and no head positions' if 'hajj' in D else ''))
    txt = []
    if 'qnrf' in D:
        q_, a_ = D['qnrf'], D['sha']
        txt.append('The test images of UCF-QNRF {cite:qnrf} are denser than those of Part A (mean %.0f against %.0f people) and have %.1f '
                   'times as many pixels' % (q_['count_mean']['test'], a_['count_mean']['test'],
                                              q_['mean_size_test'][0] * q_['mean_size_test'][1] / (a_['mean_size_test'][0] * a_['mean_size_test'][1])))
    if 'jhu' in D:
        j = S['datasets']['jhu']
        txt.append('The test images of JHU-CROWD++ {cite:jhu} cover varied scenes and carry a weather label (none, fog or haze, rain, snow), which '
                   'gives a test under real adverse weather')
    if 'cc50' in D:
        txt.append('UCF_CC_50 {cite:cc50} has %d extremely dense images' % D['cc50']['images']['test'])
    if 'mall' in D:
        txt.append('The %s frames of the Mall camera {cite:mall} are a sparse indoor surveillance scene, the kind of fixed camera a deployed '
                   'counter serves' % num(D['mall']['images']['test']))
    if txt:
        p.par('The other datasets serve for testing only, each for a condition that ShanghaiTech does not cover. ' + '. '.join(txt) + '. '
              'We did not train on UCF-QNRF or JHU-CROWD++: they have about four and eight times as many training images as Part A, at '
              'about four times the pixels per image, and five seeds for eight backbones on them exceeded the budget of this study. '
              'NWPU-Crowd {cite:nwpu} was not used because the annotations of its test images are not public.')
    if 'hajj' in D:
        h = D['hajj']
        p.par('For a setting that matters locally, we used the %d frames of the HAJJv2 videos {cite:hajjv2} for which AlYabis *et al.* '
              'published manually verified totals {cite:hajjcount}: one frame per second from 18 videos recorded during Hajj, with '
              '%d to %s people per frame. Only totals exist, so this is a count-level test; we found no public Hajj dataset with head '
              'annotations.' % (h['images']['test'], h['count_min']['test'], num(h['count_max']['test'])))
    p.par('Preparing the data exposed two facts. One image of Part A is stored, byte for byte, in both the training and the test '
          'folder, with %d annotated heads in one copy and %d in the other. We kept the official split; the two copies differ by %d '
          'heads (%.0f%%), one example of annotation noise rather than an estimate of it. In addition, %d of the %s head points of Part A '
          'and %d of the %s points of Part B lie outside the image. They stay in the ground-truth count, which is the number of '
          'annotated points.'
          % (max(d['n'] for d in dup[0]), min(d['n'] for d in dup[0]), max(d['n'] for d in dup[0]) - min(d['n'] for d in dup[0]),
             100 * (max(d['n'] for d in dup[0]) - min(d['n'] for d in dup[0])) / max(d['n'] for d in dup[0]), a['points_outside'], num(a['n_heads']), b['points_outside'], num(b['n_heads'])))
    assert (a['points_outside'], b['points_outside']) == (402, 216)
    # ------------------------------------------------------------------ preprocessing, step by step
    p.h2('Preprocessing')
    q = D.get('qnrf', {})
    p.par('The same steps, in the same code, were applied to every dataset.')
    p.bullets([
        '*Reading.* An image is decoded with the Pillow library and converted to three-channel RGB; the %d gray-scale images of Part A '
        'are replicated over the channels.' % a['grey'],
        '*Size.* An image whose longer side exceeds 2,048 pixels is reduced once to 2,048 pixels with Lanczos resampling, its head '
        'coordinates are scaled by the same factor, and the result is stored as JPEG with quality 95%s. No ShanghaiTech image is '
        'changed; they are used byte for byte as distributed.' % (
            ' (%s of the %s images of UCF-QNRF)' % (num(q['resized']), num(q['n_images'])) if q else ''),
        '*Annotations.* The head points are kept as coordinates; no density map is computed in advance. For each head, the mean '
        'distance to its three nearest neighbors is found with a k-d tree; the loss uses it to weight heads cut by the border of a crop.',
        '*Training input.* A square crop of %d × %d pixels at a random position, flipped horizontally with probability 0.5. An image '
        'whose shorter side is below %d pixels (%d of the %d images of Part A) is first enlarged by bicubic interpolation so that the '
        'crop fits. No color or scale augmentation is used in the main experiments.' % (S['protocol']['crop'], S['protocol']['crop'], S['protocol']['crop'],
                                                                                       a['smaller_than_crop'], a['n_images']),
        '*Normalization.* Pixel values are scaled to [0, 1] and standardized with the channel means and standard deviations stored '
        'with the pretrained weights of the backbone.',
        '*Test input.* The whole image at its stored size, with no crop, resize or test-time augmentation.',
    ])
    assert S['protocol']['crop'] == 384 and a['grey'] == 20
    return t_data


def decoder_size(S):
    """Clause with the range of the parameters that the decoder and the head add, from the cost measurements (empty until they exist)."""
    eff = S.get('efficiency', {}).get('models', {})
    if not all(k in eff for k in CORE):
        return ''          # reported as missing by the check of the cost measurements in method()
    v = [(eff[k]['parameters'] - eff[k]['backbone_parameters']) / 1e6 for k in CORE]
    ref = ' (%.2f million for VGG-19)' % ((eff[REF]['parameters'] - eff[REF]['backbone_parameters']) / 1e6) if REF in eff else ''
    return '; they add between %.2f and %.2f million parameters for the eight compared backbones%s' % (min(v), max(v), ref)


def method(p, S):
    D = S['datasets']
    a, b = D['sha'], D['shb']
    assert (a['n_images'], a['n_heads'], b['n_images'], b['n_heads']) == (482, 241677, 716, 88488)       # the published totals
    assert a['images'] == {'test': 182, 'train': 270, 'val': 30} and b['images'] == {'test': 316, 'train': 360, 'val': 40}
    p.h1('Methodology')
    f_model = p.n_fig + 1
    p.par('Fig. %d summarizes the study. We trained one counting model with one recipe and changed only the pretrained backbone. '
          'Every trained model then passed through tests 1 to 3, and the first-seed model of each backbone on Part B also through '
          'test 4.' % f_model)
    p.figure(os.path.join(FIG, 'fig_model.png'), 'The counting model (top) and the study design (bottom). Tests 1–3 are applied to every trained model; test 4 (CPU deployment, dashed arrow) is applied to the first-seed model of each backbone trained on Part B.')
    # ------------------------------------------------------------------ datasets
    t_data = datasets(p, S)
    # ------------------------------------------------------------------ model
    p.h2('Counting Model')
    p.par('The model is a plain encoder-decoder, as in MobileCount and FFNet {cite:mobilecount,ffnet}. '
          'The backbone, without its classification layers, returns the feature maps of its last three stages, at 1/8, '
          '1/16 and 1/32 of the input resolution: for a 768 × 1024 image they are 96 × 128, 48 × 64 and 24 × 32 cells, with a '
          'number of channels that depends on the backbone (32, 96 and 320 for MobileNetV2). A 1 × 1 convolution maps each of them '
          'to 128 channels. The maps are fused from the coarsest to the finest '
          'as in a feature pyramid {cite:fpn}: the coarser map is enlarged by bilinear interpolation, added to the finer one, and '
          'the sum is smoothed by a depthwise-separable 3 × 3 convolution {cite:mnv2}. Two further depthwise-separable 3 × 3 '
          'convolutions with dilation 2, as used in CSRNet to widen the receptive field {cite:csrnet}, refine the fused map, and '
          'a 1 × 1 convolution followed by an absolute value gives a non-negative density map at 1/8 of the input resolution. '
          'The predicted count is the sum of the map. The decoder and the head are the same for every backbone, apart from the '
          'input widths of the three 1 × 1 convolutions%s.' % decoder_size(S))
    # ------------------------------------------------------------------ backbones
    p.h2('Backbones')
    t_bb = p.n_tab + 1
    p.par('We compared eight lightweight backbones (Table %s). Four are convolutional networks: MobileNetV2 {cite:mnv2}, '
          'MobileNetV3-Large (MobileNetV3-L) {cite:mnv3}, EfficientNet-B0 {cite:effnet} and the recent MobileNetV4-Conv-Small '
          '(MobileNetV4-S) {cite:mnv4}. Four are hybrids of convolutional and transformer designs: MobileViT-XS and MobileViT-S {cite:mobilevit}, '
          'EfficientViT-B1 {cite:efficientvit} and FastViT-T8 {cite:fastvit}. VGG-19 {cite:vgg}, trained in the same framework, serves '
          'as a heavy reference. All weights come from the timm library {cite:timm} (identifiers in Table %s) and were pretrained on '
          'ImageNet-1k {cite:imagenet} without distillation and without additional data, so no backbone gains an advantage from its '
          'pretraining.' % (ROMAN(t_bb), ROMAN(T_APPX)))
    # Doctor's round (2026-12-20): one paragraph on the design idea of each backbone, each clause from the authors' abstract.
    p.par('The eight backbones cover the design ideas of efficient networks since 2018. MobileNetV2 introduced the inverted residual '
          'block, in which the shortcut connections join thin bottleneck layers and a depthwise convolution filters the expanded '
          'features {cite:mnv2}. MobileNetV3 was found by hardware-aware architecture search complemented by the NetAdapt algorithm '
          '{cite:mnv3}. EfficientNet scales depth, width and resolution together with one compound coefficient {cite:effnet}, and '
          'MobileNetV4 is built from a universal inverted bottleneck block searched for mobile hardware {cite:mnv4}. Among the '
          'hybrids, MobileViT processes global information with transformers used as convolutions {cite:mobilevit}, EfficientViT '
          'replaces the softmax attention by a multi-scale linear attention {cite:efficientvit}, and FastViT uses a token mixer, '
          'RepMixer, that removes skip connections through structural reparameterization {cite:fastvit}. The FastViT-T8 variant used '
          'here mixes tokens with RepMixer in all four stages and has no self-attention layer.')
    p.par('We excluded two candidates. EfficientFormer and EfficientFormerV2 {cite:efficientformer,efficientformerv2} use attention '
          'biases indexed by position at the pretraining resolution of 224 × 224 pixels, and their timm implementations cannot process '
          'a whole frame of another size. A counter must do exactly that. The backbones in Table %s accept any input size.' % ROMAN(t_bb))
    eff = S.get('efficiency', {}).get('models', {})
    lra, lrb = S.get('lr_choice', {}).get('sha', {}), S.get('lr_choice', {}).get('shb', {})
    have_eff = need(all(k in eff for k in CORE + [REF]), 'cost measurements (efficiency.json) are incomplete')
    need(all(k in lra for k in CORE + [REF]), 'learning-rate choice on Part A is incomplete')
    have_lrb = need(all(k in lrb for k in CORE + [REF]), 'learning-rate choice on Part B is incomplete')
    rows = []
    for k in CORE + [REF]:
        m = S['models'][k]
        rows.append(['%s' % m['name'], m['family'], str(m['year']), f2(eff[k]['parameters'] / 1e6) if k in eff else '–',
                     f1(eff[k]['gmacs']) if k in eff else '–', lr_txt(lra[k]['lr']) if k in lra else '–', lr_txt(lrb[k]['lr']) if k in lrb else '–'])
    fr = S.get('efficiency', {}).get('frame', [768, 1024])
    p.table('Backbones, Cost of the Complete Counter, and Chosen Learning Rates', ['Backbone', 'Type', 'Year', 'Params', 'GMACs', 'Rate, Part A', 'Rate, Part B'], rows,
            [1.35, 0.6, 0.45, 0.8, 0.8, 0.95, 0.95],
            note='Type: CNN, convolutional; Hybrid, convolutional and transformer designs combined. Params (millions) and GMACs (10^{9} multiply-accumulate operations for one '
                 '%d × %d frame) refer to the complete counter in its inference form (for FastViT-T8, after its branches are merged for inference). Rate: learning rate chosen on the validation images of the '
                 'training dataset. VGG-19 is the heavy reference.' % (fr[0], fr[1]))
    # ------------------------------------------------------------------ loss
    p.h2('Training Objective')
    p.par('We trained the models with the Bayesian loss with background modeling {cite:bl}, which is supervised by the head points '
          'directly and needs no ground-truth density map. For a training crop with *N* annotated heads at '
          'positions *z*_{n} and a predicted density *D* on the *M* cells of the output map, the expected count of head *n* is')
    p.equation(msub(mr('c'), mr('n')) + mr(' = ') + msum(mr('m=1'), mr('M'), mr('p') + mdelim(msub(mr('y'), mr('n')) + mr(' | ') + msub(mr('x'), mr('m')))
                                                         + mr(' D') + mdelim(msub(mr('x'), mr('m')))) + mr(','))
    p.par('where *p*(*y*_{n} | *x*_{m}) is the posterior probability that cell *m* belongs to head *n* under isotropic Gaussian '
          'likelihoods of standard deviation 8 pixels centered on the heads, with one additional background component. The loss is',
          first=False)
    p.equation(mr('L = ') + msum(mr('n=1'), mr('N'), mdelim(msub(mr('w'), mr('n')) + mr(' − ') + msub(mr('c'), mr('n')), '|', '|')) + mr(' + ')
               + msub(mr('c'), mr('0')) + mr(','))
    p.par('where *c*_{0} is the expected count of the background and *w*_{n} is 1 for a head inside the crop and smaller for a head '
          'cut by the border of the crop. We re-implemented the loss from the description and the public code of its authors and '
          'checked it against a direct computation.', first=False)
    p.par('We chose this loss for three reasons. First, it is supervised by the head points and needs no ground-truth density map, '
          'so no Gaussian kernel, fixed or geometry-adaptive as in earlier counters {cite:mcnn,csrnet}, has to be chosen for each '
          'dataset {cite:bl}. Second, its constants, the width of the likelihood and the background term, do not depend on the '
          'backbone, so the loss adds no setting that would have to be tuned per backbone. Third, it was published with a VGG-19 '
          'backbone, with errors of 62.8 on Part A and 7.7 on Part B {cite:bl}, which gives our VGG-19 reference a published point '
          'of comparison. Later losses, DM-Count with optimal transport {cite:dmcount} and the generalized loss that contains the '
          'Bayesian loss as a special case {cite:wan2021}, report lower errors with heavy backbones. Comparing losses is outside the '
          'scope of this study; the loss is held fixed so that the comparison isolates the backbone.')
    # ------------------------------------------------------------------ training
    p.h2('Training Setup')
    steps = next((S['main'][t][k]['steps'] for t in S['main'] for k in S['main'][t] if not k.startswith('_')), 10000)
    lrs = S['lr_rates']
    assert len(lrs) == 6 and all(sorted(lra[k]['candidates'], key=float) == lrs for k in CORE if k in lra)
    assert steps == 10000 and all(lra[k]['rule'] == 'full-length runs' for k in CORE if k in lra) and lra[REF]['lr'] == '3e-5'
    gpu = S.get('machine', {}).get('gpu') or 'NVIDIA GeForce RTX 5080'
    p.par('We trained every model with AdamW {cite:adamw} (weight decay 10^{−4}) on batches of 8 random crops of %d × %d pixels with '
          'random horizontal flipping, in mixed precision (16-bit floating point with loss scaling), with a linear warm-up of 300 steps '
          'and cosine decay, for %s optimizer steps on either part. The backbone and the decoder share one learning rate, and the '
          'batch-normalization layers of both are in training mode. The budget is fixed and the weights after the last step are '
          'tested; no checkpoint is selected. We adopted this rule after the first run, whose checkpoint chosen on 30 validation images '
          'had a higher test error than its last step, and Section IV measures what the rule is worth on both parts. '
          'Every configuration was trained five times, with different seeds for the initialization of the decoder and for the order '
          'and position of the crops; the validation split, drawn once with seed %d, stays the same. Three seeds were planned, and we '
          'added the fourth and fifth after two runs on Part B had failed silently (Section IV-%s). All five are reported, and '
          'Section IV gives the results of the first three where they matter. All experiments ran in PyTorch {cite:pytorch} on one '
          'consumer GPU (%s, %d GB of memory); Table %s lists the software versions.'
          % (S['protocol']['crop'], S['protocol']['crop'], num(steps), S['protocol']['split_seed'], SEC_BN, gpu, GPU_MEMORY_GB[gpu], ROMAN(T_APPX)))
    p.par('The learning rate is the only setting chosen per backbone, and we chose it for each part on its own validation images. '
          'Each backbone was trained at full length with the first seed at each of six rates, %s. The rate with the lowest validation '
          'error at the end of the run (the mean of its last three validation steps) was used for all runs of the backbone on that '
          'dataset (Table %s), and the run at that rate became its first-seed run. VGG-19, which is outside the comparison, was trained '
          'with %s on both parts, a rate fixed by a pilot of 2,000 steps per rate on Part A. We dropped that rule for the compared '
          'backbones because its choice agreed with the full-length one for only three of the eight (Section IV-%s). Section IV-%s '
          'reports how much the results of the compared backbones depend on the learning rate.' % (', '.join(lr_txt(v) for v in lrs[:-1]) + ' and ' + lr_txt(lrs[-1]), ROMAN(t_bb), lr_txt(lra[REF]['lr']), SEC_LR, SEC_LR))
    assert S['protocol']['crop'] == 384
    # ------------------------------------------------------------------ evaluation
    p.h2('Metrics')
    p.par('Each test image is processed whole, at its stored resolution and in 32-bit floating point, and the predicted count is '
          'the sum of the density map. With *ĉ*_{k} and *c*_{k} the predicted and the annotated count of image *k* of *K*, the two '
          'metrics of the field are the mean absolute error and the root mean squared error; the latter is the quantity labeled '
          'MSE in the tables of crowd counting papers such as {cite:ffnet},')
    p.equation(mr('MAE', plain=True) + mr(' = ') + mfrac(mr('1'), mr('K')) + msum(mr('k=1'), mr('K'), mdelim(msub(mr('ĉ'), mr('k')) + mr(' − ')
                                                                                                    + msub(mr('c'), mr('k')), '|', '|')) + mr(','))
    p.equation(mr('RMSE', plain=True) + mr(' = ') + msup(mdelim(mfrac(mr('1'), mr('K')) + msum(mr('k=1'), mr('K'), msup(mdelim(
        msub(mr('ĉ'), mr('k')) + mr(' − ') + msub(mr('c'), mr('k'))), mr('2')))), mr('1/2')) + mr('.'))
    p.par('We report both because the literature states its results in them and because they answer different questions. In the '
          'words of the paper that introduced the benchmark, the MAE indicates the accuracy of the estimates and the MSE (our RMSE) '
          'their robustness {cite:mcnn}, since the square gives more weight to an image with a large error. Three additions cover what '
          'they miss. Both are in units of people, so dense images dominate them; we add the normalized absolute error of the '
          'NWPU-Crowd benchmark {cite:nwpu}, the mean of |*ĉ*_{k} − *c*_{k}| / *c*_{k} over the images that contain people. An average '
          'hides its direction, so we also give the mean signed error, which shows whether a model over- or undercounts. A difference '
          'between two averages may be noise, so we compared models with paired tests on the same images and give every number with '
          'its spread over five seeds (Section III-%s).' % chr(64 + p.n_h2 + 2), first=False)
    p.par('A count says nothing about where the people are, and a model can reach the right total with density in the wrong place. '
          'For the test sets that come with head positions we therefore add the Grid Average Mean Absolute Error (GAME) '
          '{cite:game}, used for crowd counting in {cite:csrnet}. The image is cut into 4^{L} regions of equal size, a grid of '
          '2^{L} × 2^{L}, and the absolute count errors of the regions are added,')
    EQ['game'] = p.equation(mr('GAME', plain=True) + mdelim(mr('L')) + mr(' = ') + mfrac(mr('1'), mr('K')) + msum(mr('k=1'), mr('K'), msum(
        mr('r=1'), msup(mr('4'), mr('L')), mdelim(msubsup(mr('ĉ'), mr('k'), mr('r')) + mr(' − ') + msubsup(mr('c'), mr('k'), mr('r')), '|', '|'))) + mr(','))
    p.par('where *ĉ*_{k}^{r} and *c*_{k}^{r} are the predicted and the annotated count of region *r* of image *k*. GAME(0) is the MAE, '
          'and GAME can only grow with *L*; the growth measures how much of a correct total rests on errors that cancel between '
          'regions. We report *L* = 1, 2 and 3. The HAJJv2 frames have totals only and get no GAME.', first=False)
    p.h2('Testing Strategy')
    t_tests = p.n_tab + 1
    f_corr = p.n_fig + 1
    D = S['datasets']
    other = [k for k in ('qnrf', 'jhu', 'cc50', 'mall', 'hajj') if k in D]
    n_other = {k: D[k]['images']['test'] for k in other}
    p.par('Every trained model passed through tests 1 to 3 of Table %s, and the first-seed model of each backbone on Part B also '
          'through test 4, always with the weights after the last training step.' % ROMAN(t_tests))
    p.table('Testing Strategy', ['Test', 'Images', 'Measure', 'Question'], [
        ['1. In-domain test set', 'official test images of the training dataset (%d for Part A, %d for Part B)' % (D['sha']['images']['test'], D['shb']['images']['test']),
         'MAE, RMSE, normalized error, signed error, GAME; paired tests', 'Which backbone counts best where it was trained?'],
        ['2. Other datasets', 'test images of the other part and of ' + ', '.join('%s (%s)' % (DS[k].replace('ShanghaiTech ', ''), num(n_other[k])) for k in other)
         + '; no adaptation', 'MAE; JHU-CROWD++ split by weather', 'Does the ranking survive a change of scene, density and camera?'],
        ['3. Corruptions', 'the in-domain test images under 9 corruptions × 3 severities (27 copies)', 'MAE per condition; relative degradation RD',
         'Does it survive degraded images?'],
        ['4. CPU deployment', 'the %d test frames of Part B; %d training frames for calibration' % (D['shb']['images']['test'],
                                                                                              S.get('efficiency', {}).get('n_calibration_frames', 64)),
         'latency (1 and 4 threads), file size, MAE after export and after 8-bit quantization', 'What does it cost to run, and does the accuracy survive the export?'],
    ], [1.15, 2.3, 2.1, 1.7], wide=True, left_cols=(0, 1, 2, 3))
    p.par('Test 3 degrades the images by sensor noise, low light with the noise of a raised sensor gain, over-exposure, low '
          'contrast, homogeneous haze, defocus, horizontal motion blur, JPEG compression, and a low-resolution stream enlarged back to '
          'the frame size (Fig. %d). The design follows the corruption benchmark of Hendrycks and Dietterich {cite:hendrycks2019}, '
          'with kinds chosen for what a fixed camera meets in service. The random part of a corruption depends on the image and the '
          'condition only, so every model sees the same degraded image. Besides the MAE on each of the 27 corrupted copies we report '
          'the relative degradation' % f_corr)
    EQ['rd'] = p.equation(mr('RD', plain=True) + mr(' = 100 × ') + mfrac(msub(mr('MAE', plain=True), mr('corrupted', plain=True)) + mr(' − ')
                                                             + msub(mr('MAE', plain=True), mr('clean', plain=True)),
                                                             msub(mr('MAE', plain=True), mr('clean', plain=True))) + mr(','))
    p.par('in percent, where the corrupted error is the mean over the 27 conditions; RD is computed for every run and then averaged '
          'over the seeds.', first=False)
    p.par('In test 4 we exported the first-seed model to ONNX (Open Neural Network Exchange) and ran it with ONNX Runtime '
          '{cite:onnxruntime} on the CPU of the same machine (AMD Ryzen 9 9950X3D, 16 cores), first in 32-bit floating point and then '
          'after static post-training quantization to 8-bit integers {cite:jacob2018}. Latency is the median of 30 runs of one %d × %d '
          'frame after 5 warm-up runs, with 1 and with 4 intra-operator threads and all graph optimizations enabled. We measured the '
          'test error again after each step, so that a faster model is not credited with an accuracy it no longer has. The test '
          'measures the relative cost of the models on x86 CPUs, a desktop one here and a laptop one in Section IV-%s.' % (fr[0], fr[1], SEC_CPU))
    p.figure(os.path.join(FIG, 'fig_corruptions.png'), 'A 400 × 300 detail of a test image and its nine corruptions at the middle severity.', width_in=7.1, wide=True)
    p.h2('Statistics and Selection Bias')
    p.par('We compared two models on the same test images. For every image, the absolute error of a model is averaged over its five '
          'seeds. The paired differences between two models are tested with the Wilcoxon signed-rank test {cite:wilcoxon1945}, with '
          'Holm correction {cite:holm1979} over the seven comparisons with the best backbone, and the difference of the MAEs is given '
          'with a 95%% bootstrap interval {cite:efron1979} over %s resamples of the test images. Rank agreement between two conditions '
          'is measured with the Spearman correlation and an exact permutation test. These per-image tests treat the five trained models '
          'of a backbone as fixed. The protocol fixed the Wilcoxon test with Holm correction before the first run. Because it ignores '
          'the variation between seeds, we added during the study a second test of the difference to the best backbone: a bootstrap '
          'that resamples both the seeds of each backbone and the test images, with a 95%% interval and a Holm-corrected p-value.'
          % num(S['protocol']['bootstrap']))
    p.par('ShanghaiTech has no validation set (Section II), so the choice of the checkpoint matters. To measure what it is worth, '
          'every run scored the validation images and stored its test predictions at each of 20 evenly spaced steps. The stored test '
          'predictions entered no decision. They give, for each run, three numbers next to the reported one: the test MAE of the '
          'checkpoint with the lowest validation MAE, the same with the choice restricted to the second half of the run, and the '
          'lowest test MAE over the checkpoints, which is what a selection on the test set would have reported.')


# Section letters of the results (fixed by the order of sections_results.PARTS) and the label of the reproducibility table,
# which the methods cite first; it is reserved as A1 before the body is written, and main() checks both after the build.
SEC_LR, SEC_CPU, SEC_BN = 'B', 'F', 'G'
T_APPX = 'A1'


def appendix(p, S):
    """Appendix A: the reproducibility details asked for in review round 3 (2026-12-04) and the detail tables that the results
    cite by label (learning-rate grids, every run on Part B, the failed runs under other statistics), moved out of the body on
    2026-12-09 so that the body keeps the tables a reader needs to follow the argument."""
    detail = [(lab, a[0]) for lab, a, kw in p.appx[1:]]       # p.appx[0] is the reserved A1
    p.h1('Appendix A: Detailed Results and Reproducibility', numbered=False)
    caps = [c for _, c in detail]
    assert len(caps) == 4 and caps[0].startswith('Test MAE on Part A at Each Learning Rate') and caps[1].startswith('Test MAE on Part B at Each')             and caps[2] == 'Test MAE of Every Run on Part B' and caps[3].startswith('Test MAE of the Failed Runs'), caps
    L = [lab for lab, _ in detail]
    p.par('Table %s lists what is needed to repeat the study beyond the description in Section III. The code, the protocol and the '
          'per-image predictions hold the same information in executable form (Statements and Declarations). Tables %s and %s give '
          'the test MAE of every backbone at each of the six learning rates on Part A and Part B (Section IV-%s), Table %s the test '
          'MAE of every run on Part B, and Table %s the test MAE of the failed runs under other normalization statistics (Section '
          'IV-%s).' % (T_APPX, L[0], L[1], SEC_LR, L[2], L[3], SEC_BN), first=False)
    M = S['models']
    rows = [
        ['Software', 'Python 3.14.3; PyTorch 2.14.1 with CUDA 13.0; torchvision 0.29.1; timm 1.0.31; ONNX 1.22.0; ONNX Runtime 1.31.1; '
                     'NumPy 2.5.4; SciPy 1.17.1; Pillow 13.0.0; Windows 11 Pro; NVIDIA driver 621.40'],
        ['Hardware', 'AMD Ryzen 9 9950X3D (16 cores), 62 GB of memory, NVIDIA GeForce RTX 5080 (16 GB)'],
        ['timm weights', '; '.join('%s: %s' % (M[k]['name'], M[k]['tag']) for k in CORE + [REF])],
        ['Seeds', 'seed k of this paper (k = 1 to 5) is run s(k − 1) of the record; it seeds PyTorch and NumPy with 1000 + 100(k − 1) for '
                  'training and 5000 + 100(k − 1) for the fine-tuning phase; the validation split (10% of the training images) is '
                  'drawn once with seed 42'],
        ['Loss constants', 'Gaussian likelihood σ = 8 pixels; background distance (crop side)² / (distance to the nearest head); '
                           'loss weight of head n = share of a square box around it (side = mean distance to its three nearest heads, clipped to '
                           '4 to 128 pixels) that lies inside the crop; heads with less than 30% of the box inside are dropped'],
        ['Validation', 'whole images at stored size, 32-bit, 20 evaluations per run; the rate is chosen on the mean of the last three'],
        ['Corruptions', 'severities 1/2/3: sensor noise σ = 0.04/0.08/0.16; low light gain 0.5/0.3/0.15 with noise σ = 0.01/0.02/0.03; '
                        'over-exposure gain 1.4/1.8/2.4; low contrast factor 0.6/0.4/0.2 around the image mean; haze transmission '
                        '0.7/0.5/0.3 with airlight 0.9; defocus Gaussian σ = 1/2/4 pixels; horizontal motion blur 5/9/15 pixels; JPEG '
                        'quality 30/15/8; low resolution factor 2/3/4 (bilinear down and up); pixel values in [0, 1], clipped'],
        ['Latency', 'ONNX Runtime CPU execution provider, all graph optimizations, 1 or 4 intra-operator threads, 1 inter-operator thread; '
                    '5 warm-up runs, median of 30 runs of one 768 × 1024 frame'],
        ['8-bit model', 'ONNX Runtime static quantization, QDQ format, per-channel signed 8-bit weights, unsigned 8-bit activations, '
                        'min-max calibration on 64 training frames of Part B (8 frames for the percentile recipes of Section IV-%s)' % SEC_CPU],
    ]
    assert p.appx and p.appx[0][0] == T_APPX and p.appx[0][2].get('reserved'), 'the reproducibility table must be the reserved ' + T_APPX
    lab, a, kw = p.appx[0]
    kw.pop('reserved')
    p.appx[0] = (lab, ('Reproducibility Details', ['Item', 'Setting'], rows, [1.3, 5.6]), dict(kw, wide=True, left_cols=(0, 1)))
    p.flush_appendix()


# =============================================================================== main
def main():
    S = json.load(open(SUMMARY))
    p = Paper(REFS)
    p.title(TITLE)
    p.authors(AUTHORS)
    p.end_front()
    import sections_results as XR
    H = sys.modules[__name__]
    import ieee_docx
    p.abstract(XR.abstract(S, H), ('Crowd counting · Lightweight neural networks · Batch normalization · Domain shift · Model quantization · '
                                   'Reproducibility') if ieee_docx.SPRINGER else
               'Crowd counting, lightweight neural networks, batch normalization, domain shift, quantization, reproducibility.')
    n_abs = p.words
    p.appx.append((T_APPX, None, {'reserved': True}))      # the reproducibility table is A1; its rows are filled in appendix()
    p.n_appx = 1
    XR.introduction(p, S, H)
    XF.related_work(p)
    method(p, S)
    XR.results(p, S, H)
    XR.closing(p, S, H)
    assert [k for k, _ in XR.PARTS].index('lr') == ord(SEC_LR) - 65 and [k for k, _ in XR.PARTS].index('cpu') == ord(SEC_CPU) - 65         and [k for k, _ in XR.PARTS].index('bn') == ord(SEC_BN) - 65
    appendix(p, S)
    XR.declarations(p, S, H)
    p.references()
    # No vague quantifiers: a statement about "most" or "few" studies has to be a count that the reader can check.
    import re
    vague = re.compile(r'\b((?<!at )most|nearly all|almost all|majority|few|many|widely|commonly|usually|typically|generally|often|rarely|well[- ]known|'
                       r'state[- ]of[- ]the[- ]art|standard practice)\b', re.I)
    # Allowed: paraphrases of what a cited source itself says about crowd scenes (not counts of studies).
    #   "most people in a very dense crowd are occluded": CSRNet, Sec. 2.1, and MCNN, introduction (texts read on 2026-11-15).
    #   "few pixels for the people far from the camera": Idrees et al. (UCF-QNRF paper), Sec. 5 (text read on 2026-11-15).
    #   "at most 2,048 pixels" and "times as many training images" are exact quantities, not vague ones.
    allowed = ('that most people in a very dense crowd are occluded', 'few pixels for the people far from the camera', 'longer side at most 2,048',
               'eight times as many training images',
               'neither the most accurate nor the fastest', 'selects the most suitable scale')      # superlatives, not quantifiers
    body = [''.join(t.text or '' for t in par.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')) for par in p.body.iter(
        '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')]
    ref_start = next(i for i, t in enumerate(body) if t.strip().lower() == 'references')
    hits = [(m.group(0), t[max(0, m.start() - 60):m.end() + 60]) for t in body[:ref_start] for m in vague.finditer(t)
            if not any(a in t for a in allowed)]
    for w, ctx in hits:
        print('VAGUE WORDING "%s": ...%s...' % (w, ctx))
    if hits:
        MISSING.append('%d sentence(s) with a vague quantifier (listed above)' % len(hits))
    cp = p.doc.core_properties          # the file properties name the authors, not the library that wrote the file
    cp.title, cp.author, cp.last_modified_by = TITLE, '; '.join(a['name'] for a in AUTHORS), AUTHORS[0]['name']
    cp.subject, cp.keywords, cp.comments, cp.category = 'Crowd density estimation', 'crowd counting; lightweight neural networks', '', ''
    assert 'python' not in ('%s %s %s' % (cp.author, cp.last_modified_by, cp.comments)).lower()
    unused = p.save(OUT)
    print('saved', OUT)
    print('abstract words', n_abs, '| body words (incl. abstract)', p.words, '| figures', p.n_fig, '| tables', p.n_tab, '| equations', p.n_eq,
          '| references cited', len(p.order), '| unused references', unused)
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
