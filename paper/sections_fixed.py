"""Sections of the paper that do not depend on the results: related work.

Rule for this file (after a reviewer's remark on the proposal, "not accurate and where is the reference"): no "most" or "few"
without a count the reader can check; every general statement carries a reference whose text was read; statements about older
methods are dated. The evidence behind each statement about a cited paper is its abstract (paper/abstracts.txt) or the sentence
stored in paper/claims_evidence.txt (fetched from the full text by check_claims.py).
"""

# Summary table of the reviewed studies (added 2026-12-09 at the course instructor's request). Every cell is taken from a stored
# source; where none states a fact the cell is qualitative or says "not reported". Sources per row:
#   mobilecount: encoder from MobileNetV2 blocks (sentence already in this section, survey_related_work.md 1.1); datasets and MAE
#                89.4 (A), 9.0 (B) as listed in Table 5 of the ZIP paper (survey_related_work.md 1.1; PUBLISHED in sections_results).
#   skt:         abstracts.txt (distilled VGG-based student, about 6% of parameters and computation, at least 6.5x speed-up on an
#                Nvidia 1080 GPU, three benchmarks).
#   zhao2025:    abstracts.txt (stem-encoder-decoder, three benchmarks, 381.7 FPS GTX 1080Ti, 71.9 FPS Jetson TX1);
#                survey_related_work.md 1.11 and 5.4 (Table 1: ShanghaiTech A, B and UCF-QNRF; no quantization).
#   asfnet:      abstracts.txt (MobileNet and MobileViT under one downstream network; ShanghaiTech A, B and UCF-CC-50; pruning);
#                claims_evidence.txt (0 hits for "seed" and "validation" in the full text).
#   ffnet:       abstracts.txt and claims_evidence.txt (backbone replacement with MobileNet-v3, ConvNeXt-Tiny and Swin-Small in FFNet,
#                CCTrans and PET, fine-tuned on SHA; 0 hits for "seed" and "validation set"); numbers_evidence.txt (Table III, 64.3 with
#                MobileNet-v3, 3.05 M parameters).
#   zip:         abstracts.txt (ShanghaiTech A and B, UCF-QNRF, NWPU-Crowd; backbones over 100x in size); claims_evidence.txt (five
#                variants from MobileNetV4-Small-0.5x to CLIP-ConvNeXt-Base). Repeated runs: the version fetched before 2026-12-09
#                reports five seeds for ZIP-B on the NWPU-Crowd validation split; the version fetched on 2026-12-09 reports three seeds
#                for an ablation table. Both cover part of the experiments only, which is what the paper states;
#                numbers_evidence.txt (FPS on an AMD 5900X CPU and an RTX 3090).
#   crowdcc:     abstracts.txt (26 models, 23 corruptions, three severities, four datasets, TensorRT FP32/FP16/INT8 on an A100 and a
#                Jetson Orin NX; clean accuracy does not reliably predict corrupted accuracy); claims_evidence.txt ("each model is
#                trained using its architecture-specific recipe"; 0 hits for "cross-dataset").
#   dccus:       abstracts.txt (single source domain, meta-learning over sub-domains; SHA, SHB, QNRF, NWPU).
#   mpcount:     abstracts.txt (single domain generalization, memory bank, patch-wise classification); claims_evidence.txt (VGG16-BN,
#                random seed 2023, JHU-Crowd++ described among its datasets); survey_related_work.md 3.2 (A->B, A->Q, B->A, B->Q).
#   awcc:        abstracts.txt (adverse weather: haze, rain, snow; weather queries); survey_related_work.md 4.2 (VGG-19 encoder,
#                JHU-Crowd++ test split by weather).
#   hajjcount:   abstracts.txt (per-second human-annotated counts for the HAJJv2 test videos; zero-shot YOLO-World 92.0, APGCC 152.9,
#                SAM3Count 70.4).
#   wang2024dkd, hu2025, bhuiyan2022peerj (added 2026-12-20): abstracts_round2.txt.
LIT = [
    ('MobileCount {cite:mobilecount}', 'encoder built from MobileNetV2 blocks', 'ShanghaiTech A, B; UCF-QNRF (as listed in {cite:zip})',
     'accuracy of one compact counter; MAE 89.4 (A) and 9.0 (B) in the table of {cite:zip}', 'one backbone'),
    ('SKT {cite:skt}', 'VGG-based student distilled from a teacher', 'three benchmarks',
     'student with about 6% of the parameters; at least 6.5× speed-up on an NVIDIA 1080 GPU', 'one student design; GPU speed only'),
    ('Zhao *et al.* {cite:zhao2025}', 'purpose-built stem-encoder-decoder', 'ShanghaiTech A, B; UCF-QNRF',
     '381.7 frames/s on a GTX 1080Ti, 71.9 on a Jetson TX1', 'one network; no quantization'),
    ('ASFNet {cite:asfnet}', 'one fusion decoder on MobileNetV3 and MobileViT', 'ShanghaiTech A, B; UCF_CC_50',
     'accuracy, ablation and pruning of the two models', 'two backbones; no validation set or repeated runs reported'),
    ('FFNet {cite:ffnet}', 'backbone with plain multi-scale fusion; backbones swapped in FFNet, CCTrans and PET',
     'four datasets; swap on ShanghaiTech A only', 'MAE 64.3 on Part A with MobileNetV3 (3.05 M parameters)',
     'three backbones, one dataset; no validation set or seeds reported'),
    ('DKD {cite:wang2024dkd}', 'teacher-student distillation with optimal-transport alignment of feature maps', 'four datasets',
     'student with about 6% of the parameters and computations of the teacher', 'one student design; no backbone comparison'),
    ('LMGNet {cite:hu2025}', 'MobileOne backbone with large-kernel attention and global context guidance', 'four datasets',
     'comparable counting performance at small size and low latency; deployed on a Jetson Nano', 'one network; speed on one edge board'),
    ('ZIP {cite:zip}', 'zero-inflated Poisson head on five backbones, MobileNetV4-Small-0.5× to CLIP-ConvNeXt-Base',
     'ShanghaiTech A, B; UCF-QNRF; NWPU-Crowd', 'accuracy at each model size; frames/s on a desktop CPU and GPU',
     'backbone family and size vary together within one method; repeated runs for part of the experiments only'),
    ('CrowdCC {cite:crowdcc}', 'benchmark of 26 published counters', 'four datasets',
     '23 corruptions at three severities; TensorRT FP32, FP16 and INT8 on A100 and Jetson Orin NX',
     'each model trained with its own recipe; no transfer between datasets, no CPU'),
    ('DCCUS {cite:dccus}', 'domain generalization by meta-learning over sub-domains', 'ShanghaiTech A, B; UCF-QNRF; NWPU-Crowd',
     'transfer from a single source to unseen datasets', 'one model; no lightweight backbone compared'),
    ('MPCount {cite:mpcount}', 'VGG16-BN with a memory bank and patch classification', 'ShanghaiTech A, B; UCF-QNRF; JHU-CROWD++',
     'transfer from a single source to unseen datasets', 'one heavy backbone; one fixed seed'),
    ('AWCC-Net {cite:awcc}', 'VGG-19 encoder with learned weather queries', 'JHU-CROWD++ (split by weather)',
     'counts under haze, rain and snow', 'one heavy backbone; no CPU or quantization'),
    ('Bhuiyan *et al.* {cite:bhuiyan2022peerj}', 'fully convolutional network that classifies crowd density',
     'Hajj-Crowd-2021; two public datasets', 'classification accuracy of 98% to 100% on the three datasets',
     'density classes, not counts; one network'),
    ('AlYabis *et al.* {cite:hajjcount}', 'per-second totals for the HAJJv2 test videos', 'HAJJv2',
     'zero-shot MAE: SAM3Count 70.4, YOLO-World 92.0, APGCC 152.9', 'zero-shot counters only; no trained compact counter'),
]


def related_work(p):
    p.h1('Related Work')
    p.h2('Density-Map Crowd Counting')
    p.par('The first counting systems detected each person. In 2018 the survey of Sindagi and Patel reported that the detectors of '
          'the time worked at low density and were adversely affected by high density {cite:survey2018}. The papers that introduced '
          'the multi-column network and CSRNet gave the reason, that most people in a very dense crowd are occluded {cite:mcnn,csrnet}, '
          'and Idrees *et al.* added in 2018 that, with severe occlusion and few pixels for the people far from the camera, detecting '
          'every person is not feasible in images that hold up to 12,865 people {cite:qnrf}.')
    p.par('Before deep learning, regression-based methods counted without detecting. Chan *et al.* segmented a crowd into '
          'components of homogeneous motion and learned the number of people per segment from holistic features with Gaussian '
          'process regression, on 2000 video frames with 49,885 pedestrian instances {cite:chan2008}. An evaluation on five public '
          'datasets with K-fold cross-validation found local features better than holistic and histogram features, and Gaussian '
          'process regression better than linear, nearest-neighbor and neural-network regression {cite:ryan2015}. Lempitsky and '
          'Zisserman learned an image density from dot annotations, so that its integral over any region gives the count of that '
          'region {cite:lempitsky2010}; every density-map counter since, ours included, rests on this formulation. The first '
          'convolutional counter in this line was trained alternately on density and count objectives and fine-tuned to unseen '
          'scenes, on a dataset of 108 scenes with nearly 200,000 annotated heads {cite:zhang2015}.')
    p.par('Zhang *et al.* introduced the multi-column network and the ShanghaiTech dataset {cite:mcnn}. CSRNet replaced the columns '
          'by a VGG-16 front end with dilated convolutions {cite:csrnet}. Later work changed the training objective more than the '
          'network. The Bayesian loss supervises the expected count at each annotated head and removes the choice of a density '
          'kernel {cite:bl}, and DM-Count matches the predicted and annotated distributions with optimal transport {cite:dmcount}; '
          'both were published with a VGG-19 backbone {cite:vgg}. A generalized loss based on unbalanced optimal transport contains '
          'the pixel-wise L2 loss and the Bayesian loss as special cases {cite:wan2021}. Point-based {cite:p2pnet} and vision-language '
          '{cite:clipebc} counters followed, as did architectures for the variation of scale within a crowd image: the Multifaceted '
          'Attention Network adds learnable local and instance attention to the global attention of a transformer {cite:lin2022}, '
          'STEERER selects the most suitable scale for each patch and passes discriminative features from lower to higher resolution '
          '{cite:han2023}, and CLTR treats crowd localization as direct set prediction with a transformer decoder {cite:liang2022cltr}. '
          'Two recent surveys give the breadth of the field: one classifies 36 datasets and evaluates more than 100 methods of the '
          'preceding five years {cite:deng2023}, and the other reviews more than 300 works, mainly on density-map estimation, and '
          'releases the density maps and predictions of mainstream algorithms {cite:gao2025}. These methods were developed and '
          'reported with heavy backbones; the question of this paper begins where the backbone has to be small.')
    p.h2('Lightweight Counters')
    p.par('A second line of work reduces the cost. SANet is a small encoder-decoder with scale aggregation modules {cite:sanet}. '
          'MobileCount builds the encoder from MobileNetV2 blocks {cite:mobilecount}. Structured knowledge transfer distills a '
          'VGG-based counter into a student with about 6% of its parameters {cite:skt}, and later studies distill smaller students '
          'for edge boards {cite:khan2025,shen2025}. ShuffleCount distills a teacher into an optimized ShuffleNet student through '
          'hierarchical feature regulation and reports 15% higher accuracy than MobileCount on ShanghaiTech Part A {cite:jiang2021}, '
          'and dual knowledge distillation adds self-distillation with an optimal-transport alignment of feature maps, for a student '
          'with about 6% of the parameters and computations of its teacher {cite:wang2024dkd}. Purpose-built compact networks include Lw-Count {cite:lwcount}, PDDNet '
          '{cite:pddnet}, LCDnet {cite:lcdnet}, TinyCount {cite:tinycount}, and the stem-encoder-decoder model of Zhao *et al.*, '
          'which reports 71.9 frames per second on a Jetson TX1 {cite:zhao2025}; others target edge computers {cite:wang2021} or '
          'aerial images {cite:constantinou2025}. Li *et al.* replace the inverted residual layers of MobileNetV2 by dynamic '
          'convolution kernels and train with curriculum reinforcement learning, for surveillance computers at the edge {cite:li2025}, '
          'and LMGNet builds on a MobileOne backbone and was deployed on an NVIDIA Jetson Nano to estimate the density of '
          'non-motorized traffic participants {cite:hu2025}. Three methods place a standard pretrained mobile backbone under a new head. ASFNet '
          'pairs MobileNetV3 and MobileViT with one fusion decoder {cite:asfnet}. FFNet shows that a backbone with a plain '
          'multi-scale fusion is enough, and replaces the backbones of FFNet, CCTrans {cite:cctrans} and PET {cite:pet} by '
          'MobileNetV3, ConvNeXt-Tiny and Swin-Small, fine-tuned on ShanghaiTech Part A {cite:ffnet}. ZIP instantiates one '
          'zero-inflated Poisson head on five backbones from MobileNetV4-Small to CLIP-ConvNeXt-Base {cite:zip}.')
    p.par('These papers establish that a compact counter can be accurate. They tell a practitioner less about which standard '
          'backbone to pick, for three reasons. Among the papers cited above, only two vary the backbone under one recipe, ASFNet on '
          'two backbones and FFNet on three {cite:asfnet,ffnet}, and ZIP scales one model from three sizes of MobileNetV4 to '
          'CLIP-ConvNeXt-Base {cite:zip}. Speed is reported on different hardware, for example an NVIDIA GTX 1080 GPU {cite:skt}, a GTX 1080Ti and a Jetson '
          'TX1 {cite:zhao2025}, or an A100 and a Jetson Orin NX {cite:crowdcc}, so the latencies cannot be compared across papers. '
          'And the two benchmarks used here, ShanghaiTech and UCF-QNRF {cite:qnrf}, have no validation split. The documentation of '
          'the public C^{3} Framework code (github.com/gjy3035/C-3-Framework) states that its "validation is directly on the test set" and that its results are '
          'therefore better than those of the corresponding paper {cite:c3}. The full texts of ASFNet and FFNet mention neither a '
          'validation set nor repeated runs {cite:asfnet,ffnet}, and ZIP reports repeated runs for part of its experiments only {cite:zip}. '
          'The later datasets NWPU-Crowd {cite:nwpu} and JHU-CROWD++ {cite:jhu} come with official validation sets.')
    p.h2('Efficient Networks and Edge Deployment')
    p.par('The backbones compared here descend from networks designed for mobile and embedded vision. MobileNets build light '
          'networks from depthwise-separable convolutions and expose two hyper-parameters that trade latency against accuracy '
          '{cite:howard2017}. MobileNetV2 adds inverted residual blocks with linear bottlenecks {cite:mnv2}; MobileNetV3 was tuned to '
          'mobile phone CPUs by hardware-aware architecture search complemented by the NetAdapt algorithm, and its large version is '
          'reported 3.2% more accurate on ImageNet than MobileNetV2 at 15% lower latency {cite:mnv3}. EfficientNet scales a searched '
          'baseline with one compound coefficient {cite:effnet}. Hybrid networks bring transformer designs to the same cost range '
          '{cite:mobilevit,efficientvit,fastvit}. Benchmarks of this kind are run on ImageNet classification; a counter uses the '
          'backbone for dense prediction at a far higher resolution, so the ranking of the classification benchmark need not carry over.')
    p.par('A second line reduces the cost of a trained network. Deep compression combines pruning, trained quantization and '
          'Huffman coding and reduced the storage of VGG-16 by 49 times without loss of accuracy {cite:han2016}. Quantization to '
          '8-bit integers, with quantization-aware training {cite:jacob2018} or after training {cite:krishnamoorthi2018,nagel2019}, '
          'lowers latency and memory, at a cost in accuracy that differs between networks. Surveys of edge '
          'intelligence describe the architectures, frameworks and technologies for training and inference at the network edge '
          '{cite:zhou2019} and the ways to execute inference across end devices, edge servers and the cloud {cite:chen2019}. For '
          'crowd counting, the open question is which backbone keeps its counting accuracy after these steps, which Section IV-F '
          'measures on two CPUs.')
    p.h2('Generalization and Robustness')
    p.par('Generalization was a concern of crowd counting before lightweight models. An evaluation of regression-based counters '
          'noted that insufficient testing across datasets made the methods difficult to compare {cite:ryan2015}, and the first '
          'cross-scene convolutional counter reported that the performance of existing counters dropped significantly on scenes '
          'unseen in training, which it addressed by fine-tuning on the target scene {cite:zhang2015}. Wang *et al.* built a large '
          'synthetic dataset, pretrained a counter on it before fine-tuning on real data, and proposed a domain adaptation that '
          'needs no annotation of the target data {cite:gcc2019}. STEERER reports its scale generalization on nine counting and '
          'localization datasets {cite:han2023}.')
    p.par('A counter trained on one dataset loses accuracy on another. Domain generalization methods train on a single source and '
          'test on unseen datasets. DCCUS uses meta-learning over sub-domains {cite:dccus}, and MPCount, built on VGG-16 with batch '
          'normalization and trained with one fixed seed, uses a memory bank of density values and an auxiliary patch classification '
          '{cite:mpcount}. We found no transfer results without adaptation for MobileNet- or EfficientNet-class backbones. For image '
          'quality, Hendrycks and Dietterich proposed testing classifiers on corrupted copies of the test set at graded severities '
          '{cite:hendrycks2019}. AWCC-Net addresses haze, rain and snow with learned weather queries {cite:awcc}, and the images of '
          'JHU-CROWD++ carry a weather label {cite:jhu}. Closest to our study is CrowdCC, which appeared while this work was in '
          'preparation. It evaluates 26 published counters under 23 corruptions at three severities on four datasets, with TensorRT '
          'engines at three precisions on an A100 GPU and a Jetson Orin NX, and finds that accuracy on clean images does not reliably '
          'predict accuracy on corrupted ones {cite:crowdcc}. In CrowdCC, "each model is trained using its architecture-specific '
          'recipe", so the effect of the backbone cannot be separated from that of the rest of the model and of its training. Its '
          'text reports neither transfer between datasets nor inference on a CPU.')
    p.par('Outside crowd counting, a study with four real-world distribution-shift datasets found that larger models and '
          'artificial data augmentation can improve robustness, that improvements on artificial robustness benchmarks can transfer to '
          'real shifts, and that no evaluated method improves robustness consistently, so that several shifts have to be studied '
          'together {cite:hendrycks2021}. Our tests follow this advice on a small scale: six other datasets, nine kinds of '
          'corruption at three severities and the weather split of JHU-CROWD++, all applied to the same trained models.')
    p.h2('Normalization and Evaluation Practice')
    p.par('Batch normalization normalizes each layer with the statistics of the mini-batch during training and with stored running '
          'statistics at test time {cite:ioffe2015}. Its error grows when the batch is small, because the batch statistics are then '
          'estimated inaccurately {cite:wu2018gn}, and the difference between its behavior in training and in testing can lower the '
          'accuracy of a model {cite:wu2021batch}. Replacing the stored statistics with those of the test images improves robustness '
          'to image corruptions {cite:schneider2020}. On the evaluation side, a re-examination of metric learning under one protocol '
          'found the reported progress to be marginal {cite:musgrave2020}. Outside crowd counting, the value of comparing pretrained '
          'backbones under one protocol {cite:bob} and of reporting the variance over seeds {cite:bouthillier2021,picard2021} is '
          'documented as well. A survey of 400 papers from IJCAI and AAAI found that none documents all the variables needed for '
          'reproduction and that between 20% and 30% of the variables of each factor are documented {cite:gundersen2018}. In deep '
          'reinforcement learning, non-determinism of the benchmark environments and the variance of the methods make reported '
          'results hard to interpret without significance metrics {cite:henderson2018}. Dodge *et al.* showed that test-set scores '
          'alone are insufficient to decide which model performs best and proposed to report the expected validation performance '
          'as a function of the computation budget {cite:dodge2019}, and Kapoor and Narayanan found data leakage in 17 fields, '
          'affecting 294 papers, and proposed a taxonomy of eight types of leakage {cite:kapoor2023}. Choosing a checkpoint or a '
          'setting on the test set, as the crowd counting benchmarks without a validation split invite {cite:c3}, breaks the '
          'same separation of development and test data. These studies motivate the protocol of Section III: a held-out validation split, several seeds, paired tests, '
          'and a measurement of what a choice on the test set would have changed.')
    p.h2('Crowd Analysis for Hajj and Umrah')
    p.par('Research on the crowds of the Hajj began with their dynamics. Video recordings of the crowd disaster in Mina in 2006 '
          'showed transitions from laminar to stop-and-go and then to turbulent flow, and led to organizational changes for the '
          'following Hajj {cite:helbing2007}; video measurements at the former Jamarat Bridge found that the average speed does not '
          'reach zero even at 10 persons per square meter {cite:johansson2008}. A technology survey of Hajj crowd management '
          'classifies the work into wireless, computer vision, spatial computing, data analytics, mobile applications, immersive '
          'technologies, and crowd modeling and simulation {cite:felemban2020}, and a survey of AI for the Hajj and Umrah extends '
          'it {cite:shah2024}. Among the vision systems, CDES estimated the density at Masjid al-Haram from foreground blob pixels, '
          'corrected for perspective and passed to a backpropagation network, and classified it into five ranges {cite:hussain2011}. '
          'A fully convolutional network classified the density of Hajj and Umrah scenes with 7 to 8 persons per square meter on '
          'the Hajj-Crowd-2021 dataset {cite:bhuiyan2022peerj}, and YOLOv9 was adapted to detect abnormal behavior in real time on '
          'the HAJJv2 videos {cite:alsabei2025}.')
    p.par('Bhuiyan *et al.* trained a Hajj counting model on images that they state cannot be released {cite:bhuiyan2022}. The public '
          'HAJJv2 videos were annotated for abnormal behavior {cite:hajjv2}, and AlYabis *et al.* recently added manually verified '
          'per-second totals for these videos and reported the errors of three zero-shot counters {cite:hajjcount}. These totals '
          'allow a count-level test of any trained counter, which we include.')
    p.h2('Summary and Position of This Study')
    t = p.n_tab + 1
    p.par('Table %s summarizes the studies closest to this one: what each did, on which data, what it reports, and what it leaves '
          'open for the choice of a lightweight backbone.' % _num(t), first=False)
    p.table('Summary of the Reviewed Studies', ['Study', 'Approach and backbone', 'Datasets', 'What it reports', 'Limitation relative to this study'],
            [list(r) for r in LIT], [1.15, 1.75, 1.35, 1.9, 1.75], wide=True, left_cols=(0, 1, 2, 3, 4), size=15,
            note='A, B: ShanghaiTech Part A, Part B. Entries are taken from the abstracts and full texts of the cited papers; where a '
                 'paper does not state a fact, the entry describes what it does report.')
    p.par('Searches of Crossref, arXiv and a web search engine in November 2026 found no study that holds the decoder, the loss and '
          'the training budget fixed while varying a set of standard lightweight backbones, repeats the training over seeds, and then '
          'asks whether the resulting ranking survives a change of dataset, degraded images and CPU deployment with 8-bit '
          'quantization {cite:jacob2018}. The closest experiments are the backbone replacement table of FFNet, with three backbones '
          'fine-tuned on one dataset {cite:ffnet}, and the CrowdCC benchmark {cite:crowdcc}. The same searches found no measurement '
          'of how the rule that picks the checkpoint, by validation images or on the test set, changes the reported error.')


def _num(n):
    import ieee_docx
    return ieee_docx.ROMAN[n]
