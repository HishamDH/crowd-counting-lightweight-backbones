"""Sections of the paper that do not depend on the results: related work.

Rule for this file (after a reviewer's remark on the proposal, "not accurate and where is the reference"): no "most" or "few"
without a count the reader can check; every general statement carries a reference whose text was read; statements about older
methods are dated. The evidence behind each statement about a cited paper is its abstract (paper/abstracts.txt) or the sentence
stored in paper/claims_evidence.txt (fetched from the full text by check_claims.py).
"""


def related_work(p):
    p.h1('Related Work')
    p.h2('Density-Map Crowd Counting')
    p.par('The first counting systems detected each person. The survey of Sindagi and Patel reports that such detectors work at low '
          'density and are adversely affected by high density {cite:survey2018}; the papers that introduced the multi-column network '
          'and CSRNet give the reason, that most people in a very dense crowd are occluded {cite:mcnn,csrnet}; and Idrees *et al.* '
          'add that, with severe occlusion and few pixels for the people far from the camera, detecting every person is not '
          'feasible in images that hold up to 12,865 people {cite:qnrf}. These statements were made between 2016 and 2018 about the '
          'detectors of that time; we do not extend them to current detectors. Dense scenes have since been counted by regressing '
          'a density map whose integral is the number of people {cite:survey2018,khan2023}.')
    p.par('Zhang *et al.* introduced the multi-column network and the ShanghaiTech dataset {cite:mcnn}. CSRNet replaced the columns '
          'by a VGG-16 front end with dilated convolutions {cite:csrnet}. Later work changed the training objective more than the '
          'network: the Bayesian loss supervises the expected count at each annotated head and removes the choice of a density '
          'kernel {cite:bl}, and DM-Count matches the predicted and annotated distributions with optimal transport '
          '{cite:dmcount}; both were published with a VGG-19 backbone {cite:vgg}. Point-based {cite:p2pnet} and vision-language '
          '{cite:clipebc} counters followed.')
    p.h2('Lightweight Counters')
    p.par('A second line of work reduces the cost. SANet is a small encoder-decoder with scale aggregation modules {cite:sanet}. '
          'MobileCount builds the encoder from MobileNetV2 blocks {cite:mobilecount}. Structured knowledge transfer distills a '
          'VGG-based counter into a student with about 6% of its parameters {cite:skt}, and later studies distill smaller '
          'students for edge boards {cite:khan2025,shen2025}. Purpose-built compact networks include Lw-Count {cite:lwcount}, '
          'PDDNet {cite:pddnet}, LCDnet {cite:lcdnet}, TinyCount {cite:tinycount}, and the stem-encoder-decoder model of Zhao '
          '*et al.*, which reports 71.9 frames per second on a Jetson TX1 {cite:zhao2025}; others target edge '
          'computers {cite:wang2021} or aerial images {cite:constantinou2025}. Three recent methods place a standard pretrained '
          'mobile backbone under a new head. ASFNet pairs MobileNetV3 and MobileViT with one fusion decoder {cite:asfnet}. '
          'FFNet shows that a backbone with a plain multi-scale fusion is enough, and replaces the backbones of FFNet, CCTrans '
          'and PET by MobileNetV3, ConvNeXt-Tiny and Swin-Small, fine-tuned on ShanghaiTech Part A {cite:ffnet}. ZIP '
          'instantiates one zero-inflated Poisson head on five backbones from MobileNetV4-Small to CLIP-ConvNeXt-Base {cite:zip}.')
    p.par('These papers establish that a compact counter can be accurate. Three things limit what they tell a practitioner who has '
          'to pick a standard backbone. First, among the papers cited above, two vary the backbone under one recipe, ASFNet on two '
          'backbones and FFNet on three {cite:asfnet,ffnet}, and ZIP varies the size of the backbone {cite:zip}. Second, speed is reported on different '
          'hardware in each paper, for example an Nvidia 1080 GPU {cite:skt}, a GTX 1080Ti and a Jetson TX1 {cite:zhao2025}, or '
          'an A100 and a Jetson Orin NX {cite:crowdcc}, so the latencies cannot be compared across papers. Third, the two '
          'benchmarks used here, ShanghaiTech and UCF-QNRF {cite:qnrf}, have no validation split. The documentation of the '
          'public C^{3} Framework code states that its "validation is directly on the test set" and that its results are therefore '
          'better than those of the corresponding paper {cite:c3}. In the full texts of ASFNet and FFNet we found no mention of a '
          'validation set or of repeated runs {cite:asfnet,ffnet}; ZIP reports five seeds for one of its five models '
          '{cite:zip}. The later datasets NWPU-Crowd {cite:nwpu} and JHU-CROWD++ {cite:jhu} come with official validation sets.')
    p.h2('Generalization and Robustness')
    p.par('A counter trained on one dataset loses accuracy on another. Domain generalization methods train on a single source and '
          'test on unseen datasets: DCCUS uses meta-learning over sub-domains {cite:dccus}, and MPCount, built on VGG-16 with '
          'batch normalization and trained with one fixed seed, uses a memory bank of density values and an auxiliary patch '
          'classification {cite:mpcount}. We found no transfer results without adaptation for MobileNet- or EfficientNet-class '
          'backbones. For image quality, Hendrycks and Dietterich proposed testing classifiers on corrupted copies of the test '
          'set at graded severities {cite:hendrycks2019}. AWCC-Net addresses haze, rain and snow with learned weather queries '
          '{cite:awcc}, and the images of JHU-CROWD++ carry a weather label {cite:jhu}. Closest to our study, CrowdCC, which '
          'appeared while this work was in preparation, evaluates 26 published counters under 23 corruptions at three severities '
          'on four datasets, with TensorRT engines at three precisions on an A100 GPU and a Jetson Orin NX, and finds that '
          'accuracy on clean images does not reliably predict accuracy on corrupted ones {cite:crowdcc}. In CrowdCC, "each model '
          'is trained using its architecture-specific recipe", so the effect of the backbone cannot be separated from that of the '
          'rest of the model and of its training. Its text reports neither transfer between datasets nor inference on a CPU.')
    p.h2('Normalization and Evaluation Practice')
    p.par('Batch normalization normalizes each layer with the statistics of the mini-batch during training and with stored running '
          'statistics at test time {cite:ioffe2015}. Its error grows when the batch is small, because the batch statistics are then '
          'estimated inaccurately {cite:wu2018gn}, and the difference between its behaviour in training and in testing causes caveats '
          'that can lower the accuracy of a model in subtle ways {cite:wu2021batch}. Replacing the stored statistics with those of the '
          'test images improves robustness to image corruptions {cite:schneider2020}. On the evaluation side, a re-examination of metric '
          'learning under one protocol found the reported progress of several years to be marginal {cite:musgrave2020}; outside crowd '
          'counting, the value of comparing pretrained backbones under one protocol {cite:bob} and of reporting the variance over seeds '
          '{cite:bouthillier2021,picard2021} is documented as well.')
    p.h2('Crowd Analysis for Hajj and Umrah')
    p.par('Bhuiyan *et al.* trained a Hajj counting model on images that they state cannot be released {cite:bhuiyan2022}. The '
          'public HAJJv2 videos were annotated for abnormal behavior {cite:hajjv2}; AlYabis *et al.* recently added manually '
          'verified per-second totals for these videos and reported the errors of three zero-shot counters {cite:hajjcount}. '
          'These totals allow a count-level test of any trained counter, which we include.')
    p.h2('Position of This Study')
    p.par('To our knowledge, no study holds the decoder, the loss and the training budget fixed while varying a set of standard '
          'lightweight backbones, repeats the training over seeds, and then asks whether the resulting ranking survives a '
          'change of dataset, degraded images and CPU deployment with 8-bit quantization {cite:jacob2018}. The closest experiments '
          'are the backbone replacement table of FFNet, with three backbones fine-tuned on one dataset {cite:ffnet}, and the '
          'CrowdCC benchmark {cite:crowdcc}. We also found no measurement of how the rule that picks the checkpoint, by validation '
          'images or on the test set, changes the reported error. The searches behind these statements used Crossref, arXiv '
          'and a web search engine in November 2026 and may have missed work that is not indexed there.')
