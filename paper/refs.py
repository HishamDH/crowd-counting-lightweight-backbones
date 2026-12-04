"""Reference list of the paper (IEEE style). Inline markup: *italic*.

Every entry was written from its Crossref or arXiv record (refs_fetch.py -> refs_records.json; a second source, OpenAlex, in
refs_extra.json). refs_records.json also holds, per key, the LNCS volume ("lncs", from the link.springer.com chapter page), the
peer-reviewed version of four former arXiv entries ("proceedings", from the official proceedings page) and the MobileNetV3 author
order of the paper ("author_order", CVF page; the Crossref deposit lists the authors in another order). verify_refs.py compares each string below with the stored records again and fails on a mismatch.
Entries whose page range or issue is not in a fetched record are listed in NOT_IN_RECORD and in the notes for the team.
"""
REFS = {
    # ---- crowd counting: foundations, datasets, surveys
    'mcnn': 'Y. Zhang, D. Zhou, S. Chen, S. Gao, and Y. Ma, "Single-image crowd counting via multi-column convolutional neural network," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, 2016, pp. 589–597, doi: 10.1109/CVPR.2016.70.',
    'csrnet': 'Y. Li, X. Zhang, and D. Chen, "CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 1091–1100, doi: 10.1109/CVPR.2018.00120.',
    'qnrf': 'H. Idrees *et al.*, "Composition loss for counting, density map estimation and localization in dense crowds," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Lecture Notes in Computer Science, vol. 11206. Cham, Switzerland: Springer, 2018, pp. 544–559, doi: 10.1007/978-3-030-01216-8_33.',
    'bl': 'Z. Ma, X. Wei, X. Hong, and Y. Gong, "Bayesian loss for crowd count estimation with point supervision," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Seoul, South Korea, 2019, pp. 6141–6150, doi: 10.1109/ICCV.2019.00624.',
    'dmcount': 'B. Wang, H. Liu, D. Samaras, and M. Hoai, "Distribution matching for crowd counting," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 1595–1607. [Online]. Available: https://arxiv.org/abs/2009.13077',
    'survey2018': 'V. A. Sindagi and V. M. Patel, "A survey of recent advances in CNN-based single image crowd counting and density estimation," *Pattern Recognit. Lett.*, vol. 107, pp. 3–16, 2018, doi: 10.1016/j.patrec.2017.07.007.',
    'khan2023': 'M. A. Khan, H. Menouar, and R. Hamila, "Revisiting crowd counting: State-of-the-art, trends, and future perspectives," *Image Vis. Comput.*, vol. 129, Art. no. 104597, 2023, doi: 10.1016/j.imavis.2022.104597.',
    'jhu': 'V. A. Sindagi, R. Yasarla, and V. M. Patel, "JHU-CROWD++: Large-scale crowd counting dataset and a benchmark method," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 44, no. 5, pp. 2594–2609, May 2022, doi: 10.1109/TPAMI.2020.3035969.',
    'nwpu': 'Q. Wang, J. Gao, W. Lin, and X. Li, "NWPU-Crowd: A large-scale benchmark for crowd counting and localization," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 43, no. 6, pp. 2141–2149, 2021, doi: 10.1109/TPAMI.2020.3013269.',
    'mall': 'K. Chen, C. C. Loy, S. Gong, and T. Xiang, "Feature mining for localised crowd counting," in *Proc. Brit. Mach. Vis. Conf. (BMVC)*, Surrey, U.K., 2012, pp. 21.1–21.11, doi: 10.5244/C.26.21.',
    'cc50': 'H. Idrees, I. Saleemi, C. Seibert, and M. Shah, "Multi-source multi-scale counting in extremely dense crowd images," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Portland, OR, USA, 2013, pp. 2547–2554, doi: 10.1109/CVPR.2013.329.',
    'p2pnet': 'Q. Song *et al.*, "Rethinking counting and localization in crowds: A purely point-based framework," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Montreal, QC, Canada, 2021, pp. 3345–3354, doi: 10.1109/ICCV48922.2021.00335.',
    'cctrans': 'Y. Tian, X. Chu, and H. Wang, "CCTrans: Simplifying and improving crowd counting with transformer," 2021, *arXiv:2109.14483*.',
    'pet': 'C. Liu, H. Lu, Z. Cao, and T. Liu, "Point-query quadtree for crowd counting, localization, and more," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Paris, France, 2023, pp. 1676–1685, doi: 10.1109/ICCV51070.2023.00161.',
    'clipebc': 'Y. Ma, V. Sanchez, and T. Guha, "CLIP-EBC: CLIP can count accurately through enhanced blockwise classification," in *Proc. IEEE Int. Conf. Multimedia Expo (ICME)*, Nantes, France, 2025, pp. 1–6, doi: 10.1109/ICME59968.2025.11209839.',
    # ---- lightweight counters
    'mobilecount': 'P. Wang, C. Gao, Y. Wang, H. Li, and Y. Gao, "MobileCount: An efficient encoder-decoder framework for real-time crowd counting," *Neurocomputing*, vol. 407, pp. 292–299, 2020, doi: 10.1016/j.neucom.2020.05.056.',
    'skt': 'L. Liu, J. Chen, H. Wu, T. Chen, G. Li, and L. Lin, "Efficient crowd counting via structured knowledge transfer," in *Proc. 28th ACM Int. Conf. Multimedia*, Seattle, WA, USA, 2020, pp. 2645–2654, doi: 10.1145/3394171.3413938.',
    'sanet': 'X. Cao, Z. Wang, Y. Zhao, and F. Su, "Scale aggregation network for accurate and efficient crowd counting," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Lecture Notes in Computer Science, vol. 11209. Cham, Switzerland: Springer, 2018, pp. 757–773, doi: 10.1007/978-3-030-01228-1_45.',
    'lwcount': 'Y. Liu, G. Cao, H. Shi, and Y. Hu, "Lw-Count: An effective lightweight encoding-decoding crowd counting network," *IEEE Trans. Circuits Syst. Video Technol.*, vol. 32, no. 10, pp. 6821–6834, 2022, doi: 10.1109/TCSVT.2022.3171235.',
    'pddnet': 'L. Liang, H. Zhao, F. Zhou, M. Ma, F. Yao, and X. Ji, "PDDNet: Lightweight congested crowd counting via pyramid depth-wise dilated convolution," *Appl. Intell.*, vol. 53, no. 9, pp. 10472–10484, 2023, doi: 10.1007/s10489-022-03967-6.',
    'lcdnet': 'M. A. Khan, H. Menouar, and R. Hamila, "LCDnet: A lightweight crowd density estimation model for real-time video surveillance," *J. Real-Time Image Process.*, vol. 20, no. 2, Art. no. 29, 2023, doi: 10.1007/s11554-023-01286-8.',
    'tinycount': 'H. Lee and J. Lee, "TinyCount: An efficient crowd counting network for intelligent surveillance," *J. Real-Time Image Process.*, vol. 21, no. 4, Art. no. 153, 2024, doi: 10.1007/s11554-024-01531-8.',
    'ffnet': 'X. Gao *et al.*, "The effectiveness of a simplified model structure for crowd counting," *IEEE Trans. Instrum. Meas.*, vol. 74, pp. 1–11, 2025, doi: 10.1109/TIM.2025.3554288.',
    'zip': 'Y. Ma, V. Sanchez, and T. Guha, "ZIP: Scalable crowd counting via zero-inflated Poisson modeling," 2025, *arXiv:2506.19955*.',
    'asfnet': 'Y. Chaudhuri, A. Kumar, O. C. Phukan, and A. B. Buduru, "A lightweight feature fusion architecture for resource-constrained crowd counting," 2024, *arXiv:2401.05968*.',
    'zhao2025': 'Z. Zhao, Y. Wen, S. Yang, L. Ning, Y. Liu, and J. Gao, "Real-time crowd counting for embedded systems with lightweight architecture," *Vicinagearth*, vol. 2, no. 1, Art. no. 13, 2025, doi: 10.1007/s44336-025-00025-w.',
    'khan2025': 'M. A. Khan, H. Menouar, R. Hamila, and A. Abu-Dayya, "Crowd counting at the edge using weighted knowledge distillation," *Sci. Rep.*, vol. 15, no. 1, Art. no. 11932, 2025, doi: 10.1038/s41598-025-90750-5.',
    'wang2021': 'S. Wang, Z. Pu, Q. Li, Y. Guo, and M. Li, "Edge computing-enabled crowd density estimation based on lightweight convolutional neural network," in *Proc. IEEE Int. Smart Cities Conf. (ISC2)*, Manchester, U.K., 2021, pp. 1–7, doi: 10.1109/ISC253183.2021.9562877.',
    'constantinou2025': 'M. Constantinou, P. Kolios, and C. Kyrkou, "A lightweight and efficient convolutional neural network for crowd counting," in *Proc. IEEE 6th Int. Conf. Image Process., Appl. Syst. (IPAS)*, Lyon, France, 2025, pp. 1–6, doi: 10.1109/IPAS63548.2025.10924561.',
    'shen2025': 'Z. Shen, G. Li, R. Xia, H. Meng, and Z. Huang, "A lightweight object counting network based on density map knowledge distillation," *IEEE Trans. Circuits Syst. Video Technol.*, vol. 35, no. 2, pp. 1492–1505, Feb. 2025, doi: 10.1109/TCSVT.2024.3469933.',
    # ---- benchmarks, protocol, generalisation, robustness
    'crowdcc': 'S. M. Hasan and L. Peng, "CrowdCC: Jointly benchmarking corruption robustness and deployment quantization in crowd counting," 2026, *arXiv:2610.36340*.',
    'c3': 'J. Gao, W. Lin, B. Zhao, D. Wang, C. Gao, and J. Wen, "C^{3} Framework: An open-source PyTorch code for crowd counting," 2019, *arXiv:1907.02724*.',
    'bob': 'M. Goldblum *et al.*, "Battle of the backbones: A large-scale comparison of pretrained models across computer vision tasks," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 36, New Orleans, LA, USA, 2023, pp. 29343–29371, doi: 10.52202/075280-1277.',
    'dccus': 'Z. Du, J. Deng, and M. Shi, "Domain-general crowd counting in unseen scenarios," in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 1, 2023, pp. 561–570, doi: 10.1609/aaai.v37i1.25131.',
    'mpcount': 'Z. Peng and S.-H. G. Chan, "Single domain generalization for crowd counting," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 28025–28034, doi: 10.1109/CVPR52733.2024.02647.',
    'awcc': 'Z.-K. Huang, W.-T. Chen, Y.-C. Chiang, S.-Y. Kuo, and M.-H. Yang, "Counting crowds in bad weather," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Paris, France, 2023, pp. 23251–23262, doi: 10.1109/ICCV51070.2023.02130.',
    'hendrycks2019': 'D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Online]. Available: https://arxiv.org/abs/1903.12261',
    'shivapuja2022': 'S. V. Shivapuja, A. Gopinath, A. Gupta, G. Ramakrishnan, and R. K. Sarvadevabhatla, "Counting in the 2020s: Binned representations and inclusive performance measures for deep crowd counting approaches," 2022, *arXiv:2204.04653*.',
    'bouthillier2021': 'X. Bouthillier *et al.*, "Accounting for variance in machine learning benchmarks," in *Proc. Mach. Learn. Syst. (MLSys)*, vol. 3, 2021, pp. 747–769. [Online]. Available: https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html',
    'ioffe2015': 'S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. 32nd Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 37, 2015, pp. 448–456. [Online]. Available: https://proceedings.mlr.press/v37/ioffe15.html',
    'wu2018gn': 'Y. Wu and K. He, "Group normalization," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Lecture Notes in Computer Science, vol. 11217. Cham, Switzerland: Springer, 2018, pp. 3–19, doi: 10.1007/978-3-030-01261-8_1.',
    'wu2021batch': 'Y. Wu and J. Johnson, "Rethinking ‘batch’ in BatchNorm," 2021, *arXiv:2105.07576*.',
    'schneider2020': 'S. Schneider, E. Rusak, L. Eck, O. Bringmann, W. Brendel, and M. Bethge, "Improving robustness against common corruptions by covariate shift adaptation," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 11539–11551. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html',
    'musgrave2020': 'K. Musgrave, S. Belongie, and S.-N. Lim, "A metric learning reality check," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Lecture Notes in Computer Science, vol. 12370. Cham, Switzerland: Springer, 2020, pp. 681–699, doi: 10.1007/978-3-030-58595-2_41.',
    'nagel2019': 'M. Nagel, M. van Baalen, T. Blankevoort, and M. Welling, "Data-free quantization through weight equalization and bias correction," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Seoul, South Korea, 2019, pp. 1325–1334, doi: 10.1109/ICCV.2019.00141.',
    'krishnamoorthi2018': 'R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper," 2018, *arXiv:1806.08342*.',
    'picard2021': 'D. Picard, "Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision," 2021, *arXiv:2109.08203*.',
    # ---- backbones and building blocks
    'mnv2': 'M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 4510–4520, doi: 10.1109/CVPR.2018.00474.',
    'mnv3': 'A. Howard *et al.*, "Searching for MobileNetV3," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Seoul, South Korea, 2019, pp. 1314–1324, doi: 10.1109/ICCV.2019.00140.',
    'effnet': 'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2019. [Online]. Available: https://arxiv.org/abs/1905.11946',
    'mnv4': 'D. Qin *et al.*, "MobileNetV4: Universal models for the mobile ecosystem," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Lecture Notes in Computer Science, vol. 15098. Cham, Switzerland: Springer, 2024, pp. 78–96, doi: 10.1007/978-3-031-73661-2_5.',
    'mobilevit': 'S. Mehta and M. Rastegari, "MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022. [Online]. Available: https://arxiv.org/abs/2110.02178',
    'efficientvit': 'H. Cai, J. Li, M. Hu, C. Gan, and S. Han, "EfficientViT: Lightweight multi-scale attention for high-resolution dense prediction," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Paris, France, 2023, pp. 17256–17267, doi: 10.1109/ICCV51070.2023.01587.',
    'fastvit': 'P. K. A. Vasu, J. Gabriel, J. Zhu, O. Tuzel, and A. Ranjan, "FastViT: A fast hybrid vision transformer using structural reparameterization," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Paris, France, 2023, pp. 5762–5772, doi: 10.1109/ICCV51070.2023.00532.',
    'efficientformer': 'Y. Li *et al.*, "EfficientFormer: Vision transformers at MobileNet speed," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 35, 2022, pp. 12934–12949, doi: 10.52202/068431-0940.',
    'efficientformerv2': 'Y. Li *et al.*, "Rethinking vision transformers for MobileNet size and speed," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Paris, France, 2023, pp. 16843–16854, doi: 10.1109/ICCV51070.2023.01549.',
    'vgg': 'K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015. [Online]. Available: https://arxiv.org/abs/1409.1556',
    'imagenet': 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Miami, FL, USA, 2009, pp. 248–255, doi: 10.1109/CVPR.2009.5206848.',
    'fpn': 'T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature pyramid networks for object detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Honolulu, HI, USA, 2017, pp. 936–944, doi: 10.1109/CVPR.2017.106.',
    'adamw': 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Online]. Available: https://arxiv.org/abs/1711.05101',
    'pytorch': 'A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019, pp. 8026–8037. [Online]. Available: https://arxiv.org/abs/1912.01703',
    'jacob2018': 'B. Jacob *et al.*, "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 2704–2713, doi: 10.1109/CVPR.2018.00286.',
    'timm': 'R. Wightman, "PyTorch image models," GitHub repository, 2019. Accessed: Dec. 1, 2026. [Online]. Available: https://github.com/huggingface/pytorch-image-models',
    'onnxruntime': 'ONNX Runtime developers, "ONNX Runtime," 2018. Accessed: Dec. 1, 2026. [Online]. Available: https://onnxruntime.ai',
    'shi2016': 'W. Shi, J. Cao, Q. Zhang, Y. Li, and L. Xu, "Edge computing: Vision and challenges," *IEEE Internet Things J.*, vol. 3, no. 5, pp. 637–646, 2016, doi: 10.1109/JIOT.2016.2579198.',
    # ---- statistics
    'wilcoxon1945': 'F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945, doi: 10.2307/3001968.',
    'efron1979': 'B. Efron, "Bootstrap methods: Another look at the jackknife," *Ann. Statist.*, vol. 7, no. 1, pp. 1–26, 1979, doi: 10.1214/aos/1176344552.',
    'holm1979': 'S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.',
    # ---- Hajj
    'bhuiyan2022': 'M. R. Bhuiyan *et al.*, "Crowd density estimation using deep learning for Hajj pilgrimage video analytics," *F1000Research*, vol. 10, Art. no. 1190, 2022, doi: 10.12688/f1000research.73156.2.',
    'hajjv2': 'T. Alafif *et al.*, "Hybrid classifiers for spatio-temporal abnormal behavior detection, tracking, and recognition in massive Hajj crowds," *Electronics*, vol. 12, no. 5, Art. no. 1165, 2023, doi: 10.3390/electronics12051165.',
    'hajjcount': 'R. AlYabis, F. AlTuwaim, A. AlOtaibi, and M. Eltahir, "HAJJv2-CrowdCount: Zero-shot benchmark for dense crowd counting," 2026, *arXiv:2607.07322*.',
    'game': 'R. Guerrero-Gómez-Olmedo, B. Torre-Jiménez, R. López-Sastre, S. Maldonado-Bascón, and D. Oñoro-Rubio, "Extremely overlapping vehicle counting," in *Pattern Recognition and Image Analysis*, Lecture Notes in Computer Science, vol. 9117. Cham, Switzerland: Springer, 2015, pp. 423–431, doi: 10.1007/978-3-319-19390-8_48.',
    'shah2024': 'A. A. Shah, "Enhancing Hajj and Umrah rituals and crowd management through AI technologies: A comprehensive survey of applications and future directions," *IEEE Access*, vol. 12, pp. 161820–161841, 2024, doi: 10.1109/ACCESS.2024.3487923.',
}

# Author rule (both styles): all authors are listed when a work has at most six; with seven or more the IEEE string gives the first
# author and "et al." and the Springer list gives the first three and "et al". The three names come from the record (verify_refs checks them).
ETAL_FIRST_AUTHORS = {
    'qnrf': ('H. Idrees', 'M. Tayyab', 'K. Athrey'),
    'p2pnet': ('Q. Song', 'C. Wang', 'Z. Jiang'),
    'ffnet': ('X. Gao', 'L. Chen', 'F. Chao'),
    'bob': ('M. Goldblum', 'H. Souri', 'R. Ni'),
    'bouthillier2021': ('X. Bouthillier', 'P. Delaunay', 'M. Bronzi'),
    'mnv3': ('A. Howard', 'M. Sandler', 'G. Chu'),
    'mnv4': ('D. Qin', 'C. Leichner', 'M. Delakis'),
    'efficientformer': ('Y. Li', 'G. Yuan', 'Y. Wen'),
    'efficientformerv2': ('Y. Li', 'J. Hu', 'Y. Wen'),
    'pytorch': ('A. Paszke', 'S. Gross', 'F. Massa'),
    'jacob2018': ('B. Jacob', 'S. Kligys', 'B. Chen'),
    'bhuiyan2022': ('M. R. Bhuiyan', 'J. Abdullah', 'N. Hashim'),
    'hajjv2': ('T. Alafif', 'A. Hadi', 'M. Allahyani'),
}

# Details that are in the string above but not in a fetched record (to be confirmed by a person on the publisher page).
NOT_IN_RECORD = {
    'jhu': 'page range 2594-2609 and "May 2022" (Crossref shows the early-access record with pages 1-1; OpenAlex confirms vol. 44, no. 5; '
           'the sibling session confirmed the pages from PubMed, PMID 33147141, on 2026-11-15)',
    'wilcoxon1945': 'last page 83 (Crossref gives the first page, 80, only)',
    'holm1979': 'issue number 2 (OpenAlex gives vol. 6, pp. 65-70; the journal record has no DOI in Crossref, JSTOR 4615733)',
    'effnet': 'venue ICML 2019 is taken from the arXiv journal reference; no page range is cited',
    'mobilevit': 'venue ICLR 2022 is taken from the arXiv comment',
    'adamw': 'venue ICLR 2019 is taken from the arXiv comment',
    'hendrycks2019': 'venue ICLR 2019 is taken from the arXiv comment',
    'timm': 'software repository, no bibliographic record',
    'onnxruntime': 'software web site, no bibliographic record',
}
