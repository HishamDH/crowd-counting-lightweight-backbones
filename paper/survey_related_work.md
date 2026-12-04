# Related-work survey: lightweight crowd counting, backbone comparisons, generalization, robustness, deployment

Prepared 2026-11-15 for the planned study "Crowd Density Estimation Using Lightweight Deep Learning Models" (controlled comparison of ImageNet-pretrained lightweight backbones inside one density-map framework; in-dataset accuracy, cross-dataset transfer, corruption robustness, CPU/ONNX/INT8 efficiency; multi-seed, validation-based model selection, paired per-image statistics).

## How each entry was checked

- **CR** = bibliographic record found in the Crossref REST API (`api.crossref.org/works?query.bibliographic=`); title, venue, year and DOI are copied from the Crossref record. Author lists are shortened to the first authors Crossref returned.
- **AX** = record found in the arXiv API (`export.arxiv.org/api/query`) or on the arXiv abstract page.
- **FT** = I opened the full text (arXiv HTML, open-access publisher page or PMC) and the numbers come from the table named.
- **SEC** = numbers taken second-hand from a comparison table in another paper (named); the original paper's table was NOT opened. Re-check before quoting.
- **UNVERIFIED** = I could not find or open a bibliographic record. Do not cite until checked.
- Numbers were extracted by an automatic page reader. Before any number goes into the manuscript, re-read it in the PDF. Where two sources disagree, both values are given.

---

## Group 1. Lightweight / efficient / edge crowd-counting models

| # | Paper | Verification | Backbone | Params / FLOPs | SHA MAE/MSE | SHB MAE/MSE | QNRF MAE/MSE | Speed hardware | Code |
|---|---|---|---|---|---|---|---|---|---|
| 1.1 | Wang P., Gao C., Wang Y., Li H., Gao Y. "MobileCount: An efficient encoder-decoder framework for real-time crowd counting." *Neurocomputing* 407, 2020. DOI 10.1016/j.neucom.2020.05.056 (conference version: LNCS/PRCV 2019, DOI 10.1007/978-3-030-31723-2_50) | CR; numbers SEC | Tailored MobileNetV2 encoder (4 bottlenecks) + Light-weight-RefineNet-style decoder; multi-layer KD (from abstract/search) | 3.40 M / 16.49 G (ZIP Table 5) | 89.4/146.0 (ZIP Table 5); 86.7 MAE when retrained by CrowdCC (Table 3, FP32) | 9.0/15.4 (ZIP T5); 9.2 (CrowdCC) | 131.1/222.6 (ZIP T5); 114.7 (CrowdCC) | not opened | C^3-style code exists (not checked) |
| 1.2 | Liu L., Chen J., Wu H., Chen T., Li G., Lin L. "Efficient Crowd Counting via Structured Knowledge Transfer." ACM MM 2020. DOI 10.1145/3394171.3413938; arXiv 2003.10120 | CR, AX; numbers SEC | Distilled VGG-based student (1/4-CSRNet) | 1.02 M / 11.64 G (Zhao et al. 2025, Table 1) | 71.6/114.4 | 7.5/11.7 | 144.4/234.6 (all Zhao 2025 T1) | ">= 6.5x speed-up on Nvidia 1080" (abstract) | github.com/HCPLab-SYSU/SKT |
| 1.3 | Jiang, Wu, Huo, Zhao et al. "LigMSANet: Lightweight multi-scale adaptive convolutional neural network for dense crowd counting." *Expert Systems with Applications*, 2022. DOI 10.1016/j.eswa.2022.116662 | CR; full text not opened | Lightweight multi-scale adaptive CNN | not obtained | not obtained | not obtained | not evaluated (abstract lists ShanghaiTech, UCF_CC_50, UCSD) | not obtained | not checked |
| 1.4 | Liu, Cao, Shi, Hu et al. "Lw-Count: An Effective Lightweight Encoding-Decoding Crowd Counting Network." *IEEE TCSVT*, 2022. DOI 10.1109/tcsvt.2022.3171235 | CR; numbers SEC | Lightweight encoder-decoder | listed as 0.07 (unit unclear) in Zhao 2025 T1; treat as doubtful | 69.7/100.5 | 10.1/12.4 | 149.7/238.4 (Zhao 2025 T1) | 232.5 FPS (hardware not stated in that table) | not checked |
| 1.5 | Liang, Zhao, Zhou, Ma et al. "PDDNet: lightweight congested crowd counting via pyramid depth-wise dilated convolution." *Applied Intelligence*, 2022. DOI 10.1007/s10489-022-03967-6 | CR; numbers SEC | First 13 layers of GhostNet + lightweight pyramidal conv modules (abstract) | 1.10 M (TCFormer Table IV) | 72.6/112.2 | 10.3/17.0 | 130.2/246.6 (TCFormer T-IV) | not obtained | not checked |
| 1.6 | Khan M.A., Menouar H., Hamila R. "LCDnet: a lightweight crowd density estimation model for real-time video surveillance." *J. Real-Time Image Processing* 20:29, 2023. DOI 10.1007/s11554-023-01286-8; arXiv 2302.05374 | CR, AX | Very small CNN + curriculum learning | 0.05 M / 4.85 GMACs (Khan et al. 2025, Table 2) | original paper evaluates DroneRGBT and CARPK, not SHA/QNRF; SHA MAE 118.4 w/o KD in Khan 2025 T1 | 31.6 (Khan 2025 T1) | n/a | Jetson Nano / Xavier (Khan 2025 T2) | not checked |
| 1.7 | Lee H., Lee J. "TinyCount: an efficient crowd counting network for intelligent surveillance." *J. Real-Time Image Processing*, 2024. DOI 10.1007/s11554-024-01531-8 | CR; numbers SEC | Tiny CNN, ~60 k params (abstract) | 0.06 M / 0.16 G at 224x224 (TCFormer T-IV/T-V) | 78.2/120.8 | 10.8/18.4 | 134.7/223.3 (TCFormer T-IV) | Raspberry Pi 4, Jetson Nano, Jetson AGX Xavier (abstract); 23.9 ms on Kunpeng-920 CPU (TCFormer T-V) | not checked |
| 1.8 | Chaudhuri Y., Kumar A., Phukan O.C., Buduru A.B. "A Lightweight Feature Fusion Architecture For Resource-Constrained Crowd Counting" (ASFNet). arXiv 2401.05968, 2024 (no venue stated) | AX, FT (Table 1) | MobileNetV3-small and MobileViT variants (text and Fig. 1 contradict each other on which variant uses which) | ASFNet-S 2.58 M / 2.19 G; ASFNet-B 5.69 M / 29.8 G | S 61.09/91.67; B 59.32/88.67 | S 11.2/18; B 8.2/11.02 | not evaluated (UCF-CC-50 instead) | Nvidia T400 (27 / 71.2 ms) | none; no validation split described |
| 1.9 | Gao, Chen, Chao, Chang et al. (arXiv author order: Chen L., Gao X., ...) "The Effectiveness of a Simplified Model Structure for Crowd Counting" (FFNet, "Fuss-Free Network"). *IEEE Trans. Instrumentation and Measurement*, 2025. DOI 10.1109/tim.2025.3554288; arXiv 2404.07847 | CR, AX, FT (Tables II, III) | ConvNeXt-Tiny (main); MobileNetV3 variant | 29.02 M / 23.67 G (512x512) ; MobileNetV3 variant 3.05 M / 1.51 G | 48.3/80.5 (ConvNeXt-T); 64.3/109.3 (MobileNetV3), Table III | 6.1/9.0 (ConvNeXt-T) | not evaluated in paper; CrowdCC retrain of FFNet-MobileNetV3: QNRF MAE 107.9 | not stated | github.com/erdongsanshi/Fuss-Free-structure |
| 1.10 | Ma Y., Sanchez V., Guha T. "ZIP: Scalable Crowd Counting via Zero-Inflated Poisson Modeling." arXiv 2506.19955, 2025 (no venue stated on arXiv page) | AX, FT (Tables 1, 5, 11) | MobileNetV4-Small-0.5x (Pico), MobileNetV4-Small (Nano), MobileNetV4-Medium (Tiny), MobileCLIP-S1 (Small), CLIP-ConvNeXt-Base (Base) | P 0.81 M / 6.46 G; N 3.36 / 24.73; T 10.53 / 61.6; S 33.7 / 242.7 (FLOPs at 1920x1080) | P 71.18/109.60; N 58.86/94.63; T 56.36/90.55; S 55.17/88.99 | P 8.23/12.62; N 7.74/12.14; T 6.67/9.90 | P 96.29/161.82; N 86.46/147.64; T 76.02/129.40 | FPS in Table 6 (not extracted) | not linked in the text I read. Seeds (5) reported only for ZIP-B on NWPU val (MAE 29.00 +/- 0.83) |
| 1.11 | Zhao Z., Wen Y., Yang S., Ning L., Liu Y., Gao J. "Real-Time Crowd Counting for Embedded Systems with Lightweight Architecture." arXiv 2510.13250, 2025 | AX, FT (Table 1) | Stem-encoder-decoder with large-kernel stem, FPN | 0.15 M / 1.32 G | 63.4/106.3 | 7.3/11.2 | 104.1/172.2 | 381.7 FPS GTX 1080Ti; 71.9 FPS Jetson TX1 | none |
| 1.12 | Guo Q., Zhang R., Zhang B., Liu J., Liu J. "TCFormer: A 5M-Parameter Transformer with Density-Guided Aggregation for Weakly-Supervised Crowd Counting." arXiv 2512.22203, 2025 | AX (via page), FT (Tables IV, V) | TinyViT | 5.52 M / 1.18 G (224x224) | 64.5/110.1 | 8.2/14.0 | 93.6/162.7 | 329.6 ms on Kunpeng-920 CPU | not checked |
| 1.13 | Achmadiah M.N., Sun C.-C., Kuo W.-K., Hsieh J.-W. "RepSFNet: A Single Fusion Network with Structural Reparameterization for Crowd Counting." AVSS 2025. DOI 10.1109/avss65446.2025.11149882; arXiv 2601.20369 | CR, AX, FT (Table 6) | RepLK-ViT (re-parameterized large kernels) | 26.06 M / 62.59 GMACs | 54.9/87.6 | 7.0/11.3 | 90.7/179.3 | RTX 4070 Ti Super only (no edge device despite edge claims) | none |
| 1.14 | Zhu, Yan, Chen, Li et al. "Real-time crowd counting via lightweight scale-aware network." *Neurocomputing*, 2022. DOI 10.1016/j.neucom.2021.11.099 | CR; identity with "LSANet" in ZIP Table 5 is LIKELY but not confirmed | Lightweight scale-aware network | 0.20 M / 14.40 G (ZIP T5, "LSANet") | 66.1/110.2 | 8.6/13.9 | 112.3/186.9 (ZIP T5) | not obtained | not checked |
| 1.15 | Xi, Yan. "Lightweight multi-scale network with attention for accurate and efficient crowd counting." *The Visual Computer*, 2023. DOI 10.1007/s00371-023-03099-z | CR; possibly the "LMSNet" in TCFormer Table IV (not confirmed) | Lightweight extractor + multi-scale + attention fusion | "LMSNet" 0.73 M (TCFormer T-IV) | 62.9/108.4 | 8.2/13.5 | 110.7/178.7 | not obtained | not checked |
| 1.16 | "LMSFFNet" (lightweight multi-scale feature fusion network) | **UNVERIFIED** (no Crossref/arXiv record found) | ? | XS variant 4.58 M / 39.28 G (ZIP T5) vs 2.88 M (TCFormer T-IV): sources disagree | 85.8/139.9 (ZIP) or 85.9/139.9 (TCFormer) | 9.2/15.1 | 112.8/201.6 (ZIP) vs 112.8/372.8 (TCFormer) | - | - |
| 1.17 | Lin, Hu. "Efficient crowd density estimation with edge intelligence via structural reparameterization and knowledge transfer." *Applied Soft Computing*, 2024. DOI 10.1016/j.asoc.2024.111366 | CR only; content not opened | - | - | - | - | - | - | - |

Not found: "GhostCount", "EdgeCount" (as a crowd counter; an "EdgeCount" for remote-sensing object counting was mentioned by a search engine but not located), "RepSNet" (the closest real paper is RepSFNet, 1.13). No crowd counter built on EfficientFormer/EfficientFormerV2, RepViT, FastViT or EfficientViT was found (arXiv API query `abs:"crowd counting" AND abs:EfficientFormer` returned nothing). MobileViT appears only in ASFNet (1.8).

Observations for the paper:
- Almost every lightweight paper proposes a new architecture and compares against numbers copied from other papers, each trained with its own recipe, so the comparisons are not controlled.
- Speed is reported on whatever hardware the authors had (1080Ti, T400, 4070 Ti, Kunpeng CPU, Jetson). Only TCFormer reports CPU latency.
- None of the papers I opened report a validation split for checkpoint selection on ShanghaiTech/QNRF, or variance over seeds.

---

## Group 2. Benchmarks and controlled backbone comparisons (most important group)

**2.1 Hasan S.M., Peng L. "CrowdCC: Jointly Benchmarking Corruption Robustness and Deployment Quantization in Crowd Counting."** arXiv 2610.36340 (v1 26 Oct 2026, v2 28 Oct 2026). Comment: "Accepted in WACV 2027". Code: github.com/Tulane-Computer-Architecture-Systems/CrowdCC-Release. Verification: AX, FT (v2 HTML, Tables 2, 3, 4, Appendix C.2).
- 26 models (Table 2): 18 CNN, 5 transformer, 2 hybrid, 1 vision-language. Lightweight entries: MobileCount (3.40 M), FFNet-MobileNetV3 (3.29 M), ZIP-Pico (0.82 M), ZIP-Nano (3.37 M), ZIP-Tiny (10.53 M), MCNN (0.13 M). Others: CSRNet, DM-Count, P2PNet, APGCC, STEERER (VGG19, HRNet), FIDTM, MPCount, CHF/GCHF, FFNet-ConvNeXt-T, CCST, TransCrowd (2), CCTrans (2), Gramformer, PET, CLIP-EBC-RN50.
- Each model "is trained using its architecture-specific recipe to recover its reported clean accuracy" - i.e. NOT one shared decoder/loss/budget. No backbone is swapped inside one framework.
- Datasets: SHA, SHB, UCF-QNRF, JHU-Crowd++ (full test splits). 23 corruptions in 6 families (environment incl. rain/snow/haze/shadow; optics/motion; sensor/exposure incl. Gaussian noise, low light; encoding/transport incl. H.264; scene clutter; visibility loss), 3 severities. Metrics MAE, RMSE, mcMAE, relative degradation (RD), mCE normalised to CSRNet, Spearman rank agreement.
- Deployment: ONNX export, TensorRT FP32/FP16/INT8 (post-training, NVIDIA ModelOpt, count-stratified calibration from training images; clipping threshold tuned per configuration to minimise clean INT8 MAE on the calibration images, App. C.2). Accuracy on A100; throughput/energy on Jetson Orin NX 16 GB. **No CPU or ONNX Runtime evaluation** (the only CPU mentioned is the host server). No cross-dataset evaluation. No validation split or seeds reported (keyword search of v2 found none). Statistics: exact sign test on INT8 direction (p = 0.141).
- Key numbers: median |delta RD| 0.04 points FP16 vs 1.91 points INT8; INT8 lowered RD in 60 and raised it in 44 of 104 comparisons; INT8 slower than FP16 in 17 of 104 device measurements. Clean MAE FP32/INT8 (Table 3): MobileCount SHA 86.7/88.3, QNRF 114.7/116.3; FFNet-MobileNetV3 SHA 70.7/68.8, QNRF 107.9/109.3; ZIP-Nano SHA 70.5/62.3, QNRF 114.4/122.9; ZIP-Tiny SHA 62.9/61.3. mcMAE FP32 (Table 4): MobileCount SHA 108.3; FFNet-MobileNetV3 SHA 96.0; ZIP-Tiny SHA 78.7; CSRNet SHA 87.2.
- A search engine reported that v1 and v2 differ on whether INT8 thresholds were tuned on evaluation or calibration images (v2 says calibration images). I did not open v1; if this matters, check it.
- **This paper overlaps directly with parts (c) and (d) of the planned study.**

**2.2 Chen/Gao et al., FFNet (see 1.9), Table III "Backbone replacement experiment".** IEEE TIM 2025, DOI 10.1109/tim.2025.3554288. Verification: CR, FT. The only backbone-swap table found that includes a lightweight backbone. Three backbones x three frameworks, **ShanghaiTech A only, single run, no validation split described**:
| Framework | MobileNet-v3 | ConvNeXt-Tiny | Swin-S |
|---|---|---|---|
| CCTrans | 4.74 M / 9.08 G, 62.9/102.1 | 32.12 M / 41.01 G, 53.9/86.5 | 37.35 M / 47.78 G, 56.6/92.4 |
| PET | 15.19 M / 133.81 G, 66.6/110.6 | 90.96 M / 343.54 G, 54.1/85.1 | 106.68 M / 404.46 G, 58.1/90.0 |
| FFNet | 3.05 M / 1.51 G, 64.3/109.3 | 29.02 M / 23.67 G, 48.3/80.5 | 34.26 M / 30.44 G, 54.7/88.1 |
(params / FLOPs at 512x512, SHA MAE/MSE)

**2.3 Ma, Sanchez, Guha, ZIP (see 1.10).** One framework instantiated on five backbones (MobileNetV4-S-0.5x, MobileNetV4-S, MobileNetV4-M, MobileCLIP-S1, CLIP-ConvNeXt-B). This is a backbone-scale sweep inside one method, with numbers in Table 11. Single runs except a 5-seed check for ZIP-B on NWPU val. Table 10 compares frameworks on a fixed VGG19 backbone.

**2.4 Gao J., Lin W., Zhao B., Wang D., et al. "C^3 Framework: An Open-source PyTorch Code for Crowd Counting."** arXiv 1907.02724, 2019. Verification: AX; README of github.com/gjy3035/C-3-Framework read. Older anchor: same codebase, several ImageNet backbones (AlexNet, VGG-16, ResNet-50, ResNet-101) and classic models (MCNN, CSRNet, SANet, CMTL, SFCN) on GCC, QNRF, SHA, SHB. Examples (README table): VGG-16 (conv4_3) SHA 71.4/115.7, QNRF 119.3/207.7; ResNet-101 SHB 7.6/12.2. The README says the code validates directly on the test set (see Group 7). No lightweight mobile backbones. Repository is unmaintained.

**2.5 Wang Q., Gao J., Lin W., Li X. "NWPU-Crowd: A Large-Scale Benchmark for Crowd Counting and Localization."** IEEE TPAMI 2021. DOI 10.1109/tpami.2020.3013269; arXiv 2001.03360. Verification: CR, AX. 5,109 images, 2.13 M heads, official validation set and online test server; benchmarks "some mainstream" SOTA methods. Its official val/test split is the main counter-example to test-set model selection. Not a lightweight-backbone study.

**2.6 Chaudhuri et al., ASFNet (see 1.8).** Pairs MobileNetV3 and MobileViT with one shared fusion decoder, so it is a two-backbone comparison. Single run, no QNRF, no validation split.

**2.7 Khan M.A., Menouar H., Hamila R., Abu-Dayya A. "Crowd counting at the edge using weighted knowledge distillation."** *Scientific Reports* 15:11932, 2025. DOI 10.1038/s41598-025-90750-5 (PMC11978936). Verification: CR, FT (Tables 1, 2). Three tiny students (MCNN 0.13 M, DroneNet 0.15 M, LCDnet 0.05 M) and a CSRNet teacher compared under one KD protocol, with inference time on a server, Jetson Xavier and Jetson Nano (Table 2; the paper says seconds in the table and ms in the text). SHA/SHB MAE only, no QNRF, no MSE, no quantization, no code, no validation split for ShanghaiTech.

**2.8 Goldblum M., Souri H., Ni R., Shu M., et al. "Battle of the Backbones: A Large-Scale Comparison of Pretrained Models across Computer Vision Tasks."** NeurIPS 36, 2023. DOI 10.52202/075280-1277. Verification: CR. General-vision anchor for "controlled backbone comparison" methodology; does not include crowd counting.

**Answer to the key question:** I found **no** study that swaps several modern ImageNet-pretrained lightweight backbones (MobileNetV2/V3/V4, EfficientNet, MobileViT, EfficientFormer, RepViT, FastViT, EfficientViT) inside one fixed density-map decoder with the same loss and training budget, several seeds, and validation-based model selection. The closest are FFNet Table III (3 backbones, SHA only, one seed), ZIP (one backbone family, one framework) and CrowdCC (26 models with their own recipes, robustness plus TensorRT INT8). The search was by Crossref, the arXiv API and web search; papers that are not in English, not indexed, or posted in the last few weeks could have been missed.

---

## Group 3. Cross-dataset / domain generalization

**3.1 Du Z., Deng J., Shi M. "Domain-General Crowd Counting in Unseen Scenarios" (DCCUS).** AAAI 2023, 37(1). DOI 10.1609/aaai.v37i1.25131; arXiv 2212.02573. Verification: CR, AX, FT (ar5iv, Table 1 and Table 3). Base model: encoder-decoder from Song et al. 2021 (backbone not named in Table 1). Source-only numbers in **Table 1** (no adaptation, MAE/MSE):
| Method | A->B | A->Q | B->A | B->Q |
|---|---|---|---|---|
| MCNN | 85.2/142.3 | - | 221.4/357.8 | - |
| BL | 15.9/25.8 | 166.7/287.6 | 138.1/228.1 | 226.4/411.0 |
| DM-Count | 23.1/34.9 | 134.4/252.1 | 143.9/239.6 | 203.0/386.1 |
| SASNet | 21.3/33.2 | 211.2/418.6 | 132.4/225.6 | 273.5/481.3 |
| MAN | 22.1/32.8 | 138.8/266.3 | 133.6/255.6 | 209.4/378.8 |
| DG-MAN | 17.3/28.7 | 129.1/238.2 | 130.7/225.1 | 182.4/325.8 |
| DCCUS | 12.6/24.6 | 119.4/216.6 | 121.8/203.1 | 179.1/316.2 |
"Baseline" row (Table 3, ablation): 22.0/37.3, 240.2/469.5, 164.9/273.9, 342.6/607.7.

**3.2 Peng Z., Chan S.-H.G. "Single Domain Generalization for Crowd Counting" (MPCount).** CVPR 2024, pp. 28025-28034; arXiv 2403.09124. Code github.com/Shimmer93/MPCount. Verification: AX, CVF open-access page listed by search, FT (Table 1). Backbone VGG16-BN with skip connections; AdamW, OneCycleLR, 300 epochs, batch 16, 320x320 crops, **single seed (2023)**; no validation/checkpoint rule described for cross-domain runs. Table 1 copies BL/DM-Count/DCCUS numbers from earlier papers (the paper says so). MPCount: A->B 11.4/19.7, A->Q 115.7/199.8, B->A 99.6/182.9, B->Q 165.6/290.4.

**3.3 Ding, Liu, Chen, Chen et al. "Domain-Agnostic Crowd Counting via Uncertainty-Guided Style Diversity Augmentation."** ACM MM 2024. DOI 10.1145/3664647.3681310. Verification: CR; tables not opened. Source-only DG with SHA/SHB (and SHA+SHB+QNRF) as sources.

**3.4 Gong S., Zhang S., Yang J., Dai D., Schiele B. "Bi-level Alignment for Cross-Domain Crowd Counting."** CVPR 2022. DOI 10.1109/cvpr52688.2022.00739; arXiv 2205.05844. Verification: CR, AX, FT (Table 3). Synthetic-to-real only (GCC source), VGG16. "NoAdpt" row, Table 3: GCC->SHA 160.0/216.5; GCC->SHB 22.8/30.6; GCC->QNRF 275.5/458.5. No real-to-real settings.

**3.5 Zhu H., Yuan J., Zhong X., Yang Z., et al. "DAOT: Domain-Agnostically Aligned Optimal Transport for Domain-Adaptive Crowd Counting."** ACM MM 2023, pp. 4319-4329. DOI 10.1145/3581783.3611793; arXiv 2308.05311. Verification: CR, AX; tables not opened.

**3.6 Gao J., Han T., Yuan Y., Wang Q. "Domain-Adaptive Crowd Counting via High-Quality Image Translation and Density Reconstruction."** IEEE TNNLS 2023. DOI 10.1109/tnnls.2021.3124272. Verification: CR; tables not opened.

**3.7 Wang Q., Gao J., Lin W., Yuan Y. "Learning From Synthetic Data for Crowd Counting in the Wild" (GCC).** CVPR 2019. DOI 10.1109/cvpr.2019.00839. Verification: CR. Older anchor for synthetic-to-real transfer.

**3.8 Delussu R., Putzu L., Fumera G. "An Empirical Evaluation of Cross-scene Crowd Counting Performance."** VISAPP 2020 (VISIGRAPP proceedings). DOI 10.5220/0008983003730380. Verification: CR; content not opened. An early empirical cross-scene study, worth citing as prior "evaluation-only" work.

Observation: every cross-dataset table I opened uses VGG-family backbones (VGG16/VGG16-BN/VGG19) or does not name the backbone. I found **no source-only A->B / A->Q / B->A numbers for MobileNet-, EfficientNet- or MobileViT-class backbones**. Many cross-dataset tables copy baseline numbers from earlier papers instead of re-running them.

---

## Group 4. Robustness: corruptions, adverse weather, low light, adversarial

**4.1 CrowdCC (see 2.1).** The first ImageNet-C-style corruption benchmark for crowd counting that I found: 23 corruptions x 3 severities x 4 datasets x 26 models, with mCE. Finding: clean accuracy does not reliably predict corrupted accuracy; far-field defocus is the worst corruption (mean FP32 degradation 98.75%), cast shadow the mildest (11.50%).

**4.2 Huang Z.-K., Chen W.-T., Chiang Y.-C., Kuo S.-Y., Yang M.-H. "Counting Crowds in Bad Weather" (AWCC-Net).** ICCV 2023. DOI 10.1109/iccv51070.2023.02130; arXiv 2306.01209; code github.com/awccnet/AWCC-Net. Verification: CR, AX, FT (Table 1). VGG-19 encoder + transformer decoder with learned weather queries. JHU-Crowd++ test: 191 adverse-weather vs 1,409 normal images. Table 1 (MAE/MSE, clear | adverse): AWCC-Net 47.6/153.9 | 87.3/430.1; MAN 46.5/137.9 | 105.3/478.4; GL 54.2/159.8 | 115.9/602.1; BL 66.2/200.6 | 140.1/675.7; SFCN 71.4/225.3 | 122.8/606.3. Restore-then-count pipelines ("-U", "-UF") often did not beat the plain counters.

**4.3 Sindagi V.A., Yasarla R., Patel V.M. "JHU-CROWD++: Large-Scale Crowd Counting Dataset and A Benchmark Method."** IEEE TPAMI 2020. DOI 10.1109/tpami.2020.3035969; arXiv 2004.03597 (conference version ICCV 2019, DOI 10.1109/iccv.2019.00131). Verification: CR, AX. Only public real dataset with weather labels: rain 151, snow 190, fog/haze 175 images (per search summary of the paper; re-check), with an official val split.

**4.4 Pan, Jia. "Boosting Adverse Weather Crowd Counting via Multi-Queue Contrastive Learning."** Frontiers in AI and Applications (FAIA) 2025. DOI 10.3233/faia250854; arXiv 2408.05956. Verification: CR, AX (abstract via search). Builds synthetic NWPU-Weather (rain, haze) from NWPU-Crowd.

**4.5 Kong, Shen, Li, Li et al. "WeaCount: Adverse weather crowd counting via spatial aware feature disentanglement."** *Pattern Recognition* (vol. dated 2027, online 2026). DOI 10.1016/j.patcog.2026.115188. Verification: CR only.

**4.6 Cheng, Feng, Xiao, Cao et al. "An illumination-robust feature decomposition approach for low-light crowd counting."** *Pattern Recognition Letters* 2026. DOI 10.1016/j.patrec.2025.12.005. Verification: CR only.

**4.7 Kim, Kwak. "Robust Crowd Counting via Image Enhancement and Dynamic Feature Selection."** BMVC 2021. DOI 10.5244/c.35.380. Verification: CR only.

**4.8 Liu L., Chen J., Wu H., Li G., et al. "Cross-Modal Collaborative Representation Learning and a Large-Scale RGBT Benchmark for Crowd Counting" (RGBT-CC).** CVPR 2021. DOI 10.1109/cvpr46437.2021.00479. Verification: CR. Illumination robustness via thermal modality (different input, so only a related-work mention).

**4.9 Liu S., Wang J., Liu A., Li Y., et al. "Harnessing Perceptual Adversarial Patches for Crowd Counting."** ACM CCS 2022. DOI 10.1145/3548606.3560566; arXiv 2109.07986. Verification: CR, AX.

**4.10 Wu Q., Zou Z., Zhou P., Ye X., et al. "Towards Adversarial Patch Analysis and Certified Defense against Crowd Counting."** ACM MM 2021. DOI 10.1145/3474085.3475378; arXiv 2104.10868. Verification: CR, AX.

**4.11 AllGhayth A., AlOtaibi A., AlSubaie J. "Validated Adaptation for Aerial Crowd Monitoring at Mass Gathering Scale ... Toward the FIFA World Cup 2034 (Saudi Arabia)."** arXiv 2608.17625, Aug 2026. Verification: AX. Label-free test-time adaptation of a drone counter under four synthetic corruptions x five severities (CSRNet named in a search summary; not confirmed on the abstract page). Saudi mass-gathering motivation; not Hajj data.

**4.12 Hendrycks D., Dietterich T. "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations" (ImageNet-C).** arXiv 1903.12261 (ICLR 2019). Verification: AX (arXiv record returned by web search; Crossref has no DOI for ICLR). Anchor for the corruption protocol and mCE.

Observation: corruption robustness of crowd counters is now covered by CrowdCC; real-weather robustness by AWCC-Net and JHU-Crowd++. None of them isolates the **backbone** as the variable, and none tests robustness of CPU INT8 models.

---

## Group 5. Quantization, ONNX, CPU and embedded deployment

| # | Paper | Verification | What is measured |
|---|---|---|---|
| 5.1 | CrowdCC (2.1) | AX, FT | ONNX -> TensorRT FP32/FP16/INT8 PTQ; accuracy on A100; latency/energy on Jetson Orin NX. INT8 changes MAE in both directions (Table 3) and changes robustness far more than FP16. No CPU/ONNX Runtime/OpenVINO. |
| 5.2 | Lee & Lee, TinyCount (1.7) | CR (abstract via search) | Raspberry Pi 4, Jetson Nano, Jetson AGX Xavier; numbers not obtained. |
| 5.3 | Khan et al. 2025 (2.7) | CR, FT | Server / Jetson Xavier / Jetson Nano latency for 0.05-0.15 M models; no quantization. |
| 5.4 | Zhao et al. 2025 (1.11) | AX, FT | 71.9 FPS Jetson TX1; no quantization. |
| 5.5 | Guo et al., TCFormer (1.12) | AX, FT | CPU latency on Kunpeng-920 at 224x224 (TinyCount 23.9 ms, RepMobileNet 736 ms, TCFormer 329.6 ms); no quantization. |
| 5.6 | Huang Z., Sinnott R.O., Ke Q. "Crowd Counting Using Deep Learning in Edge Devices." IEEE/ACM BDCAT 2021. DOI 10.1145/3492324.3494161 | CR only | Content not obtained. |
| 5.7 | Huang, Sinnott. "Improved Knowledge Distillation for Crowd Counting on IoT Devices." IEEE EDGE 2023. DOI 10.1109/edge60047.2023.00041 | CR only | Content not obtained. |
| 5.8 | Lin & Hu 2024, ASOC (1.17) | CR only | "edge intelligence" claim; content not obtained. |
| 5.9 | Alotibi, Jarraya, Ali, Moria. "CNN-Based Crowd Counting Through IoT: Application For Saudi Public Places." Procedia Computer Science 2019. DOI 10.1016/j.procs.2019.12.095 | CR only | IoT deployment in Saudi public places; content not opened. |

Observation: I found **no peer-reviewed paper that reports INT8 accuracy loss of crowd counters on a CPU with ONNX Runtime**, and none that crosses quantization with cross-dataset transfer. Every edge paper measures a different device, so latency numbers are not comparable across papers.

---

## Group 6. Hajj / Umrah / Makkah crowd analysis

| # | Paper | Verification | Task / data | Public data? |
|---|---|---|---|---|
| 6.1 | Bhuiyan M.R., Abdullah J., Hashim N., Al Farid F., Uddin J., Abdullah N., Samsudin M.A. "Crowd density estimation using deep learning for Hajj pilgrimage video analytics." *F1000Research* 10:1190, v2 2022. DOI 10.12688/f1000research.73156.2 | publisher page (FT) | HAJJ-Crowd: 1,500 images + 10 videos around the Kaaba from a 2019 YouTube broadcast; 1,050 train / 450 test; head detection + counting; MAE 200 / MSE 240 (the table caption says UCF-CC-50, so which dataset the numbers belong to is unclear). | **No**: "underlying data ... cannot be disclosed" (ethics/copyright). Code on GitHub/Zenodo (10.5281/zenodo.5635486). |
| 6.2 | Bhuiyan, Abdullah, Hashim, Farid. "Hajj pilgrimage video analytics using CNN." *Bull. Electr. Eng. Inform.* 10(5), 2021. DOI 10.11591/eei.v10i5.2361 | CR | Same group; MAE 240.0 / MSE 260.5 (per search summary). | not stated |
| 6.3 | Bhuiyan, Abdullah, Hashim, Al Farid. "Deep Dilated Convolutional Neural Network for Crowd Density Image Classification with Dataset Augmentation for Hajj Pilgrimage." *Sensors* 22(14):5102, 2022. DOI 10.3390/s22145102 | CR | Density **classification** (levels), not counting. | not checked |
| 6.4 | Bhuiyan et al. "A deep crowd density classification model for Hajj pilgrimage using fully convolutional neural network." *PeerJ Computer Science* 2022 (article 895). DOI 10.7717/peerj-cs.895 | Crossref returned the figure/review records 10.7717/peerj-cs.895/fig-8 etc.; the article DOI is inferred from them (PARTIAL) | Density classification; accuracy 100% / 98% / 98.16% on own, UCSD, JHU (per search summary). | not checked |
| 6.5 | Shah A.A. "Enhancing Hajj and Umrah Rituals and Crowd Management Through AI Technologies: A Comprehensive Survey of Applications ..." *IEEE Access* 12, 2024. DOI 10.1109/access.2024.3487923 | CR | Survey; cite for context. | - |
| 6.6 | AlYabis R., AlTuwaim F., AlOtaibi A., Eltahir M. "HAJJv2-CrowdCount: Zero-Shot Benchmark for Dense Crowd Counting." arXiv 2607.07322, Jul 2026 | AX | Per-second human count annotations for HAJJv2 test videos; zero-shot YOLO-World (MAE 92.0), APGCC (152.9), SAM3Count (70.4, 95% CI 56.0-86.1). | **Annotations released** (GitHub link on arXiv); licence of underlying videos not stated. |
| 6.7 | Alshammari A.F., Alzahrani B.A., Alowidi N.A. "CrowdH-Edit: Reference-Guided Instruction-Based Synthetic Hajj Crowd Image Generation for Crowd Counting." arXiv 2610.23945, Oct 2026 | AX | 6,122 synthetic Hajj images, 387 annotated; helps MAE for 3 of 5 counters. | No link on arXiv page. |
| 6.8 | Shah A.A. "A Machine Learning Model for Crowd Density Classification in Hajj Video Frames." arXiv 2501.04911, 2025 | AX (abs page via search) | Hand-crafted LBP features, three density levels on KAU-Smart Crowd HAJJv2. | HAJJv2 is a KAU dataset (access terms not checked). |
| 6.9 | Alturki, Wedyan, Nasayreh. "AI-powered directional anomaly detection in dense hajj crowds for proactive safety management." *J. King Saud Univ. - Comput. Inf. Sci.* 2026. DOI 10.1007/s44443-026-00793-5 | CR | YOLO-based flow/anomaly analysis, not counting. | not checked |
| 6.10 | Alotibi et al. 2019 (5.9) and Kammoun Jarraya, Alotibi, Ali. "A Deep-CNN Crowd Counting Model for Enforcing Social Distancing during COVID19 Pandemic: Application to Saudi ..." *CMC* 2021. DOI 10.32604/cmc.2020.013522 | CR | Saudi public-place counting. | not checked |
| 6.11 | Hussain, Yatim, Hussain, Yan et al. "CDES: A pixel-based crowd density estimation system for Masjid al-Haram." *Safety Science* 2011. DOI 10.1016/j.ssci.2011.01.005 | CR | Pre-deep-learning anchor. | - |

Observation: Hajj work is dominated by one group's density **classification** papers on private data; the only openly released counting labels are the 2026 HAJJv2-CrowdCount annotations (zero-shot only). A study on public data can motivate with Hajj but cannot claim Hajj results unless it evaluates (zero-shot) on HAJJv2-CrowdCount, which could be a cheap, valuable addition if the video access terms allow it.

---

## Group 7. Protocol critiques: test-set model selection, validation splits, seeds, reproducibility

**7.1 C^3 Framework README (Gao et al., 2.4).** States that "the validation is directly on the test set", that this makes its numbers better than in the paper, and advises holding out part of the training data as validation. Verification: repository README read (github.com/gjy3035/C-3-Framework). This is the clearest written admission in the crowd-counting literature; it is a README, not a peer-reviewed paper, so cite it as software/documentation.

**7.2 Wang H. "DCA-MoE: Spatially Adaptive Cross-Layer Fusion and Density-Routed Experts for Crowd Counting."** arXiv 2608.15213 (v2 Sep 2026). Verification: AX. The abstract says several baselines "report independently selected minima from a single seed" and that "broader paired and multi-seed evaluation remains necessary". A search engine summary says the paper uses a deterministic internal hold-out from the training set for checkpoint selection; I did not confirm that in the full text.

**7.3 ZIP (1.10).** Reports a 5-seed check (seeds 1, 42, 1234, 3407, 12345) for one model: NWPU val MAE 29.00 +/- 0.83 vs single run 28.2. Useful as a published estimate of seed spread in counting (about 3% of MAE on NWPU).

**7.4 MPCount (3.2).** Single fixed seed (2023), no checkpoint rule stated - typical of the field.

**7.5 CrowdCC (2.1).** Notes that small energy/throughput differences need repeated measurements; reports no seeds or validation split for model training.

**7.6 Shivapuja S.V., Gopinath A., Gupta A., Ramakrishnan G., et al. "Counting in the 2020s: Binned Representations and Inclusive Performance Measures for Deep Crowd Counting Approaches."** arXiv 2204.04653, 2022. Verification: AX. Argues that aggregate MAE hides failures in dense/sparse strata; supports reporting per-image / per-density-bin errors (fits the planned paired per-image statistics).

**7.7 Picard D. "Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision."** arXiv 2109.08203 (2021, rev. 2023). Verification: AX. Scanned up to 10^4 seeds; variance is modest but outliers are easy to find.

**7.8 Bouthillier X., Delaunay P., Bronzi M., Trofimov A., et al. "Accounting for Variance in Machine Learning Benchmarks."** arXiv 2103.03098 (MLSys 2021). Verification: AX. Methodological anchor for multi-seed, multi-split comparisons and paired tests.

**7.9 NWPU-Crowd (2.5)** and **JHU-Crowd++ (4.3)** provide official validation splits; ShanghaiTech A/B and UCF-QNRF do not, which is why most papers select on the test set or do not say.

I found **no peer-reviewed paper that systematically measures how much test-set checkpoint selection inflates crowd-counting results**. This is an open, cheap-to-measure question the planned study could quantify (report test MAE of the val-selected checkpoint vs the test-best checkpoint per backbone and seed).

---

## Backbone references (needed in Methods)

All verified via Crossref (CR) or arXiv (AX):
- Sandler et al. "MobileNetV2: Inverted Residuals and Linear Bottlenecks." CVPR 2018. DOI 10.1109/cvpr.2018.00474 (CR).
- Howard et al. "Searching for MobileNetV3." ICCV 2019. arXiv 1905.02244 (AX).
- Qin, Leichner, Delakis, Fornoni et al. "MobileNetV4: Universal Models for the Mobile Ecosystem." ECCV 2024, LNCS. DOI 10.1007/978-3-031-73661-2_5 (CR).
- Tan, Le. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." ICML 2019. arXiv 1905.11946 (AX).
- Mehta, Rastegari. "MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer." ICLR 2022. arXiv 2110.02178 (AX).
- Li, Yuan, Wen, Hu et al. "EfficientFormer: Vision Transformers at MobileNet Speed." NeurIPS 35, 2022. DOI 10.52202/068431-0940 (CR).
- Li, Hu, Wen, Evangelidis et al. "Rethinking Vision Transformers for MobileNet Size and Speed" (EfficientFormerV2). ICCV 2023. DOI 10.1109/iccv51070.2023.01549 (CR).
- Wang, Chen, Lin, Han et al. "RepViT: Revisiting Mobile CNN From ViT Perspective." CVPR 2024. DOI 10.1109/cvpr52733.2024.01506 (CR).
- Anasosalu Vasu, Gabriel, Zhu, Tuzel et al. "FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization." ICCV 2023. DOI 10.1109/iccv51070.2023.00532 (CR).
- Cai, Li, Hu, Gan et al. "EfficientViT: Lightweight Multi-Scale Attention for High-Resolution Dense Prediction." ICCV 2023. DOI 10.1109/iccv51070.2023.01587 (CR).

## Essential older anchors (verified via Crossref)

- Zhang Y., Zhou D., Chen S., Gao S., et al. "Single-Image Crowd Counting via Multi-Column CNN" (MCNN, ShanghaiTech). CVPR 2016. DOI 10.1109/cvpr.2016.70.
- Idrees H., Tayyab M., Athrey K., Zhang D., et al. "Composition Loss for Counting, Density Map Estimation and Localization in Dense Crowds" (UCF-QNRF). ECCV 2018, LNCS. DOI 10.1007/978-3-030-01216-8_33.
- Li Y., Zhang X., Chen D. "CSRNet." CVPR 2018. DOI 10.1109/cvpr.2018.00120.
- Ma Z., Wei X., Hong X., Gong Y. "Bayesian Loss for Crowd Count Estimation With Point Supervision." ICCV 2019. DOI 10.1109/iccv.2019.00624.
- Wan J., Liu Z., Chan A.B. "A Generalized Loss Function for Crowd Counting and Localization." CVPR 2021. DOI 10.1109/cvpr46437.2021.00201.
- Song Q., Wang C., Jiang Z., Wang Y., et al. "Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework" (P2PNet). ICCV 2021. DOI 10.1109/iccv48922.2021.00335.
- Liu C., Lu H., Cao Z., Liu T. "Point-Query Quadtree for Crowd Counting, Localization, and More" (PET). ICCV 2023. DOI 10.1109/iccv51070.2023.00161.
- Liang D., Xie J., Zou Z., Ye X., et al. "CrowdCLIP: Unsupervised Crowd Counting via Vision-Language Model." CVPR 2023. DOI 10.1109/cvpr52729.2023.00283.
- Ma Y., Sanchez V., Guha T. "CLIP-EBC: CLIP Can Count Accurately through Enhanced Blockwise Classification." ICME 2025. DOI 10.1109/icme59968.2025.11209839.
- Khan M.A., Menouar H., Hamila R. "Revisiting crowd counting: State-of-the-art, trends, and future perspectives." *Image and Vision Computing* 2023. DOI 10.1016/j.imavis.2022.104597 (survey).
- Sindagi V.A., Patel V.M. "A survey of recent advances in CNN-based single image crowd counting and density estimation." *Pattern Recognition Letters* 2018. DOI 10.1016/j.patrec.2017.07.007 (survey).
- "Distribution Matching for Crowd Counting" (DM-Count, NeurIPS 2020): **UNVERIFIED** here (Crossref query hit the rate limit and the retry returned a different paper). Check before citing.

---

## Honest assessment: what is done, what is left

**(a) In-dataset accuracy of lightweight counters - well covered.** Dozens of lightweight models report SHA/SHB/QNRF numbers (MobileCount, SKT, Lw-Count, PDDNet, TinyCount, FFNet, ZIP, TCFormer, Zhao et al. 2025). ZIP-N (3.4 M params) already reaches SHA MAE 58.9 and QNRF 86.5; ZIP-T 56.4 / 76.0. A new backbone comparison will not beat these numbers and should not try to. What is missing is a *controlled* comparison: every table copies numbers trained with different decoders, losses, crops, epochs, and (mostly) test-set selection. FFNet Table III is the only backbone swap that includes a mobile backbone, and it covers 3 backbones, SHA only, one run.

**(b) Cross-dataset generalization - covered for heavy VGG models, not for lightweight backbones.** DCCUS and MPCount (and the DA works) give A->B, A->Q, B->A numbers, all with VGG-family backbones and usually copied baselines. I found no source-only transfer numbers for MobileNet/EfficientNet/MobileViT/EfficientFormer-class backbones. This is a genuine gap.

**(c) Corruption robustness - now largely covered by CrowdCC (WACV 2027, posted 26 Oct 2026).** It has 23 corruptions, 3 severities, 4 datasets, 26 models including MobileCount, FFNet-MobileNetV3 and three ZIP sizes, plus mCE. A standalone "robustness of lightweight counters" claim is no longer novel. What CrowdCC does not do: hold the decoder/loss/budget fixed while varying the backbone, use multiple seeds or a validation split, or test transfer across datasets. Real-weather robustness (JHU-Crowd++ weather subset) is covered by AWCC-Net for heavy models only.

**(d) Efficiency and INT8 - partially covered.** CrowdCC covers TensorRT FP16/INT8 on A100 and Jetson Orin NX, and finds that INT8 changes robustness and accuracy inconsistently. CPU inference with ONNX Runtime (FP32 vs INT8, static vs dynamic) on commodity x86 has not been reported for crowd counters in the papers I found, and neither has INT8 combined with cross-dataset transfer.

**The combination that appears not to have been done:** one fixed density-map decoder and loss, with 8-10 modern ImageNet-pretrained lightweight backbones swapped in (including the hybrid/ViT families EfficientFormer(V2), RepViT, FastViT, MobileViT, MobileNetV4, which no crowd paper has used except MobileViT in ASFNet and MobileNetV4 in ZIP), several seeds, validation-based checkpoint selection, and paired per-image statistics, measuring in-dataset accuracy, source-only transfer (A->B, A->Q, B->A, B->Q, Q->A, Q->B), corruption robustness, and CPU ONNX Runtime FP32/INT8 latency and accuracy. A further measurable contribution is the size of the test-set-selection bias (val-selected vs test-best checkpoint), which I found no paper quantifying. The defensible framing is "a controlled, statistically sound backbone study under deployment constraints", not "a new lightweight model".

**Five papers a reviewer would most likely say were "missed":**
1. Hasan & Peng, CrowdCC, WACV 2027, arXiv 2610.36340 - the most dangerous overlap; must be positioned against explicitly.
2. Ma, Sanchez & Guha, ZIP, arXiv 2506.19955 - MobileNetV4-based scale family with strong lightweight numbers.
3. Chen/Gao et al., FFNet, IEEE TIM 2025, DOI 10.1109/tim.2025.3554288 - the existing backbone-replacement experiment (MobileNetV3 / ConvNeXt-T / Swin-S).
4. Peng & Chan, MPCount, CVPR 2024, arXiv 2403.09124 - current single-domain-generalization reference with A/B/Q tables.
5. Huang et al., AWCC-Net, ICCV 2023, DOI 10.1109/iccv51070.2023.02130 - adverse-weather counting on JHU-Crowd++.
(Close runners-up: DCCUS AAAI 2023; MobileCount 2020; C^3 Framework / NWPU-Crowd for the validation-split issue.)

**Strongest objections a reviewer would raise:**
1. *Novelty after CrowdCC.* "Robustness and INT8 of crowd counters were just benchmarked." The answer must be the controlled backbone variable, seeds, validation selection, cross-dataset transfer and CPU, and the paper should reproduce a few CrowdCC corruption types with matching definitions so results can be compared.
2. *A benchmark without a method.* Some Scopus/WoS venues expect a method. Mitigate with clear, actionable findings (e.g. which backbone family transfers best per MFLOP; whether INT8 hurts transfer), released code, splits and per-image errors.
3. *A fixed decoder is not neutral.* Backbones differ in output stride, feature pyramid and input-size constraints (MobileViT/EfficientFormer patch sizes; attention cost at QNRF resolution). A single decoder may favour CNNs. State the feature-tap rule per backbone and add a sensitivity check (e.g. two decoder widths or two feature levels).
4. *Unequal "same budget".* Equal epochs is not equal compute or equal convergence; ImageNet weights differ in recipe (distillation, resolution, timm vs torchvision). Report the exact weight tags and consider budgets in both epochs and GPU-hours.
5. *4 GB GPU limits.* Small batch and crops (especially for QNRF at high resolution) can change rankings; ViT-like backbones may need resizing that CNNs do not. Disclose crop/batch, mixed precision and any downsampling.
6. *Small data and the validation carve-out.* SHA has 300 training images; holding out 10-15% for validation reduces training data and increases variance. Justify the split, fix it across seeds, and possibly retrain on full train after selection (state which).
7. *Statistics.* Per-image errors across seeds are not independent; many backbone pairs need multiple-comparison control. Use per-image paired tests on seed-averaged errors or mixed-effects models, report effect sizes and Holm/BH correction.
8. *Synthetic corruptions are not real conditions.* Expect the "real weather" question; the JHU-Crowd++ weather subset requires training/evaluating on JHU (or zero-shot transfer from SHA/QNRF), which should be stated.
9. *CPU latency is hardware-specific.* Report CPU model, thread count, ONNX Runtime version and execution provider, batch 1, warm-up and repeats; INT8 static quantization of attention/LayerNorm blocks may fall back to FP32 kernels, so report per-model operator coverage.
10. *Hajj motivation without Hajj data.* Either keep the motivation modest or add a zero-shot evaluation on the released HAJJv2-CrowdCount annotations (arXiv 2607.07322) after checking the video licence.

## Limits of this survey

Searches were run on 2026-11-15 with Crossref, the arXiv API and a web search engine. Paywalled full texts (Elsevier, Springer, IEEE) were mostly not opened, so several numbers are second-hand (marked SEC). Papers posted in the last weeks, non-English papers, and papers not indexed under the queried titles may be missing. A Scopus or Web of Science keyword search (e.g. "crowd counting" AND (lightweight OR MobileNet OR quantization OR robustness), 2022-2026) should be run once before submission to catch anything missed.
