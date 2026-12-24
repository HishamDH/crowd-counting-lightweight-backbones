# Experimental protocol, fixed before any model was trained

Written on 2026-11-15 at about 01:25 local time, before the first GPU run of this project. Later changes are listed at the
end with their date and reason. A change may follow from run time or from a failure of the software, never from a test result.

## Question

How do standard ImageNet-pretrained lightweight backbones compare as feature extractors for crowd density estimation when
everything else is held equal, and does the ranking measured on the usual test sets survive (a) a change of dataset,
(b) degraded images, and (c) deployment on a CPU with ONNX Runtime and 8-bit quantisation?

## Fixed choices

- **Backbones** (ImageNet-1k weights from timm, no distillation, no larger pretraining set): MobileNetV2 1.0, MobileNetV3-Large,
  EfficientNet-B0, MobileNetV4-Conv-Small (CNNs); MobileViT-XS, MobileViT-S, EfficientViT-B1, FastViT-T8 (convolution-attention
  hybrids). Heavy reference in the same framework: VGG-19, the backbone of the Bayesian-loss baseline.
  EfficientFormer-L1 and EfficientFormerV2-S1 were planned in the proposal; a CPU probe (logs/probe_backbones.log) showed that
  their attention bias is tied to 224 x 224 inputs, so they cannot process whole frames of other sizes and are excluded.
- **Counting model**: stride 8/16/32 features, 1 x 1 lateral convolutions to 128 channels, top-down fusion, two dilated
  depthwise-separable 3 x 3 convolutions, 1 x 1 head, absolute value; density map at 1/8 resolution. Identical for every backbone.
- **Loss**: Bayesian loss with the background term (sigma 8, background ratio 1), re-implemented from the authors' public code.
- **Training**: AdamW, weight decay 1e-4, batch 8, random 384 x 384 crops with horizontal flip (images smaller than the crop are
  enlarged in training only), 300 warm-up steps then cosine decay, mixed precision, a fixed number of optimiser steps that is the
  same for every backbone and dataset (planned 10,000; may be lowered once the speed of the GPU is known, for all runs alike).
- **Validation**: 10% of the official training images of each dataset, drawn once with seed 42 (data/<name>/manifest.json).
  The checkpoint with the lowest validation MAE (ties: RMSE) is kept. Test images are never used for any choice.
- **Learning rate**: the only hyperparameter chosen per backbone, from {3e-5, 1e-4, 3e-4} (extended to 1e-3, see the changes at the end), by the validation MAE of a short run
  (2,000 steps, a fifth of the planned budget) on ShanghaiTech Part A; the chosen rate is used on every dataset.
- **Seeds**: three training seeds per backbone and training set (0, 1, 2). The validation split stays the same.
- **Test**: whole images at their stored resolution (longer side capped at 2048 pixels), 32-bit floats, count = sum of the map.
  MAE and RMSE per test set; per-image predictions are stored for every run.
- **Cross-dataset test**: every trained model is applied without adaptation to the test images of every other prepared dataset.
- **Corruptions**: nine kinds (sensor noise, low light, over-exposure, low contrast, haze, defocus, motion blur, JPEG, low
  resolution) at three severities, applied to the test images only; the noise of an image is the same for every model.
- **Statistics**: mean and standard deviation over seeds; paired comparisons on per-image absolute errors (averaged over the
  seeds of a model) with the Wilcoxon signed-rank test and Holm correction; bootstrap confidence intervals over test images.
- **Cost**: parameters, multiply-accumulate operations for one 768 x 1024 frame, latency of ONNX Runtime on the laptop CPU with
  1 and 4 threads in 32-bit and after static 8-bit quantisation (calibrated on training frames only), and the test MAE after
  each deployment step.

- **Selection bias** (added at 01:25 on 2026-11-15 after the literature survey, still before the first run): each final run also
  records its test predictions at every validation step (20 per run). They never enter a decision. They allow one analysis: the
  difference between the test MAE of the validation-selected checkpoint and the lowest test MAE over the checkpoints, which is
  what a selection on the test set would have reported.
- **Real conditions** (same time): the trained models are also applied without adaptation to JHU-CROWD++ (test images, split by
  the weather label) and to the Hajj frames of HAJJv2 with the public HAJJv2-CrowdCount totals (count-level test only).
- **Decoder sensitivity** (same time): a second decoder width (64 channels) for a subset of backbones, to check that the ranking
  does not come from the fixed decoder.

## Planned order

1. Learning-rate checks. 2. Seed 0 on ShanghaiTech A and B for the eight backbones, then VGG-19 and the cost measurements.
3. Seeds 1 and 2. 4. Further training sets and ablations (loss, training recipe) as time allows; each is reported as such.

## Changes after the start

- **2026-11-15 09:25, learning-rate grid extended to 1e-3.** The first five backbones whose checks finished (MobileNetV2,
  MobileNetV3-L, EfficientNet-B0, MobileNetV4-S, MobileViT-XS) all had their lowest validation MAE at 3e-4, the upper end of the
  planned grid {3e-5, 1e-4, 3e-4}. A best value at the edge of a grid says that the grid is too narrow, so 1e-3 was added for
  every backbone, including those already checked. The decision uses validation errors only; no test image had been scored by
  any model at that time (the first final run had not started). The choice rule is unchanged.
- **2026-11-15 12:40, no checkpoint selection: every test uses the weights after the last step.** This is a change of the main
  rule ("the checkpoint with the lowest validation MAE is kept"), made after the first final run (MobileNetV2, Part A, seed 0)
  and before any other final run. What was seen, stated in full: (a) in the learning-rate checks and in that run, the
  validation MAE on the 30 validation images of Part A moved by 5 to 38 counts (standard deviation over the last five
  validation steps of the short runs) from one validation step to the next, and its lowest value was an isolated dip early
  in training, at step 1,000 of 10,000, between two much higher values and at a training loss more than twice the final one;
  (b) the recorded test trace of that one run, which I looked at, showed a test MAE of 90.1 at the validation-selected step and
  75.2 at the last step. Observation (a) alone shows that a minimum over twenty noisy validation readings is not a sound
  selection rule; observation (b) is a test result and is disclosed here because it was seen before the decision.
  New rule: a fixed budget and the weights after the last step, with no selection at all, for every backbone and dataset.
  The original rule is not dropped from the report: for every run, the test MAE of the checkpoint that the original rule
  would have kept is computed from the recorded trace and reported next to the main number, together with the lowest test
  MAE over the checkpoints. The superseded first run is kept in `results/_superseded/`.
- **Same time, learning-rate choice by the end of the short run.** For consistency with the rule above, the rate of a
  backbone is the one with the lowest mean validation MAE over the last three validation steps of its 2,000-step run
  (before: the lowest validation MAE at any step). Validation data only. The choice changes for one backbone
  (EfficientNet-B0: 1e-3 instead of 3e-4); both tables are stored in `results/lr_choice.json`.
- **2026-11-15 19:25, the check of the short learning-rate runs is run early.** MobileViT-S, whose rate (3e-5) lies at the low
  end of the grid, reached a test MAE of 104.3 on Part A with the first seed, against 71.6 to 72.4 for the four CNNs and 86.9
  for MobileViT-XS. Before two more seeds are trained, the full-length runs with the neighbouring rates (validation only, no
  test images) are therefore done right after the first seed on Part A, MobileViT-S first. Decision rule, written before
  these runs: if, for a backbone, a neighbouring rate gives a lower mean validation MAE over the last three validation steps
  of the full-length run than the chosen rate does in its own full-length run, the short check is shown to be unreliable, and
  the rate of every backbone is then chosen from full-length runs on the validation images instead (all results obtained
  with a replaced rate are redone and the superseded ones kept). The comparison uses validation errors only.
- **2026-11-15 22:25, learning rates are chosen from full-length runs.** Outcome of the check announced at 19:25, on validation
  images only (mean validation MAE of the last three validation steps of full-length runs, Part A, seed 0):
  MobileViT-S 102.4 at the chosen 3e-5 against 100.5 at 1e-4; MobileNetV2 88.3 at the chosen 3e-4 against 78.2 at 1e-4.
  In both cases a neighbouring rate was lower, so by the rule written at 19:25 the short check is not relied on any more.
  The two differences are small next to the noise of this validation set: the same configuration (MobileNetV2, 3e-4, seed 0)
  trained twice ended at validation MAEs of 77.6 and 83.4. The check also answers the question that prompted it: the weak
  result of MobileViT-S is not explained by its rate, since 1e-4 gives the same validation error.
  New rule for the eight compared backbones: all four rates are trained at full length on Part A (seed 0, 24 further runs),
  and the rate with the lowest mean validation MAE over the last three validation steps is used for every run of the backbone.
  The full-length runs keep their weights and their recorded test predictions, so (a) the run with the chosen rate becomes the
  first-seed run of the backbone without retraining (`code/promote.py`; a replaced run is moved into the grid, nothing is
  deleted), and (b) the paper can report the test error of every backbone at every rate, as a sensitivity analysis that
  plays no part in the choice. VGG-19, the heavy reference outside the comparison, keeps the rate of its short check (3e-5);
  a full-length grid for it would cost about four GPU hours and decide nothing in the comparison.
  The two validation-only runs of the 19:25 check are kept (`results/sha/*_lrfull*`, `results/lrfull.json`) and are repeated
  inside the grid with recorded test predictions. Cost of this change: about 12 GPU hours.
- **2026-11-16 14:55, the full-length grid is extended to 3e-3.** Result of the full-length grid over {3e-5, 1e-4, 3e-4, 1e-3}
  (mean validation MAE of the last three validation steps, Part A, seed 0; chosen rate in brackets): MobileNetV2 86.1, 79.7,
  88.3, 79.6 [1e-3]; MobileNetV3-L 78.8, 78.3, 73.0, 81.4 [3e-4]; EfficientNet-B0 100.0, 73.6, 72.5, 65.3 [1e-3];
  MobileNetV4-S 89.2, 83.9, 89.7, 78.1 [1e-3]; MobileViT-XS 107.3, 86.8, 87.1, 84.3 [1e-3]; MobileViT-S 102.4, 107.7, 83.9,
  73.5 [1e-3]; EfficientViT-B1 80.5, 75.7, 67.0, 79.1 [3e-4]; FastViT-T8 82.9, 81.8, 80.6, 81.0 [3e-4]. Five of the eight
  choices lie at the highest rate, and for MobileViT-S the validation error still falls steeply towards it (the short check
  had chosen the lowest rate for this backbone, and its first-seed result of 104.3 with that rate is superseded). The grid
  is therefore too narrow at the top, and 3e-3 is added for all eight backbones (eight further full-length runs, validation
  rule unchanged, table of the four-rate choice kept in `results/lr_choice_grid4.json`). Stopping rule, written before these
  runs: if more than two backbones choose 3e-3, one further rate (1e-2) is added for all; otherwise the grid is closed.
  No final run on Part B had started; the tests already made for a first-seed run whose rate is replaced are kept with that
  run in the grid.
- **2026-11-16 19:55, last extension of the grid, to 1e-2, by the stopping rule of 14:55.** Validation error at the end of
  the full-length runs with 3e-3 (the value at 1e-3 in brackets): MobileNetV2 83.8 (79.6); MobileNetV3-L 85.7 (81.4);
  EfficientNet-B0 77.8 (65.3); MobileNetV4-S 77.8 (78.1); MobileViT-XS 78.1 (84.3); MobileViT-S 87.9 (73.5);
  EfficientViT-B1 82.3 (79.1); FastViT-T8 78.7 (81.0). Three backbones (MobileNetV4-S, MobileViT-XS, FastViT-T8) have their
  lowest value at 3e-3, which is more than two, so 1e-2 is added for all eight backbones. Two of the three margins (0.3 and
  2.3) are well inside the noise of the 30 validation images, but the rule was written without a margin and is followed as
  written. With 1e-2 the grid is closed: the rate of each backbone is the one with the lowest validation error among the
  six rates, wherever it lies. One run of this round (MobileViT-S, 3e-3) stopped at step 3,000 with a CUDA library error
  (cuBLAS execution failed) and was repeated from its first step; the repeated run finished normally.
- **Interruptions of the queue (external causes, unrelated to any result).** Every step of the queue either finishes and writes
  its result file or leaves none; an interrupted run is repeated from its first step, and no partial checkpoint is used.
  1. 2026-11-15 12:42 to 14:19: the laptop switched itself off (Windows system log: power-off by winlogon; the event of
     2026-11-16 below shows the cause, a drained battery). The run in progress was repeated.
  2. 2026-11-15 15:34 to 15:55: the researcher closed the console window that the queue had opened, not knowing what it was.
     The queue has had no window since (`code/launch_detached.py`, CREATE_NO_WINDOW). The run in progress was repeated.
  3. 2026-11-16 00:12 to 05:34: the laptop switched itself off again; the system log has "Critical Battery Trigger Met" at
     00:12:33. Under full GPU load the battery drains although the charger is connected. The run in progress (MobileNetV3-L,
     1e-4, of the learning-rate grid) was repeated. Since 05:34 the queue checks the battery before every step and pauses below
     40% until it is back at 90%; a training or test run pauses below 15% until 60% (`common.battery_pause`). A pause changes
     no number; its length is stored in `run.json` (`paused_seconds`) and is not counted as training time.
- **Same time, planned check of the short learning-rate runs.** A 2,000-step check can favour high rates, which converge
  faster. For four backbones (MobileNetV2, whose choice is inside the grid, and EfficientNet-B0, MobileViT-S and FastViT-T8,
  whose choices are at an end of the grid) the full-length run is therefore repeated with the neighbouring rates, and the
  validation errors of the full-length runs are reported next to the choice of the short check. The grid is not extended again.

- **2026-11-17 07:00, the learning rate is chosen for each training dataset separately; Part B gets its own full-length grid.**
  *What was seen.* Seven of the eight first-seed runs on Part B had finished, each with the rate chosen on Part A. Two of them
  (MobileNetV4-S and MobileViT-XS, both with 1e-2) ended as a model that predicts almost no people: validation MAE at the end
  127.1 and 127.2, which is the error of predicting zero, and a mean predicted count of 0.3 and 0.0 on the test images against
  a mean of 124.1. The collapse is visible on the validation images alone (validation MAE above 100 from step 1,000 on), but
  this decision was taken after `analyze.py` had also printed the test errors of the six runs tested so far: MobileNetV2
  13.5, MobileNetV3-L 20.9, EfficientNet-B0 21.4, MobileNetV4-S 123.8, MobileViT-XS 124.1, MobileViT-S 16.5.
  *Diagnosis before the decision* (`code/diag_bias.py`, on the CPU, MobileNetV2 trained on Part B, 60 images; log in
  `logs/diag_shb_mnv2.log`). The four runs that did not collapse undercount almost every image (mean signed error −12 to −20
  people, 10 to 17% of the count). Three test-time explanations were measured and rejected: (a) the stored statistics of the
  batch-normalisation layers: re-estimating them on training crops, three times, leaves the ratio of predicted to annotated
  people at 0.89 (0.90 before); (b) whole image against crop: cutting a test image into four tiles gives 0.885; (c) a gap
  between training and test images: on whole training images the ratio is 0.895, and on training crops the model reaches
  0.94 of the target of its own loss with the batch-normalisation layers in either mode. The undercount is therefore in the
  trained weights, on the training data as well. It is reported as it is (the signed error is one of the metrics); the loss
  and the budget of 10,000 steps were fixed before the experiments and are not changed.
  *Decision.* The rule of 2026-11-15 22:25 (full-length runs with seed 0 at each rate of the grid; the rate with the lowest
  mean validation MAE over the last three validation steps) is now applied to each training dataset on its own validation
  images, instead of taking the rate of Part A for every dataset. Nothing changes for Part A. For Part B the grid is the same
  six rates {3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}; the first-seed runs already made are its points for their rates, and 41
  further runs are added (the run of FastViT-T8 with the Part A rate had not started). The Part B grid is not extended,
  wherever the choices fall. A collapsed run takes part in the choice with its validation error like any other run. As on
  Part A, the run with the chosen rate becomes the first-seed run (`code/promote.py shb`), a replaced first-seed run is
  moved into the grid with the tests it has, and nothing is deleted. VGG-19 keeps 3e-5 on both parts.
  *Why.* One rate for all datasets was a way to save GPU time, written into this protocol before any run on Part B; it is
  not needed by any question of the study, and a collapsed model says nothing about its backbone. The paper reports the
  results on Part B with the Part A rates as they are (two collapses in eight), as a finding about the transfer of a tuned
  rate between datasets, next to the results with the rates chosen on Part B. No test image enters the choice; what is
  disclosed here is that the test errors above had been seen when the rule was changed.
  *Cost and order.* About 20 GPU hours. New order of the queue (`code/plan.py`): VGG-19 with the first seed on both parts,
  the Part B grid, the choice and the promotion, the tests of the eight first-seed models of Part B, the cost measurements
  (they use these models), then seeds 1 and 2 on both parts, the decoder-width runs and the two further seeds of VGG-19.
  *Addendum, 07:05, a third failed run and its diagnosis.* The seventh first-seed run on Part B, EfficientViT-B1 with the
  Part A rate 3e-4, finished while the entry above was written: validation MAE at the end 83.2 (lowest 23.0 at step 3,500),
  test MAE 82.8, with a mean predicted count of 187 against 124.1, and a validation error that jumps between 23 and 624
  from one validation step to the next while the training loss falls smoothly from 39.4 to 3.4. The same diagnosis
  (`logs/diag_shb_evit_b1.log`, 40 images) gives a different cause from the undercount above: on training crops the model
  predicts 0.94 of the loss target when its batch-normalisation layers use the statistics of the batch, as in training, and
  1.14 when they use the stored statistics, as in every test; on whole test images the ratio is 1.34, and after re-estimating
  the stored statistics on three different sets of 320 training crops it is 1.68, 1.36 and 1.85. This model therefore
  depends on the statistics of the batch, and its test-mode output changes with the sample the statistics come from. For
  MobileNetV2 the same re-estimation changes the ratio by less than 0.01. The recipe (batch-normalisation layers in
  training mode, batch of 8 crops) was fixed before the experiments and stays; the per-dataset choice of the rate decided
  above applies to this backbone as to the others, and the paper reports this failure and its measurement.
- **2026-11-17 07:10, two analyses added for the dependence on batch statistics (planned before their results exist).**
  They follow from the diagnosis above and change no run of the comparison; both come after the three seeds in the queue.
  1. *Measurement for every backbone* (`code/bn_gap.py`, writes `bn_gap.json` into the run folder): for the first-seed model
     of each of the eight backbones on both parts, and for the Part B runs made with the Part A rates, the predicted count on
     the same 320 training crops with batch statistics and with stored statistics, each divided by the target of the loss,
     and the validation MAE after the stored statistics have been re-estimated three times on other crops.
  2. *Sensitivity run* (`train.py --freeze-bn`, tag `fbn`): MobileNetV2, MobileViT-XS and EfficientViT-B1 (the three whose
     Part A rate failed or was the highest on Part B) are trained once on Part B, first seed, with the rate chosen on Part B,
     with the batch-normalisation layers of the backbone kept in test mode with their pretrained statistics (scale and shift
     still trained; the decoder unchanged). The rate is not re-tuned for this variant; it is a sensitivity analysis, reported
     as such, and not a second recipe.
- **2026-11-17 10:55, order of the queue only: the tests of VGG-19 on Part B move to the end.** The test pass of the first
  VGG-19 run (Part A) has been running for two and a half hours, against 6 to 43 minutes for the eight backbones: at full
  resolution VGG-19 exceeds the 4 GB of the GPU on the large images and the driver falls back to shared memory (one
  out-of-memory warning of the allocator in `logs/evaluate.log`; the predictions are complete and are computed in 32-bit
  floats as for every model). No experiment is removed or changed. VGG-19 is trained on Part B before the cost
  measurements, which need its weights, and its tests on Part B run after the three seeds of the eight backbones, before
  its two further seeds. Whether these two further seeds of the reference are run at all is left to the researcher; they
  stay in the plan.
- **2026-11-18 03:08, the queue is stopped on the laptop; 03:20, the study will be run again in full on a faster machine (the
  researcher's decisions).**
  *State at the stop.* Part A: the full-length grid (48 runs), the first seed of the eight backbones with all tests, and VGG-19
  with its tests are complete. Part B: 28 of the 41 added grid runs are complete (MobileNetV2, MobileNetV3-L, EfficientNet-B0,
  MobileNetV4-S and MobileViT-XS at all six rates; MobileViT-S at four; EfficientViT-B1 at one; FastViT-T8 at none). The run in
  progress (MobileViT-S, Part B, 3e-3) was stopped after step 7,500 of 10,000 and left no file. Nothing after the Part B grid
  had started: no choice of the Part B rates, no seed 1 or 2, no cost measurement, no sensitivity run.
  *Decision.* The researcher moves the work to a desktop machine with an RTX 5080 (16 GB) and chose a complete repetition
  over a continuation. Every run of the study is made again there from the first one, with the same code, the same seeds
  and the same recipe: batch of 8 crops of 384 × 384 and 10,000 steps stay as they are although the card has room for more,
  because the learning-rate rule and both grids are defined on that recipe. The learning rates are chosen again by the rule
  from the new runs, on each part; they may differ from the choices made here.
  *What is kept from the laptop.* The whole results folder is kept unchanged as a record (to be renamed
  `results_laptop_2026_11` on the new machine) and enters no table of the comparison. It may be reported as a repetition on
  other hardware (choices of the rate and first-seed errors side by side), labelled as such. Two things are carried over as
  settings and records, not as results: the superseded short learning-rate check (`results/lr_choice_short.json` and the
  folders `results/sha/*_lr*`), and with it the rate of VGG-19 (3e-5), which was fixed on 2026-11-15 and is not tuned again.
  *Why.* Runs from two machines and two PyTorch builds inside one comparison would need a disclosure and a measurement of
  the difference, and the choice of the rate of MobileViT-S and EfficientViT-B1 on Part B would have compared runs from
  different machines. The CPU timings have to come from one machine in any case.
  *To be written here by whoever starts the runs on the new machine, before the first run:* date, processor, GPU and driver,
  PyTorch version (the present build, 2.14.1+cu126, is not expected to support the new card), and the measured time of
  the first run. *Open, for the researcher and the course supervisor:* the revised preliminary report of 2026-11-15 commits
  to the GAME metric, to density maps with a geometry-adaptive kernel and to EfficientFormer-L1 among six backbones; the
  study as run uses the Bayesian loss on head points, eight backbones without EfficientFormer, and has no GAME yet.
- **2026-12-02 20:40, the study starts again on the new machine; the GAME metric is added before the first run.**
  *Machine.* Desktop with an AMD Ryzen 9 9950X3D (16 cores), 62 GB of memory, NVIDIA GeForce RTX 5080 (16 GB, driver 621.40),
  Windows 11 Pro. *Software.* A new Python 3.14.3 environment inside the project (`_env/venv`): PyTorch 2.14.1+cu130, the
  same PyTorch version as on the laptop in its CUDA 13.0 build (the laptop build, 2.14.1+cu126, cannot run on this card: "no
  kernel image is available"); torchvision 0.29.1+cu130, timm 1.0.31, onnx 1.22.0, onnxruntime 1.31.1, scipy 1.17.1, numpy
  2.5.4, pillow 13.0.0 as before; opencv-python 5.1.0.95 and psutil 7.2.2. Full list in `logs/env_install_2026_12_02.log`.
  *Checks before the first run.* (a) The copied laptop results pass the independent check on this machine (85 checks,
  `logs/verify_new_machine_laptop_results.log`). (b) The code self-tests pass (18 checks). (c) One model trained on the
  laptop (MobileNetV2, Part B, first seed) was tested here on its own test set (`code/check_new_machine.py`,
  `logs/check_new_machine.log`): the predicted count of an image differs from the laptop's by 0.069 people at most and
  0.019 on average, and the MAE is 13.489 here against 13.474 there. Inference therefore agrees between the two machines to
  a small fraction of the differences studied; training is not expected to repeat bit for bit and is run again in full, as
  decided on 2026-11-18.
  *Results folders.* The laptop results are now `results_laptop_2026_11` (unchanged, outside every table). The new
  `results` folder started with the record of the superseded short check only (`lr_choice_short.json`, `sha/*_lr*`).
  *Addition decided before the first run: GAME.* The revised preliminary report of 2026-11-15 commits to the Grid Average
  Mean absolute Error. The test of a model on a dataset with head positions now also stores, for every image, the
  predicted and the annotated count in 8 × 8 cells (`pred_cells`, `gt_cells` in `pred_<dataset>.npz`; a cell of the density
  map belongs to the image cell that holds its centre; points outside the image go to the border cell). GAME(L) for L = 1,
  2, 3 is computed from them over 2^L × 2^L regions; GAME(0) is the MAE. The cells add up to the predicted and to the
  annotated count of the image, the predicted count itself is computed exactly as before, and no other number changes. The
  HAJJv2 frames have totals only and get no cells; the corrupted copies get none either. The check script and
  `verify_results.py` test the sums.
  *What stays as it was, with the researcher's report that the course supervisor did not object (2026-12-02):* the Bayesian
  loss on head points instead of density maps with a fixed or adaptive kernel, eight backbones without EfficientFormer, and
  CPU timing instead of an embedded board. The recipe is unchanged: batch of 8 crops of 384 × 384, 10,000 steps, six rates
  per backbone and training set, three seeds.

## 2026-12-03 04:50 — Observation after the Part A grid on the new machine (no decision, nothing changed)

- The 48 full-length grid runs on Part A, the choice of rates, the promotion, the seed-0 tests and VGG-19 on Part A are finished on the new machine without a failed step. The Part B grid is running.
- The rule chose a different rate than on the laptop for five of the eight backbones (new / laptop): MobileNetV3-L 1e-3 / 3e-4, MobileNetV4-S 3e-4 / 1e-2, MobileViT-XS 3e-3 / 1e-2, EfficientViT-B1 1e-3 / 3e-4, FastViT-T8 1e-3 / 3e-3; the same for MobileNetV2 (1e-2), EfficientNet-B0 (1e-3) and MobileViT-S (1e-3). Same code, same seed, same data: the difference comes from the hardware and the PyTorch build (training is not bit-reproducible across them), and the validation set has 30 images.
- Seed-0 test MAE on Part A, new machine / laptop: MobileNetV2 65.4 / 63.3, MobileNetV3-L 72.4 / 72.4, EfficientNet-B0 71.1 / 71.6, MobileNetV4-S 71.8 / 81.0, MobileViT-XS 67.6 / 67.4, MobileViT-S 82.7 / 81.2, EfficientViT-B1 69.4 / 69.7, FastViT-T8 68.3 / 68.2, VGG-19 67.4 / 67.0.
- Consequence for the paper (to be written from the final summary, not from this note): the choice of the rate on 30 validation images is itself a source of variation, to be reported with the laptop repetition as a labelled second run on other hardware. The rule is not changed. The chosen rate of MobileNetV2 is the highest of the grid on both machines; this is stated as a limit of the grid.

## 2026-12-03 14:50 — Collapse of MobileNetV4-S, Part B, seed 1; bn_gap.py extended to all seeds (decided after seeing the collapse)

- *What happened.* The run `shb/mnv4/s1` (rate 1e-3, chosen by the rule) ends with a test MAE of 490.3 and a mean prediction of
  588.9 people against 124.1 annotated (signed bias +464.8). Its training loss falls to the end (3.86 at the last step, lower
  than seed 0 with 4.83), while its validation MAE swings from step 5,000 on and reaches 733.8 at the last step. Seed 0 of the
  same configuration ends at 18.8. The step did not fail; the queue reported nothing because the run finished normally.
- *Diagnosis (bn_gap.py, run by hand on this run, 14 s).* On training crops the count ratio is 0.91 with the statistics of the
  batch and 3.65 with the stored running statistics; re-estimating the statistics on the training images lowers the validation
  MAE only to 237–391. The weights count correctly with batch statistics; the stored statistics do not fit the test images. This
  is the dependence on batch statistics already recorded for EfficientViT-B1 (2026-11-17), now in a convolutional backbone.
- *What is not changed.* The reported number of the run stays the last-step test MAE, 490.3; no checkpoint is chosen, the run
  is not repeated and no seed is replaced. Means, standard deviations and paired tests include it. The paper states the
  collapse with this diagnosis.
- *What is added.* bn_gap.py now runs for every seed of the eight compared backbones on both parts, not only for the first
  seed (48 instead of 16 measurements of about 15 s each, `plan.py` step 6; `analyze.py` writes them to `bn_gap_seeds` with the
  test MAE and bias of the run). The rule covers all runs alike, so it does not pick the runs to measure by their result. It
  was decided after the collapse was seen; the paper says so.

## 2026-12-03 15:50 — Second collapse on Part B; frozen-statistics runs extended to all backbones and seeds; health check of every run

- *Second collapse.* `shb/mnv3/s2` (MobileNetV3-L, rate 3e-4) ends with a test MAE of 172.6 and a signed bias of +141.6 against a
  mean of 124.1 annotated people (seeds 0 and 1: 23.8 and 36.8). Its last validation MAE is 153.4 against a lowest of 25.2 in the
  same run. Like `shb/mnv4/s1`, it overcounts. No run on Part A shows this. The reported numbers stay the last-step ones.
- *How it was found, and the gap it showed.* The queue reports a step as ok when the script ends normally; a run that ends
  with a useless model is still ok. The monitoring read only the queue log, so the first collapse (finished about 12:05) was
  seen at 14:50, when the analysis was run on the partial results. New script `code/health_check.py` reads every finished run
  and flags a last validation MAE above twice the lowest of the same run, a test MAE above twice the median of its seeds, a
  bias above half the mean count, and non-finite values. It is run at every monitoring check from now on; its first run
  flagged the two collapses above, the grid runs that diverged (already known and excluded by the rate rule) and six grid runs
  of Part B whose end is unstable at rates the rule did not choose.
- *Decision.* The frozen-statistics runs (`--freeze-bn`, backbone batch-normalisation layers keep their pretrained statistics;
  the layers of the decoder still learn theirs) were planned for three backbones and one seed on Part B. They now cover all
  eight compared backbones and all three seeds on Part B (24 runs, own and cross-dataset tests, no corruption test, plus
  bn_gap.py), with the same rate as the main run of each backbone. Part B is chosen because both collapses happened there;
  Part A gets no frozen runs. This was decided after the collapses were seen and is reported as such. The main results and their
  rule are not changed; the frozen runs are a second, labelled arm that tells whether the collapses come from the statistics of
  the backbone. If collapses remain with frozen backbone statistics, the decoder's layers are the next suspect and the paper
  says so.

## 2026-12-03 17:20 — Five seeds instead of three; the frozen-statistics arm on both parts with all tests

- *Reason.* Two of the Part B runs collapsed (entries above). With three seeds, one collapse decides the mean and the standard
  deviation of a backbone, and the share of collapsing runs cannot be estimated from three runs per backbone. The researcher
  stated on 2026-12-03 that time and cost are secondary to the quality of the study.
- *Decision.* Seeds 3 and 4 are added for the eight compared backbones on both parts and for the VGG-19 reference. The
  frozen-statistics arm (`--freeze-bn`) now covers both parts, all five seeds and the corruption tests, at the rate of the main
  run of each backbone and part (the rate was chosen with trainable statistics; this favours the main arm and is stated).
  bn_gap.py runs on every run of both arms. The added runs come after the runs planned before (`plan.py`, steps 8 and 9).
- *What this is not.* No run is removed or replaced and no seed is chosen; all five seeds are reported for every backbone, with
  the first three also shown on their own so that the change of the sample size after seeing results can be checked. The
  learning-rate rule, the recipe and the last-step reporting are unchanged. The decision to add seeds was taken after the test
  errors of seeds 0 to 2 had been seen, and the paper says so.
- *Analysis.* The paper reports the mean and standard deviation over the five seeds (as planned for three), and in addition the
  median and the number of collapsed runs per backbone (a run counts as collapsed when its test MAE is more than twice the median
  of its configuration, the threshold of `health_check.py`, fixed before seeds 3 and 4 were run).

## 2026-12-03 18:48 — Frozen-statistics arm stopped after 11 runs; test-time diagnosis of the statistics on every main run instead

- *What the first frozen runs showed (Part B, `--freeze-bn`, rate of the main run, 16-bit arithmetic with loss scaling).* Of the
  first 11 runs, 5 stopped with a non-finite loss within the first 1,776 steps (EfficientNet-B0 s0 at step 285, MobileNetV4-S s0
  at 201, FastViT-T8 s0 at 1,776, EfficientViT-B1 s0 at 349 and s1 at 784). The runs that finished have a higher last-step
  validation error than the main runs of the same backbone and seed.
- *Diagnosis of the divergence.* `train.py` got a `--precision` option (fp16 default, as in every run so far; bf16; fp32), used
  only for the diagnosis below. EfficientViT-B1 s0 frozen was run again three times side by side (`logs/diag_fbn`, `--no-ckpt`):
  in fp16 it diverged again, at step 1,162 instead of 349 (the GPU is not bit-reproducible), in bf16 and fp32 it did not. The
  four other diverged runs, repeated in bf16, passed their step of divergence; MobileNetV4-S then stays at a validation MAE near
  the mean count (output near zero). Reading: with the pretrained statistics fixed, activations are no longer re-normalised and
  exceed the range of 16-bit floats; trainable statistics kept them in range in the main runs. The arm would therefore measure
  arithmetic and learning-rate effects as much as the statistics.
- *Decision.* The arm is stopped; no frozen run is added. The 11 runs made and the 7 diagnostic runs are kept and reported as a
  pilot with these facts. The question the arm was meant to answer — do the collapses come from the stored statistics, and of
  which part — is answered without retraining by `code/bn_modes.py`: the own test set of a run is scored with stored statistics,
  with the statistics of the test image in every layer, in the backbone only and in the decoder only. It runs on every main run
  (eight backbones, both parts, five seeds; `plan.py` step 8). No reported number changes.
- *First results (by hand, before the queue step).* shb/mnv4/s1: stored 490.3, image 20.0, backbone only 23.7, decoder only
  210.3 — the stored statistics of the backbone cause the collapse. shb/mnv3/s2: stored 172.6, image 41.6, backbone only 43.6,
  decoder only 52.4. For normal runs the statistics of the image make the error larger (sha/mnv2/s0: 65.4 stored, 146.9 image;
  shb/mnv4/s0: 18.8 and 25.0), so this is a diagnosis, not a remedy.
  *Correction, 19:20.* The bf16 repetition of MobileNetV4-S s0 also stopped with a non-finite loss, at step 3,188 (after
  staying near zero output). bf16 has the range of 32-bit floats, so this divergence is not a 16-bit range overflow: the reading
  above holds for EfficientViT-B1 (fp16 diverged twice, bf16 and fp32 not so far) but not for every backbone. The paper states
  both: at the rates of the main runs, frozen statistics make training unstable, and part of the instability is arithmetic.
  The decision to stop the arm stands; the final numbers of the diagnostic runs are read from `logs/diag_fbn` when they end.
  *Final numbers of the diagnostic runs, 19:50* (Part B, frozen backbone statistics, rate of the main run, last-step validation
  MAE; main run of the same backbone and seed in brackets): EfficientViT-B1 s0 fp16 diverged at step 1,162, bf16 30.2, fp32 32.6
  (main 20.0); EfficientViT-B1 s1 bf16 32.0; FastViT-T8 s0 bf16 27.8 (main 15.0); EfficientNet-B0 s0 bf16 34.1 (main 22.5);
  MobileNetV4-S s0 bf16 diverged at step 3,188. Where they finish, frozen statistics give a higher error than trainable ones at
  these rates. The run folders were moved from `results/shb/*_diagfbn_*` to `logs/diag_fbn/runs/` so that no analysis reads them.

## 2026-12-04 01:24 — Third flagged run: EfficientViT-B1, Part B, seed 3

- `shb/evit_b1/s3` (rate 1e-4) ends with a test MAE of 47.2 and a signed bias of +30.8 (seeds 0 to 2: 16.8, 14.4, 23.3, all
  undercounting). Its validation MAE is 21.3 at step 9,000, 59.3 at 9,500 and 40.2 at the last step, while the training loss
  keeps falling (3.50, 3.47, 3.39). By the threshold fixed before seeds 3 and 4 were run (test MAE above twice the median of its
  seeds) it counts as collapsed. The reported number stays 47.2.
- Diagnosis: bn_modes.py — stored 47.2, image 32.3, backbone only 23.7, decoder only 69.6; bn_gap.py — crop count ratio 0.945
  with batch statistics and 1.087 with stored ones, validation MAE 40.2 and 22.5 to 24.1 after re-estimating the statistics. The
  same mechanism as the two collapses above (the stored statistics of the backbone), milder; here, unlike MobileNetV4-S, a plain
  re-estimation of the statistics brings the error back to the level of the other seeds.
- Both scripts were run by hand ahead of the queue; their outputs are the files the queue step would write, so it skips them.

## 2026-12-04 04:25 — Fourth flagged run: EfficientViT-B1, Part B, seed 4

- `shb/evit_b1/s4` (rate 1e-4) ends with a test MAE of 74.8 and a signed bias of +61.4 (seeds 0 to 3: 16.8, 14.4, 23.3, 47.2).
  Its validation MAE stays between 36 and 63 over the last 2,500 steps while the training loss stays near 3.6. It counts as
  collapsed by the fixed threshold; the reported number stays 74.8.
- Diagnosis: bn_modes.py — stored 74.8, image 30.9, backbone only 22.8, decoder only 72.5; bn_gap.py — crop ratio 0.948 with
  batch statistics, 1.181 with stored ones; validation MAE 63.2, after re-estimation 33.4, 24.6 and 64.0 (the outcome depends
  on which training crops the statistics are taken from). Same mechanism: the stored statistics of the backbone.
- EfficientViT-B1 now has two collapsed runs of five on Part B, MobileNetV4-S and MobileNetV3-L one each. Run by hand ahead of
  the queue step, which skips them.

## 2026-12-04 05:25 — Count of the frozen-statistics runs corrected

- The entry of 2026-12-03 18:48 speaks of 11 runs. The queue made 12 before the arm was stopped: seed 0 of the eight backbones
  and seed 1 of MobileNetV2, MobileViT-XS, EfficientViT-B1 and MobileNetV3-L (the last one was already running when the plan was
  changed). Five of the 12 diverged; the list of diverged runs in that entry is right. `analyze.py` reads all 12 into
  `fbn_pilot` together with the 7 diagnostic repetitions in `logs/diag_fbn/runs`.

## 2026-12-04 06:20 — Internal review of the finished paper; analyses and runs added in response

Three independent reviewers (separate model instances, read-only, briefed with the paper, this protocol, the summary and the
code) read the complete paper. Their main points and what is done about them (nothing already reported is removed):
- *The collapse diagnosis claimed too much.* The "backbone only" error of a failed run was compared with the stored-statistics
  median of its seeds, not with its seeds under the same intervention; statistics of the image double the error of normal runs;
  the re-estimation of bn_gap.py, which did not repair the failures, was left out. The claim is narrowed to what the data show
  (the weights count correctly when each image is normalized with its own statistics; stored and re-estimated population
  statistics do not fit), the controls are reported, and `code/bn_recal.py` re-estimates the statistics of every main run on
  training crops and on whole training images and scores validation and test images (`run_bn_recal_all.py`, 80 runs).
- *The four failed runs are repeated* with the same seed and rate in 32-bit floating point and again in 16-bit
  (`run_review_extras.py`, tags fp32 and rerun): arithmetic, seed or chance.
- *Inference ignores the variation between trained models.* The per-image tests treat five fixed models as given. A
  hierarchical bootstrap over seeds and images is added for the differences to the best backbone, and the text says which claims
  concern these trained models and which the backbones.
- *Means that contain failed runs drive some headline numbers* (test-set selection optimism on Part B, rank correlations of the
  Part B models). These are also given without the failed runs or with medians, and the abstract uses the robust values.
- *The failure rule.* Its sensitivity to thresholds of 1.5 and 3 times the median and a validation-only criterion are reported,
  with a confidence interval for the rate and a Fisher test of Part A against Part B.
- *Learning-rate headline.* The comparison of the grid extremes with the spread between backbones is complemented by the
  regret of the chosen rate; the agreement between the two machines counts the eight compared backbones only (VGG-19's rate was
  fixed by hand).
- *Schedule.* Three backbones are trained three times longer on both parts (30,000 steps, first seed; tag long30k).
- *Presentation.* Duplicated and templated sentences, a broken sentence, a wrong figure caption, stale table notes, the
  description of equation (6) (RD is computed per run and averaged), the INT8 recipe, and the missing declarations are corrected.

## 2026-12-04 08:24 — Results of the review runs so far; two 8-bit recipes; target journal

- *Repetitions of the four failed runs* (Part B, same seed and rate; tags fp32 and rerun). Last validation MAE against the lowest
  of the same run: MobileNetV4-S seed 2 — fp32 23.3 (lowest 17.0), fp16 again 24.1 (15.9); MobileNetV3-L seed 3 — fp32 74.1
  (26.6), fp16 51.1 (29.6); EfficientViT-B1 seed 4 — fp32 15.0 (12.5), fp16 34.9 (15.3); EfficientViT-B1 seed 5 — fp32 42.1 (9.7),
  fp16 139.3 (16.1). Test errors are read from the run folders by analyze.py. Failures recur in both arithmetics for some runs
  and not for others: they are neither tied to the seed nor caused by 16-bit arithmetic alone.
- *8-bit recipes* (`code/int8_variants.py`): percentile calibration (99.999th) and the same with the first and last convolution in
  floating point. With the 64 calibration frames of the default recipe, the histograms of the MobileViT models needed more than
  100 GB of memory; the process was stopped by PID twice (it starved the machine, and the long FastViT-T8 run that was training
  at the time hung with a cuDNN error and was stopped by PID too; it is run again at the end). The recipes now use the first 8 of
  the same 64 frames for every model, under a 30 GB memory cap (`code/run_with_memory_cap.py`); the partial results with 64
  frames for four CNNs are kept in `logs/int8_variants_calib64_partial.json`.
- *Target journal.* Journal of Real-Time Image Processing was dropped after reading its guidelines (12-page limit in its
  two-column format; real-time issues must be "fully addressed", reporting speed is not enough). Pattern Analysis and
  Applications (Springer; Web of Science SCIE, checked on mjl.clarivate.com on 2026-12-04; Scopus) has no page limit, accepts
  Word, asks for an abstract of 150–250 words, 4–6 keywords, declarations on a separate title page and the use of AI tools to
  be documented in the Methods. The builder makes a Springer-style manuscript with PAPER_STYLE=springer.

## 2026-12-04 09:33 — Second review round; corrections; extra INT8 recipes; Springer manuscript

- *Second round* (two further independent reviewers on the revised manuscript): methods and claims — minor revision; editor of
  the target journal — in scope, return for formatting. All points were addressed in the text without new experiments: the
  bootstrap over seeds and images is now also reported with Holm correction (on Part A the best backbone is separated from one
  of the other seven after correction); the cost of a poor rate is measured from the chosen rate (up to 35.7 people) and no longer
  from the best rate of the grid; the selection optimism is stated as the mean of the per-run reductions; the re-estimation of
  the statistics on whole images is stated to raise the error of normal runs as well, so only the crop-based one is informative
  (it repairs the two milder EfficientViT-B1 failures); the closeness of some repetitions to the failure threshold is stated;
  the twelfth frozen-statistics run (trained, not tested) is stated; the abstract and the cover letter no longer say that
  re-estimated statistics do not fit the failed runs.
- *8-bit recipes, final.* With 8 calibration frames under the memory cap: MobileNetV2 12.8 / 11.4, MobileNetV3-L 26.7 / 26.6,
  EfficientNet-B0 14.9 / 13.5, MobileNetV4-S 19.4 / 18.8, EfficientViT-B1 100.9 / 100.5, FastViT-T8 116.8 / 109.9 (percentile /
  percentile with the first and last convolution in floating point); MobileViT-XS and MobileViT-S exceeded 30 GB and were not
  run. The 64-frame results for four CNNs are reported next to them, since they differ.
- *Manuscript.* PAPER_STYLE=springer gives the PAA manuscript (single column, decimal headings, Arabic table numbers, footnote
  letters, Springer reference style with DOI links, citation ranges [4–6]); the IEEE two-column version is kept for the slides
  and for the record. Title changed to "Lightweight Backbones for Crowd Counting Under One Protocol: Accuracy, Cross-Dataset
  Transfer, Robustness, CPU Deployment and Silent Normalization Failures". The declarations are on a separate title page with
  placeholders that only the authors can fill (funding, competing interests, contributions, corresponding author, ORCID).

## 2026-12-04 — Extension requested by the researcher: a remedy for the silent failures (statistics-consistent fine-tuning)

- *Request.* The researcher asked for the three strengthening steps proposed at the end of the study (public code with a DOI, an
  embedded measurement, a remedy for the failures), and allowed a new model built on an open model if that makes the study
  stronger; the work is part of a master's thesis.
- *Remedy (code/bn_finetune.py).* From the weights after the last step, 1,000 further steps with every batch-normalization layer
  in test mode (stored statistics, not updated; scale and shift still trained), same loss and crops, rate x 0.1 with cosine decay.
  The weights adapt to the statistics that every test uses. Pilot (16-bit): the failed runs MobileNetV3-L s3 172.6 -> 19.7,
  EfficientViT-B1 s4 47.2 -> 21.2, s5 74.8 -> 19.0; MobileNetV4-S s2 diverged at step 12 in 16-bit (also after a re-estimation);
  in 32-bit it goes 490.3 -> 15.6 (rate x 0.01: 16.8). Normal runs barely move (MobileNetV4-S s1 18.8 -> 18.9, MobileNetV3-L s1
  23.8 -> 23.7, EfficientViT-B1 s1 16.8 -> 17.6, MobileNetV2 s1 11.7 -> 11.5). The pilot was chosen on the test errors of these
  eight runs; the rule applied to all runs is fixed now, before the full run: 1,000 steps, 32-bit, rate x 0.1, every main run
  (80), reported for all runs, with the validation error as the only criterion a user could apply (`code/run_bnft_all.py`).
- *Full run of the remedy (80 runs, rule fixed above).* All four failed runs are repaired: MobileNetV3-L s3 172.6 -> 20.1, MobileNetV4-S
  s2 490.3 -> 15.6, EfficientViT-B1 s4 47.2 -> 22.1, s5 74.8 -> 18.8. For the runs that had not failed, the test MAE changes by
  -0.51 on average on Part A (30 of 40 improve, range -1.8 to +1.9) and by -0.38 on Part B (median +0.04, range -14.2 to +8.5).
  The remedy is reported as an addition: the reported numbers of the main runs stay the last-step ones.
- *Embedded measurement.* The researcher offered the old laptop (RTX 2050). Emulation of an ARM board gives no meaningful latency,
  and renting a device or a cloud machine needs an account and payment, which are outside what may be done without the researcher;
  the laptop is used as a low-power platform (its CPU and its 4 GB GPU), measured with a self-contained script that he runs, and
  the paper calls it a laptop, not an embedded board.
- *Code repository.* Created private on the researcher's GitHub account at his instruction; it becomes public at submission.

## 2026-12-04 19:35 — Review round 3 (independent reviewers of the final manuscript): control and held-out test of the remedy, fixed before running

- *Why.* The methods reviewer pointed out that the remedy's settings were chosen on the test errors of a pilot that contained all
  four failures, so "repairs all four" is in-sample, and that the phase changes four things at once (normalization layers in
  test mode, a restarted low rate, 32-bit arithmetic, 1,000 more steps), so the mechanism is not separated.
- *Control (tag ctrl, `bn_finetune.py --fp32 --bn-train --tag ctrl`).* The identical phase (same weights, seed, crops, rate x 0.1
  with cosine decay, 32-bit, 1,000 steps) with the normalization layers in training mode, on all 80 main runs. Reading fixed now:
  if the control also brings the four failed runs below the failure threshold (2 x the median of the five main seeds of the
  backbone, last-step values), the paper attributes the repair to a short low-rate 32-bit phase, not to test-mode statistics; if it
  leaves them failed while the test-mode phase repairs them, the paper may say that the test mode is what repairs them in this sample.
- *Held-out test (tag f32, the recipe unchanged).* Every other run with saved last-step weights that the pilot never saw: on Part B
  the 48 grid runs, the 3 repetitions in 16-bit (rerun), the 3 in 32-bit (fp32) and the 3 of 30,000 steps; on Part A the 48 grid
  runs and the 3 of 30,000 steps. Excluded: frozen-statistics runs (other training), VGG-19 (no batch normalization), the
  2,000-step pilots (lr*) and the decoder-width runs (w64). Reading fixed now: a held-out run counts as failed if its last-step test
  MAE exceeds 2 x the median of the main seeds of its backbone on the same part; it counts as repaired if the phase brings it
  below that threshold. All held-out runs are reported, failed or not; for grid runs at a poor rate a high error may be
  under-training rather than a silent failure, and this is said where it applies. Nothing is changed after seeing the results.
- *Counts (from `code/run_review3.py` before any run).* Held-out runs with saved weights: Part B 50 (39 grid runs, the 8
  repetitions, 3 runs of 30,000 steps), Part A 41 (38 grid runs, 3 of 30,000 steps). Grid runs at the chosen rate are excluded
  because their seed-1 run was copied to the main run; grid runs that diverged saved no weights. Order: Part B held-out, control
  on Part B, control on Part A, Part A held-out.
- *Manuscript changes from review round 3 (three independent reviewers: numbers, methods, prose; reports in
  `review_round3/`).* Every change is wording, disclosure or presentation; no reported number of the main runs changes.
  Numbers: the abstract ratio now names the five-seed median; Table 1 sizes of UCF-QNRF and JHU-CROWD++ to be computed on
  the test images; the failed runs "also fail on other datasets" replaced by the datasets where they do (computed); "every
  trained model" passes test 4 corrected to the first-seed models of Part B; fine-tuning time 20 to 62 s; median of the
  Part A change computed as a true median (-0.50); decoder size names VGG-19 separately. Methods: no causal claim about the
  stored statistics in the abstract; the pilot of the fine-tuning disclosed as chosen on test errors, and the control and
  held-out test above added; "the test set takes no part in any choice" replaced; the pre-specified Wilcoxon test reported
  next to the later bootstrap in the abstract and conclusion; edge claims limited to x86 CPUs; transfer rank correlations
  reported on means and medians with Holm correction over the 12 targets; the validation rule's flags outside the main runs
  and the independence assumption of the failure-rate interval stated; the repetitions no longer claimed to clear 16-bit
  arithmetic; an appendix table with versions, timm identifiers, seeds, loss constants, corruption parameters and the
  latency protocol; the code is cited at its repository (public at submission). Prose: duplicates removed, names unified
  ("silently failed runs", MobileNetV3-L/V4-S defined), vague quantifiers replaced, CCTrans and PET cited, Springer
  "Statements and Declarations" section in the manuscript; references in Springer style with the peer-reviewed versions;
  figures in Arial at 8.5 pt or more, Fig. 4 stacked, label overlaps removed; title ends "Silent Failures Linked to Batch
  Normalization".
- *Results of the two checks (run 19:35 to 21:33, 171 runs, no error; `logs/review3.log`).* Control (training mode): the four
  failed runs go to 156.8, 212.7, 22.5 and 57.8 against thresholds 58.6, 35.7, 46.7 and 46.7, so one of four is repaired
  (EfficientViT-B1 seed 4, the run just above its threshold); test mode repairs all four. By the reading fixed above, the test
  mode is needed for three of the four repairs. Held-out: 91 runs; 17 fail before the phase, all on Part B: 9 near-zero
  outputs at high rates (unchanged), 4 at the lowest rate 3e-5 (under-training; 3 end below the threshold), and 4 with the
  silent-failure signature, all repaired (EfficientViT-B1 30k steps 131.9 -> 15.0, its 16-bit repetition 130.0 -> 18.5,
  FastViT-T8 at 3e-4 120.3 -> 13.6, MobileNetV4-S at 3e-4 111.4 -> 14.2). No held-out run that had not failed fails after.
  Verification passes; private repository updated (commit f2eeec1).

## 2026-12-05 — Declarations completed and an animated presentation (researcher's requests)

- *Declarations (Hesham Alsenani in the chat).* Corresponding author Hesham Alsenani (university e-mail, ORCID
  0009-0007-1373-9006; Abdullah Aloufi has no ORCID yet), no funding, no competing interests, equal contributions. The
  manuscript (author block and "Statements and Declarations"), the title page and the cover letter now contain no
  placeholder; the cover letter is dated on the day it is built and the sentence inviting suggested reviewers was removed.
- *Presentation, version 2 (`slides/v2/build_deck_v2.py`).* Asked for a better-looking deck with motion, like the
  AdFactory defense deck but with other colours and shapes, in English and Arabic, for presenters whose English is weak.
  New identity (violet ink, coral, mint, gold; Segoe UI; hexagons; a synthetic crowd density-map background, no real
  image); 15 main slides + 2 backup slides; every number read from the summary through the paper's own helpers;
  animations through PowerPoint (`animate_v2.py`: fade, wipe, zoom, rise, fly, pulse; checked by
  `check_animation_v2.py`: 30 clicks, 0 mismatches in both decks); speech in short simple sentences planned at 90 words a
  minute (742 words, about 8:15), with the Arabic under each passage and a pronunciation table of hard words
  (`SPEECH_EN_AR.md`); motion previews `ANIMATION_PREVIEW_EN/AR.mp4`. The first, static deck stays in the working folder.
- *2026-12-05: repository made public* at the researcher's instruction ("انشره كما هو"): history left as it is, so the commits
  carry his Gmail address (his choice after being told). URL: https://github.com/HishamDH/crowd-counting-lightweight-backbones
- *2026-12-07: live demo for the course instructor* (`5_DEMO_FOR_DOCTOR`, researcher's request). A local web page served by
  `app/server.py` (standard library + PyTorch/timm, 127.0.0.1 only) runs the trained weights: live counting with the
  density map, all nine networks on one image, the paper's corruptions, the four failed runs in five versions (as trained,
  per-image statistics in the backbone, repaired, training-mode control, healthy sibling), every result table, and the
  recomputation of any reported error from the stored predictions. Checked in the browser: a live count equals the stored
  prediction of the study (MobileNetV2, Part A, test_IMG_81: 451.62); MobileNetV4-S seed 2 recomputed MAE 490.2560 =
  reported. Bundle (559 MB) built by `tools/make_bundle.py`; ShanghaiTech images only.
- *2026-12-07: demo in Arabic and packaged for Abdullah.* The page has an English / Arabic button (right-to-left layout,
  every text written in both languages); INSTALL_FIRST.cmd makes a private CPU environment on a new computer;
  `Crowd_Counting_Lab_Demo.zip` (516 MB, 212 files) was extracted to another folder and run from there (failure demo on the
  CPU: 18,690 as trained, 43.0 repaired, 40.2 healthy sibling), then the test copy was removed.
- *2026-12-07: public link to the demo (researcher's request; download approved in the chat).* cloudflared 2026.12.0 from the
  official Cloudflare release (Authenticode signature valid, "Cloudflare, Inc.") in `5_DEMO_FOR_DOCTOR/tunnel`;
  `SHARE_LINK.cmd` -> `tools/share.py` starts the server (127.0.0.1 only) and a quick tunnel and prints the
  trycloudflare.com link (new at every start). Server hardened for outside use: POST bodies over 15 MB refused, only the
  API paths accept POST, nosniff header, larger accept queue, 260-px thumbnails. Checked through the public link: a live
  count (451.62 = stored), all 27 thumbnails in parallel, the Arabic page on a phone-sized screen, the failure demo.
- *2026-12-09: text revision for the course instructor (no result changed).* Promised to Dr. Tawfeeq Alsanoosy and made in
  the builders only (`build_paper.py`, `sections_results.py`, `sections_fixed.py`, `make_submission_docs.py`; copies of the
  previous versions in `paper/_backup_before_restyle_2026_12_09`). (1) The introduction has a Problem Statement and
  Research Objectives O1-O5, each with a research question RQ1-RQ5. (2) Section 2.6 has a summary table of 11 reviewed
  studies; every cell comes from a stored source (abstracts, full-text evidence, survey notes), listed per row in a comment
  in `sections_fixed.py`; where no source states a fact the cell says what the paper does report. (3) Section 4.8 has an
  Objectives and Findings table whose numbers are read from the summary like every other number. (4) The whole text was
  restyled: active voice and past tense for what was done, each limitation stated once in Section 5 (the caveats on VGG-19
  tuning, ARM boards, the coarse bootstrap and the selection of the best backbone, the independence assumption of the
  failure-rate tests and the missing photometric augmentation moved there) or scoped in the sentence of its claim.
  (5) Methods subsection "Use of AI Tools" removed; the use of Claude (Anthropic) is stated once, in the Acknowledgements
  (IEEE: Acknowledgment) and on the title page, from one constant `AI_USE` in `build_paper.py`. Two new asserts guard
  wording (corrupted-ranking sentence: |rho| < 0.3; one best backbone on both parts in the conclusion and the table).
  check_claims.py fetched a newer version of ZIP (arXiv 2506.19955) that no longer contains the five-seed experiment and
  reports three seeds for an ablation; the sentence was changed to "repeated runs for part of its experiments only", true
  for both versions. verify_results.py: all checks passed. Pages: Springer 27 (was 25), IEEE 21 (was 20).

- 2026-12-09 20:25: text only. The AI-use statement now sits inside the Acknowledgements paragraph, worded like the authors' published JCP article (a thanks sentence, the tool, what it assisted with, and the authors' responsibility). No result changed.

- 2026-12-09 22:10 — Layout aligned with the course instructor's published articles (Sci Rep 15:42304; Information 17:133), on his request relayed by the authors. The introduction now ends with a paragraph that outlines the paper; Fig. 3 and Fig. 4 each get a paragraph that reads the figure (axes and key values, computed in the builder from the files the figures are drawn from); four detail tables (learning-rate grids on Part A and Part B, every run on Part B, failed runs under other normalization statistics) moved to Appendix A as Tables A2 to A5, with the reproducibility table as A1. Body tables 17 → 13. No result, method or decision changed; verify_results.py passes. Report: section 1.5 "Organization of the Report" added.

- 2026-12-20 20:15 — Second round for the course instructor (he compared the texts with his own articles and asked for fuller opening sections). Text only, no experiment or result changed; verify_results.py passes. Paper: the introduction now has five paragraphs (crowd safety and the Hajj, the development of counting methods, edge deployment, lightweight and distilled counters, evaluation practice in machine learning) and a second problem-statement paragraph; related work gained earlier regression and density methods, recent methods and surveys, distillation and edge counters, a new subsection "Efficient Networks and Edge Deployment", reproducibility studies, and the vision work on the Hajj; the summary table has three more rows; Methodology gained a paragraph on the design idea of each backbone; the conclusion gained a future-work paragraph. 35 references were added (72 -> 107 cited); each was matched to its Crossref, arXiv or NeurIPS record by verify_refs.py, and every sentence about them rests on the abstract stored in paper/abstracts_round2.txt. The pilgrim total (1,673,230 in 1446H) is from the GASTAT Hajj statistics publication 2025. Springer layout: 30 pages; IEEE layout: 25. Presentation: four slides added (objectives and research questions, literature review and gap, objectives and findings, conclusion and future work); 21 slides. Graduation report: the same additions in Chapters 1 and 2; cover title set back to the template's "Master's Graduation Research Preliminary Report"; 95 pages.

- 2026-12-20 20:45 — Text only, on the researcher's request after a section-by-section length comparison with the instructor's articles: 1.2 gained the research aim and a sentence linking the objectives to the open questions; 2.4 (Generalization and Robustness) gained earlier cross-scene and synthetic-data work and a distribution-shift study (2 references added: gcc2019, hendrycks2021, both matched to Crossref, abstracts in paper/abstracts_round2.txt); 3.5 gained the reasons for the choice of the Bayesian loss. 109 references cited. No result changed; verify_results.py passes.

- 2026-12-20 21:10 — Presentation shortened on the researcher's request: 15 slides instead of 21 (build_deck_v2.py, DROP): the results on the checkpoint rule and on corruptions, the separate repair slide, the practices slide and the two backup slides are left out; the repair is folded into the slide on the silent failures, and the dropped points remain in the slides on the objectives and findings and on the conclusion. 28 clicks, about 9.5 minutes at 90 words a minute.

- 2026-12-22 — Conference version for IEEE IntelliSecAI 2027 (PMU, Al-Khobar; online presentation), decided by the researcher. paper/build_conf.py builds a 5-page A4 IEEE two-column paper (Crowd_Density_IntelliSecAI2027.docx/.pdf) from the same summary.json through the helpers of the journal builder; two assertions corrected draft sentences before they were kept (not every model was faster after 8-bit quantization: the text gives the count; the failed runs' per-image-statistics scores were checked against their sibling seeds). No new experiment; no result changed. The journal manuscript must not be submitted while the conference paper is under review.

- 2026-12-23 — Conference paper revised on the course instructor's review (the CFP requires clear objectives, significance, methods and specific results with key equations): explicit problem statement with three reasons, objectives O1–O4, a significance paragraph, the specific results tied to each objective, and an expanded method (problem formulation, training objective, protocol, evaluation) with five numbered equations (count, expected count, Bayesian loss, MAE, RD), the statistics, the failure definition and the repair procedure. Now 6 A4 pages (the limit). No result changed; verify_results passes.

- 2026-12-23 (2) — The instructor annotated the PDF with 16 comments; all addressed in paper/build_conf.py: abstract rewritten in short sentences (problem → method → results, 250 words; "poor learning rate" → "the least suitable of the six tested rates"); problem as three numbered reasons R1–R3 (R2 stated as a problem of evaluation practice, not of one dataset); objectives O1–O4 each tied to the reason it answers; "first comparison"/novelty claims removed; code URL moved to the method as reference [54]; Fig. 1 referenced and tied to the text (top/bottom); failed-run detection and repair moved to its own subsection III-F with its purpose stated; accuracy paragraph and conclusion (problem → solution → results) rewritten; acknowledgment reduced to the one-sentence AI disclosure IEEE requires (the instructor may ask to drop it). Still 6 pages; verify_results passes.

- 2026-12-24 — Instructor's second annotated PDF (21 comments) addressed in paper/build_conf.py: abstract sentences split; "backbone" defined in the introduction; the 507 ms example explained (about 2 frames per second) and tied to the need for a lightweight backbone; R1–R3 labels removed (First/Second/Third); the deployment claim now cites MobileCount and LCDnet; objectives paragraph opens "To address this problem", "faults" → "limitations", the "Section III describes…" line deleted; significance rewritten as "The results of this research will help…"; results bullets labelled O1–O4; Method opens by explaining Fig. 1 before its parts are used; new subsection A. Datasets (all counts from summary.json) and a paragraph on the four criteria for choosing the eight backbones (EfficientFormer excluded: fixed input size); the contradiction on which tests apply to which models fixed; Table I, Table II and Fig. 2 are each described before their content is used. To stay at 6 pages: related work trimmed (one survey clause, one reference on test-time statistics), conclusion tightened, Fig. 1 narrowed. No result changed; verify_results passes.

- 2026-12-24 (2) — Reference check asked for by the instructor (paper/build_ref_audit.py -> 7_CONFERENCE_IntelliSecAI2027/Reference_Check): all 54 references exist; 47 peer reviewed, 3 preprints (ASFNet, C3 report, HAJJv2-CrowdCount), 4 non-papers. Statements corrected because the source did not support them: FastViT-T8 has no self-attention (RepMixer in all four stages); ASFNet, FFNet and ZIP do not each change the backbone together with the head (they vary it under their own head; head and recipe differ between the works); ZIP does report a spread over three runs in an ablation, so "single training runs" is limited to ASFNet and FFNet; Kapoor and Narayanan cited for leakage, not for seed variation; Dodge et al. for the tuning computation; the C3 paper does not validate on the test set, its public code does (repository now cited); FFNet reports no speed; HAJJv2 frames split into 167 test and 216 training frames. Records: ZIP -> IEEE TIP 35 (2026) 11982–11997; CrowdCC -> accepted, WACV 2027. AI disclosure corrected: the shortened sentence of 2026-12-23 had dropped the drafting of the text; it now names drafting, software and checks. 6 pages; verify_results passes.

- 2026-12-24 (3) — The corrections of the reference check carried over to the journal paper, both versions of the report and the slides (researcher's request): FastViT-T8 no longer described as using self-attention (the four hybrids "combine convolutional and transformer designs"); head, recipe and hardware change between published counters, not inside each; ZIP scales from three sizes of MobileNetV4 to CLIP-ConvNeXt-Base; the C3 statement points to the README of its code; "often chosen on the test set" and "rarely tested" removed from the report; choosing on the test set "breaks the separation of development and test data" instead of being listed as one of the leakage types of Kapoor and Narayanan; ZIP cited in IEEE TIP 35 (2026), CrowdCC in WACV 2027. refs_records.json has the Crossref record of ZIP. Backups in paper/_backup_before_refcheck_2026_12_24. verify_refs 110 / 0 mismatches; verify_results passes; report number check passes; decks 15 slides, 28 clicks, 0 mismatches. No result changed.

- 2026-12-24 (4) — The conference version was submitted to IEEE IntelliSecAI 2027 (three authors; file sha256 3b585225324de178…). A text-similarity check before the submission found no copied sentence. No analysis or result changed. The journal version is not to be submitted while the conference paper is under review.
