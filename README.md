# Lightweight backbones for crowd density estimation: code and results

Everything needed to repeat the experiments of the paper and to rebuild the paper and the slides from the result files.
The protocol was written down before the first model was trained: see `PROTOCOL.md`.

## Folders

| Folder | Content |
|---|---|
| `code/` | experiments: data preparation, training, tests, cost measurements, analysis, independent checks |
| `paper/` | builder of the IEEE-format paper (Word and PDF), reference list and its checks, literature and venue surveys |
| `slides/` | builder of the slide deck |
| `results/` | one folder per training set, backbone and seed with the settings, the validation history and the per-image predictions; `summary.json` holds every number that appears in the paper |
| `figures/` | figures of the paper, drawn from `results/` |
| `logs/` | output of every step |
| `data/`, `_data/`, `_env/` | prepared datasets, downloaded archives and pretrained weights (not part of the archive) |

## Data

The datasets are public and are downloaded from their authors' pages or, for JHU-CROWD++, a public mirror (`code/get_data.py`;
sources and terms in `paper/survey_datasets.md`). They are for academic, non-commercial use and are not redistributed here.
`code/prep.py <name>` unpacks an archive and converts it to one layout (`data/<name>/manifest.json`, original images, head points).
The validation images are 10% of the official training images, drawn once with seed 42 and listed in the manifest.

## Steps

```
python code/get_data.py                 download the archives
python code/prep.py sht mall cc50 qnrf jhu hajjv2
python code/check_data.py sha shb       sanity report and a contact sheet with the head points drawn
python code/selftest.py                 unit checks of the model, the loss and the corruptions (CPU)
python code/dry_pipeline.py             a few steps of the whole pipeline on the CPU (not an experiment)
python code/crowd_queue.py              all experiments of code/plan.py, one after another on one GPU
python code/health_check.py             flags runs that finished but left a broken model (run it while the queue works)
python code/analyze.py                  results/summary.json
python code/verify_results.py           independent recomputation of the reported numbers
python code/make_figures.py             figures
python paper/build_paper.py && python paper/finalize.py
python slides/build_slides.py
```

`code/py.cmd` and `code/launch_detached.py` run a script with the GPU Python environment named in `_env/python_path.txt`
(Python 3.14, PyTorch 2.14.1 with CUDA 13.0, timm 1.0.31, ONNX Runtime 1.31; all runs of the paper were made on one NVIDIA GeForce RTX 5080). The builders of the paper and the slides run with any Python that
has python-docx, python-pptx, PyMuPDF and pywin32 (Word and PowerPoint are needed for the PDF export).

## What a run stores

`results/<train set>/<backbone>/s<seed>/`:
- `run.json`: settings, training loss and validation error at every validation step;
- `last.pt`: weights after the last step, the ones every test uses (not in the archive); `best.pt`: weights of the step with the
  lowest validation error, kept for the selection analysis only (not in the archive);
- `pred_<target>.npz`: true and predicted count of every test image of a target dataset;
- `corrupt_<train set>.npz`: predicted counts for the 27 corrupted copies of the own test set;
- `trace_test.npz`: test predictions at every validation step. They are recorded for the analysis of selection bias only and
  never enter a decision;
- `bn_gap.json`, `bn_modes.json`: the dependence of the model on normalization statistics (`code/bn_gap.py`, `code/bn_modes.py`).

`results_laptop_2026_11/` holds the first, complete-up-to-Part-A run of the study on a laptop GPU (RTX 2050), kept as a record of
a repetition on other hardware; it enters no table. `logs/diag_fbn/` holds the diagnostic repetitions of the frozen-statistics
pilot.

## Checks

- `code/verify_results.py` recomputes the numbers of `summary.json` from the prediction files without using `analyze.py`, checks
  that every test used the weights after the last step, recomputes the collapsed runs, and lists byte-identical images shared by a training set and a test set.
- `paper/verify_refs.py` compares every reference with its Crossref, arXiv or OpenAlex record.
- The builders of the paper and the slides read every number from `summary.json`; assertions stop the build when a sentence no
  longer matches the numbers.
