# AIP304 CW2 — Plant disease recognition

Option 1: RGB classification of the prescribed nine-host PlantSeg v7 subset. The project compares a majority predictor, an ImageNet ResNet-18 frozen feature extractor, last-stage fine-tuning, class weighting and conservative augmentation. Both coursework options are eligible for 100 marks; Option 1 concentrates the work on controlled experiments and reproducibility.

## Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_experiment.py --report
```

The pinned dependencies require Python 3.12 or newer. The script downloads the official 1.1 GB archive, verifies its checksum, audits images, freezes the manifest, trains four models, selects using validation macro-F1, evaluates the frozen configurations and generates the report.

```bash
python scripts/run_experiment.py --mode demo
python -m pytest -q
python scripts/build_notebook.py
python scripts/execute_notebook.py
```

The report is authored in **LaTeX**, with editable prose in `reports/latex/main.tex` and references in `references.bib`. Install pdfLaTeX and BibTeX (TeX Live or TinyTeX), then run `python scripts/build_report.py` to regenerate it from the frozen results without training. On Colab/Kaggle, the notebook always exports the complete LaTeX source ZIP; it compiles the PDF when these TeX tools are available. Without them, upload `submission/aip304-cw2-latex.zip` to Overleaf and compile `main.tex`. `--source-only` exports measured inputs and figures without compiling. Edit the name, identifier and contribution fields directly in `main.tex`; generated numbers and tables remain linked to experiment outputs.

### Reproduce the A800 results from the notebook

Download `aip304-cw2.ipynb` and `reproduction-assets.zip` from the submission or release. Keep the ZIP intact.

- **Local Jupyter** · Put both files in the same folder, open the notebook there and select **Run All**.
- **Google Colab** · Open the notebook, use **Files → Upload** to put `reproduction-assets.zip` in `/content/`, then select **Runtime → Run all**.

With the default `MODE = 'full'` and `RUN_SOURCE = 'auto'`, the notebook reads the supplied ZIP, verifies the four A800 checkpoints, recalculates test metrics from the recorded predictions and uses the validation-selected model for live inference. The first run downloads the public PlantSeg dataset and the runtime can use the attached ZIP without a GitHub login.

Full mode also accepts previously extracted assets. If both the ZIP and the unpacked checkpoints are absent, it trains four CNNs in a new `notebook-runs/` directory. Set `RUN_SOURCE = 'train'` to request fresh training with the assets present, or `MODE = 'demo'` for a one-epoch demonstration using at most four training images per class. The notebook prints its installed package versions. The recorded training versions are in `requirements.txt` and `artifacts/results/full/environment.json`.

## Files

| Directory | Contents |
|---|---|
| `docs/` | Original task sheet, injection audit, experiment plan, video script |
| `src/aip304/` | Data audit, PyTorch models, experiments, figure/report generation |
| `tests/` | Data integrity and independently checked metric tests |
| `scripts/` | Reproduction, notebook construction/execution and packaging |
| `data/manifests/` | Frozen labels/splits, exact counts, hashes and exclusions |
| `data/raw/`, `data/extracted/` | Local dataset; excluded from Git |
| `artifacts/results/full/` | Output destination for the protocol, training histories and predictions |
| `artifacts/checkpoints/full/` | Output destination for model checkpoints, excluded from Git |
| `notebooks/` | Self-contained coursework notebook |
| `figures/full/`, `reports/` | Output destinations for figures, tables and the PDF report |
| `reports/latex/` | Editable main.tex, BibTeX references, generated result macros and report figures |
| `submission/` | Submission instructions and destination for packaged deliverables |
| `.work/`, `.venv/` | Ignored temporary files, feature cache and isolated environment |

## Protocol and evidence

- Dataset: [PlantSeg v7](https://zenodo.org/records/17719108), MD5 `9358a66dff88cdd15c4fe009763c40a3`. Preserve the original partitions and labels. Individual image source URLs/licences remain in the manifest; the dataset is CC BY-NC 4.0.
- The original nine-host subset has 4,349 images across 43 classes. Audit excludes 70 conflicting-label duplicate images and 60 lower-priority cross-partition duplicates, leaving 2,906 train / 460 validation / 853 test images; no unreadable files. All classes retain support in every split.
- Same-partition duplicates remain by the predeclared policy. The test partition has 853 filenames and 847 unique decoded RGB hashes. Near duplicates remain unresolved.
- Same seed 42, 224-pixel whole-frame inputs, batch 32 and eight epochs for each CNN. Selection uses validation macro-F1 only; test inference follows frozen selection. All planned models are reported, including negative changes.
- This is a single-seed modest-budget comparison. Numerical differences do not establish statistical significance. Softmax scores are uncalibrated; Option 1 has no unknown-disease rejection.

## A800 experiment

XJTLU SIP Slurm job `3320326` (partition `aiaca800`, elapsed 00:08:49, finished 2026-12-10T18:51:16) ran the full experiment on NVIDIA A800 80GB PCIe with CUDA 12.6, PyTorch 2.7.1+cu126 and torchvision 0.22.1+cu126. All five methods used the same 853 held-out test images.

| Method | Validation macro-F1 | Test macro-F1 | Test accuracy | Test balanced accuracy |
|---|---:|---:|---:|---:|
| Majority | — | 0.33% | 7.62% | 2.33% |
| Frozen CNN | 56.22% | 54.65% | 60.14% | 54.86% |
| Fine-tuning | 67.84% | 64.68% | 70.69% | 64.48% |
| Fine-tuning + weights | 68.17% | 64.14% | 70.46% | 64.44% |
| Fine-tuning + augmentation (selected) | 68.45% | 69.04% | 73.51% | 68.39% |

Validation macro-F1 selected Fine-tuning + augmentation at epoch 8 (68.45%). Training and validation across the four CNNs took 5.74 minutes, with 0.67 additional minutes for feature-cache preparation.

## Before submission

Fill student names, identifiers and actual contributions in the notebook and report. Record a video of at most three minutes with every member's face visible during narration and show inference with the selected checkpoint. Follow `docs/video-script.md`. Submit the notebook, PDF and video together. If checkpoints are used for rapid reproduction, include the assets and loading instructions so the marker can access them. No course-platform submission has been made.

AI assistance is disclosed in the notebook and report. Review and understand the code, results and claims before submission.

## References

- Wei et al. (2026), [PlantSeg data descriptor](https://doi.org/10.1038/s41597-025-06513-4).
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- Chilamkurthy (2025), [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
