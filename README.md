# AIP304 CW2 — Plant disease recognition

Option 1: RGB classification of the prescribed nine-host PlantSeg v7 subset. The project compares a majority predictor, an ImageNet ResNet-18 frozen feature extractor, last-stage fine-tuning, class weighting and conservative augmentation. Both coursework options are eligible for 100 marks; Option 1 concentrates the work on controlled experiments and reproducibility.

## Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_experiment.py --report
```

Python 3.12 or newer is required by the recorded dependency versions. The script downloads the fixed official 1.1 GB archive, verifies its checksum, audits images, freezes the manifest, trains four models, selects using validation macro-F1, evaluates the frozen configurations and generates the report. A GPU is recommended; CUDA and Apple MPS are detected automatically. The recorded experiment uses Apple M4 (8 GPU cores), 16 GB RAM. The runtime is recorded in the result JSON and report; the archive download depends on the network.

```bash
python scripts/run_experiment.py --mode demo
python -m pytest -q
python scripts/build_notebook.py
python scripts/execute_notebook.py
```

The report is authored in **LaTeX**, with editable prose in `reports/latex/main.tex` and references in `references.bib`. Install pdfLaTeX and BibTeX (TeX Live or TinyTeX), then run `python scripts/build_report.py` to regenerate it from the frozen results without training. On Colab/Kaggle, the notebook always exports the complete LaTeX source ZIP; it compiles the PDF when these TeX tools are available. Without them, upload `submission/aip304-cw2-latex.zip` to Overleaf and compile `main.tex`. `--source-only` exports measured inputs and figures without compiling. Edit the name, identifier and contribution fields directly in `main.tex`; generated numbers and tables remain linked to experiment outputs.

Demo uses at most four training images per class and one epoch, with separate output directories. It verifies the pipeline and does not produce formal coursework results. The notebook embeds all project code and can run independently in a fresh Colab/Kaggle Python environment with Internet enabled; it does not require access to this private repository. It includes a working RGB-only inference demonstration. The full notebook defaults to the complete experiment. Saved runs are reused only after validating their manifest, implementation, protocol and checkpoint hashes.

## Files

| Directory | Contents |
|---|---|
| `docs/` | Original task sheet, injection audit, experiment plan, video script |
| `src/aip304/` | Data audit, PyTorch models, experiments, figure/report generation |
| `tests/` | Data integrity and independently checked metric tests |
| `scripts/` | Reproduction, notebook construction/execution and packaging |
| `data/manifests/` | Frozen labels/splits, exact counts, hashes and exclusions |
| `data/raw/`, `data/extracted/` | Local dataset; excluded from Git |
| `artifacts/results/full/` | Formal protocol, training histories and predictions |
| `artifacts/checkpoints/full/` | Local model checkpoints; included in submission assets, excluded from Git |
| `notebooks/` | Self-contained notebook with actual executed outputs |
| `figures/full/`, `reports/` | Generated visualisations/tables and five-page LaTeX PDF |
| `reports/latex/` | Editable main.tex, BibTeX references, generated result macros and report figures |
| `submission/` | Collected deliverables and reproducibility assets |
| `.work/`, `.venv/` | Ignored temporary files, feature cache and isolated environment |

## Protocol and evidence

- Dataset: [PlantSeg v7](https://zenodo.org/records/17719108), MD5 `9358a66dff88cdd15c4fe009763c40a3`. Preserve the original partitions and labels. Individual image source URLs/licences remain in the manifest; the dataset is CC BY-NC 4.0.
- The original nine-host subset has 4,349 images across 43 classes. Audit excludes 70 conflicting-label duplicate images and 60 lower-priority cross-partition duplicates, leaving 2,906 train / 460 validation / 853 test images; no unreadable files. All classes retain support in every split.
- Same-partition duplicates remain by the predeclared policy. The test partition has 853 filenames and 847 unique decoded RGB hashes. Near duplicates remain unresolved.
- Same seed 42, 224-pixel whole-frame inputs, batch 32 and eight epochs for each CNN. Selection uses validation macro-F1 only; test inference follows frozen selection. All planned models are reported, including negative changes.
- This is a single-seed modest-budget comparison. Numerical differences do not establish statistical significance. Softmax scores are uncalibrated; Option 1 has no unknown-disease rejection.

## Recorded results

All five methods use the same 853 retained test images. The final model is selected by validation macro-F1, not by the test ranking.

| Method | Test macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Majority | 0.33% | 7.62% | 2.33% |
| Frozen CNN | 54.63% | 60.14% | 54.86% |
| Last-stage fine-tuning | 64.03% | 70.22% | 64.07% |
| Fine-tuning + weights **(selected)** | **64.48%** | **70.69%** | **64.77%** |
| Fine-tuning + augmentation | 68.52% | 73.27% | 67.96% |

The weighted model was selected at epoch 6 with validation macro-F1 68.76%. Augmentation ranked higher on test but lower on validation (67.63%); the frozen selection is retained. Fine-tuning improved test macro-F1 by 9.40 percentage points over the frozen baseline; weighting added 0.45 points over unweighted fine-tuning. These single-seed differences are descriptive. Training/validation took 15.2 minutes, with 0.5 minutes of feature-cache preparation on the recorded M4, excluding download, audit and final testing.

## Before submission

The notebook and report intentionally leave student names/identifiers and actual member contributions blank. Fill these accurately and record a video of at most three minutes with every member's face visible during narration. Follow `docs/video-script.md`; the script does not replace the required video. Submit notebook, PDF and video together. Include the supplied checkpoint assets or use full reproduction; a private GitHub link alone is not accessible to the marker. No submission to the course platform is performed by this project.

AI assistance is disclosed in the notebook and report. Review and understand the code, results and claims before submission.

## References

- Wei et al. (2026), [PlantSeg data descriptor](https://doi.org/10.1038/s41597-025-06513-4).
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- Chilamkurthy (2025), [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
