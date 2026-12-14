# AIP304 CW2 · Plant disease recognition

Group 75 studied how fine-tuning, class weighting and mild augmentation affect ResNet-18 on 43 host–disease classes from PlantSeg v7. Validation macro-F1 selected fine-tuning with augmentation at epoch 8. On 853 test images it reached **69.04% macro-F1** and **73.51% accuracy**.

[Notebook](submission/Group_75.ipynb) · [Report](submission/Group_75.pdf) · [Submission files](submission/) · [Verification record](docs/verification.md)

## Reproduce the recorded experiment

Open the [executed notebook](submission/Group_75.ipynb) in Google Colab with Python 3.12 or later and select **Runtime → Run all**. The default settings use a CPU or GPU to verify the recorded A800 run, recompute metrics from saved predictions, regenerate plots and run single-image inference.

The notebook downloads PlantSeg v7 (1.1 GB) and the checkpoint archive (167 MB) when needed. It verifies the files before use. If Drive limits downloads, follow the [manual download instructions](submission/README.md) and place the intact ZIP beside the notebook. No Drive mount is required.

For fresh training, set `RUN_SOURCE = 'train'` for eight epochs per CNN or `MODE = 'demo'` for a one-epoch demonstration. The notebook writes new runs under `notebook-runs/` and leaves the recorded results intact.

## Results

| Method | Validation macro-F1 | Test macro-F1 | Test accuracy | Test balanced accuracy |
|---|---:|---:|---:|---:|
| Majority | 0.31% | 0.33% | 7.62% | 2.33% |
| Frozen CNN | 56.22% | 54.65% | 60.14% | 54.86% |
| Fine-tuning | 67.84% | 64.68% | 70.69% | 64.48% |
| Fine-tuning + weights | 68.17% | 64.14% | 70.46% | 64.44% |
| Fine-tuning + augmentation | **68.45%** | **69.04%** | **73.51%** | **68.39%** |

The [data audit](data/manifests/data_audit.json) excluded 70 conflicting-label images and 60 lower-priority cross-split duplicates. The original partitions retained 2,906 training, 460 validation and 853 test images across nine hosts. No exact duplicates crossed the retained splits.

The [sensitivity analysis](figures/full/sensitivity_audit.csv) excluded 50 potential near-duplicates from the test set. Macro-F1 for the selected model fell to 67.90%, with the same ranking across all five methods. This single-seed comparison used seed 42, 224-pixel RGB inputs and batches of 32. Softmax scores are uncalibrated.

## Local checks and rebuilds

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/verify_submission.py
```

| Task | Command | Local output |
|---|---|---|
| Create a working notebook | `python scripts/build_notebook.py` | `notebooks/aip304-cw2.ipynb` |
| Run that working copy | `python scripts/execute_notebook.py` | Cell outputs and `notebook-runs/` |
| Compile the saved figures and tables with pdfLaTeX and BibTeX | `python scripts/build_report.py --compile-only` | `reports/aip304-cw2-report.pdf` |
| Rebuild the six slides and presenter notes | `python scripts/build_presentation.py` | `reports/aip304-cw2-slides.pptx` |

To regenerate the measured tables and plots from the original images, run `python src/aip304/data.py --download --output data/manifests` and then `python scripts/build_report.py --source-only`. This refreshes `figures/full/` and `reports/latex/generated/`. Omit `--source-only` to also compile a PDF. The final submission stays separate from these builds.

## Repository layout

- [submission/](submission/) holds the final files and their checksums. Keep the repository private because the coursework includes student identifiers.
- [src/aip304/](src/aip304/), [scripts/](scripts/) and [tests/](tests/) contain the experiment implementation, build tools and checks.
- [data/manifests/](data/manifests/) records labels, original partitions, licences and hashes. [PlantSeg v7](https://zenodo.org/records/17719108) is licensed under CC BY-NC 4.0.
- [artifacts/results/full/](artifacts/results/full/) records the A800 protocol, model selection, histories and predictions.
- [figures/full/](figures/full/) holds the plots and tables used by the [LaTeX report](reports/latex/main.tex) and slides.
- [docs/](docs/) contains the task sheet, experiment plan, audits and [recording script](docs/video-script.md). The timed [subtitles](reports/Group_75.srt) accompany the recording.

## References

- Wei et al. (2026), [PlantSeg data descriptor](https://doi.org/10.1038/s41597-025-06513-4).
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- Chilamkurthy (2025), [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
