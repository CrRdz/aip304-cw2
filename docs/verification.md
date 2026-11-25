# Verification record

Date: 25 November 2026 (Asia/Shanghai).

## Hidden prompt-injection check

See `security-audit.md`: nine task-sheet pages were parsed and visually compared. No evidence of hidden prompt injection, active script or embedded payload was found. Original task-sheet checksum is recorded there.

## Dependencies and private repository

Git 2.54.0 and GitHub CLI 2.95.0 were available. The authenticated account was CrRdz. Repository `CrRdz/aip304-cw2` was created and its `isPrivate: true` setting was verified. The connector did not provide repository creation, so the installed GitHub CLI was used.

A project-local Python 3.12.16 virtual environment was created. Direct versions are in `requirements.txt`; full installed versions are in `requirements-lock.txt`. `pip check` reported no broken requirements. PyTorch 2.15.0 and torchvision 0.29.2 imported successfully, Apple MPS was available, and a forward/backward benchmark executed on the M4 GPU. Official ImageNet ResNet-18 weights were downloaded. No system Python environment was modified.

## Data, training and evaluation

- Official PlantSeg v7 archive verified against MD5 `9358a66dff88cdd15c4fe009763c40a3`.
- Full nine-host image readability and exact byte/pixel duplicate audit completed before training.
- Frozen manifest checksums independently verified; retained data have no cross-partition exact duplicates or conflicting-label identical images. All 43 classes occur in every partition.
- Twenty automated data/metric tests passed. Classification metrics were independently compared against scikit-learn, including absent-class and undefined-value cases. A separate miniature synthetic lifecycle smoke check exercised all four configurations, checkpoint loading, selection, test evaluation and safe reuse; synthetic results were not used in the report.
- Four actual full-data training runs completed, eight epochs each. Validation chose weighted fine-tuning at epoch 6. All five planned methods, including majority, were then evaluated on the same 853 test images. No further tuning was performed.
- Training implementation hashes and checkpoint hashes agree with the frozen protocol. The notebook's embedded source matches those files exactly.
- RGB-only checkpoint inference was separately verified on CPU; `inference-demo.json` records the actual result.

## Notebook and report

The standalone notebook executed all 14 code cells without errors on the local Python 3.12/MPS environment and saved outputs. This execution reused the completed runs after integrity checks, regenerated every report figure/table, compiled the LaTeX report and ran real inference. The earlier script execution performed the complete training and final testing. The notebook contains the same complete training code for from-scratch reproduction.

Independent review checked notebook setup, imports, embedded source, repeat-run working-directory handling and Python version requirements. An actual remote Colab or Kaggle runtime was not provisioned or tested. Exact cached-run reuse requires matching library build identifiers; otherwise use a clean full run, or load supplied checkpoints through `scripts/predict.py` for inference.

The report was migrated to editable LaTeX and BibTeX at the user's request. The final A4 PDF contains five pages and uses a 10pt single-column article layout. It compiles with the installed TeX Live 2026 pdfLaTeX and BibTeX, with shell escape disabled and no unresolved references or overfull boxes. All pages were rendered and inspected for text/image overflow and readability. Report numbers and table rows are regenerated from actual stored predictions and histories in `reports/latex/generated/results.tex`; the editable prose and references are in `main.tex` and `references.bib`. The source ZIP includes all report figures for standalone/Overleaf compilation. A TeX-free notebook runtime exports these sources instead of failing to generate figures; it does not claim to have compiled a PDF there. All checkpoint assets are bundled locally for access independent of the private GitHub repository.

## Required human completion

Names, student identifiers and actual contributions remain blank as requested. The required <=3-minute video must still be recorded by the member(s), with their faces visible during narration. The video script is ready; it is not a completed video. No course-platform submission was made.
