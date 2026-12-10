# Verification record

Coursework checks were recorded on 25 November 2026. The A800 run status was updated on 10 December 2026 (Asia/Shanghai).

## Hidden prompt-injection check

See `security-audit.md`: nine task-sheet pages were parsed and visually compared. No evidence of hidden prompt injection, active script or embedded payload was found. Original task-sheet checksum is recorded there.

## Dependencies and private repository

Git 2.54.0 and GitHub CLI 2.95.0 were available. The authenticated account was CrRdz. Repository `CrRdz/aip304-cw2` was created and its `isPrivate: true` setting was verified. The connector did not provide repository creation, so the installed GitHub CLI was used.

The project uses an isolated Python environment. Direct dependencies are in `requirements.txt`. The official ImageNet ResNet-18 weights were downloaded.

## Data, training and evaluation

- Official PlantSeg v7 archive verified against MD5 `9358a66dff88cdd15c4fe009763c40a3`.
- Full nine-host image readability and exact byte/pixel duplicate audit completed before training.
- Frozen manifest checksums independently verified; retained data have no cross-partition exact duplicates or conflicting-label identical images. All 43 classes occur in every partition.
- Twenty automated data/metric tests passed. Classification metrics were independently compared against scikit-learn, including absent-class and undefined-value cases. A separate synthetic smoke check exercised all four configurations, checkpoint loading, selection, test evaluation and safe reuse.

A800 experiment record. XJTLU SIP Slurm job `3320326` (partition `aiaca800`, elapsed 00:08:49, finished 2026-12-10T18:51:16) ran on NVIDIA A800 80GB PCIe with CUDA 12.6, PyTorch 2.7.1+cu126 and torchvision 0.22.1+cu126 using Python 3.12.13. Four CNN checkpoints each have eight recorded training epochs. The frozen protocol, manifest, selection and checkpoint hashes matched. Independent scoring of the saved per-image predictions confirmed the reported validation and test metrics. Validation macro-F1 selected Fine-tuning + augmentation at epoch 8 (68.45%). Test macro-F1 was 69.04% across 853 images and 43 classes. Training and validation across the four CNNs took 5.74 minutes, with 0.67 additional minutes for feature-cache preparation.

## Notebook and report

Independent review checked notebook setup, imports, embedded source, repeat-run working-directory handling and Python version requirements. Execution in a fresh remote Colab or Kaggle runtime remains unverified. Exact cached-run reuse requires matching library build identifiers.

A800 notebook and PDF. The saved notebook contains 14 executed code cells and no error outputs. Its recorded RGB inference on `apple_black_rot_143.jpg` used `cuda` and predicted apple black rot (softmax score 0.711). The report was compiled locally from the downloaded LaTeX tables and figures. The five-page PDF identifies the A800 and CUDA version. The packaged report, executed notebook, editable sources, frozen data manifests and four checkpoints were checked against their source files.

## Required human completion

Names, student identifiers and actual contributions remain blank as requested. The required <=3-minute video must still be recorded by the member(s), with their faces visible during narration. The video script is ready; it is not a completed video. No course-platform submission was made.
