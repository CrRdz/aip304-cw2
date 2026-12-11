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

On 11 December 2026 the experiment-ordered notebook completed all 54 code cells on the local Mac. It verified the original A800 assets, recalculated all five methods' test metrics from 853 per-image predictions, regenerated the seven analysis CSVs and measured LaTeX tables, and compiled the five-page report. The CSVs and measured LaTeX tables matched the archived versions byte for byte. The notebook's single-image prediction used the selected A800 checkpoint on Apple MPS.

A second Run All used demo mode in a separate workspace containing the public dataset archive and ImageNet weights, with no project source, coursework checkpoints or prior results. It trained all four variants for one epoch, evaluated all five methods and ran live inference. It used 172 training, 86 validation and 86 test photographs. Both runs saved the inline plots and completed without cell errors. Execution on hosted Colab or Kaggle remains unverified.

The two-file release was also tested in a fresh local kernel. The working directory contained the notebook, the companion ZIP and a cached copy of the public PlantSeg archive. Setup restored four checkpoints from the ZIP and their SHA-256 checksums matched the A800 selection record. All 54 code cells completed, the selected model reproduced 69.04% test macro-F1, and live inference returned apple black rot as the top prediction. The seven CSV tables and measured LaTeX values matched the archived results byte for byte.

## Required human completion

Names, student identifiers and actual contributions remain blank as requested. The required <=3-minute video must still be recorded by the member(s), with their faces visible during narration. The video script is ready; it is not a completed video. No course-platform submission was made.
