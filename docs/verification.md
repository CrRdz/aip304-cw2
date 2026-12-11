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

A second Run All used demo mode in a separate workspace containing the public dataset archive and ImageNet weights, with no project source, coursework checkpoints or prior results. It trained all four variants for one epoch, evaluated all five methods and ran live inference. It used 172 training, 86 validation and 86 test photographs. Both runs saved the inline plots and completed without cell errors.

The v1.0.0 release was also tested in a fresh local kernel. The working directory contained the notebook, the companion ZIP and a cached copy of the public PlantSeg archive. Setup restored four checkpoints from the ZIP and their SHA-256 checksums matched the A800 selection record. All 54 code cells completed, the selected model reproduced 69.04% test macro-F1, and live inference returned apple black rot as the top prediction. The seven CSV tables and measured LaTeX values matched the archived results byte for byte.

The revised 50-cell notebook exports each plot and data table in the corresponding experimental step. Both the checkpoint replay and one-epoch training demo completed in separate local kernels. Replay regenerated all five PNGs identically to the earlier rendering on this Mac, reproduced the seven archived CSVs byte for byte and exported the five-row data audit table. The final code cell performed live inference.

The separate report occupies three A4 pages with a two-column body, three figures and five tables. Compiling the packaged LaTeX and BibTeX sources in a fresh directory reproduced the submitted PDF's text on all three pages. The rendered pages and the three author names and student IDs were checked.

## Hosted Colab replay on 11 December 2026

The 19:30 submission build ran to completion on a Google Colab CPU runtime with PyTorch 2.14.1+cpu and torchvision 0.29.1+cpu. Setup verified the four A800 checkpoints and the downloaded PlantSeg v7 archive. Scoring the recorded predictions for 853 test images gave 69.04% macro-F1, 73.51% accuracy and 68.39% balanced accuracy for the validation-selected augmented model. Live CPU inference on the first test image predicted apple black rot with probability 0.711317.

The subsequent 20:23 submission build contains 53 executed code cells with no saved error outputs. The hosted run above covers the earlier build. [Saved Colab run](https://colab.research.google.com/drive/1HKPDW_WcHSp7q5cR4iVzDv4dEOi_uHFj)

## Required human completion

The notebook and report identify all three team members. Each member's actual contributions and the required video still need to be supplied by the team. Every member must appear in the video, with the speaker's face visible during narration.
