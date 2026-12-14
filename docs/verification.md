# Verification record

## Data and tests

The initial review on 25 November 2026 covered all nine pages of the task sheet. `docs/security-audit.md` records the file checksum and the checks for hidden text and active content.

- The PlantSeg v7 archive matched MD5 `9358a66dff88cdd15c4fe009763c40a3`.
- The image audit checked readability, file hashes and decoded pixels. After exclusions, all 43 classes appeared in each split. No identical images crossed splits or carried conflicting labels. The frozen manifests in `data/manifests/` cover 4,219 photographs.
- Twenty data and metric tests passed, including comparisons with scikit-learn for missing classes and undefined metrics. A synthetic run exercised all four CNN variants, checkpoint loading, model selection and test evaluation.

## A800 experiment · 10 December 2026

XJTLU SIP Slurm job `3320326` ran for 8 minutes 49 seconds on partition `aiaca800`. It used an NVIDIA A800 80GB PCIe, Python 3.12.13, CUDA 12.6, PyTorch 2.7.1+cu126 and torchvision 0.22.1+cu126. The environment, protocol, selection record, training histories and per-image predictions are in `artifacts/results/full/`.

Each CNN trained for eight epochs. Feature caching took 0.67 minutes and training with validation took 5.74 minutes across the four models. Validation macro-F1 selected the augmented model at epoch 8 (68.45%). Independent scoring of the saved predictions confirmed the validation and test metrics. The protocol, manifest and checkpoint hashes matched the experiment records.

## Local reproduction · 11 December 2026

An earlier notebook build restored all four A800 checkpoints and reproduced the seven analysis CSVs and measured LaTeX tables byte for byte. Live inference ran on Apple MPS. A separate demo trained each CNN for one epoch without saved checkpoints, using 172 training, 86 validation and 86 test images.

## Final Colab replay · 13 December 2026

A fresh Google Colab CPU runtime started with only the notebook supplied. It downloaded and verified PlantSeg v7 and `reproduction-assets.zip` (four checkpoints and 17 experiment files). All 53 code cells completed in order with no errors and nine image outputs. The runtime used PyTorch 2.14.1+cpu and torchvision 0.29.1+cpu.

Scoring the recorded predictions for 853 test images reproduced 69.04% macro-F1, 73.51% accuracy and 68.39% balanced accuracy. Live CPU inference on the first test image returned apple black rot with a softmax score of 0.711317.

The code, Markdown, outputs and execution counts in `submission/Group_75.ipynb` match the Colab export. Only cell metadata changed to remove account and runtime identifiers. The local verification log is `.work/checkpoint-qa/colab-verification.txt`.

## Learning Mall · 13 December 2026

Learning Mall recorded the Group 75 report at 16:54, the video at 17:03 and the notebook at 18:55 (Asia/Shanghai). The notebook receipt showed **Submitted for grading**. The SHA-256 values in `submission/checksums.json` cover the local files. The archived PDF and video have not been compared byte for byte with copies from Learning Mall.
