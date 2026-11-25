# Frozen experiment plan — Option 1

Option 1 and Option 2 are each eligible for 100 marks. Option 1 was selected to concentrate effort on controlled comparisons, reproducibility and interpretation. Student names and identifiers are intentionally left blank at the user's request.

Use only PlantSeg v7, Zenodo record 17719108, and the nine prescribed hosts. Preserve official partitions; freeze an audited manifest before training. No dataset filenames or host metadata are model inputs. Duplicate exclusions are determined before modelling.

Primary selection metric: validation macro-F1 over the fixed class list, with undefined class metrics set to zero. Pick each configuration's checkpoint by its highest validation macro-F1, breaking ties in favour of the earliest epoch. Select the final configuration by the same metric. Evaluate every planned configuration on test only after all training and configuration selection finish.

Controlled comparisons use an ImageNet-initialised ResNet-18 (`IMAGENET1K_V1`) and a fresh classification head, seed 42, 224 x 224 inputs, batch size 32 and 8 epochs. AdamW uses a head learning rate of 0.001, a final residual-stage learning rate of 0.0001, and weight decay 0.0001. Baseline: frozen backbone. Change 1: fine-tune the last residual stage. Change 2: add training-derived inverse-square-root class weights to that fine-tuned configuration. A further comparison adds conservative augmentation to the unweighted fine-tuned configuration: horizontal flips (p=0.5), brightness/contrast/saturation jitter of 0.1 and hue jitter of 0.02. Each change is compared to its immediate unmodified reference. A majority-class predictor uses training counts only.

Frozen stages stay in evaluation mode, including BatchNorm. Deterministic outputs of the common first three residual stages may be cached in float32 for the three configurations without augmentation; this changes compute cost, not supervision or the number of optimisation steps. Augmented images are encoded online. Feature caches are keyed to the manifest and preprocessing; validation features never receive augmentation.

Inputs are resized with the whole image retained and ImageNet normalisation; no crop can delete a lesion. Validation/test transforms are deterministic. Training never observes test metrics. Any runtime-driven changes must be logged before test evaluation. This small-budget, single-seed Option 1 study does not establish statistical significance; its main purpose is a transparent, reproducible controlled comparison.
