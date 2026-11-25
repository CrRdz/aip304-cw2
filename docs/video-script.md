# Coursework video: recording plan (target 2 minutes 45 seconds)

Record a real presenter with their face visible during narration, using a webcam overlay if preferred. Every team member must appear. The video is a remaining human deliverable; this script is not a substitute for it. Names and student identifiers are intentionally blank until supplied.

## Prepare the live demonstration

1. Open the executed submission notebook and run its inference demonstration with the selected full-experiment checkpoint. Use an actual RGB image. Show its true label only after the input is loaded; filenames and labels must not be model inputs.
2. Open `artifacts/results/full/selection.json` and `test_summary.json`. Use `selected_model`, its `best_epoch`, and its actual `macro_f1`, `accuracy` and `balanced_accuracy`. Do not use demonstration-mode results or the best test model instead of the validation-selected model.
3. Display `figures/full/model_comparison.csv` and the prediction output, enlarged enough to read in the recording. Scores are uncalibrated softmax values.
4. Use the notebook's displayed result values in the spoken lines below. Do not invent, round away or promise a gain that the experiment did not show.

## 0:00-0:20 - Identity and task

> Hello, my name is __________, student ID __________. This is AIP304 Coursework 2, Option 1. Our task is to classify a plant photograph into its host and disease category using only RGB pixels. We used the prescribed nine-host subset of PlantSeg version seven and kept the supplied training, validation and test partitions.

For a team, introduce each member and show each face; shorten later narration if necessary.

## 0:20-0:50 - Method and fair comparison

> Our baseline is an ImageNet-pretrained ResNet-18 with a frozen backbone. We compare fine-tuning the last residual stage, adding training-derived class weights, and adding mild image augmentation. We also include a majority-class baseline. These changes use the same data and fixed training budget. We selected the model and checkpoint using validation macro-F1 before examining test results.

Show the experiment table, then the line identifying the validation-selected model. Mention the recorded epoch budget displayed in `protocol.json`.

## 0:50-1:35 - Working inference

> I will now run the selected model on this image. The model receives resized RGB pixels, without the filename, host metadata or a lesion mask. The output is a predicted host-disease class and a softmax score.

Run the inference cell live. Point to the input, predicted class and score.

> The predicted class is [read the actual output]. The supplied label is [read the actual label]. This example is [correct / incorrect]. The score indicates the model's relative confidence; it is not a calibrated probability of a biological diagnosis.

If the example is wrong, keep it and explain it honestly. Do not edit the displayed result.

## 1:35-2:15 - One measured result

> The validation-selected configuration is [read `selected_model`]. On the held-out test set it achieved [read `100 * macro_f1`] percent macro-F1. Macro-F1 weights every class equally, which matters for this imbalanced dataset. Compared with [state the relevant controlled reference], the change in test macro-F1 is [read the signed difference in percentage points from `controlled_differences.csv`].

If the change is negative, say it reduced performance under this budget. If validation and test disagree, say so. State only one main comparison to keep the video clear.

## 2:15-2:45 - Limitation and conclusion

> This is a single-seed study with a limited training budget, so these differences do not establish statistical significance. The model always predicts one of the known classes and cannot reliably reject an unseen disease. Small lesions and variable backgrounds remain difficult. Our notebook regenerates the data audit, experiments, metrics and figures, and the report discloses AI assistance.

End the recording before 3:00.

## Final checks

- Duration is at most three minutes; presenter face remains visible during narration and every member appears.
- State Option 1 and identify the member(s), after filling the currently blank identity fields.
- Show genuinely executed inference, one measured result and one limitation.
- Keep the notebook, report and narration consistent with the same frozen full experiment.
- Check screen text and sound are readable/audible; do not record tokens or private account screens.
- Submit the actual video with the notebook and PDF; incomplete submissions receive zero under the task sheet.
