"""Author the held-out evaluation, error analysis and live inference sections."""


def add_evaluation(nb):
    nb.md("""## Final test evaluation

Validation has fixed one checkpoint per CNN and the model used for inference.
For a fresh run, the evaluation function loads each frozen checkpoint, predicts
the held-out images, and saves one prediction per image. The training-majority
baseline predicts the same label for every image.""")
    nb.source("experiment", "evaluate_test", hidden=True, title="Evaluate each frozen checkpoint on the test split")
    nb.md("""A replay opens the verified test summary. A fresh experiment runs the evaluator.
The printed image count and model name confirm the size of the test set and the choice made on validation.""")
    nb.code("""if USE_SAVED:
    final = json.loads((RESULTS / 'test_summary.json').read_text())
else:
    final = evaluate_test(dataset.manifest_path, dataset.image_root, RESULTS, CHECKPOINTS, device=DEVICE)

selected = selection['selected_model']
test_labels = final['class_names']
test_rows = manifest[manifest.partition.eq('test')]
if MODE == 'demo':
    test_rows = test_rows.groupby('class_id', sort=False).head(2)
assert final['selected_model'] == selected and final['n_test'] == len(test_rows)
print(f'Evaluating {len(test_rows):,} test images. Validation selected {NAMES[selected]}.')""")
    nb.md("""We match each saved prediction to its test image and recorded label, then recompute every
score in the table from those pairs. Macro-F1 weights all 43 classes equally, with zero for
undefined class scores. Accuracy weights each image equally. Balanced accuracy averages
recall across classes present in the test sample. An asterisk marks the validation-selected
model. The exported comparison leaves the majority baseline's checkpoint fields empty.""")
    nb.code("""scores = {}
test_predictions = {}
comparison_rows = []
for name in ORDER:
    predictions = pd.read_csv(RESULTS / name / 'test_predictions.csv', dtype={'confidence': str})
    np.testing.assert_array_equal(predictions.image_id, test_rows.image_id)
    np.testing.assert_array_equal(predictions.true_class_id, test_rows.class_id)
    metrics = classification_metrics(test_rows.class_id, predictions.predicted_class_id, test_labels)
    assert metrics == final['models'][name], f'Test predictions disagree with the frozen metrics for {name}'
    scores[name] = metrics
    test_predictions[name] = predictions
    training = selection['models'].get(name)
    comparison_rows.append({
        'model': name, 'selected': int(name == selected),
        'val_macro_f1': training['validation']['macro_f1'] if training else '',
        'test_macro_f1': metrics['macro_f1'], 'test_accuracy': metrics['accuracy'],
        'test_balanced_accuracy': metrics['balanced_accuracy'],
        'best_epoch': training['best_epoch'] if training else '',
        'training_seconds': training['training_seconds'] if training else 0,
        'cache_seconds': training['cache_seconds'] if training else 0,
    })
_save_table(FIGURES / 'model_comparison.csv', comparison_rows)

comparison = pd.DataFrame(comparison_rows).set_index('model')
metric_labels = {'val_macro_f1': 'Validation macro-F1', 'test_macro_f1': 'Test macro-F1',
                 'test_accuracy': 'Test accuracy', 'test_balanced_accuracy': 'Test balanced accuracy'}
display_scores = comparison[list(metric_labels)].copy()
display_scores.loc['majority', 'val_macro_f1'] = baseline_val['macro_f1']
display_scores.index = [NAMES[name] + (' *' if name == selected else '') for name in display_scores.index]
display(display_scores.rename(columns=metric_labels).map(lambda value: f'{value:.2%}'))""")
    nb.md("""### What changed when we unfroze stage 4, weighted the loss, or augmented the images?

Each row below changes one training decision relative to its reference.
Differences are in percentage points. Comparing validation and test shows whether
the direction of a change carried over to the held-out images. Each estimate comes
from one seed and one split.""")
    nb.code("""changes = []
for reference, variant in [('frozen', 'finetune'), ('finetune', 'weighted'), ('finetune', 'augmented')]:
    changes.append({
        'reference': reference, 'variant': variant,
        'val_macro_f1_difference': comparison.at[variant, 'val_macro_f1'] - comparison.at[reference, 'val_macro_f1'],
        'test_macro_f1_difference': comparison.at[variant, 'test_macro_f1'] - comparison.at[reference, 'test_macro_f1'],
    })
_save_table(FIGURES / 'controlled_differences.csv', changes)
differences = pd.DataFrame(changes).rename(columns={
    'reference': 'Reference', 'variant': 'Variant',
    'val_macro_f1_difference': 'Validation Δ (pp)', 'test_macro_f1_difference': 'Test Δ (pp)',
})
for column in ('Variant', 'Reference'):
    differences[column] = differences[column].map(NAMES)
differences = 100 * differences.set_index(['Variant', 'Reference'])
display(differences.map(lambda delta: f'{delta:+.2f}'))
validation_delta, test_delta = differences['Validation Δ (pp)'], differences['Test Δ (pp)']
agreement = (np.sign(validation_delta) == np.sign(test_delta)).sum()
print(f'{agreement} of {len(differences)} comparisons had the same direction on validation and test.')
for (variant, reference), row in differences[validation_delta * test_delta < 0].iterrows():
    print(f"{variant} vs {reference} reversed direction: {row['Validation Δ (pp)']:+.2f} points "
          f"on validation and {row['Test Δ (pp)']:+.2f} on test.")""")

    nb.md("""### Support-quartile decomposition and host vs. disease accuracy

Grouping the 43 classes into Rare, Medium, and Common training-support quartiles shows
where each intervention helps or fails, while contrasting host-level accuracy against
exact class accuracy decomposes errors into within-host vs. cross-host mistakes. This
cell regenerates **Figure 3** (`support_and_hosts.png`), `support_strata.csv`, and
`host_performance.csv`.""")
    nb.code(nb.get_source("presentation", "plot_support_and_hosts") + "\n\n" + """chosen_predictions = test_predictions[selected]
per_class_by_model = {name: scores[name]['per_class'] for name in ORDER[1:]}
train_support = counts.sort_values('class_id')['train'].to_numpy()
fig, host_stats = plot_support_and_hosts(
    per_class_by_model,
    train_support,
    chosen_predictions.astype(str).to_dict('records'),
    manifest.to_dict('records'),
)
save_figure(fig, 'support_and_hosts.png')
_save_table(FIGURES / 'host_performance.csv', host_stats)

strata_rows = []
for key, label, mask in _support_strata(train_support):
    entry = {'stratum': key, 'label': label, 'num_classes': int(mask.sum())}
    for name in ORDER[1:]:
        f1_vals = np.array([float(r['f1']) for r in per_class_by_model[name]])
        entry[name] = float(f1_vals[mask].mean())
    strata_rows.append(entry)
_save_table(FIGURES / 'support_strata.csv', strata_rows)
strata_df = pd.DataFrame(strata_rows).set_index('label')[['num_classes', *ORDER[1:]]].rename(columns={'num_classes': 'Classes', **NAMES})
for m in ORDER[1:]:
    strata_df[NAMES[m]] = strata_df[NAMES[m]].map(lambda v: f'{v:.2%}')
display(strata_df)
plt.show()""")
    nb.md("""### Which labels did the selected model confuse?

The five most frequent true-to-predicted label pairs show where errors accumulate.
The count above the table tells us how often a wrong disease label still identified the correct host.""")
    nb.code("""mistakes = chosen_predictions[chosen_predictions.true_class_id.ne(chosen_predictions.predicted_class_id)]
class_hosts = manifest.drop_duplicates('class_name').set_index('class_name').host
same_host = mistakes.true_class_name.map(class_hosts).eq(mistakes.predicted_class_name.map(class_hosts))
print(f'{len(mistakes)} of {len(chosen_predictions)} images were misclassified. '
      f'{int(same_host.sum())} of those errors retained the correct host.')
error_pairs = (mistakes.groupby(['true_class_name', 'predicted_class_name']).size()
               .rename('count').reset_index()
               .rename(columns={'true_class_name': 'true_class', 'predicted_class_name': 'predicted_class'})
               .sort_values(['count', 'true_class', 'predicted_class'],
                            ascending=[False, True, True]))
error_pairs.to_csv(FIGURES / 'confusion_pairs.csv', index=False, lineterminator='\\r\\n')
display(error_pairs.head(5).reset_index(drop=True))""")
    nb.md("""Expand the table to inspect precision, recall and F1 for each disease. Support gives
the number of test images behind each row. Change `detail_model` to inspect another classifier.""")
    nb.code("""from IPython.display import HTML

detail_model = selected  # Other options: 'majority', 'frozen', 'finetune', 'weighted', 'augmented'.
per_class = pd.DataFrame(scores[detail_model]['per_class']).set_index('class_name')
columns = ['precision', 'recall', 'f1', 'support']
formats = {key: '{:.1%}'.format for key in ['precision', 'recall', 'f1']}
display(HTML(f'<details><summary>Class-level test results · {NAMES[detail_model]} '
             f'({len(per_class)} classes)</summary>'
             + per_class[columns].to_html(formatters=formats) + '</details>'))""")
    nb.md("""Read each row of the full 43×43 confusion matrix from its true label to the predicted
labels along the horizontal axis. Colour intensity shows row recall / error percentage
with integer counts inside every non-zero cell.""")
    nb.code(nb.get_source("presentation", "plot_confusion_matrix") + "\n\n" + """matrix = np.asarray(scores[selected]['confusion_matrix'])
matrix_table = pd.DataFrame(matrix, index=test_labels, columns=test_labels)
matrix_table.to_csv(FIGURES / 'confusion_matrix.csv', index_label='true_class', lineterminator='\\r\\n')
fig = plot_confusion_matrix(matrix, test_labels, selected, len(test_rows))
save_figure(fig, 'confusion_matrix.png')
plt.show()""")
    nb.md("""Aggregating the matrix to the 9 plant hosts alongside the top-10 highest-error disease
classes regenerates **Figure 4** (`confusion_focus.png`) and `host_confusion.csv`.""")
    nb.code(nb.get_source("presentation", "plot_confusion_focus") + "\n\n" + """fig, hcm, host_names = plot_confusion_focus(
    matrix,
    test_labels,
    chosen_predictions.astype(str).to_dict('records'),
    manifest.to_dict('records'),
)
save_figure(fig, 'confusion_focus.png')
pd.DataFrame(hcm, index=host_names, columns=host_names).to_csv(
    FIGURES / 'host_confusion.csv', index_label='true_host', lineterminator='\\r\\n'
)
plt.show()""")
    nb.md("""### Inspect correct and incorrect predictions and softmax calibration

Within each outcome, sort by image ID and take two examples across distinct hosts. Pairing
the four deterministic prediction cards (with top-2 softmax probabilities) alongside the
test-wide maximum-softmax calibration distribution regenerates **Figure 5**
(`prediction_gallery.png`) and `gallery_examples.csv`.""")
    nb.code(nb.get_source("presentation", "plot_prediction_gallery") + "\n\n" + """gallery_groups = []
for correct in (1, 0):
    candidates = chosen_predictions[chosen_predictions.correct.eq(correct)].sort_values('image_id')
    first_per_host = candidates.loc[~candidates.true_class_name.map(class_hosts).duplicated()]
    gallery_groups.append(pd.concat([first_per_host, candidates]).drop_duplicates('image_id').head(2))

examples = pd.concat(gallery_groups).astype(str).to_dict('records')
_save_table(FIGURES / 'gallery_examples.csv', examples)
logits_path = RESULTS / selected / 'test_logits.npz'
logits_npz = np.load(logits_path) if logits_path.is_file() else None
fig = plot_prediction_gallery(
    examples,
    dataset.image_root,
    all_predictions=chosen_predictions.astype(str).to_dict('records'),
    logits_npz=logits_npz,
    class_names=test_labels,
    manifest=manifest.to_dict('records'),
)
save_figure(fig, 'prediction_gallery.png')
plt.show()""")
    nb.md("""### Post-hoc residual overlap sensitivity audit

To verify robustness against resized or recompressed near-duplicates and shared source URLs
that bypass exact SHA-256 deduplication, we evaluate the frozen test predictions after
excluding (1) perceptual 8×8 DCT near-duplicates (Hamming ≤ 6, RGB MAD ≤ 5/255) and
(2) test images sharing an HTTP(S) source URL with training metadata. This cell regenerates
Table 6 (`sensitivity_audit.csv`) without retraining or changing model selection.""")
    nb.code(nb.get_source("presentation", "_compute_sensitivity_audit") + "\n\n" + """if MODE == 'full':
    sens_meta = _compute_sensitivity_audit(
        manifest.to_dict('records'),
        dataset.image_root,
        RESULTS,
        len(test_labels),
    )
    _save_table(FIGURES / 'sensitivity_audit.csv', sens_meta['cohorts'])
    print(f"Perceptual near-duplicates: {sens_meta['train_test_pairs']} train–test pairs "
          f"({sens_meta['unique_test_match_train']} test images, {sens_meta['unique_test_conflict_train']} label conflicts); "
          f"{sens_meta['unique_test_match_any']} test images matching train/val.")
    print(f"Shared HTTP(S) train source URLs: {sens_meta['unique_test_url_overlap']} test images.")
    sens_df = pd.DataFrame(sens_meta['cohorts']).set_index('cohort')[['n_test', *ORDER[1:]]].rename(columns={'n_test': 'n', **NAMES})
    for m in ORDER[1:]:
        sens_df[NAMES[m]] = sens_df[NAMES[m]].map(lambda v: f'{v:.2%}')
    display(sens_df)
else:
    print('Post-hoc full-cohort sensitivity audit runs in MODE = "full".')""")

    nb.md("""## Try the selected model on one image

The predictor restores the weights and class order from the selected checkpoint.
It applies the evaluation transform to the RGB pixels, runs a forward pass, and
returns the five highest softmax scores among the 43 known labels.""")
    nb.source("model", "load_predictor", "predict_image")
    nb.md("""This cell makes a live prediction on the current device. The default photograph is the
first retained test image, so its recorded label can be compared with the top prediction.
Set `custom_image` to try your own photograph. Even an unrelated image receives a label from this closed set.""")
    nb.code("""custom_image = None  # Example: Path('my-leaf.jpg')
sample = test_rows.iloc[0]
image_path = Path(custom_image) if custom_image is not None else dataset.image_root / sample.path
model, class_names, inference_device = load_predictor(CHECKPOINTS / f'{selected}.pt', DEVICE)
image_size = json.loads((RESULTS / 'protocol.json').read_text())['image_size']
top_five = predict_image(image_path, model, class_names, inference_device, image_size=image_size)

preview = read_rgb(image_path)
preview.thumbnail((460, 360))
display(preview)
print(f'Checkpoint: {NAMES[selected]} | Live inference device: {inference_device}')
if custom_image is None:
    print('Recorded label:', sample.class_name)
display(pd.DataFrame(top_five)[['class_name', 'probability']].rename(columns={'probability': 'Softmax score'}))""")
