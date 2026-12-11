"""Author the held-out evaluation, inference and report-export notebook sections."""


def add_evaluation(nb):
    nb.md("""## Final test evaluation

Validation has fixed one checkpoint per CNN and the model used for inference.
For a fresh run, the evaluation function loads each frozen checkpoint, predicts
the held-out images, and saves one prediction per image. The training-majority
baseline predicts the same label for every image.""")
    nb.source("experiment", "evaluate_test", hidden=True, title="Evaluate each frozen checkpoint on the test split")
    nb.md("""The result tables and report plots use the same model names, ordering and colours across comparisons.""")
    nb.source("presentation", "NAMES", "ORDER", "COLOURS", hidden=True, title="Model names and colours")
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
recall across classes present in the test sample.""")
    nb.code("""scores = {}
test_predictions = {}
for name in ORDER:
    predictions = pd.read_csv(RESULTS / name / 'test_predictions.csv')
    np.testing.assert_array_equal(predictions.image_id, test_rows.image_id)
    np.testing.assert_array_equal(predictions.true_class_id, test_rows.class_id)
    metrics = classification_metrics(test_rows.class_id, predictions.predicted_class_id, test_labels)
    assert metrics == final['models'][name], f'Test predictions disagree with the frozen metrics for {name}'
    scores[name] = metrics
    test_predictions[name] = predictions

comparison = pd.DataFrame([
    {'Model': NAMES[name], 'Validation macro-F1': selection['models'][name]['validation']['macro_f1']
     if name in selection['models'] else baseline_val['macro_f1'],
     'Test macro-F1': scores[name]['macro_f1'], 'Test accuracy': scores[name]['accuracy'],
     'Test balanced accuracy': scores[name]['balanced_accuracy']}
    for name in ORDER
]).set_index('Model')
display(comparison.map(lambda value: f'{value:.2%}'))""")
    nb.md("""### What changed when we unfroze stage 4, weighted the loss, or augmented the images?

Each row below changes one training decision relative to its reference.
Differences are in percentage points. Comparing validation and test shows whether
the direction of a change carried over to the held-out images. Each estimate comes
from one seed and one split.""")
    nb.code("""changes = []
for reference, variant in [('frozen', 'finetune'), ('finetune', 'weighted'), ('finetune', 'augmented')]:
    baseline_scores = comparison.loc[NAMES[reference]]
    variant_scores = comparison.loc[NAMES[variant]]
    changes.append({
        'Variant': NAMES[variant], 'Reference': NAMES[reference],
        'Validation Δ (pp)': 100 * (variant_scores['Validation macro-F1'] - baseline_scores['Validation macro-F1']),
        'Test Δ (pp)': 100 * (variant_scores['Test macro-F1'] - baseline_scores['Test macro-F1']),
    })
differences = pd.DataFrame(changes).set_index(['Variant', 'Reference'])
display(differences.map(lambda delta: f'{delta:+.2f}'))
validation_delta, test_delta = differences['Validation Δ (pp)'], differences['Test Δ (pp)']
agreement = (np.sign(validation_delta) == np.sign(test_delta)).sum()
print(f'{agreement} of {len(differences)} comparisons had the same direction on validation and test.')
for (variant, reference), row in differences[validation_delta * test_delta < 0].iterrows():
    print(f"{variant} vs {reference} reversed direction: {row['Validation Δ (pp)']:+.2f} points "
          f"on validation and {row['Test Δ (pp)']:+.2f} on test.")""")

    nb.md("""### Which labels did the selected model confuse?

The five most frequent true-to-predicted label pairs show where errors accumulate.
The count above the table tells us how often a wrong disease label still identified the correct host.""")
    nb.code("""chosen_predictions = test_predictions[selected]
mistakes = chosen_predictions[chosen_predictions.true_class_id.ne(chosen_predictions.predicted_class_id)]
class_hosts = manifest.drop_duplicates('class_name').set_index('class_name').host
same_host = mistakes.true_class_name.map(class_hosts).eq(mistakes.predicted_class_name.map(class_hosts))
print(f'{len(mistakes)} of {len(chosen_predictions)} images were misclassified. '
      f'{int(same_host.sum())} of those errors retained the correct host.')
error_pairs = (mistakes.groupby(['true_class_name', 'predicted_class_name']).size()
               .rename('Images').reset_index()
               .sort_values(['Images', 'true_class_name', 'predicted_class_name'],
                            ascending=[False, True, True]))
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
    nb.md("""Read each row of the full confusion matrix from its true label to the predicted labels
along the horizontal axis. The diagonal counts correct predictions. Colour intensity shows
image counts, so common classes can produce darker cells.""")
    nb.code("""matrix = np.asarray(scores[selected]['confusion_matrix'])
fig, ax = plt.subplots(figsize=(12, 10))
heatmap = ax.imshow(matrix, cmap='Blues', interpolation='nearest')
ax.set_xticks(range(len(test_labels)), test_labels, rotation=90, fontsize=8)
ax.set_yticks(range(len(test_labels)), test_labels, fontsize=8)
ax.set(xlabel='Predicted class', ylabel='True class', title=f'{NAMES[selected]} · held-out images')
fig.colorbar(heatmap, ax=ax, label='Image count', shrink=0.7)
fig.tight_layout()
plt.show()""")
    nb.md("""### Inspect correct and incorrect predictions

Within each outcome, sort by image ID and take two examples, using different
hosts when available. This rule lets us inspect repeatable examples. The matrix
above shows the frequency of errors across the whole test sample.""")
    nb.code("""gallery_groups = []
for correct in (1, 0):
    candidates = chosen_predictions[chosen_predictions.correct.eq(correct)].sort_values('image_id')
    first_per_host = candidates.loc[~candidates.true_class_name.map(class_hosts).duplicated()]
    gallery_groups.append(pd.concat([first_per_host, candidates]).drop_duplicates('image_id').head(2))

fig, axes = plt.subplots(2, 2, figsize=(9, 7))
for row_axes, examples in zip(axes, gallery_groups):
    for ax in row_axes:
        ax.set_axis_off()
    for ax, item in zip(row_axes, examples.itertuples()):
        image = read_rgb(dataset.image_root / item.path)
        image.thumbnail((560, 380))
        ax.imshow(image)
        outcome = 'Correct' if item.correct else 'Error'
        ax.set_title(f'{outcome} · score {item.confidence:.3f}\\n'
                     f'True: {item.true_class_name}\\nPredicted: {item.predicted_class_name}', fontsize=10)
fig.tight_layout()
plt.show()""")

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

    nb.md("""## Appendix · Recreate the report figures, tables and editable source

The plotting functions use the frozen predictions, validation histories and audited
manifest to regenerate the report figures. They also export the underlying class
counts, confusion matrix and error pairs as tables.""")
    nb.source("presentation", "_json", "_csv", "_save_table", "_inputs", "_class_counts", "_finish",
              "generate_figures", hidden=True, title="Render the report plots and export source tables")
    nb.md("""The report builder inserts the measured values and examples into LaTeX tables and figure captions.
When a TeX installation is available, it also compiles the PDF and checks its page count.""")
    nb.source("presentation", "_tex", "_gallery_interpretation", "build_report", hidden=True, title="Generate the measured LaTeX tables and compile the report")
    templates = {name: (nb.root / "reports/latex" / name).read_text()
                 for name in ("main.tex", "references.bib")}
    nb.md("""The editable report text and its bibliography travel with the notebook so a fresh runtime can recreate the source files.""")
    nb.code(f"""latex_templates = {templates!r}""", hidden=True, title="Editable LaTeX and bibliography")
    nb.md("""Full mode writes the figures, tables and editable source ZIP to the paths printed below.
Open the ZIP in Overleaf, or use the locally compiled PDF when pdfLaTeX and BibTeX are available.
Demo mode ends after inference.""")
    nb.code("""if MODE == 'full':
    source_dir = REPORT_DIR / 'latex'
    source_dir.mkdir(parents=True, exist_ok=True)
    for name, contents in latex_templates.items():
        template_path = source_dir / name
        if not template_path.exists():
            template_path.write_text(contents)

    compile_pdf = bool(shutil.which('pdflatex') and shutil.which('bibtex'))
    report_path = build_report(dataset.manifest_path, dataset.image_root, RESULTS, FIGURES,
                               REPORT_DIR / 'aip304-cw2-report.pdf', compile_pdf=compile_pdf)
    source_zip = REPORT_DIR / 'aip304-cw2-latex.zip'
    with zipfile.ZipFile(source_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source_dir.rglob('*')):
            if path.is_file() and 'build' not in path.relative_to(source_dir).parts:
                archive.write(path, path.relative_to(source_dir))

    print('Report figures and analysis tables:', FIGURES.relative_to(ROOT))
    for path in (report_path, source_zip):
        print(path.relative_to(ROOT))
else:
    print('Short demonstration complete. Full mode generates the report and editable LaTeX source.')""")
