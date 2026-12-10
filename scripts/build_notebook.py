"""Build the self-contained submission notebook from reviewed source modules."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []
    md = lambda text: cells.append(nbf.v4.new_markdown_cell(text))
    code = lambda text: cells.append(nbf.v4.new_code_cell(text))
    md("""# AIP304 Coursework 2 — Plant disease recognition in the wild
## Option 1: controlled transfer-learning comparisons
**Student name(s):** ____________________\x20\x20
**Student ID(s):** ____________________

We classify RGB photographs into 43 host–disease categories from the nine prescribed
PlantSeg v7 hosts. The primary metric is macro-F1. We compare a training-majority
rule, a frozen ImageNet ResNet-18, last-stage fine-tuning, class weighting, and mild
augmentation. The test set is used only after validation has selected every checkpoint
and the final configuration.

This notebook includes the full implementation; no private repository, local path,
credential or external source-code download is required. All dataset access is from
the fixed public Zenodo v7 record and weights come from torchvision's official source.

**Modes:** `full` uses all audited images and eight epochs per CNN; `demo` uses at most
four training and two evaluation images per class and one epoch. Demo output is isolated
and is not formal coursework evidence. The data download is approximately 1.1 GB in
both modes. Select a GPU runtime in Colab/Kaggle and enable Internet access. Uploading
the supplied checkpoint/results assets into the working directory enables verified
reuse and fast inference. Full training is always available without those assets.
""")
    code("""from pathlib import Path
import os, sys, json, subprocess, importlib.metadata

assert sys.version_info >= (3, 12), 'Select a Python 3.12+ runtime for the recorded dependencies.'
is_workspace = any((Path.cwd() / name).exists() for name in ['pyproject.toml', '.aip304-cw2-workspace'])
ROOT = Path.cwd() if is_workspace else Path.cwd() / 'aip304-cw2'
ROOT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
Path('.aip304-cw2-workspace').touch()
for directory in ['src/aip304', 'data/raw', 'data/manifests', 'data/extracted',
                  'artifacts/results', 'artifacts/checkpoints', 'reports', 'figures', '.work']:
    Path(directory).mkdir(parents=True, exist_ok=True)
os.environ['TORCH_HOME'] = str(ROOT / 'artifacts/torch')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.work/matplotlib')
MODE = 'full'  # Set to 'demo' only for a small pipeline demonstration.
DEVICE = 'auto'  # CUDA, Apple MPS, or CPU, in that order.
print('Mode:', MODE)
""")
    requirements = (ROOT / "requirements.txt").read_text()
    code(f"""# Install the recorded direct dependency versions if necessary.
requirements = {requirements!r}
Path('requirements.txt').write_text(requirements)
needs_install = []
for line in requirements.splitlines():
    package, expected = line.split('==')
    try:
        actual = importlib.metadata.version(package).split('+')[0]
    except importlib.metadata.PackageNotFoundError:
        actual = None
    if actual != expected:
        needs_install.append(line)
if needs_install:
    module_names = {{'Pillow': 'PIL', 'scikit-learn': 'sklearn'}}
    already_imported = [line.split('==')[0] for line in needs_install
                        if module_names.get(line.split('==')[0], line.split('==')[0]) in sys.modules]
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *needs_install])
    if already_imported:
        raise RuntimeError('Packages already loaded were upgraded. Restart the kernel, then Run All: '
                           + ', '.join(already_imported))
print('Dependency versions checked. If an already-imported package was upgraded, restart the kernel and Run All.')
""")
    md("""## Complete implementation
The following four cells write the complete, reviewable source modules. Their contents
are included in the notebook rather than fetched from a private repository. The training
protocol records implementation hashes and software versions; cached results are reused
only when their manifest, configuration and checkpoint hashes agree.
""")
    code("Path('src/aip304/__init__.py').write_text('')\nsys.path.insert(0, str(ROOT / 'src'))")
    for name in ["data", "model", "experiment", "presentation"]:
        md(f"### `{name}.py`")
        code(f"%%writefile src/aip304/{name}.py\n" + (ROOT / f"src/aip304/{name}.py").read_text())
    md("""### Editable LaTeX report
The report uses `reports/latex/main.tex` and `references.bib`. Measured numbers and
table rows are regenerated into `generated/results.tex`. All source files and report
figures are exported even when the runtime lacks LaTeX. With pdfLaTeX and BibTeX
installed, the notebook also compiles the PDF. Otherwise, upload the generated
`aip304-cw2-latex.zip` to Overleaf and compile `main.tex` with pdfLaTeX.
On a fresh Colab/Kaggle Linux runtime, an optional setup command is
`!apt-get update -qq && apt-get install -y texlive-latex-recommended lmodern`.
LaTeX is needed only for PDF typesetting; training and figure generation use Python.
""")
    templates = {name: (ROOT / 'reports/latex' / name).read_text()
                 for name in ['main.tex', 'references.bib']}
    code(f"""latex_templates = {templates!r}
Path('reports/latex').mkdir(parents=True, exist_ok=True)
for name, content in latex_templates.items():
    target = Path('reports/latex') / name
    if not target.exists():  # Preserve edits to the prose or identity fields on rerun.
        target.write_text(content)
print('Editable LaTeX and BibTeX sources are ready.')
""")
    md("""## Acquire, audit and freeze the dataset
Use only [PlantSeg v7, record 17719108](https://zenodo.org/records/17719108), with
MD5 `9358a66dff88cdd15c4fe009763c40a3`. Labels and original partitions are read from
`Metadata.csv`; the nine hosts are apple, banana, citrus, corn, potato, soybean,
tomato, wheat and zucchini. Original class identifiers, labels, image source URLs and
licences are retained in the manifest. Metadata and filenames are never model inputs.

We check readability, byte hashes and decoded RGB pixel hashes before modelling.
For a conflicting-label duplicate group, all members are excluded. Otherwise exact
copies remain in their highest-priority original partition (test > validation > train),
and copies in lower-priority partitions are excluded. No image is moved to another
partition. Same-partition copies remain and are documented. Near-duplicate leakage is
unresolved. All models use precisely the same frozen manifest.
""")
    code("""import pandas as pd
from aip304.data import download_plantseg, prepare_dataset
archive = download_plantseg('data/raw/plantseg.zip')
dataset = prepare_dataset(archive, 'data/manifests', 'data/extracted')
audit = dataset.audit
display({key: audit[key] for key in ['class_count', 'raw_subset_count', 'retained_count',
                                    'unreadable_count', 'excluded_count', 'retained_partition_counts']})
counts = pd.read_csv('data/manifests/class_counts.csv')
display(counts)
assert not audit['classes_without_training_support'], 'Closed-set class missing from training'
""")
    md("""## Explore training images and class imbalance
The counts table above includes every class and every partition, before and after
exclusions. The following examples are selected only from training. Lesion sizes,
backgrounds, capture conditions and symptom appearance vary; similar host-specific
diseases and unequal class frequencies motivate macro-F1 and controlled improvements.
""")
    code("""import matplotlib.pyplot as plt
from PIL import Image
manifest = pd.read_csv(dataset.manifest_path)
examples = manifest[manifest.partition.eq('train')].groupby('host', sort=True).head(1)
fig, axes = plt.subplots(3, 3, figsize=(11, 9))
for ax, row in zip(axes.flat, examples.itertuples()):
    with Image.open(dataset.image_root / row.path) as im:
        ax.imshow(im.convert('RGB'))
    ax.set_title(row.class_name.replace(' ', '\\n', 1), fontsize=9)
    ax.axis('off')
plt.suptitle('Training examples: one per host, selected by stable manifest order')
plt.tight_layout(); plt.show()
""")
    md("""## Predeclared comparisons and training
All CNNs use ResNet-18 `IMAGENET1K_V1`, a fresh 43-output head, seed 42,
224 × 224 images, batch size 32, eight epochs, AdamW, head learning rate 0.001,
stage-4 learning rate 0.0001 and weight decay 0.0001. Stages 1–3 and their
BatchNorm statistics remain frozen. Full-frame resizing avoids cropping away lesions
but distorts aspect ratios. ImageNet mean/std are used without fitting statistics to
validation or test images.

| Configuration | Training change | Reference |
|---|---|---|
| frozen | classification head only | CNN baseline |
| finetune | additionally train residual stage 4 | frozen |
| weighted | inverse-square-root training-frequency CE weights | finetune |
| augmented | horizontal flip and mild colour jitter | finetune |

For deterministic inputs the common frozen stages are cached in float32. Augmented
inputs are encoded online. This preserves the supervised objective and optimisation
budget while reducing repeated computation. Validation/test always use deterministic
transforms, `eval()` and disabled gradients. Each model is independently initialised.

The best validation macro-F1 selects each checkpoint; earliest epoch wins ties. The
best checkpoint validation macro-F1 selects the final configuration. The budget is fixed;
we do not claim convergence. Class-weighted training loss is an average of per-batch
weighted losses and should not be compared numerically with the unweighted objectives.
""")
    code("""from aip304.experiment import run_training
RESULTS = Path('artifacts/results') / MODE
CHECKPOINTS = Path('artifacts/checkpoints') / MODE
selection = run_training(dataset.manifest_path, dataset.image_root, RESULTS, CHECKPOINTS,
                         mode=MODE, device=DEVICE, epochs=8, batch_size=32,
                         cache_dir=Path('.work/features') / MODE)
display(pd.DataFrame([{'configuration': name, 'selected_epoch': info['best_epoch'],
                      'validation_macro_f1': info['validation']['macro_f1'],
                      'training_seconds': info['training_seconds'],
                      'cache_seconds': info['cache_seconds']}
                     for name, info in selection['models'].items()]))
print('Frozen final choice:', selection['selected_model'])
display(json.loads((RESULTS / 'environment.json').read_text()))
""")
    md("""## Final test evaluation
Run this stage only after all comparisons above have finished and the selection is
frozen. No model, hyperparameter or epoch is chosen from test performance.

Macro-F1 is the arithmetic mean of class-wise F1 over the fixed 43-class order;
undefined precision/recall/F1 values are zero. Balanced accuracy averages recall over
classes with evaluation support; unsupported classes are explicitly listed. All 43
classes have support in the audited full validation and test sets. Accuracy is micro
top-1 accuracy. Every model, including the training-majority baseline, is evaluated.
""")
    code("""from aip304.experiment import evaluate_test
final = evaluate_test(dataset.manifest_path, dataset.image_root, RESULTS, CHECKPOINTS, device=DEVICE)
display(pd.DataFrame([{'configuration': name, **{key: metric[key] for key in
                      ['n', 'macro_f1', 'accuracy', 'balanced_accuracy']}}
                     for name, metric in final['models'].items()]))
for name, metrics in final['models'].items():
    print(name, '- per-class precision, recall, F1 and support')
    display(pd.DataFrame(metrics['per_class']))
""")
    md("""## Regenerate every report figure and table
The following cell regenerates figures and tables directly from the saved real
predictions, manifest and histories. Test examples illustrate selected successes and
failures and are not an unbiased sample. Softmax scores are uncalibrated.
""")
    code("""from aip304.presentation import generate_figures, build_report
from IPython.display import display, Image as DisplayImage, FileLink
FIGURES = Path('figures') / MODE
if MODE == 'full':
    figure_paths = generate_figures(dataset.manifest_path, dataset.image_root, RESULTS, FIGURES)
    for path in sorted(FIGURES.glob('*.png')):
        print(path.name)
        display(DisplayImage(filename=str(path), width=1000))
    for path in sorted(FIGURES.glob('*.csv')):
        print(path.name)
        display(pd.read_csv(path))
    import shutil, zipfile
    latex_available = bool(shutil.which('pdflatex') and shutil.which('bibtex'))
    report_path = build_report(dataset.manifest_path, dataset.image_root, RESULTS, FIGURES,
                              'reports/aip304-cw2-report.pdf', audit_path='data/manifests/data_audit.json',
                              compile_pdf=latex_available)
    display(FileLink(str(report_path)))
    source_folder = Path('reports/latex')
    source_zip = Path('reports/aip304-cw2-latex.zip')
    with zipfile.ZipFile(source_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source_folder.rglob('*')):
            if path.is_file() and 'build' not in path.relative_to(source_folder).parts:
                archive.write(path, path.relative_to(source_folder))
    display(FileLink(str(source_zip)))
    if not latex_available:
        print('LaTeX sources exported. Upload the source ZIP to Overleaf to compile the PDF, '
              'or install pdfLaTeX/BibTeX and rerun this cell.')
else:
    print('DEMO ONLY: metrics above verify the pipeline; formal figures/report require a full run.')
""")
    md("""## Working RGB-only inference
The default example is the first retained test image in stable order; no performance
decision depends on this demonstration. Replace `image_path` with your own photograph
for the video. This is closed-set classification: even unrelated images receive a
label. Scores are not calibrated probabilities of plant health and there is no
unknown-class rejection mechanism in Option 1.
""")
    code("""import torch
from aip304.model import load_predictor, predict_image
checkpoint_path = CHECKPOINTS / f"{selection['selected_model']}.pt"
model, class_names, device = load_predictor(checkpoint_path, DEVICE)
image_size = torch.load(checkpoint_path, map_location='cpu', weights_only=True)['image_size']
sample = manifest[manifest.partition.eq('test')].iloc[0]
image_path = dataset.image_root / sample['path']
display(DisplayImage(filename=str(image_path), width=500))
print('Recorded label:', sample['class_name'])
predictions = predict_image(image_path, model, class_names, device, image_size=image_size)
from aip304.experiment import write_json
write_json(RESULTS / 'inference-demo.json', {
    'image_id': sample['image_id'], 'true_class': sample['class_name'],
    'checkpoint': selection['selected_model'], 'device': str(device),
    'predictions': predictions,
})
display(pd.DataFrame(predictions))
""")
    md("""## Interpretation, limitations and disclosures
The regenerated report interprets the actual validation and test results and controlled
differences. Negative or mixed changes remain in the results table. This single-seed,
small-budget experiment does not establish statistical significance. Same-partition
duplicates reduce the number of independent scenes, near duplicates remain unresolved,
labels may be noisy, full-frame resizing distorts shape, and one dataset does not
establish cross-domain field performance. Training may not have converged after eight epochs.

**AI disclosure:** OpenAI Codex (GPT-6 family; exact runtime model build unavailable)
assisted with code, protocol checks, literature verification, analysis, visualisation and
writing. Verification includes checksum and manifest audits, independent metric tests,
executed training/inference, regenerated report outputs and PDF inspection. Students
must review and understand the final work; no student verification or contribution is
asserted here.

**Contributions:** Student names, identifiers and actual contributions remain blank for
completion. Record each member's implementation, experiments, analysis, writing and
demonstration contributions honestly. The required ≤3-minute video must show each
member's face during narration; the supplied script does not replace that recording.

## References
1. Wei et al. (2025). PlantSeg v7. [Zenodo DOI](https://doi.org/10.5281/zenodo.17719108).
2. Wei et al. (2026). A Large-Scale In-the-wild Dataset for Plant Disease Segmentation.
   *Scientific Data*, 13, 205. [Article](https://doi.org/10.1038/s41597-025-06513-4).
3. He et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*, 770–778.
   [Original paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
4. Chilamkurthy (2025). Transfer Learning for Computer Vision Tutorial.
   [PyTorch](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
""")
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}})
    destination = ROOT / 'notebooks/aip304-cw2.ipynb'
    nbf.write(notebook, destination)
    print(destination)


if __name__ == '__main__':
    build()
