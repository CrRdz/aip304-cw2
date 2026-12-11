"""Collect executed deliverables and offline-accessible checkpoint assets."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import nbformat
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
destination = ROOT / 'submission'
destination.mkdir(exist_ok=True)
notebook_path = ROOT / 'notebooks/aip304-cw2.ipynb'
notebook = nbformat.read(notebook_path, as_version=4)
nbformat.validate(notebook)
code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
assert all(cell.execution_count is not None for cell in code_cells), 'Execute every notebook cell first'
assert not any(out.output_type == 'error' for cell in code_cells for out in cell.outputs), 'Notebook has an error'
report = ROOT / 'reports/aip304-cw2-report.pdf'
assert len(PdfReader(report).pages) <= 5
summary = json.loads((ROOT / 'artifacts/results/full/test_summary.json').read_text())
assert summary['mode'] == 'full'
selection = json.loads((ROOT / 'artifacts/results/full/selection.json').read_text())
for name, info in selection['models'].items():
    checkpoint = ROOT / f'artifacts/checkpoints/full/{name}.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == info['checkpoint_sha256']
shutil.copy2(notebook_path, destination / notebook_path.name)
shutil.copy2(report, destination / report.name)
assets = destination / 'reproduction-assets.zip'
latex_source = ROOT / 'reports/latex'
latex_files = [path for path in sorted(latex_source.rglob('*'))
               if path.is_file() and 'build' not in path.relative_to(latex_source).parts]
with zipfile.ZipFile(destination / 'aip304-cw2-latex.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in latex_files:
        archive.write(path, path.relative_to(latex_source))
folders = ['src/aip304', 'scripts', 'tests', 'data/manifests', 'artifacts/results/full',
           'artifacts/checkpoints/full', 'figures/full']
with zipfile.ZipFile(assets, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    paths = [ROOT / name for name in ['README.md', 'requirements.txt', 'requirements-lock.txt', 'pyproject.toml',
                                     'docs/video-script.md', 'docs/experiment-plan.md', 'docs/security-audit.md']]
    for folder in folders:
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.extend(latex_files)
    for path in sorted(paths):
        archive.write(path, Path('aip304-cw2') / path.relative_to(ROOT))
    assert archive.testzip() is None
notes = '''# Submission handoff

Ready: executed standalone notebook, five-page LaTeX PDF report, editable LaTeX/BibTeX source ZIP, reproduction assets with all four model checkpoints.

## Run the notebook with the saved checkpoints

Download aip304-cw2.ipynb and reproduction-assets.zip. Keep the ZIP intact.

- Local Jupyter: place both files in the same folder and open the notebook there. Select Run All.
- Google Colab: open the notebook, then use Files → Upload to put reproduction-assets.zip in /content/. Select Runtime → Run all.

The defaults (MODE = 'full', RUN_SOURCE = 'auto') read the ZIP, verify the four A800 checkpoints, recompute test metrics and run live inference. Previously extracted assets also work. The notebook downloads the public PlantSeg images on first use and reads the checkpoint assets locally, without a GitHub login.

If the ZIP and unpacked checkpoints are both absent, full mode trains four CNNs. Set RUN_SOURCE = 'train' to train with the assets present, or MODE = 'demo' for a one-epoch training demonstration.

To edit the report, unzip aip304-cw2-latex.zip and open main.tex (identity fields are near the start; contributions near the end). Upload the complete ZIP to Overleaf for pdfLaTeX compilation, or run pdflatex main, bibtex main, pdflatex main twice locally. Generated measured values are in generated/results.tex; regenerate them from the notebook rather than editing numbers by hand. From the full repository, python scripts/build_report.py rebuilds the PDF without retraining.

Required before final submission:
1. Fill student name(s), ID(s) and actual contributions in the notebook/report source and regenerate the report.
2. Record a <=3-minute video with every member's face visible during narration, working inference, a measured result and a limitation. Follow the included video script.
3. Upload the notebook, report and real video together. Include reproduction-assets.zip if using its checkpoints for rapid reproduction. No course-platform upload has been made.

## Optional command-line inference

To run the standalone prediction script, unzip reproduction-assets.zip, enter the extracted aip304-cw2/ folder and install requirements.txt. Then run:

    python scripts/predict.py --checkpoint artifacts/checkpoints/full/SELECTED.pt --image YOUR_IMAGE.jpg

Replace SELECTED with selected_model from artifacts/results/full/selection.json. This loads the exact checkpoint and accepts only RGB pixels. No dataset download is needed for a user-supplied image.

Do not submit this package without the video: the task sheet treats an incomplete submission as zero marks.
'''
(destination / 'READ-ME-FIRST.md').write_text(notes)
checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.iterdir())
             if p.is_file() and p.name != 'checksums.json'}
(destination / 'checksums.json').write_text(json.dumps(checksums, indent=2) + '\n')
print(json.dumps({'pages': len(PdfReader(report).pages), 'code_cells_executed': len(code_cells),
                  'selected_model': summary['selected_model'], 'files': list(checksums)}, indent=2))
