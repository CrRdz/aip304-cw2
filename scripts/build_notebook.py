"""Build the standalone coursework notebook in the order the experiment is read."""

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path

import nbformat as nbf

from notebook_data import add_data
from notebook_training import add_training
from notebook_evaluation import add_evaluation

ROOT = Path(__file__).resolve().parents[1]


class Notebook:
    """Copy reviewed definitions into executable cells at their point of use."""

    def __init__(self, root):
        self.root = root
        self.cells = []
        self.definitions = {}

    def get_source(self, module, name):
        if module not in self.definitions:
            source = (self.root / 'src' / 'aip304' / f'{module}.py').read_text()
            lines = source.splitlines()
            definitions = {}
            for node in ast.parse(source).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    symbol = node.name
                elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    symbol = node.targets[0].id
                else:
                    continue
                start = min([node.lineno, *(d.lineno for d in getattr(node, 'decorator_list', []))])
                definitions[symbol] = '\n'.join(lines[start - 1:node.end_lineno])
            self.definitions[module] = definitions
        return self.definitions[module][name]

    def md(self, text):
        self.cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))

    def code(self, text, hidden=False, title=None):
        text = textwrap.dedent(text).strip()
        cell = nbf.v4.new_code_cell(text)
        if hidden:
            if title:
                cell.source = f'#@title {title}\n' + text
            cell.metadata.update({'jupyter': {'source_hidden': True}, 'cellView': 'form'})
        self.cells.append(cell)

    def source(self, module, *names, hidden=False, title=None):
        self.code('\n\n\n'.join(self.get_source(module, name) for name in names), hidden, title)


def recorded_asset_digests(root):
    results = root / 'artifacts/results/full'
    models = json.loads((results / 'selection.json').read_text())['models']
    names = ['protocol.json', 'selection.json', 'environment.json', 'test_summary.json',
             'majority/test_predictions.csv']
    for name in models:
        names.extend(f'{name}/{split}_predictions.csv' for split in ('val', 'test'))
    digests = {f'results/full/{name}': hashlib.sha256((results / name).read_bytes()).hexdigest()
               for name in names}
    digests.update({f'checkpoints/full/{name}.pt': model['checkpoint_sha256']
                    for name, model in models.items()})
    return digests


def unpack_recorded_assets(archive_path, expected):
    """Restore only the experiment files named in the notebook into a private temporary directory."""
    import hashlib
    import tempfile
    import zipfile
    from pathlib import Path

    workspace = tempfile.TemporaryDirectory(prefix='aip304-checkpoints-')
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.namelist()
            for relative, digest in expected.items():
                name = 'aip304-cw2/artifacts/' + relative
                if members.count(name) != 1:
                    raise ValueError(f'Expected exactly one copy of {name} in {archive_path.name}')
                info = archive.getinfo(name)
                if info.file_size > 64 * 1024**2:
                    raise ValueError(f'Unexpected size for {name} in {archive_path.name}')
                target = Path(workspace.name) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                hasher = hashlib.sha256()
                with archive.open(info) as source, target.open('xb') as output:
                    while block := source.read(1024 * 1024):
                        hasher.update(block)
                        output.write(block)
                if hasher.hexdigest() != digest:
                    raise ValueError(f'SHA-256 mismatch for {name} in {archive_path.name}')
    except BaseException:
        workspace.cleanup()
        raise
    return workspace


def add_setup(nb):
    nb.md("""# Plant disease recognition in field photographs

**AIP304 Coursework 2 · Option 1**

**Student name(s)** ____________________　 **Student ID(s)** ____________________

Can fine-tuning the last stage of an ImageNet ResNet-18 improve recognition across
43 plant disease classes? We start with a training-majority rule and a frozen CNN,
then compare last-stage fine-tuning, class weighting and mild augmentation. Each
comparison uses the same PlantSeg images and a fixed training budget. Validation
macro-F1 chooses the model before we open its test results.""")

    nb.md("""## Run the experiment

Use **Run All** in a Python 3.12+ Colab or Kaggle runtime with internet access.
The approximately 1.1 GB dataset is downloaded on first use. A GPU speeds up training.

- **Reproduce the submitted results** · In Colab, open this notebook, choose **Files →
  Upload** and upload `reproduction-assets.zip` to `/content`. In local Jupyter, place
  the ZIP in the notebook's working directory. Keep the default settings and select
  **Run All**. Setup verifies and unpacks the four A800 checkpoints and prediction
  records automatically. Look for `Verified checkpoint ZIP` in the setup output.
- **Train the full experiment** · Set `RUN_SOURCE = 'train'` to train all four CNNs
  for eight epochs each. With no ZIP or extracted checkpoints available, the default
  `'auto'` setting also starts fresh training.
- **Short demonstration** · Set `MODE = 'demo'` for one epoch per configuration,
  using at most four training and two evaluation images per class.
  The full archive is still needed for the data audit.

The submitted full run used an NVIDIA A800. Training and validation took about
six minutes, plus about one minute for feature caching. Download and audit time
are additional. Notebook runs write their own figures, reports and fresh checkpoints
under `notebook-runs/`.""")

    nb.code("""MODE = 'full'        # 'full' or 'demo'
RUN_SOURCE = 'auto'  # 'auto' or 'train'
DEVICE = 'auto'      # 'auto', 'cuda', 'mps' or 'cpu'
ASSETS_ZIP = None    # Optional path if the ZIP is elsewhere, e.g. a Kaggle input.""")

    requirements = (nb.root / 'requirements.txt').read_text().splitlines()
    runtime_packages = {'torch', 'torchvision', 'numpy', 'pandas', 'Pillow', 'matplotlib', 'pypdf'}
    recorded = {name: version for name, version in (r.split('==') for r in requirements)
                if name in runtime_packages}
    nb.md("""The versions printed below describe the current notebook session. The validation
results later identify the hardware used to train the selected checkpoint.""")
    nb.code("""from pathlib import Path
import importlib.metadata
import os
import subprocess
import sys
import tempfile

if sys.version_info < (3, 12):
    raise RuntimeError('Select a Python 3.12 or newer kernel.')
if MODE not in {'full', 'demo'} or RUN_SOURCE not in {'auto', 'train'}:
    raise ValueError('Check MODE and RUN_SOURCE in the settings above.')

# Use the runtime's installed GPU stack. Fill missing packages from the recorded versions.
""" + f"recorded_versions = {recorded!r}\n" + """missing = []
for package, version in recorded_versions.items():
    try:
        importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        missing.append(f'{package}=={version}')
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
print('Notebook runtime:', ', '.join(f'{p} {importlib.metadata.version(p)}' for p in recorded_versions))""",
            hidden=True, title="Check the Python environment and install any missing dependencies")

    nb.md("""Check the `Run` message below. It tells you whether this session will read the
saved training results or fit four models, and where to find the outputs afterwards.""")
    nb.code("expected_assets = " + json.dumps(recorded_asset_digests(nb.root), indent=4)
            + "\n\n" + inspect.getsource(unpack_recorded_assets)
            + """
NOTEBOOK_START_DIR = Path.cwd().resolve()
def is_project(path):
    return ((path / '.aip304-cw2-workspace').is_file()
            or (path / 'data/manifests/manifest.sha256').is_file())

if is_project(NOTEBOOK_START_DIR):
    ROOT = NOTEBOOK_START_DIR
elif NOTEBOOK_START_DIR.name in {'notebooks', 'submission'} and is_project(NOTEBOOK_START_DIR.parent):
    ROOT = NOTEBOOK_START_DIR.parent
else:
    ROOT = NOTEBOOK_START_DIR / 'aip304-cw2'
ROOT.mkdir(parents=True, exist_ok=True)
(ROOT / '.aip304-cw2-workspace').touch()
os.chdir(ROOT)
os.environ['TORCH_HOME'] = str(ROOT / 'artifacts/torch')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.work/matplotlib')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

saved_artifacts = ROOT / 'artifacts'
USE_SAVED = False
if MODE == 'full' and RUN_SOURCE == 'auto':
    if ASSETS_ZIP is not None:
        bundle = NOTEBOOK_START_DIR / Path(ASSETS_ZIP).expanduser()
        if not bundle.is_file():
            raise FileNotFoundError(f'Cannot find the specified checkpoint ZIP: {bundle}')
    else:
        locations = [NOTEBOOK_START_DIR, ROOT, ROOT / 'submission']
        if ROOT.name == 'aip304-cw2':
            locations.append(ROOT.parent)
        bundle = next((folder / 'reproduction-assets.zip' for folder in locations
                       if (folder / 'reproduction-assets.zip').is_file()), None)
    if bundle is not None:
        checkpoint_workspace = unpack_recorded_assets(bundle, expected_assets)
        saved_artifacts = Path(checkpoint_workspace.name)
        print('Verified checkpoint ZIP:', bundle.name)
    USE_SAVED = any((saved_artifacts / 'checkpoints/full').glob('*.pt'))
run_parent = ROOT / 'notebook-runs'
run_parent.mkdir(exist_ok=True)
if USE_SAVED:
    run_dir = run_parent / 'recorded'
    RESULTS, CHECKPOINTS = saved_artifacts / 'results/full', saved_artifacts / 'checkpoints/full'
else:
    run_dir = Path(tempfile.mkdtemp(prefix=MODE + '-', dir=run_parent))
    RESULTS, CHECKPOINTS = run_dir / 'results', run_dir / 'checkpoints'
FIGURES, REPORT_DIR = run_dir / 'figures', run_dir / 'reports'
print('Run:', 'reproduce the recorded full experiment' if USE_SAVED else f'train four CNNs ({MODE})')
print('Notebook outputs:', run_dir.relative_to(ROOT))""", hidden=True, title="Set up data, checkpoint and output paths")

    nb.md("""Pillow reads each photograph as RGB pixels, PyTorch runs the classifier, and
pandas and Matplotlib turn its predictions into tables and figures.""")
    nb.code("""import csv
import hashlib
import io
import json
import platform
import random
import shutil
import stat
import struct
import textwrap
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import display
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms""", hidden=True, title="Import the experiment libraries")


def add_record_check(nb):
    nb.md("""For a replay, the file checksums link the four saved checkpoints and their
predictions to the exact image list audited above. A fresh run will produce its own checkpoints.""")
    nb.code('''if USE_SAVED:
    for name, expected in expected_assets.items():
        if file_hash(saved_artifacts / name) != expected:
            raise ValueError(f'Recorded result differs from this notebook: {name}')
    recorded_protocol = json.loads((RESULTS / 'protocol.json').read_text())
    recorded_selection = json.loads((RESULTS / 'selection.json').read_text())
    if recorded_protocol['manifest_sha256'] != file_hash(dataset.manifest_path):
        raise ValueError('The data audit produced a different manifest from the recorded run.')
    if recorded_selection['protocol_sha256'] != file_hash(RESULTS / 'protocol.json'):
        raise ValueError('The selected checkpoints belong to a different training protocol.')
    print('Verified the recorded protocol, manifest, prediction files and four checkpoints.')''',
            hidden=True, title="Verify the recorded experiment when reusing its checkpoints")


def add_endnotes(nb):
    nb.md("""## Scope and disclosures

These comparisons use one seed and eight epochs in the full run. Near-duplicates,
label noise and full-frame resizing can affect the results. The test photographs
come from PlantSeg, so the scores describe this dataset and label set.

**AI assistance.** OpenAI Codex (GPT-6 family) assisted with the implementation,
protocol checks, literature verification, analysis, figures and writing.
Verification includes the archive and manifest audits, independent metric checks,
training and inference runs, and regeneration of the report outputs.

**Team contributions.** Add each member's name, ID and actual contributions before submission.

### References

1. Wei et al. PlantSeg v7 dataset. [Zenodo](https://doi.org/10.5281/zenodo.17719108).
2. Wei et al. A Large-Scale In-the-wild Dataset for Plant Disease Segmentation. *Scientific Data* 13, 205 (2026). [Article](https://doi.org/10.1038/s41597-025-06513-4).
3. He et al. Deep Residual Learning for Image Recognition. *CVPR* (2016). [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
4. Chilamkurthy. Transfer Learning for Computer Vision Tutorial. [PyTorch](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).""")


def build():
    nb = Notebook(ROOT)
    add_setup(nb)
    add_data(nb)
    add_record_check(nb)
    add_training(nb)
    add_evaluation(nb)
    add_endnotes(nb)
    notebook = nbf.v4.new_notebook(cells=nb.cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'}})
    nbf.validate(notebook)
    destination = ROOT / 'notebooks/aip304-cw2.ipynb'
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, destination)
    print(destination)


if __name__ == '__main__':
    build()
