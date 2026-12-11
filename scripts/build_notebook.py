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
        names.append(f'{name}/test_logits.npz')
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
    nb.md("""# Plant disease recognition in the wild

**Chenrui Zhu** (2361387) · **Yize Zheng** (2362042) · **Qi Chen** (2363203)

*AIP304 Coursework 2 · Option 1 · CNN image classification*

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
are additional. Each analysis cell saves its figures and tables in the run's
`figures/` directory under `notebook-runs/`.""")

    nb.code("""MODE = 'full'        # 'full' or 'demo'
RUN_SOURCE = 'auto'  # 'auto' or 'train'
DEVICE = 'auto'      # 'auto', 'cuda', 'mps' or 'cpu'
ASSETS_ZIP = None    # Optional path if the ZIP is elsewhere, e.g. a Kaggle input.""")

    requirements = (nb.root / 'requirements.txt').read_text().splitlines()
    runtime_packages = {'torch', 'torchvision', 'numpy', 'pandas', 'Pillow', 'matplotlib'}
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
FIGURES = run_dir / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
print('Run:', 'reproduce the recorded full experiment' if USE_SAVED else f'train four CNNs ({MODE})')
print('Notebook outputs:', run_dir.relative_to(ROOT))""", hidden=True, title="Set up data, checkpoint and output paths")

    nb.md("""Pillow reads each photograph as RGB pixels, PyTorch runs the classifier, and
pandas and Matplotlib turn its predictions into tables and figures. The plots share
the same model names and colours throughout the experiment.""")
    plotting_setup = '\n\n'.join(nb.get_source('presentation', name) for name in (
        'NAMES', 'SHORT_NAMES', 'ORDER', 'COLOURS', 'PARTITION_COLOURS',
        'INK', 'MUTED', 'GRID_COLOR', 'SPINE_COLOR', 'CARD_BG',
        'FIGURE_STYLE', 'HEATMAP_CMAP', '_csv', '_save_table',
        '_short_class', '_spearman_corr', '_macro_f1_subset',
        '_support_strata', '_letterbox_image',
    ))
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

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import display
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms""" + "\n\n" + plotting_setup + """

plt.rcParams.update(FIGURE_STYLE)

def save_figure(fig, filename):
    fig.savefig(FIGURES / filename, dpi=300, bbox_inches='tight', facecolor='white')
""", hidden=True, title="Import libraries and set up figure and table exports")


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
    nb.md("""## Scope, disclosures, and references

These controlled comparisons use one random seed (42) and a fixed 8-epoch budget on
PlantSeg v7's official splits. Whole-frame 224×224 resizing avoids lesion excision at
leaf margins while distorting extreme aspect ratios, and closed-set softmax probabilities
remain uncalibrated (26.5% of test errors exceed 0.80 confidence). Post-hoc near-duplicate
and source-URL sensitivity audits confirm that all model rankings and single-factor
comparison directions remain unchanged.

**AI-use disclosure.** OpenAI Codex (GPT-6 agent) assisted with initial pipeline code,
experiment orchestration, and notebook packaging; Google Antigravity (Gemini) assisted
with logical review, literature verification, prose revision, and visualisation redesign.
All code, citations, sensitivity audits, and numerical claims were verified by the authors
via archive checksums, 20 unit tests (cross-checked with scikit-learn), executed checkpoints,
notebook regeneration, and PDF inspection; the authors take full responsibility for the submission.

**Author contributions.** Chenrui Zhu, Yize Zheng, and Qi Chen jointly reviewed the protocol,
verified all outputs, and approve this work; per-member task allocations will be finalised
prior to submission.

### References

1. Byrd, J. & Lipton, Z. C. What is the effect of importance weighting in deep learning? *ICML* (PMLR 97), 872–881 (2019).
2. Chilamkurthy, S. Transfer learning for computer vision tutorial. [PyTorch Docs](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) (2025).
3. Dong, J. et al. The impact of fine-tuning paradigms on unknown plant diseases recognition. *Scientific Reports* 14, 17900 (2024). [DOI](https://doi.org/10.1038/s41598-024-66958-2).
4. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. *ICML* (PMLR 70), 1321–1330 (2017).
5. He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. *IEEE CVPR*, 770–778 (2016). [DOI](https://doi.org/10.1109/CVPR.2016.90).
6. Loshchilov, I. & Hutter, F. Decoupled weight decay regularization. *ICLR* (2019).
7. Mohanty, S. P., Hughes, D. P. & Salathé, M. Using deep learning for image-based plant disease detection. *Frontiers in Plant Science* 7, 1419 (2016). [DOI](https://doi.org/10.3389/fpls.2016.01419).
8. Singh, D. et al. PlantDoc: A dataset for visual plant disease detection. *ACM CoDS-COMAD*, 249–253 (2020). [DOI](https://doi.org/10.1145/3371158.3371196).
9. Wei, T. et al. A large-scale in-the-wild dataset for plant disease segmentation (PlantSeg v7). [Zenodo](https://doi.org/10.5281/zenodo.17719108) (2025).
10. Wei, T. et al. A large-scale in-the-wild dataset for plant disease segmentation. *Scientific Data* 13, 205 (2026). [DOI](https://doi.org/10.1038/s41597-025-06513-4).
11. Yan, S. et al. PAG-MSBNet: Prototype-aware gated multi-scale branch network for open-set crop disease recognition. *Ecological Informatics* 95, 103703 (2026). [DOI](https://doi.org/10.1016/j.ecoinf.2026.103703).
12. Yosinski, J., Clune, J., Bengio, Y. & Lipson, H. How transferable are features in deep neural networks? *NeurIPS* 27, 3320–3328 (2014).""")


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
