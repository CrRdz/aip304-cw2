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
DRIVE_FILE_ID = '1QLa7KRn1yGXazyAevkV2HII2ipNFSOD5'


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

    nb.md(f"""## Run the experiment

Open this notebook in **Google Colab** or **Kaggle** with Python 3.12+ and internet
access, then select **Run all**. The default run downloads the
[checkpoints and experiment records](https://drive.google.com/file/d/{DRIVE_FILE_ID}/view?usp=drivesdk) (167 MB) and
[PlantSeg v7](https://zenodo.org/records/17719108) (1.1 GB). No Drive mount, private
credentials or manual file upload is required. A CPU is sufficient for replay.

- **Reproduce the report** · Keep `MODE = 'full'` and `RUN_SOURCE = 'auto'`.
  Setup checks the four A800 checkpoints and 17 experiment files against their
  SHA-256 hashes. The notebook audits the images, recomputes the test metrics
  from saved predictions, regenerates the figures and tables, and runs live
  inference with the validation-selected model.
- **Train new models from ImageNet weights** · Set `RUN_SOURCE = 'train'`
  to fit all four CNN variants for eight epochs each. The A800 run took 5.74 minutes
  for training and validation plus 0.67 minutes for feature caching. Allow extra
  time for downloads and the image audit. Results can vary across devices.
- **Short demonstration** · Set `MODE = 'demo'` for one epoch per model with at
  most four training and two evaluation images per class. Both training modes
  skip the checkpoint download and use the complete dataset for the audit.

If Drive limits automatic downloads, use the link above to download
`reproduction-assets.zip`, place it in the runtime's working directory or set
`ASSETS_ZIP` to its path, and select **Run all** again. Keep the ZIP intact.
Figures and tables are saved under `notebook-runs/` in the run's `figures/` folder.""")

    nb.code("""MODE = 'full'        # 'full' or 'demo'
RUN_SOURCE = 'auto'  # 'auto' replays the A800 run, 'train' fits new models
DEVICE = 'auto'      # 'auto', 'cuda', 'mps' or 'cpu'
ASSETS_ZIP = None    # Optional local path to reproduction-assets.zip""")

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

    nb.md("""The setup cell reports the run mode and output folder. In the default mode,
look for **Verified checkpoint ZIP** or **Verified local experiment files**.
If verification fails, setup stops so a new training run cannot silently replace the recorded results.""")
    nb.code("expected_assets = " + json.dumps(recorded_asset_digests(nb.root), indent=4)
            + "\n\n" + inspect.getsource(unpack_recorded_assets)
            + f"\n\nDRIVE_FILE_ID = {DRIVE_FILE_ID!r}\n"
            + '''ASSET_BYTES = 167226173
ASSET_SHA256 = '9031409576cc2d3e424bd8737560ce4ccffda5fb91095e931caf3ae24bf837d1'

import hashlib
import time
import urllib.request


def download_checkpoints(destination):
    """Cache only a complete, verified download. Do not use account credentials."""
    url = f'https://drive.usercontent.google.com/download?id={DRIVE_FILE_ID}&export=download&confirm=t'
    print('Downloading the four A800 checkpoints and experiment records from Google Drive (167 MB).')
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=destination.parent) as tmpdir:
                partial = Path(tmpdir) / 'assets.part'
                digest = hashlib.sha256()
                request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(request, timeout=90) as response, partial.open('wb') as stream:
                    if response.headers.get_content_type() == 'text/html':
                        raise ValueError('Drive returned a web page instead of the archive.')
                    while block := response.read(1024 * 1024):
                        if stream.tell() + len(block) > ASSET_BYTES:
                            raise ValueError('Unexpected download size.')
                        stream.write(block)
                        digest.update(block)
                if partial.stat().st_size != ASSET_BYTES or digest.hexdigest() != ASSET_SHA256:
                    raise ValueError('Incomplete download or SHA-256 mismatch.')
                partial.replace(destination)
                return destination
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(
                    'Could not retrieve a verified checkpoint archive. Use the Drive link in '
                    'Run the experiment, upload reproduction-assets.zip to the working directory '
                    "and retry, or select RUN_SOURCE = 'train' for a fresh experiment."
                ) from error
            time.sleep(2 ** attempt)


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
USE_SAVED = MODE == 'full' and RUN_SOURCE == 'auto'
if USE_SAVED:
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
        if bundle is None and not all((saved_artifacts / name).is_file() for name in expected_assets):
            bundle = download_checkpoints(ROOT / 'reproduction-assets.zip')
    if bundle is not None:
        checkpoint_workspace = unpack_recorded_assets(bundle, expected_assets)
        saved_artifacts = Path(checkpoint_workspace.name)
        print('Verified checkpoint ZIP:', bundle.name)
    else:
        for name, digest in expected_assets.items():
            with (saved_artifacts / name).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Invalid local experiment file: {name}')
        print('Verified local experiment files.')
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
print('Notebook outputs:', run_dir.relative_to(ROOT))''', hidden=True, title="Set up data, checkpoint and output paths")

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

**Author contributions.** All three members contributed equally to protocol design,
verification, and final review. **Chenrui Zhu**: ResNet-18 training and caching
implementation, controlled A800/M4 experiments, learning-curve and support-quartile
analysis, introduction and results writing, video opening and main results.
**Yize Zheng**: duplicate-audit and unit-test implementation, baseline and
overlap-sensitivity experiments, confusion and calibration analysis, protocol and
limitations writing, video setup and error analysis. **Qi Chen**: visualisation and
notebook/inference implementation, Colab and checkpoint-replay experiments, dataset and
per-class analysis, method and reproducibility writing, live inference demonstration.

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


def make_notebook():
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
    return notebook


def build():
    notebook = make_notebook()
    destination = ROOT / 'notebooks/aip304-cw2.ipynb'
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, destination)
    print(destination)


if __name__ == '__main__':
    build()
