"""Execute with the project interpreter and save genuine cell outputs."""
from pathlib import Path
import json
import os
import sys
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
kernel_root = ROOT / '.work/jupyter'
kernel = kernel_root / 'kernels/aip304-cw2'
kernel.mkdir(parents=True, exist_ok=True)
(kernel / 'kernel.json').write_text(json.dumps({
    'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    'display_name': 'AIP304 project Python', 'language': 'python'}))
os.environ['JUPYTER_PATH'] = str(kernel_root)
os.environ['MPLCONFIGDIR'] = str(ROOT / '.work/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(ROOT / '.work/cache')
source = ROOT / 'notebooks/aip304-cw2.ipynb'
notebook = nbformat.read(source, as_version=4)
client = NotebookClient(notebook, timeout=3600, kernel_name='aip304-cw2',
                        resources={'metadata': {'path': str(ROOT)}})
try:
    client.execute()
finally:
    nbformat.write(notebook, source)
nbformat.validate(notebook)
print('Executed cells:', sum(cell.cell_type == 'code' for cell in notebook.cells))
print('Errors:', sum(out.output_type == 'error' for cell in notebook.cells
                     if cell.cell_type == 'code' for out in cell.outputs))
