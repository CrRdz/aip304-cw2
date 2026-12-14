"""Check the frozen Group 75 files without writing, downloading or retraining."""
import argparse
import hashlib
import json
import zipfile

import nbformat
from pypdf import PdfReader

from build_notebook import ROOT, make_notebook, recorded_asset_digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='Require the video and checkpoint ZIP too.')
    args = parser.parse_args()
    folder = ROOT / 'submission'
    checksums = json.loads((folder / 'checksums.json').read_text())
    local = {'Group_75.mp4', 'reproduction-assets.zip'}
    if set(checksums) != local | {'Group_75.ipynb', 'Group_75.pdf'}:
        raise ValueError('Unexpected entries in submission/checksums.json')
    for name, expected in checksums.items():
        path = folder / name
        if name in local and not args.local and not path.exists():
            print(f'Skipped local file {name}')
            continue
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'SHA-256 mismatch for {name}')
        print(f'Verified {name}')

    notebook = nbformat.read(folder / 'Group_75.ipynb', as_version=4)
    nbformat.validate(notebook)
    for index, (saved, built) in enumerate(zip(notebook.cells, make_notebook().cells, strict=True)):
        if (saved.cell_type, saved.source) != (built.cell_type, built.source):
            raise ValueError(f'Notebook source mismatch in cell {index + 1}')
    code = [cell for cell in notebook.cells if cell.cell_type == 'code']
    if [cell.execution_count for cell in code] != list(range(1, 54)):
        raise ValueError('Expected 53 code cells executed in order')
    if any(out.output_type == 'error' for cell in code for out in cell.outputs):
        raise ValueError('Notebook contains an error output')
    if len(PdfReader(folder / 'Group_75.pdf').pages) != 5:
        raise ValueError('Expected the five-page report')
    print(f'Verified {len(notebook.cells)} cell sources, {len(code)} executions and five PDF pages')

    archive = folder / 'reproduction-assets.zip'
    if archive.is_file():
        expected_files = recorded_asset_digests(ROOT)
        with zipfile.ZipFile(archive) as bundle:
            if len(bundle.namelist()) != len(expected_files):
                raise ValueError('Unexpected checkpoint ZIP contents')
            for name, digest in expected_files.items():
                with bundle.open('aip304-cw2/artifacts/' + name) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                        raise ValueError(f'Experiment file mismatch for {name}')
        print(f'Verified {len(expected_files)} checkpoint and experiment files')


if __name__ == '__main__':
    main()
