"""Rebuild the LaTeX report from frozen results, without training or testing."""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.work/matplotlib'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--source-only', action='store_true',
                       help='Export measured LaTeX inputs and figures without a TeX installation.')
    modes.add_argument('--compile-only', action='store_true',
                       help='Compile the archived tables and figures without the dataset.')
    args = parser.parse_args()
    os.chdir(ROOT)
    from aip304.presentation import build_report, compile_report
    output = 'reports/aip304-cw2-report.pdf'
    if args.compile_only:
        print(compile_report('reports/latex', 'figures/full', output))
        return
    path = build_report('data/manifests/manifest.csv', 'data/extracted',
                        'artifacts/results/full', 'figures/full', output,
                        audit_path='data/manifests/data_audit.json',
                        compile_pdf=not args.source_only)
    print(path)


if __name__ == '__main__':
    main()
