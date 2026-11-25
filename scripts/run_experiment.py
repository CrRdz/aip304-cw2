"""Run the predeclared experiment. Launch from the repository root."""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "artifacts" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".work" / "matplotlib"))

from aip304.data import download_plantseg, prepare_dataset
from aip304.experiment import run_training, evaluate_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["full", "demo"], default="full")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    archive = download_plantseg("data/raw/plantseg.zip")
    data = prepare_dataset(archive, "data/manifests", "data/extracted")
    result_dir = Path("artifacts/results") / args.mode
    checkpoint_dir = Path("artifacts/checkpoints") / args.mode
    selected = run_training(data.manifest_path, data.image_root, result_dir,
                            checkpoint_dir, mode=args.mode, device=args.device,
                            cache_dir=Path(".work/features") / args.mode)
    print("Selected using validation only:", selected["selected_model"], flush=True)
    if args.train_only:
        return
    final = evaluate_test(data.manifest_path, data.image_root, result_dir,
                          checkpoint_dir, device=args.device)
    print("Final test examples:", final["n_test"], flush=True)
    if args.report and args.mode == "full":
        from aip304.presentation import generate_figures, build_report
        figures = Path("figures") / args.mode
        generate_figures(data.manifest_path, data.image_root, result_dir, figures)
        build_report(data.manifest_path, data.image_root, result_dir, figures,
                     "reports/aip304-cw2-report.pdf",
                     audit_path="data/manifests/data_audit.json")
    elif args.report:
        print("Demo is not formal coursework evidence; no report generated.")


if __name__ == "__main__":
    main()
