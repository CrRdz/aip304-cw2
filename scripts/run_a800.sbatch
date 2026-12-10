#!/usr/bin/env bash
#SBATCH --job-name=aip304-cw2
#SBATCH --partition=gpua800,aiaca800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
python_bin="${AIP_PYTHON:-python}"
export TORCH_HOME="$PWD/artifacts/torch"
export MPLCONFIGDIR="$PWD/.work/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

"$python_bin" - <<'PY'
import json
from pathlib import Path

import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA on the allocated node.")
gpu = torch.cuda.get_device_name()
if "A800" not in gpu:
    raise SystemExit(f"The allocated GPU is {gpu}. This job requires an A800.")
results = Path("artifacts/results/full")
if results.exists() and any(results.iterdir()):
    environment = results / "environment.json"
    previous = json.loads(environment.read_text()) if environment.is_file() else {}
    if previous.get("gpu") != gpu or previous.get("device") != "cuda":
        raise SystemExit("Existing full results belong to a different or unknown device.")
print(f"GPU: {gpu} | CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}")
PY

"$python_bin" scripts/run_experiment.py --mode full --device cuda
mkdir -p notebooks
"$python_bin" scripts/build_notebook.py
"$python_bin" scripts/execute_notebook.py
