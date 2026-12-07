#!/bin/bash
#SBATCH --job-name=pubmedqa-gradmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=pubmedqa-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the gradmem repository root}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
PYTHON_BIN="${PUBMEDQA_PYTHON:-$PWD/.venv-pubmedqa/bin/python}"
exec uv run --python "$PYTHON_BIN" python -u run_pubmedqa.py "$@"
