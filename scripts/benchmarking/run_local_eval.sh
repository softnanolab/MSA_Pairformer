#!/bin/bash
#SBATCH --job-name=ovchinnikov_local_eval
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=scripts/benchmarking/logs/local_eval_%j.out
#SBATCH --error=scripts/benchmarking/logs/local_eval_%j.err

# run_local_eval.sh — Evaluate MSA Pairformer on local colabfold_search MSAs
#
# Usage (from repo root):
#   sbatch scripts/benchmarking/run_local_eval.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPT_DIR="${REPO_DIR}/scripts/benchmarking"

# ---- Setup ----
mkdir -p "${SCRIPT_DIR}/logs"
mkdir -p "${SCRIPT_DIR}/results"

echo "=== Ovchinnikov Local Evaluation ==="
echo "Start: $(date)"
echo ""

# Activate project venv
source "${REPO_DIR}/.venv/bin/activate"

# Ensure hhfilter is on PATH
export PATH="${HOME}/hhsuite/bin:${PATH}"

# ---- Run evaluation ----
python "${SCRIPT_DIR}/evaluate_interface_contacts.py" \
    --metadata "${SCRIPT_DIR}/data/local_metadata.json" \
    --output "${SCRIPT_DIR}/results/local_results.csv"

echo ""
echo "=== Evaluation complete ==="
echo "End: $(date)"
