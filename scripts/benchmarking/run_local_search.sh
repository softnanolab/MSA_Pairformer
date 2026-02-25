#!/bin/bash
#SBATCH --job-name=ovchinnikov_local_search
#SBATCH --partition=workq
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=scripts/benchmarking/logs/local_search_%j.out
#SBATCH --error=scripts/benchmarking/logs/local_search_%j.err

# run_local_search.sh — Run colabfold_search on Ovchinnikov benchmark queries
#
# Usage (from repo root):
#   sbatch scripts/benchmarking/run_local_search.sh

set -euo pipefail

# ---- Paths ----
# Use SLURM_SUBMIT_DIR (where sbatch was invoked) instead of $0 (copied to /var/spool)
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
SCRIPT_DIR="${REPO_DIR}/scripts/benchmarking"
DATA_DIR="${SCRIPT_DIR}/data"

INPUT_FASTA="${DATA_DIR}/local_queries.fasta"
OUTPUT_DIR="${DATA_DIR}/local_search_output"

CONDA_BASE="/projects/u6bz/public/harsh/miniforge"
CONDA_ENV="colabfold"
MMSEQS_BIN="/projects/u6bz/public/harsh/miniforge/envs/mmseqs2-env/bin/mmseqs"
DB_DIR="/projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_databases"
THREADS=16

# ---- Validate ----
if [ ! -f "${INPUT_FASTA}" ]; then
    echo "ERROR: Query FASTA not found: ${INPUT_FASTA}"
    echo "Run: python scripts/benchmarking/prepare_ovchinnikov_local.py --prepare-queries"
    exit 1
fi

# ---- Setup ----
mkdir -p "${SCRIPT_DIR}/logs"
mkdir -p "${OUTPUT_DIR}"

echo "=== Ovchinnikov Local ColabFold Search ==="
echo "Input:   ${INPUT_FASTA}"
echo "Output:  ${OUTPUT_DIR}"
echo "DB:      ${DB_DIR}"
echo "mmseqs:  ${MMSEQS_BIN}"
echo "Threads: ${THREADS}"
echo "Start:   $(date)"
echo ""

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

# ---- Run search ----
colabfold_search \
    --mmseqs "${MMSEQS_BIN}" \
    --db-load-mode 0 \
    --threads "${THREADS}" \
    "${INPUT_FASTA}" \
    "${DB_DIR}" \
    "${OUTPUT_DIR}"

echo ""
echo "=== Search complete ==="
echo "End: $(date)"
echo ""
echo "Output files:"
ls -lh "${OUTPUT_DIR}"/*.a3m 2>/dev/null || echo "  (no .a3m files found)"
echo ""
echo "Next: python scripts/benchmarking/prepare_ovchinnikov_local.py --convert"
echo "Then: sbatch scripts/benchmarking/run_local_eval.sh"
