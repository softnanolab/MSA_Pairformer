#!/bin/bash
#SBATCH --job-name=msap_zenodo_ref
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/u6jv/harsh/msap_repro/logs/zenodo_ref_%j.out
#SBATCH --error=/projects/u6jv/harsh/msap_repro/logs/zenodo_ref_%j.err

# Reproduce MSA Pairformer Figure 2A on the Zenodo deposit, scoring both contact heads.
#
#   sbatch scripts/benchmarking/run_zenodo_reference.sh

set -euo pipefail

REPO_DIR="/projects/u6jv/harsh/msap_repro/wt-confind-fix"
VENV="/projects/u6jv/harsh/msap_repro/.venv"
ZENODO="/projects/u6jv/ecstasy_data/zenodo_msa_pairformer/extracted/Figure2_heterooligomer_contact_prediction"
WEIGHTS="/projects/u6jv/ecstasy/weights/msa_pairformer"
HHFILTER="/home/u6jv/harsh.u6jv/ecstasy/tools/hhsuite/bin/hhfilter"
OUT_DIR="/projects/u6jv/harsh/msap_repro/results"

mkdir -p "$OUT_DIR" /projects/u6jv/harsh/msap_repro/logs

echo "=== MSA Pairformer Zenodo reference eval ==="
echo "start:    $(date -Is)"
echo "node:     $(hostname)"
echo "code:     $(git -C "$REPO_DIR" rev-parse --short HEAD) ($(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD))"
echo "zenodo:   $ZENODO"
echo "weights:  $WEIGHTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo ""

source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1

python "$REPO_DIR/scripts/benchmarking/evaluate_zenodo_reference.py" \
    --zenodo-dir "$ZENODO" \
    --weights-dir "$WEIGHTS" \
    --hhfilter-bin "$HHFILTER" \
    --max-seqs 512 \
    --output "$OUT_DIR/zenodo_reference.csv"

echo ""
echo "end: $(date -Is)"
