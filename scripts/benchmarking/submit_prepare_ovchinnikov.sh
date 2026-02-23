#!/bin/bash
#SBATCH --job-name=prep_ovchinnikov
#SBATCH --output=logs/prepare_ovchinnikov_%j.out
#SBATCH --error=logs/prepare_ovchinnikov_%j.err
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate virtual environment
source ~/.bashrc
source .venv/bin/activate

# Set base data directory
BASE_DATA_DIR="${1:-/projects/u6bz/public/harsh/MSA_PAIRFORMER}"

echo "Base data directory: $BASE_DATA_DIR"
echo "Starting Ovchinnikov benchmark dataset preparation..."
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

# Run preparation script
python scripts/benchmarking/prepare_ovchinnikov_dataset.py \
    --base-data-dir "$BASE_DATA_DIR"

echo "End time: $(date)"
echo "Job completed"
