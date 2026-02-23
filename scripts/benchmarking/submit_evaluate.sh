#!/bin/bash
#SBATCH --job-name=eval_contacts
#SBATCH --output=logs/evaluate_%j.out
#SBATCH --error=logs/evaluate_%j.err
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=workq

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate virtual environment
source ~/.bashrc
source .venv/bin/activate

# Parse arguments
BASE_DATA_DIR="${1:-/scratch/benchmarking_data}"
DATASET="${2:-ovchinnikov_benchmark}"
MAX_SEQS="${3:-512}"

echo "Base data directory: $BASE_DATA_DIR"
echo "Dataset: $DATASET"
echo "Max sequences: $MAX_SEQS"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

# Run evaluation
python scripts/benchmarking/evaluate_interface_contacts.py \
    --base-data-dir "$BASE_DATA_DIR" \
    --dataset "$DATASET" \
    --max-seqs "$MAX_SEQS"

echo "End time: $(date)"
echo "Job completed"
