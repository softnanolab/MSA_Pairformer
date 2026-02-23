#!/bin/bash
#SBATCH --job-name=prep_pdb_clustered
#SBATCH --output=logs/prepare_pdb_multimer_%j.out
#SBATCH --error=logs/prepare_pdb_multimer_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate virtual environment
source ~/.bashrc
source .venv/bin/activate

# Set base data directory (modify this path as needed)
BASE_DATA_DIR="${1:-/scratch/benchmarking_data}"

echo "Base data directory: $BASE_DATA_DIR"
echo "Starting PDB multimer clustered test dataset preparation..."
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

# Run preparation script
python scripts/benchmarking/prepare_pdb_multimer_dataset.py \
    --base-data-dir "$BASE_DATA_DIR" \
    --skip-existing

echo "End time: $(date)"
echo "Job completed"
