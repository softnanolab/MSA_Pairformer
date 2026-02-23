# MSA Pairformer Benchmarking

Scripts for evaluating MSA Pairformer on interface contact prediction.

## Datasets

1. **Ovchinnikov Benchmark** — 32 protein complexes (target median P@K = 0.53)
2. **PDB Multimer Clustered Test** — 373 binary complexes from MINT project (sequence-clustered, ≤1024 residues)

## Prerequisites

```bash
pip install -e .
bash scripts/benchmarking/install_hhsuite.sh
source ~/.bashrc
```

## Data Directory Structure

```
${BASE_DATA_DIR}/
├── ovchinnikov_benchmark/
│   ├── structures/          # PDB files
│   ├── msas/               # Paired MSAs (.a3m)
│   └── metadata.json       # Evaluation metadata
└── pdb_multimer_clustered_test/
    ├── structures/          # PDB files
    ├── msas/               # Paired MSAs (.a3m)
    ├── metadata.json       # Evaluation metadata (includes cluster_ids)
    └── failed_complexes.json  # Failed processing log
```

## Usage

### Ovchinnikov Benchmark

```bash
# Prepare (if you have raw alignments)
python scripts/benchmarking/prepare_ovchinnikov_dataset.py \
    --base-data-dir /path/to/data \
    --raw-msas-dir /path/to/raw/alignments

# Evaluate
sbatch scripts/benchmarking/submit_evaluate.sh /path/to/data ovchinnikov_benchmark 512
```

### PDB Multimer Clustered Test

```bash
# Prepare dataset (uses pre-filtered test set from MINT project)
sbatch scripts/benchmarking/submit_prepare_pdb_multimer.sh /path/to/data

# Monitor progress (updated every 10 complexes)
tail -f scripts/benchmarking/IMPLEMENTATION_STATUS.md

# Evaluate
sbatch scripts/benchmarking/submit_evaluate.sh /path/to/data pdb_multimer_clustered_test 512
```

## Scripts

- `common.py` — Shared utilities (PDB download, sequence extraction, MSA generation)
- `prepare_ovchinnikov_dataset.py` — Ovchinnikov dataset prep
- `prepare_pdb_multimer_dataset.py` — PDB multimer clustered test dataset prep (uses MINT data)
- `evaluate_interface_contacts.py` — P@K evaluation
- `submit_prepare_pdb_multimer.sh` — Slurm job for PDB multimer prep (36h for 373 complexes)
- `submit_evaluate.sh` — Slurm job for evaluation
- `IMPLEMENTATION_STATUS.md` — Real-time progress tracking (auto-updated)

## Notes

- MSA generation uses ColabFold API (paired MSA search with genomic_distance=1)
- Contact threshold: 8Å Cb-Cb distance
- Evaluation uses ConFind contact head (layer 18)
- Submit long-running jobs via Slurm
- PDB multimer dataset uses exact sequence matching to identify chain IDs (90-98% success rate expected)
- `IMPLEMENTATION_STATUS.md` tracks progress during dataset preparation
