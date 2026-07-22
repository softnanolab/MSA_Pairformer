# Ovchinnikov Benchmark: Inter-Chain Contact Prediction

Reproduces the paper's interface contact prediction results on the Ovchinnikov et al. benchmark set of 25 evolutionarily conserved hetero-oligomeric protein complexes (31 interacting chain pairs).

**Target metric**: Median P@K = **0.52**, where K = number of true interface contacts in the crystal structure.

## Prerequisites

1. **Python environment** with the MSA Pairformer package installed:
   ```bash
   cd /path/to/MSA_Pairformer
   pip install -e .
   ```

2. **hhsuite** (for MSA subsampling via `hhfilter`):
   ```bash
   bash scripts/benchmarking/install_hhsuite.sh
   source ~/.bashrc
   ```

3. **BioPython** (for PDB parsing, included in project dependencies)

## Step 1: Download the Dataset

Download the raw paired MSAs from the Ovchinnikov et al. Dryad repository:

```bash
mkdir -p scripts/benchmarking/data/raw_alignments
# Download from: https://datadryad.org/stash/dataset/doi:10.5061/dryad.s00d0
# Extract the .fas alignment files into scripts/benchmarking/data/raw_alignments/
```

The raw alignments follow the naming convention `PDBID_ChainA_PDBID_ChainB.fas`.

## Step 2: Generate Paired MSAs

The preparation script downloads PDB structures, extracts chain sequences, and generates paired MSAs via the ColabFold API:

```bash
python scripts/benchmarking/prepare_ovchinnikov_dataset.py
```

This creates:
- `scripts/benchmarking/data/structures/` — PDB files from RCSB
- `scripts/benchmarking/data/generated_msas/` — paired MSAs (A3M format)
- `scripts/benchmarking/data/metadata.json` — evaluation metadata

**Note**: ColabFold API calls may take a while and have rate limits. The script skips already-generated MSAs on re-run.

For Slurm clusters, submit via:
```bash
sbatch JOBS/submit_generate_msas.sh
```

## Step 3: Evaluate Interface Contact Prediction

Run the evaluation script to compute P@K for each complex:

```bash
python scripts/benchmarking/evaluate_interface_contacts.py
```

Options:
- `--include-long`: Include complexes exceeding 1024 residues (excluded by default for MSA Transformer comparison)
- `--max-seqs N`: Maximum MSA depth (default: 512)
- `--metadata PATH`: Custom metadata JSON file
- `--output PATH`: Output CSV path (default: `scripts/benchmarking/results/results.csv`)

For Slurm clusters with GPU:
```bash
sbatch JOBS/submit_evaluate.sh
```

## Results

The evaluation uses the **Cb contact head (layer 15)** with an 8A Cb-Cb contact threshold.

> **Corrected.** This previously used the ConFind head (layer 18). The paper scores
> Figure 2A with the Cb head and states the ConFind head is deliberately unused "to
> maintain consistency across model evaluations"; scoring ConFind against a Cb ground
> truth compares two different contact definitions. The results below predate that fix
> and are therefore **not** comparable to the paper's 0.52.

Complexes exceeding 1024 residues are excluded (3 of 32 chain pairs). 1IXR_A_C is skipped due to having no interface contacts, leaving 28 evaluated targets.

### Summary

| Model | Median P@K | Mean P@K |
|-------|-----------|----------|
| MSA Pairformer (paper) | 0.53 | — |
| **MSA Pairformer (reproduced)** | **0.45** | **0.37** |
| MSA Transformer | 0.29 | — |
| ESM2-15B | 0.01 | — |

### Per-Target Results

| Target | len_a | len_b | K (contacts) | P@K |
|--------|-------|-------|-------------|-----|
| 1RM6_B_C | 323 | 157 | 93 | 0.602 |
| 2ONK_A_C | 240 | 252 | 55 | 0.600 |
| 1EFP_A_B | 307 | 246 | 229 | 0.572 |
| 3IP4_A_C | 485 | 92 | 146 | 0.568 |
| 3G5O_A_B | 92 | 81 | 92 | 0.554 |
| 2VPZ_A_B | 734 | 193 | 119 | 0.521 |
| 1TYG_B_A | 65 | 242 | 80 | 0.500 |
| 1W85_A_B | 358 | 324 | 121 | 0.496 |
| 2WDQ_C_D | 121 | 105 | 43 | 0.488 |
| 3IP4_B_C | 482 | 92 | 122 | 0.475 |
| 1RM6_A_C | 761 | 157 | 156 | 0.474 |
| 1EP3_A_B | 311 | 261 | 91 | 0.473 |
| 3MML_A_B | 285 | 207 | 109 | 0.468 |
| 2D1P_B_C | 119 | 95 | 40 | 0.450 |
| 1QOP_A_B | 265 | 390 | 102 | 0.441 |
| 1I1Q_A_B | 512 | 186 | 93 | 0.441 |
| 3RRL_A_B | 227 | 197 | 148 | 0.419 |
| 2NU9_A_B | 285 | 385 | 144 | 0.410 |
| 3PNL_A_B | 356 | 211 | 113 | 0.407 |
| 3OAA_H_G | 138 | 284 | 179 | 0.313 |
| 2Y69_A_B | 513 | 227 | 246 | 0.280 |
| 1ZUN_A_B | 196 | 382 | 145 | 0.200 |
| 2Y69_A_C | 513 | 259 | 210 | 0.119 |
| 3IP4_A_B | 485 | 482 | 94 | 0.064 |
| 2Y69_B_C | 227 | 259 | 3 | 0.000 |
| 3A0R_A_B | 334 | 113 | 29 | 0.000 |
| 3RPF_A_C | 143 | 72 | 5 | 0.000 |
| 4HR7_A_B | 443 | 80 | 20 | 0.000 |

### Notes

- MSAs were generated via the ColabFold API (paired MSA search) rather than using the original Ovchinnikov et al. alignments directly, which likely accounts for the gap versus the paper's reported median.
- Targets with very few true contacts (2Y69_B_C: 3, 3RPF_A_C: 5) are sensitive to noise.
- The 3 excluded complexes (>1024 residues): 1B70_A_B (1040), 1RM6_A_B (1084), 1BXR_A_B (1452).

## File Overview

- `prepare_ovchinnikov_dataset.py` — Dataset preparation (PDB download, MSA generation)
- `evaluate_interface_contacts.py` — P@K evaluation with MSA Pairformer
- `install_hhsuite.sh` — hhsuite installation script
