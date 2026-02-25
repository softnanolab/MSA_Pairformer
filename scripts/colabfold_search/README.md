# MSA Generation with colabfold_search

Generates `.a3m` MSA files locally using `colabfold_search` (mmseqs2 under the hood).
No HTTP server, no persistent job — one Slurm submission per batch.

The scripts live **outside** this repo at:
```
/projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_search/
```

This README documents how to reproduce the setup on a new cluster.

---

## What you need

| Component | Purpose | Download |
|-----------|---------|----------|
| mmseqs2 binary | runs the actual search | https://github.com/soedinglab/MMseqs2/releases |
| ColabFold databases | uniref30 + colabfold_envdb | `colabfold_search --help` / setup script below |
| colabfold Python package | provides the `colabfold_search` CLI | `pip install colabfold[alphafold]` |
| hhsuite (hhfilter) | MSA subsampling inside MSA_Pairformer | via conda or localcolabfold |

**On current cluster (aarch64 / Slurm)**:
- mmseqs2: `/projects/u6bz/public/harsh/miniforge/envs/mmseqs2-env/bin/mmseqs`
- databases: `/projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_databases/`
- colabfold env: `/projects/u6bz/public/harsh/miniforge/envs/colabfold`
- hhfilter: `/home/u6bz/harsh.u6bz/hhsuite/bin/hhfilter`
- conda: `/projects/u6bz/public/harsh/miniforge`

**On Imperial HPC (previous setup)**:
- mmseqs2: `/rds/general/user/ha1822/ephemeral/DATA/COLABFOLD/mmseqs/bin/mmseqs`
- databases: `/rds/general/user/ha1822/ephemeral/DATA/COLABFOLD/databases/`
- colabfold env: `~/miniforge3/envs/colabfold`
- hhfilter: `~/code/sarkisyan_lab/localcolabfold/colabfold-conda/bin/hhfilter`

---

## Step 1 — Install colabfold

Run the setup script on the login node (lightweight, <10 min):

```bash
cd /projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_search/
bash setup_colabfold_env.sh
```

This creates conda env `colabfold` (Python 3.10) and installs `colabfold[alphafold]`.
On ARM64, if TensorFlow fails it falls back to `pip install colabfold` (search-only).

Verify:
```bash
source /projects/u6bz/public/harsh/miniforge/etc/profile.d/conda.sh
conda activate colabfold
colabfold_search --help
```

---

## Step 2 — Download databases

Submit the download job via Slurm (~2 TB, 12-24 hours):

```bash
cd /projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_search/
sbatch download_databases.sh
```

This downloads the official ColabFold databases to:
```
/projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_databases/
```

Expected database layout:
```
uniref30_2302_db*          # UniRef30 (main search db)
colabfold_envdb_202108_db* # Environmental sequences (--use-env 1)
```

> **Note**: `--db-load-mode 0` is used so the precomputed `.idx` files are **not**
> required. This avoids needing 785 GB RAM but makes each search load the db from disk
> (~128 GB). Plan ~30-90 min per batch on a 128 GB node.

---

## Step 3 — Install hhfilter

`hhfilter` is used by MSA_Pairformer for sequence subsampling. Already installed at:
```
/home/u6bz/harsh.u6bz/hhsuite/bin/hhfilter
```

To install on a new cluster:
```bash
bash scripts/benchmarking/install_hhsuite.sh   # from the MSA_Pairformer repo
source ~/.bashrc
```

---

## Running a search

### Input FASTA format

```fasta
>PROT_A
MKTIIALSYIFCLVFA...
>COMPLEX_AB
SEQUENCEOFCHAINA...:SEQUENCEOFCHAINB...
```

- One entry per query; header becomes the output filename stem
- Complexes: join chains with `:` — each chain is searched separately and results paired

### Submit

```bash
cd /projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_search/

# Using the wrapper script (recommended):
./submit_search.sh /path/to/queries.fasta /path/to/output/

# Or directly via sbatch:
sbatch --export=ALL,INPUT_FASTA=/path/to/queries.fasta,OUTPUT_DIR=/path/to/output/ run_search.sh
```

Output: one `<id>.a3m` per query in `OUTPUT_DIR/`.

---

## Using output with MSA_Pairformer

```python
from MSA_Pairformer.dataset import MSA

# Single chain (hhfilter must be on PATH)
msa = MSA("output/PROT_A.a3m", max_seqs=512)

# Complex — chain_break_idx = length of first chain
msa = MSA("output/COMPLEX_AB.a3m", max_seqs=512)
chain_break_idx = [len_chain_A]
model.predict_cb_contacts(msa, complex_chain_break_indices=chain_break_idx)
```

If hhfilter is not on PATH yet, pass `diverse_select_method="none"` temporarily.

---

## Scripts reference

All scripts are in `/projects/u6bz/public/harsh/MSA_PAIRFORMER/colabfold_search/`:

| Script | Purpose | How to run |
|--------|---------|------------|
| `setup_colabfold_env.sh` | Create conda env + install colabfold | `bash setup_colabfold_env.sh` (login node) |
| `download_databases.sh` | Download ~2 TB ColabFold databases | `sbatch download_databases.sh` |
| `run_search.sh` | Slurm job script for colabfold_search | Submitted by `submit_search.sh` |
| `submit_search.sh` | User-friendly wrapper for submitting searches | `./submit_search.sh <input.fasta> <output_dir>` |
