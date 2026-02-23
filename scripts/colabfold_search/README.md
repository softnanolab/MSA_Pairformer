# MSA Generation with colabfold_search

Generates `.a3m` MSA files locally using `colabfold_search` (mmseqs2 under the hood).
No HTTP server, no persistent job — one PBS submission per batch.

The scripts live **outside** this repo at a path of your choice (referred to below as
`$SEARCH_DIR`). This README documents how to reproduce the setup on a new cluster.

---

## What you need

| Component | Purpose | Download |
|-----------|---------|----------|
| mmseqs2 binary | runs the actual search | https://github.com/soedinglab/MMseqs2/releases |
| ColabFold databases | uniref30 + colabfold_envdb | `colabfold_search --help` / setup script below |
| colabfold Python package | provides the `colabfold_search` CLI | `pip install colabfold[alphafold]` |
| hhsuite (hhfilter) | MSA subsampling inside MSA_Pairformer | via conda or localcolabfold |

**On Imperial HPC (current setup)**:
- mmseqs2: `/rds/general/user/ha1822/ephemeral/DATA/COLABFOLD/mmseqs/bin/mmseqs`
- databases: `/rds/general/user/ha1822/ephemeral/DATA/COLABFOLD/databases/`
- colabfold env: `~/miniforge3/envs/colabfold`
- hhfilter: `~/code/sarkisyan_lab/localcolabfold/colabfold-conda/bin/hhfilter`

---

## Step 1 — Download databases and mmseqs2

Use the official ColabFold setup script (~2 TB download, run once):

```bash
# Install mmseqs2
wget https://github.com/soedinglab/MMseqs2/releases/latest/download/MMseqs2-linux-avx2.tar.gz
tar -xzf MMseqs2-linux-avx2.tar.gz
# Move the mmseqs binary somewhere permanent, e.g. $DATA_DIR/mmseqs/bin/mmseqs

# Download ColabFold databases (~2 TB, needs fast storage)
# Uses the official setup_databases.sh from localcolabfold:
wget https://raw.githubusercontent.com/YoshitakaMo/localcolabfold/main/setup_databases.sh
bash setup_databases.sh $DATA_DIR/databases/
```

Expected database layout inside `$DATA_DIR/databases/`:
```
uniref30_2302_db*          # UniRef30 (main search db)
colabfold_envdb_202108_db* # Environmental sequences (--use-env 1)
```

> **Note**: `--db-load-mode 0` is used so the precomputed `.idx` files are **not**
> required. This avoids needing 785 GB RAM but makes each search load the db from disk
> (~128 GB). Plan ~30–90 min per batch on a 128 GB node.

---

## Step 2 — Create the search directory

```bash
SEARCH_DIR=/path/to/colabfold_msa   # wherever you want on the new cluster
mkdir -p $SEARCH_DIR/logs
```

Copy (or re-create) these two files from `scripts/colabfold_search/` in this repo:
- `setup.sh` → `$SEARCH_DIR/setup.sh`
- `run_search.pbs` → `$SEARCH_DIR/run_search.pbs`

---

## Step 3 — Install colabfold

Edit `setup.sh` to point `CONDA_BASE` at your conda installation, then run:

```bash
cd $SEARCH_DIR
bash setup.sh
```

This creates conda env `colabfold` (Python 3.10) and installs `colabfold[alphafold]`.

Verify:
```bash
source ~/miniforge3/bin/activate colabfold
colabfold_search --help
```

---

## Step 4 — Edit paths in run_search.pbs

Open `run_search.pbs` and update the four variables at the top:

```bash
CONDA_BASE="${HOME}/miniforge3"          # path to your conda/miniforge install
CONDA_ENV="colabfold"                    # name of the env created in step 3
DATA_DIR="/path/to/your/DATA/COLABFOLD"  # where mmseqs/ and databases/ live
HHFILTER_DIR="/path/to/hhfilter/bin"     # directory containing the hhfilter binary
```

Also update the PBS directives if the target cluster uses different queues/resources:
```bash
#PBS -q v1_medium24    # change to your cluster's 128GB queue
#PBS -l select=1:ncpus=16:mem=128gb
```

---

## Step 5 — Install hhfilter

`hhfilter` is used by MSA_Pairformer for sequence subsampling. Easiest via conda:

```bash
source ~/miniforge3/bin/activate colabfold
conda install -c conda-forge -c bioconda hhsuite
```

Or install localcolabfold (which bundles hhsuite):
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
cd $SEARCH_DIR
mkdir -p logs

qsub -v INPUT_FASTA=/path/to/queries.fasta,OUTPUT_DIR=/path/to/output/ run_search.pbs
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
