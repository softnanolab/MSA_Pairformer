# Local ColabFold Search Benchmark — TODO

Reproduce the Ovchinnikov inter-chain P@K benchmark using local `colabfold_search` instead of the ColabFold API. Compare results with API baseline (median P@K = 0.45) and paper (0.53).

## Pipeline

- [x] **1. Generate query FASTA**
  ```bash
  python scripts/benchmarking/prepare_ovchinnikov_local.py --prepare-queries
  ```
  Output: `data/local_queries.fasta` (32 complexes), `data/local_query_order.json`

- [ ] **2. Run colabfold_search (Slurm, >=480G RAM)**
  ```bash
  # First bump --mem to >=480G in run_local_search.sh (envdb step needs ~424G)
  sbatch scripts/benchmarking/run_local_search.sh
  ```
  Output: `data/local_search_output/0.a3m` through `31.a3m`
  Expected runtime: ~1-2h on a high-memory node

- [ ] **3. Convert output to MSA_Pairformer format**
  ```bash
  python scripts/benchmarking/prepare_ovchinnikov_local.py --convert
  ```
  Converts colabfold complex a3m (with `#len1,len2` headers, tab-separated paired headers) to simple stitched FASTA. Output: `data/local_msas/*.a3m`, `data/local_metadata.json`

- [ ] **4. Verify converted MSAs load**
  ```python
  from MSA_Pairformer.dataset import MSA
  msa = MSA("scripts/benchmarking/data/local_msas/2D1P_B_C.a3m", max_seqs=512)
  assert msa.diverse_tokenized_msa.shape[1] == 119 + 95  # len_a + len_b
  ```
  Check a few targets: no crashes, sequence lengths match metadata

- [ ] **5. Run P@K evaluation (Slurm, 1 GPU)**
  ```bash
  sbatch scripts/benchmarking/run_local_eval.sh
  ```
  Output: `results/local_results.csv`. Expected: ~30 min for 28 evaluable targets (<=1024 residues)

- [ ] **6. Compare local vs API results**
  - Local median P@K vs API median P@K (0.45) vs paper (0.53)
  - Per-target comparison table (local P@K, API P@K, delta)
  - Identify targets where local search performs better/worse
  - Check MSA depth differences (local vs API)

## Notes

- The envdb search step (209M sequences) needs ~424G RAM. The UniRef30 step (36M sequences) fits in ~95G.
- `--db-load-mode 0` loads databases from disk (avoids 785G RAM for index preloading).
- colabfold_search names output files by query index (0.a3m, 1.a3m, ...), mapped via `local_query_order.json`.
- On Slurm, scripts are copied to `/var/spool/` — use `$SLURM_SUBMIT_DIR` for path resolution, not `$0`.
