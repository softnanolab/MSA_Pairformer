# Interface Contact Prediction Benchmarking

Evaluate MSA Pairformer on the Ovchinnikov et al. protein complex dataset.

## Dataset Setup

1. Download `PDB_benchmark_alignments.zip` from:
   https://datadryad.org/dataset/doi:10.5061/dryad.s00vr

2. Extract to `data/raw_alignments/`:
   ```bash
   mkdir -p data/raw_alignments
   unzip PDB_benchmark_alignments.zip -d data/raw_alignments/
   ```

3. Run preparation script (downloads PDB structures):
   ```bash
   python prepare_ovchinnikov_dataset.py
   ```

## Evaluation

**Run on GPU node** (not login node):
```bash
pbssh  # Connect to GPU node first
python evaluate_interface_contacts.py
```

Results saved to `results/interface_contact_results.csv`.

## Reference

Ovchinnikov et al. "Protein structure determination using metagenome sequence data" (Science, 2017)
