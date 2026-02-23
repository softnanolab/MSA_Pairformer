# PDB Multimer Clustered Test Set - Evaluation Status

**Date:** 2026-02-11
**Status:** ⚠️ INTERFACE P@K ISSUE IDENTIFIED

## Summary

Successfully refactored dataset preparation and evaluation pipeline, but discovered a critical issue with interface contact prediction that needs investigation.

## What Was Completed

### 1. Dataset Preparation
- ✅ Refactored to use MINT clustered test set (373 binary complexes)
- ✅ Implemented sequence-to-chain ID matching (exact matching)
- ✅ Tested on 3 proteins successfully (7urv, 5gpy, 2a1j)
- 🔄 **Full dataset preparation RUNNING (Job ID: 2278591)**
  - Expected completion: ~24 hours
  - Progress: Check `scripts/benchmarking/IMPLEMENTATION_STATUS.md`
  - Resume if interrupted: `--skip-existing` flag supported

### 2. Evaluation Pipeline
- ✅ Modified evaluation script to compute TWO metrics:
  - **Interface P@K**: Precision@K for cross-chain contacts only
  - **Combined P@K**: Precision@K for all contacts (intra + inter)
- ✅ Outputs both `per_protein.csv` and `summary.json`
- ✅ Tested evaluation pipeline on 3 proteins

## 🔴 Critical Issue Discovered: Interface P@K Near Zero

### Test Results (3 Proteins)

| Protein | Interface Contacts | Interface P@K | Combined P@K |
|---------|-------------------|---------------|--------------|
| 7urv | 43 | 0.0000 | 0.4325 |
| 5gpy | 98 | 0.0000 | 0.6450 |
| 2a1j | 62 | 0.0161 | 0.6891 |
| **Summary** | - | **0.0054** | **0.5889** |

### Problem Analysis

Through detailed debugging, we found:

1. **Chain Break Artifact**: The model predicts high contact probabilities at the stitched chain break location (e.g., A[215-217] ↔ B[0-2]) instead of at true interface contacts

2. **True Contacts Ignored**: Actual interface contacts (e.g., A[110-114] ↔ B[207-209]) receive very low prediction scores (~0.0002) compared to chain break artifacts (~0.21)

3. **Combined P@K Works**: The model performs reasonably well on combined (all) contacts (~0.59 P@K), suggesting it's not a general model issue

### Root Cause Hypothesis

The MSA Pairformer contact heads (both Cb-Cb at layer 15 and ConFind at layer 18) appear to:
- Not be specifically trained for cross-chain contact prediction in stitched MSAs
- Pick up the chain break as a structural artifact/signal
- Predict intra-chain contacts well but fail on inter-chain contacts

### Evidence

Debug run on 7urv showed:
```
Ground truth interface contacts: 43
Top predicted interfaces: A[216-217] ↔ B[0-2] (CHAIN BREAK!)
True interface contacts: A[110-114] ↔ B[207-209] (ACTUAL INTERFACE)
Top prediction values: 0.21, 0.19, 0.15
True contact values: 0.00022, 0.00015, 0.00011
```

## Next Steps

### Option 1: Investigate Model Training (Recommended)
- Check if contact heads were trained on protein complexes
- Investigate if special preprocessing is needed for complexes
- Contact model authors or check papers/notebooks for complex handling

### Option 2: Post-Process Predictions
- Mask out predictions near chain breaks (e.g., ±5 residues from break)
- Normalize predictions differently for interface vs intra-chain regions
- Try alternative prediction methods (e.g., directly from pairwise representations)

### Option 3: Use Alternative Method
- Try using raw pairwise representations instead of contact heads
- Use a threshold on pairwise representation values
- Train a simple logistic regression on pairwise features

### Option 4: Validate with Known Benchmarks
- Test on Ovchinnikov benchmark (if it has interface contacts)
- Check if this issue exists in published results
- Compare with other protein complex contact prediction methods

## Current Files

### Evaluation Outputs (3 test proteins)
- **Per-protein results**: `scripts/benchmarking/results/pdb_multimer_clustered_test_per_protein.csv`
- **Summary**: `scripts/benchmarking/results/pdb_multimer_clustered_test_summary.json`

### Dataset Preparation
- **Job ID**: 2278591 (RUNNING)
- **Progress**: `scripts/benchmarking/IMPLEMENTATION_STATUS.md`
- **Output**: `~/benchmarking_data/pdb_multimer_clustered_test/`

### Logs
- Evaluation: `logs/evaluate_2278590.out`
- Preparation: `logs/prepare_pdb_multimer_2278591.out`
- Debug runs: `logs/debug_*.out`

## Commands

### Check dataset preparation progress:
```bash
tail -f scripts/benchmarking/IMPLEMENTATION_STATUS.md
squeue -j 2278591
```

### Resume preparation if interrupted:
```bash
sbatch scripts/benchmarking/submit_prepare_pdb_multimer.sh ~/benchmarking_data
```

### Run evaluation (after fixing interface P@K issue):
```bash
sbatch scripts/benchmarking/submit_evaluate.sh ~/benchmarking_data pdb_multimer_clustered_test 512
```

## Files Modified

1. `scripts/benchmarking/common.py` - Added `extract_all_sequences_from_pdb()`
2. `scripts/benchmarking/prepare_pdb_multimer_dataset.py` - Complete rewrite for clustered dataset
3. `scripts/benchmarking/evaluate_interface_contacts.py` - Added combined P@K, modified outputs
4. `scripts/benchmarking/submit_prepare_pdb_multimer.sh` - Updated time limit
5. `scripts/benchmarking/submit_evaluate.sh` - Fixed partition name
6. `scripts/benchmarking/README.md` - Updated documentation

## Conclusion

The infrastructure is complete and working, but the **interface contact prediction needs investigation** before meaningful evaluation can be done. The combined P@K metric works and shows reasonable performance (~0.59), but the interface-specific metric fails due to chain break artifacts.
