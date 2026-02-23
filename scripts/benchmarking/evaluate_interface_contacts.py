#!/usr/bin/env python3
"""
Evaluate MSA Pairformer on interface contact prediction.

This script computes P@K (precision at K) where K is the number of true interface contacts.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
from torch.nn.functional import one_hot

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d


# Constants
SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results"
CONTACT_THRESHOLD = 8.0  # Angstroms


def get_cb_coordinates(pdb_path: Path, chain_id: str):
    """Extract CB coordinates (CA for glycine) from a PDB chain."""
    from Bio.PDB import PDBParser
    
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    
    coords = []
    for model in structure:
        for chain in model:
            if chain.id != chain_id:
                continue
            for residue in chain:
                if residue.id[0] != ' ':
                    continue
                if 'CA' not in residue:
                    continue
                    
                if residue.resname == 'GLY':
                    coords.append(residue['CA'].coord)
                elif 'CB' in residue:
                    coords.append(residue['CB'].coord)
                else:
                    coords.append(residue['CA'].coord)
        break
    
    return np.array(coords)


def extract_interface_contacts(pdb_path: Path, chain_a: str, chain_b: str, threshold: float = 8.0):
    """Extract interface contacts between two chains."""
    coords_a = get_cb_coordinates(pdb_path, chain_a)
    coords_b = get_cb_coordinates(pdb_path, chain_b)

    len_a, len_b = len(coords_a), len(coords_b)
    if len_a == 0 or len_b == 0:
        raise ValueError(f"Could not extract coordinates for chains {chain_a} ({len_a}) and {chain_b} ({len_b})")

    # Compute cross-chain distances
    cross_distances = np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=-1)

    # Create contact matrix
    total_len = len_a + len_b
    contact_matrix = np.zeros((total_len, total_len), dtype=np.float32)
    interface_contacts = (cross_distances <= threshold).astype(np.float32)
    contact_matrix[:len_a, len_a:] = interface_contacts
    contact_matrix[len_a:, :len_a] = interface_contacts.T

    return contact_matrix, len_a, len_b


def extract_all_contacts(pdb_path: Path, chain_a: str, chain_b: str, threshold: float = 8.0):
    """Extract all contacts (intra-chain + inter-chain)."""
    coords_a = get_cb_coordinates(pdb_path, chain_a)
    coords_b = get_cb_coordinates(pdb_path, chain_b)

    len_a, len_b = len(coords_a), len(coords_b)
    if len_a == 0 or len_b == 0:
        raise ValueError(f"Could not extract coordinates for chains {chain_a} ({len_a}) and {chain_b} ({len_b})")

    # Concatenate coordinates
    all_coords = np.concatenate([coords_a, coords_b], axis=0)
    total_len = len_a + len_b

    # Compute all pairwise distances
    distances = np.linalg.norm(all_coords[:, None, :] - all_coords[None, :, :], axis=-1)

    # Create contact matrix
    contact_matrix = (distances <= threshold).astype(np.float32)
    # Set diagonal to 0 (no self-contacts)
    np.fill_diagonal(contact_matrix, 0)

    return contact_matrix, len_a, len_b


def compute_precision_at_k(predictions: np.ndarray, targets: np.ndarray, len_a: int, len_b: int, interface_only: bool = True):
    """Compute precision at K for contact prediction.

    Args:
        predictions: Predicted contact matrix
        targets: Ground truth contact matrix
        len_a: Length of chain A
        len_b: Length of chain B
        interface_only: If True, only consider cross-chain contacts; if False, consider all contacts

    Returns:
        Tuple of (precision, k) where k is the number of true contacts
    """
    total_len = len_a + len_b

    # Resize predictions if needed
    if predictions.shape[0] != total_len:
        pred_len = predictions.shape[0]
        if pred_len > total_len:
            predictions = predictions[:total_len, :total_len]
        else:
            padded = np.zeros((total_len, total_len), dtype=predictions.dtype)
            padded[:pred_len, :pred_len] = predictions
            predictions = padded

    if interface_only:
        # Extract interface region (upper-right block)
        interface_preds = predictions[:len_a, len_a:].flatten()
        interface_targets = targets[:len_a, len_a:].flatten()

        k = int(interface_targets.sum())
        if k == 0:
            return 0.0, 0

        # Top K predictions
        sorted_indices = np.argsort(interface_preds)[::-1][:k]
        true_positives = interface_targets[sorted_indices].sum()
    else:
        # Use all contacts (upper triangle to avoid double counting)
        pred_flat = []
        target_flat = []
        for i in range(total_len):
            for j in range(i + 1, total_len):
                pred_flat.append(predictions[i, j])
                target_flat.append(targets[i, j])

        pred_flat = np.array(pred_flat)
        target_flat = np.array(target_flat)

        k = int(target_flat.sum())
        if k == 0:
            return 0.0, 0

        # Top K predictions
        sorted_indices = np.argsort(pred_flat)[::-1][:k]
        true_positives = target_flat[sorted_indices].sum()

    return float(true_positives) / k, k


def run_inference(model: MSAPairformer, msa_path: Path, chain_break_idx: int, device: torch.device, max_seqs: int = 512):
    """Run MSA Pairformer inference using Cb-Cb contact head (layer 15) for interface contact prediction."""
    msa_obj = MSA(
        msa_file_path=str(msa_path),
        max_seqs=max_seqs,
        max_length=10240,
        diverse_select_method="hhfilter",
    )

    # Prepare tensors
    msa_tokenized_t = msa_obj.diverse_tokenized_msa
    msa_seq_len = msa_tokenized_t.shape[1]
    msa_onehot_t = one_hot(msa_tokenized_t, num_classes=len(aa2tok_d)).unsqueeze(0).float().to(device)

    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tokenized_t.unsqueeze(0))
    mask, msa_mask = mask.to(device), msa_mask.to(device)
    full_mask, pairwise_mask = full_mask.to(device), pairwise_mask.to(device)

    with torch.no_grad():
        with torch.amp.autocast(dtype=torch.bfloat16, device_type="cuda" if device.type == "cuda" else "cpu"):
            res = model.predict_cb_contacts(
                msa=msa_onehot_t.to(torch.bfloat16),
                mask=mask,
                msa_mask=msa_mask,
                full_mask=full_mask,
                pairwise_mask=pairwise_mask,
                complex_chain_break_indices=[[chain_break_idx]],
            )

    return res['predicted_cb_contacts'].squeeze().float().cpu().numpy(), msa_seq_len


def main():
    parser = argparse.ArgumentParser(description="Evaluate MSA Pairformer on interface contact prediction")
    parser.add_argument("--include-long", action="store_true", help="Include complexes >1024 residues")
    parser.add_argument("--max-seqs", type=int, default=512, help="Maximum MSA depth")
    parser.add_argument("--base-data-dir", type=Path, required=False, help="Base directory for datasets")
    parser.add_argument("--dataset", type=str, choices=['ovchinnikov_benchmark', 'pdb_multimer_validation', 'pdb_multimer_clustered_test'], required=False, help="Dataset name")
    parser.add_argument("--metadata", type=Path, required=False, help="Path to metadata JSON file (overrides --base-data-dir and --dataset)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV file path")
    args = parser.parse_args()

    # Resolve paths
    if args.metadata:
        metadata_path = args.metadata
        dataset_dir = args.metadata.parent
        dataset_name = args.metadata.parent.name
    elif args.base_data_dir and args.dataset:
        dataset_dir = args.base_data_dir / args.dataset
        metadata_path = dataset_dir / "metadata.json"
        dataset_name = args.dataset
    else:
        print("Error: Must provide either --metadata OR (--base-data-dir AND --dataset)")
        sys.exit(1)

    # Set output path
    if args.output:
        output_path = Path(args.output)
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = RESULTS_DIR / f"{dataset_name}_results.csv"

    print("=" * 60)
    print("MSA Pairformer Interface Contact Prediction Evaluation")
    print("=" * 60)
    print(f"Dataset: {dataset_name}")
    print(f"Metadata: {metadata_path}")
    print()

    if not metadata_path.exists():
        print(f"Error: Metadata file not found at {metadata_path}")
        print("Please run the appropriate dataset preparation script first.")
        sys.exit(1)

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"Loaded {len(metadata)} complexes")
    
    if not args.include_long:
        metadata = [m for m in metadata if not m['exceeds_max_length']]
        print(f"After filtering (≤1024 residues): {len(metadata)} complexes")
    
    if len(metadata) == 0:
        print("No complexes to evaluate.")
        sys.exit(1)
    
    # Setup
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    
    if device.type == 'cpu':
        print("\nWARNING: Running on CPU will be very slow.\n")
    
    # Load model
    print("\nLoading MSA Pairformer model...")
    model = MSAPairformer.from_pretrained(device=device).to(torch.bfloat16)
    model.eval()
    print("Model loaded")
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Evaluate
    results = []
    for entry in tqdm(metadata, desc="Evaluating"):
        pdb_id = entry['pdb_id']
        chain_a, chain_b = entry['chain_a'], entry['chain_b']
        target_name = f"{pdb_id}_{chain_a}_{chain_b}"

        # Resolve paths relative to dataset directory
        msa_path = dataset_dir / entry['msa_file']
        pdb_path = dataset_dir / entry['pdb_file']
        
        if not msa_path.exists() or not pdb_path.exists():
            print(f"  Skipping {target_name} - files not found")
            continue
        
        try:
            # Ground truth - interface contacts
            interface_contact_matrix, len_a, len_b = extract_interface_contacts(
                pdb_path, chain_a, chain_b, CONTACT_THRESHOLD
            )
            n_interface_contacts = int(interface_contact_matrix[:len_a, len_a:].sum())

            # Ground truth - all contacts
            all_contact_matrix, _, _ = extract_all_contacts(
                pdb_path, chain_a, chain_b, CONTACT_THRESHOLD
            )
            # Count upper triangle only (to avoid double counting)
            n_all_contacts = int(np.triu(all_contact_matrix, k=1).sum())

            if n_interface_contacts == 0:
                print(f"  Skipping {target_name} - no interface contacts")
                continue

            # Inference
            predictions, msa_len = run_inference(
                model, msa_path, entry['chain_break_idx'], device, args.max_seqs
            )

            # Check alignment
            expected_len = len_a + len_b
            if msa_len != expected_len:
                print(f"  ⚠️ {target_name}: MSA length ({msa_len}) != expected ({expected_len})")

            # Compute interface P@K
            interface_precision, interface_k = compute_precision_at_k(
                predictions, interface_contact_matrix, len_a, len_b, interface_only=True
            )

            # Compute combined P@K (all contacts)
            combined_precision, combined_k = compute_precision_at_k(
                predictions, all_contact_matrix, len_a, len_b, interface_only=False
            )

            results.append({
                'dataset': dataset_name,
                'target': target_name,
                'pdb_id': pdb_id,
                'chain_a': chain_a,
                'chain_b': chain_b,
                'len_a': len_a,
                'len_b': len_b,
                'n_interface_contacts': interface_k,
                'n_all_contacts': combined_k,
                'interface_precision_at_k': interface_precision,
                'combined_precision_at_k': combined_precision
            })

        except Exception as e:
            print(f"  Error processing {target_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not results:
        print("\nNo results.")
        sys.exit(1)

    # Save per-protein results
    df = pd.DataFrame(results)
    per_protein_path = output_path.parent / f"{dataset_name}_per_protein.csv"
    df.to_csv(per_protein_path, index=False)
    print(f"\nPer-protein results saved to: {per_protein_path}")

    # Compute summary statistics
    summary = {
        'dataset': dataset_name,
        'n_proteins': len(df),
        'interface_p_at_k': {
            'mean': float(df['interface_precision_at_k'].mean()),
            'median': float(df['interface_precision_at_k'].median()),
            'std': float(df['interface_precision_at_k'].std()),
            'min': float(df['interface_precision_at_k'].min()),
            'max': float(df['interface_precision_at_k'].max())
        },
        'combined_p_at_k': {
            'mean': float(df['combined_precision_at_k'].mean()),
            'median': float(df['combined_precision_at_k'].median()),
            'std': float(df['combined_precision_at_k'].std()),
            'min': float(df['combined_precision_at_k'].min()),
            'max': float(df['combined_precision_at_k'].max())
        },
        'total_interface_contacts': int(df['n_interface_contacts'].sum()),
        'total_all_contacts': int(df['n_all_contacts'].sum()),
        'mean_len_a': float(df['len_a'].mean()),
        'mean_len_b': float(df['len_b'].mean())
    }

    # Save summary JSON
    summary_path = output_path.parent / f"{dataset_name}_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Dataset: {dataset_name}")
    print(f"Proteins evaluated: {summary['n_proteins']}")
    print()
    print("Interface P@K (cross-chain contacts only):")
    print(f"  Median: {summary['interface_p_at_k']['median']:.4f}")
    print(f"  Mean:   {summary['interface_p_at_k']['mean']:.4f}")
    print(f"  Std:    {summary['interface_p_at_k']['std']:.4f}")
    print()
    print("Combined P@K (all contacts):")
    print(f"  Median: {summary['combined_p_at_k']['median']:.4f}")
    print(f"  Mean:   {summary['combined_p_at_k']['mean']:.4f}")
    print(f"  Std:    {summary['combined_p_at_k']['std']:.4f}")


if __name__ == "__main__":
    main()
