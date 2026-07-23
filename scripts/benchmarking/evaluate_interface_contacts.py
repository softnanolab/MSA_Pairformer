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
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"
METADATA_FILE = DATA_DIR / "metadata.json"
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


def compute_precision_at_k(predictions: np.ndarray, targets: np.ndarray, len_a: int, len_b: int):
    """Compute precision at K for interface contact prediction."""
    total_len = len_a + len_b
    
    # Cropping/padding here silently misaligns chain B whenever the MSA is longer than
    # the structure: it drops trailing columns rather than the unresolved ones. Use
    # evaluate_zenodo_reference.py, which maps MSA-space -> structure-space via msa_mask.
    if predictions.shape[0] != total_len:
        raise ValueError(
            f"prediction length {predictions.shape[0]} != structure length {total_len}; "
            "refusing to crop (would misalign chain B)"
        )
    
    # Extract interface region (upper-right block)
    interface_preds = predictions[:len_a, len_a:].flatten()
    interface_targets = targets[:len_a, len_a:].flatten()
    
    k = int(interface_targets.sum())
    if k == 0:
        return 0.0, 0
    
    # Top K predictions
    sorted_indices = np.argsort(interface_preds)[::-1][:k]
    true_positives = interface_targets[sorted_indices].sum()
    
    return float(true_positives) / k, k


def run_inference(model: MSAPairformer, msa_path: Path, chain_break_idx: int, device: torch.device, max_seqs: int = 512):
    """Run MSA Pairformer inference using the Cb contact head (layer 15).

    The paper scores Figure 2A with this head against a Cb-Cb <= 8A ground truth and
    states the ConFind head is deliberately unused "to maintain consistency across model
    evaluations" -- scoring ConFind against a Cb ground truth compares two different
    contact definitions.
    """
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
    parser.add_argument("--metadata", type=str, default=str(METADATA_FILE), help="Path to metadata JSON file")
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "results.csv"))
    args = parser.parse_args()
    
    print("=" * 60)
    print("MSA Pairformer Interface Contact Prediction Evaluation")
    print("=" * 60)
    
    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        print(f"Error: Metadata file not found at {metadata_path}")
        print("Please run prepare_ovchinnikov_dataset.py first.")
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
        
        msa_path = SCRIPT_DIR / entry['msa_file']
        pdb_path = SCRIPT_DIR / entry['pdb_file']
        
        if not msa_path.exists() or not pdb_path.exists():
            print(f"  Skipping {target_name} - files not found")
            continue
        
        try:
            # Ground truth
            contact_matrix, len_a, len_b = extract_interface_contacts(
                pdb_path, chain_a, chain_b, CONTACT_THRESHOLD
            )
            n_contacts = int(contact_matrix[:len_a, len_a:].sum())
            
            if n_contacts == 0:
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
            
            # Compute P@K
            precision, k = compute_precision_at_k(predictions, contact_matrix, len_a, len_b)
            
            results.append({
                'target': target_name,
                'pdb_id': pdb_id,
                'len_a': len_a,
                'len_b': len_b,
                'n_contacts': k,
                'precision_at_k': precision
            })
            
        except Exception as e:
            print(f"  Error processing {target_name}: {e}")
            continue
    
    if not results:
        print("\nNo results.")
        sys.exit(1)
    
    # Save and summarize
    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)
    print(f"\nResults saved to: {args.output}")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Targets evaluated: {len(df)}")
    print(f"Median P@K: {df['precision_at_k'].median():.4f}")
    print(f"Mean P@K: {df['precision_at_k'].mean():.4f}")
    print(f"Std P@K: {df['precision_at_k'].std():.4f}")
    print(f"\nPaper median P@K: 0.52")
    print(f"Our median P@K: {df['precision_at_k'].median():.4f}")


if __name__ == "__main__":
    main()
