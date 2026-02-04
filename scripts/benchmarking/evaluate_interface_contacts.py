#!/usr/bin/env python3
"""
Evaluate MSA Pairformer on interface contact prediction for the Ovchinnikov et al. dataset.

This script computes P@K (precision at K) where K is the number of true interface contacts,
reproducing the evaluation from the MSA Pairformer paper.

NOTE: This script should be run on a GPU node, not on the login node.
On Imperial CX3, first run `pbssh` to connect to a resource node with GPU.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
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

# Default hhfilter path for Imperial CX3
HHFILTER_PATH = "/rds/general/user/ha1822/home/hhsuite/bin/hhfilter"

# Contact distance threshold (Angstroms)
CONTACT_THRESHOLD = 8.0


def get_cb_coordinates(pdb_path: Path, chain_id: str) -> Tuple[np.ndarray, List[int]]:
    """
    Extract CB coordinates (CA for glycine) for a chain from PDB file.

    Returns:
        coords: (N, 3) array of coordinates
        residue_indices: list of residue indices
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)

    coords = []
    residue_indices = []

    for model in structure:
        for chain in model:
            if chain.id != chain_id:
                continue

            for residue in chain:
                # Skip hetero atoms
                if residue.id[0] != ' ':
                    continue

                res_name = residue.resname
                res_idx = residue.id[1]

                # Use CB for all residues except GLY (use CA)
                if res_name == 'GLY':
                    if 'CA' in residue:
                        coords.append(residue['CA'].coord)
                        residue_indices.append(res_idx)
                else:
                    if 'CB' in residue:
                        coords.append(residue['CB'].coord)
                        residue_indices.append(res_idx)
                    elif 'CA' in residue:
                        # Fallback to CA if CB missing
                        coords.append(residue['CA'].coord)
                        residue_indices.append(res_idx)

        break  # Only first model

    return np.array(coords), residue_indices


def extract_interface_contacts(
    pdb_path: Path,
    chain_a: str,
    chain_b: str,
    distance_threshold: float = CONTACT_THRESHOLD
) -> Tuple[np.ndarray, int, int]:
    """
    Extract interface contacts between two chains.

    Returns:
        contact_matrix: (len_a + len_b, len_a + len_b) binary contact matrix
                       where 1 indicates an interface contact (only in cross-chain region)
        len_a: length of chain A
        len_b: length of chain B
    """
    # Get coordinates for each chain
    coords_a, _ = get_cb_coordinates(pdb_path, chain_a)
    coords_b, _ = get_cb_coordinates(pdb_path, chain_b)

    len_a = len(coords_a)
    len_b = len(coords_b)

    if len_a == 0 or len_b == 0:
        raise ValueError(f"Could not extract coordinates for chains {chain_a} ({len_a}) and {chain_b} ({len_b})")

    # Compute cross-chain distance matrix
    # Shape: (len_a, len_b)
    cross_distances = np.linalg.norm(
        coords_a[:, None, :] - coords_b[None, :, :],
        axis=-1
    )

    # Create full contact matrix (len_a + len_b, len_a + len_b)
    total_len = len_a + len_b
    contact_matrix = np.zeros((total_len, total_len), dtype=np.float32)

    # Fill in interface contacts (cross-chain region only)
    interface_contacts = (cross_distances <= distance_threshold).astype(np.float32)

    # Upper right block: chain A (rows) to chain B (cols)
    contact_matrix[:len_a, len_a:] = interface_contacts
    # Lower left block: chain B (rows) to chain A (cols) - symmetric
    contact_matrix[len_a:, :len_a] = interface_contacts.T

    return contact_matrix, len_a, len_b


def compute_interface_precision_at_k(
    predictions: np.ndarray,
    targets: np.ndarray,
    len_a: int,
    len_b: int
) -> Tuple[float, int]:
    """
    Compute precision at K for interface contact prediction.

    Args:
        predictions: (L, L) predicted contact probabilities
        targets: (L, L) binary ground truth contacts (interface only)
        len_a: length of chain A
        len_b: length of chain B

    Returns:
        precision: P@K where K is the number of true interface contacts
        k: number of true interface contacts
    """
    total_len = len_a + len_b

    # Verify shapes
    if predictions.shape != (total_len, total_len):
        # Crop or pad if necessary
        pred_len = predictions.shape[0]
        if pred_len > total_len:
            predictions = predictions[:total_len, :total_len]
        else:
            # Pad with zeros (low confidence)
            padded = np.zeros((total_len, total_len), dtype=predictions.dtype)
            padded[:pred_len, :pred_len] = predictions
            predictions = padded

    if targets.shape != (total_len, total_len):
        raise ValueError(f"Target shape mismatch: {targets.shape} vs expected ({total_len}, {total_len})")

    # Extract interface region predictions and targets
    # Interface region: chain A rows (0:len_a) x chain B cols (len_a:)
    # We consider both upper-right and lower-left blocks

    # Upper-right block
    interface_preds_ur = predictions[:len_a, len_a:].flatten()
    interface_targets_ur = targets[:len_a, len_a:].flatten()

    # Use only upper-right to avoid double counting (matrix is symmetric)
    interface_preds = interface_preds_ur
    interface_targets = interface_targets_ur

    # Number of true interface contacts
    k = int(interface_targets.sum())

    if k == 0:
        print("  Warning: No interface contacts found in ground truth")
        return 0.0, 0

    # Sort by prediction probability (descending) and take top K
    sorted_indices = np.argsort(interface_preds)[::-1]
    top_k_indices = sorted_indices[:k]

    # Compute precision
    true_positives = interface_targets[top_k_indices].sum()
    precision = float(true_positives) / k

    return precision, k


def run_inference(
    model: MSAPairformer,
    msa_path: Path,
    chain_break_idx: int,
    device: torch.device,
    max_seqs: int = 512,
    hhfilter_binary: str = HHFILTER_PATH
) -> np.ndarray:
    """
    Run MSA Pairformer inference on a paired MSA.

    Returns:
        predicted_contacts: (L, L) contact probability matrix
    """
    # Load and process MSA
    msa_obj = MSA(
        msa_file_path=str(msa_path),
        max_seqs=max_seqs,
        max_length=10240,  # Allow long sequences
        diverse_select_method="hhfilter",
        hhfilter_kwargs={"binary": hhfilter_binary}
    )

    # Prepare tensors
    msa_tokenized_t = msa_obj.diverse_tokenized_msa
    n_tokens = len(aa2tok_d)
    msa_onehot_t = one_hot(msa_tokenized_t, num_classes=n_tokens).unsqueeze(0).float().to(device)

    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tokenized_t.unsqueeze(0))
    mask = mask.to(device)
    msa_mask = msa_mask.to(device)
    full_mask = full_mask.to(device)
    pairwise_mask = pairwise_mask.to(device)

    # Run inference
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

    # Get predicted contacts
    predicted_contacts = res['predicted_cb_contacts'].squeeze().cpu().numpy()

    return predicted_contacts


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MSA Pairformer on interface contact prediction"
    )
    parser.add_argument(
        "--include-long",
        action="store_true",
        help="Include complexes exceeding 1024 residues (excluded by default)"
    )
    parser.add_argument(
        "--max-seqs",
        type=int,
        default=512,
        help="Maximum number of sequences in MSA (default: 512)"
    )
    parser.add_argument(
        "--hhfilter",
        type=str,
        default=HHFILTER_PATH,
        help=f"Path to hhfilter binary (default: {HHFILTER_PATH})"
    )
    parser.add_argument(
        "--weights-dir",
        type=str,
        default=None,
        help="Directory containing model weights (default: download from HuggingFace)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(RESULTS_DIR / "interface_contact_results.csv"),
        help="Output CSV file path"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("MSA Pairformer Interface Contact Prediction Evaluation")
    print("=" * 70)

    # Check if metadata exists
    if not METADATA_FILE.exists():
        print(f"Error: Metadata file not found at {METADATA_FILE}")
        print("Please run download_ovchinnikov_dataset.py first.")
        sys.exit(1)

    # Load metadata
    with open(METADATA_FILE, 'r') as f:
        metadata = json.load(f)

    print(f"Loaded metadata for {len(metadata)} complexes")

    # Filter by length if needed
    if not args.include_long:
        metadata = [m for m in metadata if not m['exceeds_max_length']]
        print(f"After filtering (≤1024 residues): {len(metadata)} complexes")

    if len(metadata) == 0:
        print("No complexes to evaluate. Exiting.")
        sys.exit(1)

    # Setup device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    print(f"Using device: {device_name}")

    if device.type == 'cpu':
        print("\nWARNING: Running on CPU will be very slow.")
        print("On Imperial CX3, run 'pbssh' first to get a GPU node.\n")

    # Load model
    print("\nLoading MSA Pairformer model...")
    model = MSAPairformer.from_pretrained(
        weights_dir=args.weights_dir,
        device=device
    ).to(torch.bfloat16)
    model.eval()
    print("Model loaded successfully")

    # Create results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Evaluate each complex
    results = []

    for entry in tqdm(metadata, desc="Evaluating complexes"):
        pdb_id = entry['pdb_id']
        chain_a = entry['chain_a']
        chain_b = entry['chain_b']
        target_name = f"{pdb_id}_{chain_a}_{chain_b}"

        print(f"\n{'='*50}")
        print(f"Processing: {target_name}")
        print(f"{'='*50}")

        msa_path = SCRIPT_DIR / entry['msa_file']
        pdb_path = SCRIPT_DIR / entry['pdb_file']

        if not msa_path.exists():
            print(f"  Error: MSA file not found: {msa_path}")
            continue

        if not pdb_path.exists():
            print(f"  Error: PDB file not found: {pdb_path}")
            continue

        try:
            # Extract ground truth interface contacts
            print(f"  Extracting interface contacts from PDB...")
            contact_matrix, len_a, len_b = extract_interface_contacts(
                pdb_path, chain_a, chain_b, CONTACT_THRESHOLD
            )
            n_interface_contacts = int(contact_matrix[:len_a, len_a:].sum())
            print(f"  Chain lengths: {len_a} + {len_b} = {len_a + len_b}")
            print(f"  Interface contacts (K): {n_interface_contacts}")

            if n_interface_contacts == 0:
                print(f"  Skipping - no interface contacts found")
                continue

            # Run inference
            print(f"  Running MSA Pairformer inference...")
            chain_break_idx = entry['chain_break_idx']
            predicted_contacts = run_inference(
                model=model,
                msa_path=msa_path,
                chain_break_idx=chain_break_idx,
                device=device,
                max_seqs=args.max_seqs,
                hhfilter_binary=args.hhfilter
            )
            print(f"  Prediction shape: {predicted_contacts.shape}")

            # Compute P@K
            precision, k = compute_interface_precision_at_k(
                predicted_contacts, contact_matrix, len_a, len_b
            )
            print(f"  P@K: {precision:.4f} (K={k})")

            results.append({
                'target': target_name,
                'pdb_id': pdb_id,
                'chain_a': chain_a,
                'chain_b': chain_b,
                'len_a': len_a,
                'len_b': len_b,
                'total_length': len_a + len_b,
                'n_interface_contacts': k,
                'precision_at_k': precision
            })

        except Exception as e:
            print(f"  Error processing {target_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Create results DataFrame
    if len(results) == 0:
        print("\nNo results to report. Exiting.")
        sys.exit(1)

    df = pd.DataFrame(results)

    # Save to CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    # Print summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Number of targets evaluated: {len(df)}")
    print(f"Median P@K: {df['precision_at_k'].median():.4f}")
    print(f"Mean P@K: {df['precision_at_k'].mean():.4f}")
    print(f"Std P@K: {df['precision_at_k'].std():.4f}")
    print(f"Min P@K: {df['precision_at_k'].min():.4f}")
    print(f"Max P@K: {df['precision_at_k'].max():.4f}")

    print("\n" + "-" * 70)
    print("Comparison with paper results:")
    print("-" * 70)
    paper_median = 0.53
    our_median = df['precision_at_k'].median()
    print(f"Paper reported median P@K: {paper_median:.2f}")
    print(f"Our median P@K: {our_median:.4f}")

    if abs(our_median - paper_median) < 0.1:
        print("✓ Results are consistent with paper")
    else:
        print("Note: Results differ from paper - this may be due to:")
        print("  - Different MSA preprocessing")
        print("  - Different hhfilter parameters")
        print("  - Random seed differences in MSA subsampling")

    print("\n" + "-" * 70)
    print("Per-target results:")
    print("-" * 70)
    print(df.to_string(index=False))

    print("\nDone!")


if __name__ == "__main__":
    main()
