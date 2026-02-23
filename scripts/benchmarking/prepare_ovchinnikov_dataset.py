#!/usr/bin/env python3
"""
Prepare the Ovchinnikov et al. protein complex dataset for benchmarking.

This script:
1. Parses raw_alignments folder to get PDB IDs and chain IDs
2. Downloads PDB structures from RCSB
3. Extracts sequences from PDB chains
4. Generates paired MSAs using ColabFold API
5. Saves metadata with correct chain lengths
"""

import argparse
import json
from pathlib import Path
from typing import Tuple

# Import shared utilities
from common import (
    download_pdb,
    extract_sequence_from_pdb,
    generate_paired_msa,
    MAX_SEQ_LENGTH
)


def parse_msa_filename(filename: str) -> Tuple[str, str, str]:
    """Parse PDBID_ChainA_PDBID_ChainB.fas -> (pdb_id, chain_a, chain_b)"""
    name = Path(filename).stem
    parts = name.split('_')
    pdb_id = parts[0].upper()
    chain_a = parts[1]
    chain_b = parts[3]
    return pdb_id, chain_a, chain_b


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Ovchinnikov et al. benchmark dataset"
    )
    parser.add_argument(
        '--base-data-dir',
        type=Path,
        required=True,
        help='Base directory for dataset storage'
    )
    parser.add_argument(
        '--raw-msas-dir',
        type=Path,
        default=None,
        help='Directory containing raw MSA alignments (optional)'
    )
    args = parser.parse_args()

    # Set up directory paths
    dataset_dir = args.base_data_dir / "ovchinnikov_benchmark"
    raw_msa_dir = args.raw_msas_dir if args.raw_msas_dir else dataset_dir / "raw_alignments"
    structures_dir = dataset_dir / "structures"
    generated_msa_dir = dataset_dir / "msas"
    metadata_file = dataset_dir / "metadata.json"

    print("=" * 60)
    print("Preparing Ovchinnikov Benchmark Dataset")
    print("=" * 60)
    print(f"Dataset directory: {dataset_dir}")
    print(f"Raw MSAs directory: {raw_msa_dir}")
    print()

    if not raw_msa_dir.exists():
        print(f"Error: {raw_msa_dir} not found.")
        print("Please download the dataset first. See README.md for instructions.")
        return

    structures_dir.mkdir(parents=True, exist_ok=True)
    generated_msa_dir.mkdir(parents=True, exist_ok=True)
    
    # Get list of complexes from raw_alignments filenames
    msa_files = list(raw_msa_dir.glob("*.fas"))
    print(f"Found {len(msa_files)} complexes\n")

    metadata = []
    for msa_path in sorted(msa_files):
        print(f"Processing: {msa_path.name}")
        try:
            pdb_id, chain_a, chain_b = parse_msa_filename(msa_path.name)
            pdb_path = structures_dir / f"{pdb_id}.pdb"

            # Download PDB
            if not download_pdb(pdb_id, pdb_path):
                continue

            # Extract sequences from PDB
            seq_a = extract_sequence_from_pdb(pdb_path, chain_a)
            seq_b = extract_sequence_from_pdb(pdb_path, chain_b)

            if not seq_a or not seq_b:
                print(f"  Warning: Could not extract sequences for chains {chain_a} ({len(seq_a) if seq_a else 0}) and {chain_b} ({len(seq_b) if seq_b else 0})")
                continue

            len_a, len_b = len(seq_a), len(seq_b)
            total_length = len_a + len_b
            exceeds_max = total_length > MAX_SEQ_LENGTH

            print(f"  Chains: {chain_a}({len_a}) + {chain_b}({len_b}) = {total_length}")

            if exceeds_max:
                print(f"  [EXCLUDED: >{MAX_SEQ_LENGTH} residues]")

            # Generate paired MSA
            output_msa = generated_msa_dir / f"{pdb_id}_{chain_a}_{chain_b}.a3m"

            if not output_msa.exists():
                success = generate_paired_msa(
                    seq_a=seq_a,
                    seq_b=seq_b,
                    output_file=output_msa,
                    prefix=f"{pdb_id}_{chain_a}_{chain_b}"
                )
                if not success:
                    print(f"  Skipping - MSA generation failed")
                    continue
            else:
                print(f"  MSA already exists: {output_msa}")

            metadata.append({
                "msa_file": f"msas/{output_msa.name}",
                "pdb_file": f"structures/{pdb_path.name}",
                "pdb_id": pdb_id,
                "chain_a": chain_a,
                "chain_b": chain_b,
                "chain_break_idx": len_a,  # Chain break is after chain A
                "len_chain_a": len_a,
                "len_chain_b": len_b,
                "total_length": total_length,
                "exceeds_max_length": exceeds_max
            })

        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()

    # Save metadata
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    included = [m for m in metadata if not m['exceeds_max_length']]
    excluded = [m for m in metadata if m['exceeds_max_length']]
    print(f"\n{'='*60}")
    print(f"Total: {len(metadata)} | Included: {len(included)} | Excluded: {len(excluded)}")
    print(f"Metadata saved to: {metadata_file}")


if __name__ == "__main__":
    main()
