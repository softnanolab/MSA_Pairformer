#!/usr/bin/env python3
"""
Prepare PDB multimer clustered test dataset for benchmarking.

This script uses the pre-filtered, clustered test set from MINT project:
1. Loads test split from index.json (374 binary complexes with clustering)
2. Matches provided sequences to PDB chain IDs using exact matching
3. Downloads PDB structures
4. Generates paired MSAs using ColabFold API
5. Saves metadata for evaluation with cluster_ids
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

# Import shared utilities
from common import (
    download_pdb,
    extract_all_sequences_from_pdb,
    generate_paired_msa,
    MAX_SEQ_LENGTH
)

# MINT data paths
MINT_INDEX_PATH = Path("/projects/u6bz/public/harsh/MINT/DATA/pdb_mtm_clustered_v1/processed/index.json")
MINT_FEATURES_PATH = Path("/projects/u6bz/public/harsh/MINT/DATA/pdb_mtm_clustered_v1/raw/pdb_features.json")


def load_clustered_test_set() -> List[Dict[str, Any]]:
    """
    Load test set from MINT with chain ID metadata.

    Returns:
        List of test entries with sequences and available chains
    """
    print("Loading clustered test set from MINT...")

    # Load test split with sequences
    with open(MINT_INDEX_PATH) as f:
        index = json.load(f)
    test_entries = [x for x in index if x.get('split') == 'test' and x.get('num_chains') == 2]

    # Load chain ID metadata
    with open(MINT_FEATURES_PATH) as f:
        features = json.load(f)

    # Create lookup dict {pdb_id: chain_ids_list}
    chain_lookup = {
        entry['pdb_id'].upper(): list(entry['chain_lengths'].keys())
        for entry in features
    }

    # Add available chains to test entries
    for entry in test_entries:
        pdb_id = entry['id'].upper()
        if pdb_id in chain_lookup:
            entry['available_chains'] = chain_lookup[pdb_id]
        else:
            entry['available_chains'] = []

    print(f"Loaded {len(test_entries)} test binary complexes")
    return test_entries


def match_sequences_to_chains(
    pdb_chains: Dict[str, str],
    expected_sequences: List[str]
) -> Optional[Dict[int, str]]:
    """
    Match expected sequences to PDB chains using exact matching.

    Args:
        pdb_chains: Dictionary mapping chain_id -> sequence from PDB
        expected_sequences: List of sequences from index.json [seq_a, seq_b]

    Returns:
        Dictionary mapping sequence_index -> chain_id, or None if matching fails
    """
    mapping = {}
    used_chains = set()

    for seq_idx, expected_seq in enumerate(expected_sequences):
        matched = False
        for chain_id, pdb_seq in pdb_chains.items():
            if chain_id not in used_chains and pdb_seq == expected_seq:
                mapping[seq_idx] = chain_id
                used_chains.add(chain_id)
                matched = True
                break

        if not matched:
            return None

    return mapping if len(mapping) == len(expected_sequences) else None


def update_progress_file(progress_file: Path, stats: Dict[str, Any], recent_activity: List[str]) -> None:
    """Update IMPLEMENTATION_STATUS.md with current progress."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    content = f"""# PDB Multimer Clustered Test Set - Progress

**Started:** {stats['started']}
**Last Updated:** {now}

## Progress
- Total: {stats['total']}
- Completed: {stats['completed']} / Failed: {stats['failed']} / Skipped: {stats['skipped']} / Excluded (>1024): {stats['excluded']}

## Mapping Statistics
- Exact matches: {stats['exact_matches']}
- Mapping failures: {stats['mapping_failures']}

## Recent Activity (Last 10)
"""

    for activity in recent_activity[-10:]:
        content += f"{activity}\n"

    with open(progress_file, 'w') as f:
        f.write(content)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare PDB multimer clustered test dataset"
    )
    parser.add_argument(
        '--base-data-dir',
        type=Path,
        required=True,
        help='Base directory for dataset storage'
    )
    parser.add_argument(
        '--max-structures',
        type=int,
        default=None,
        help='Limit number of structures (for testing)'
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Skip if MSA already exists'
    )
    args = parser.parse_args()

    # Set up directory paths - use new directory name
    dataset_dir = args.base_data_dir / "pdb_multimer_clustered_test"
    structures_dir = dataset_dir / "structures"
    msas_dir = dataset_dir / "msas"
    metadata_file = dataset_dir / "metadata.json"
    failed_file = dataset_dir / "failed_complexes.json"
    progress_file = Path("scripts/benchmarking/IMPLEMENTATION_STATUS.md")

    print("=" * 60)
    print("Preparing PDB Multimer Clustered Test Dataset")
    print("=" * 60)
    print(f"Dataset directory: {dataset_dir}")
    print()

    # Create directories
    structures_dir.mkdir(parents=True, exist_ok=True)
    msas_dir.mkdir(parents=True, exist_ok=True)

    # Load clustered test set
    test_entries = load_clustered_test_set()

    if args.max_structures:
        test_entries = test_entries[:args.max_structures]
        print(f"Limited to: {args.max_structures} structures")

    print()

    # Initialize progress tracking
    stats = {
        'started': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total': len(test_entries),
        'completed': 0,
        'failed': 0,
        'skipped': 0,
        'excluded': 0,
        'exact_matches': 0,
        'mapping_failures': 0
    }
    recent_activity = []

    # Initialize progress file
    update_progress_file(progress_file, stats, recent_activity)

    # Process each complex
    metadata = []
    failed = []

    for i, entry in enumerate(test_entries, 1):
        pdb_id = entry['id']
        expected_sequences = entry.get('sequences', [])
        cluster_ids = entry.get('cluster_ids', [])

        if len(expected_sequences) != 2:
            print(f"[{i}/{len(test_entries)}] {pdb_id}: Invalid number of sequences")
            stats['failed'] += 1
            recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: Invalid sequences")
            continue

        print(f"[{i}/{len(test_entries)}] Processing: {pdb_id}")

        try:
            # Check if MSA already exists
            # We don't know chain IDs yet, so check if any MSA for this PDB exists
            existing_msas = list(msas_dir.glob(f"{pdb_id}_*.a3m"))
            if args.skip_existing and existing_msas:
                print(f"  MSA already exists, skipping")
                # Try to reconstruct metadata from existing file
                existing_msa = existing_msas[0]
                pdb_path = structures_dir / f"{pdb_id}.pdb"
                if pdb_path.exists():
                    # Extract chain IDs from filename
                    parts = existing_msa.stem.split('_')
                    if len(parts) == 3:
                        chain_a, chain_b = parts[1], parts[2]
                        seq_a = expected_sequences[0]
                        seq_b = expected_sequences[1]
                        len_a, len_b = len(seq_a), len(seq_b)

                        metadata.append({
                            "msa_file": f"msas/{existing_msa.name}",
                            "pdb_file": f"structures/{pdb_path.name}",
                            "pdb_id": pdb_id,
                            "chain_a": chain_a,
                            "chain_b": chain_b,
                            "chain_break_idx": len_a,
                            "len_chain_a": len_a,
                            "len_chain_b": len_b,
                            "total_length": len_a + len_b,
                            "exceeds_max_length": (len_a + len_b) > MAX_SEQ_LENGTH,
                            "cluster_ids": cluster_ids
                        })
                        stats['skipped'] += 1
                        recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: Skipped (existing)")
                continue

            # Download PDB structure
            pdb_path = structures_dir / f"{pdb_id}.pdb"
            if not download_pdb(pdb_id, pdb_path):
                failed.append({
                    "pdb_id": pdb_id,
                    "error": "PDB download failed",
                    "expected_lengths": [len(seq) for seq in expected_sequences]
                })
                stats['failed'] += 1
                recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: Download failed")
                continue

            # Extract all chain sequences from PDB
            pdb_chains = extract_all_sequences_from_pdb(pdb_path)

            if not pdb_chains:
                print(f"  Warning: No chains extracted from PDB")
                failed.append({
                    "pdb_id": pdb_id,
                    "error": "No chains extracted from PDB",
                    "expected_lengths": [len(seq) for seq in expected_sequences]
                })
                stats['failed'] += 1
                recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: No chains")
                continue

            # Match sequences to chains
            mapping = match_sequences_to_chains(pdb_chains, expected_sequences)

            if mapping is None:
                print(f"  Warning: Sequence-to-chain mapping failed")
                failed.append({
                    "pdb_id": pdb_id,
                    "error": "Sequence-to-chain mapping failed",
                    "expected_lengths": [len(seq) for seq in expected_sequences],
                    "pdb_chains": {chain_id: len(seq) for chain_id, seq in pdb_chains.items()}
                })
                stats['failed'] += 1
                stats['mapping_failures'] += 1
                recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: Mapping failed")
                continue

            # Extract chain IDs (preserving order: 0->chain_a, 1->chain_b)
            chain_a = mapping[0]
            chain_b = mapping[1]
            seq_a = expected_sequences[0]
            seq_b = expected_sequences[1]

            stats['exact_matches'] += 1

            len_a, len_b = len(seq_a), len(seq_b)
            total_length = len_a + len_b
            exceeds_max = total_length > MAX_SEQ_LENGTH

            print(f"  Chains: {chain_a}({len_a}) + {chain_b}({len_b}) = {total_length}")

            if exceeds_max:
                print(f"  [EXCLUDED: >{MAX_SEQ_LENGTH} residues]")
                stats['excluded'] += 1

            # Generate paired MSA
            output_msa = msas_dir / f"{pdb_id}_{chain_a}_{chain_b}.a3m"
            success = generate_paired_msa(
                seq_a=seq_a,
                seq_b=seq_b,
                output_file=output_msa,
                prefix=f"{pdb_id}_{chain_a}_{chain_b}"
            )

            if not success:
                print(f"  Skipping - MSA generation failed")
                failed.append({
                    "pdb_id": pdb_id,
                    "chains": [chain_a, chain_b],
                    "error": "MSA generation failed"
                })
                stats['failed'] += 1
                recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: MSA failed")
                continue

            metadata.append({
                "msa_file": f"msas/{output_msa.name}",
                "pdb_file": f"structures/{pdb_path.name}",
                "pdb_id": pdb_id,
                "chain_a": chain_a,
                "chain_b": chain_b,
                "chain_break_idx": len_a,
                "len_chain_a": len_a,
                "len_chain_b": len_b,
                "total_length": total_length,
                "exceeds_max_length": exceeds_max,
                "cluster_ids": cluster_ids
            })

            stats['completed'] += 1
            recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: Success ({chain_a},{chain_b})")

            # Update progress file every 10 complexes
            if i % 10 == 0:
                update_progress_file(progress_file, stats, recent_activity)

        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            failed.append({
                "pdb_id": pdb_id,
                "error": str(e)
            })
            stats['failed'] += 1
            recent_activity.append(f"[{datetime.now().strftime('%H:%M:%S')}] {pdb_id}: Exception")

    # Final progress update
    update_progress_file(progress_file, stats, recent_activity)

    # Save metadata
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    # Save failed complexes
    if failed:
        with open(failed_file, 'w') as f:
            json.dump(failed, f, indent=2)

    included = [m for m in metadata if not m['exceeds_max_length']]
    excluded = [m for m in metadata if m['exceeds_max_length']]
    print(f"\n{'='*60}")
    print(f"Total: {len(metadata)} | Included: {len(included)} | Excluded: {len(excluded)}")
    print(f"Failed: {len(failed)}")
    print(f"Mapping: {stats['exact_matches']} exact / {stats['mapping_failures']} failures")
    print(f"Metadata saved to: {metadata_file}")
    if failed:
        print(f"Failed complexes saved to: {failed_file}")
    print(f"Progress tracking: {progress_file}")


if __name__ == "__main__":
    main()
