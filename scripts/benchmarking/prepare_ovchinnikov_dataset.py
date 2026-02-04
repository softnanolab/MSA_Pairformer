#!/usr/bin/env python3
"""
Prepare the Ovchinnikov et al. protein complex dataset for benchmarking.

Expects MSA files to already be downloaded and extracted to data/raw_alignments/
See README.md for download instructions.
"""

import os
import json
import urllib.request
import ssl
from pathlib import Path
from typing import Tuple
from Bio import SeqIO

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
RAW_MSA_DIR = DATA_DIR / "raw_alignments"
STRUCTURES_DIR = DATA_DIR / "structures"
METADATA_FILE = DATA_DIR / "metadata.json"

MAX_SEQ_LENGTH = 1024  # Paper excludes >1024 for MSA Transformer comparison


def download_pdb(pdb_id: str, output_path: Path) -> bool:
    """Download PDB structure from RCSB."""
    if output_path.exists():
        return True
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    print(f"  Downloading PDB {pdb_id}...")
    try:
        ctx = ssl.create_default_context()
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=60, context=ctx) as response:
            with open(output_path, 'wb') as f:
                f.write(response.read())
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def parse_msa_filename(filename: str) -> Tuple[str, str, str]:
    """Parse PDBID_ChainA_PDBID_ChainB.fas -> (pdb_id, chain_a, chain_b)"""
    name = Path(filename).stem
    parts = name.split('_')
    pdb_id = parts[0].upper()
    chain_a = parts[1]
    chain_b = parts[3]
    return pdb_id, chain_a, chain_b


def get_chain_lengths_from_pdb(pdb_path: Path, chain_a: str, chain_b: str) -> Tuple[int, int]:
    """Extract sequence lengths for each chain from PDB."""
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    len_a = len_b = 0
    for model in structure:
        for chain in model:
            n_res = sum(1 for res in chain if res.id[0] == ' ' and 'CA' in res)
            if chain.id == chain_a:
                len_a = n_res
            elif chain.id == chain_b:
                len_b = n_res
    return len_a, len_b


def get_chain_break_from_msa(msa_path: Path, len_a: int) -> int:
    """Find chain break index in alignment coordinates."""
    records = list(SeqIO.parse(msa_path, "fasta"))
    query_seq = str(records[0].seq)
    seq_pos = 0
    for i, char in enumerate(query_seq):
        if char != '-':
            seq_pos += 1
        if seq_pos == len_a:
            return i + 1
    return len_a


def main():
    print("=" * 60)
    print("Preparing Ovchinnikov et al. Dataset")
    print("=" * 60)

    if not RAW_MSA_DIR.exists():
        print(f"Error: {RAW_MSA_DIR} not found.")
        print("Please download the dataset first. See README.md for instructions.")
        return

    STRUCTURES_DIR.mkdir(parents=True, exist_ok=True)
    msa_files = list(RAW_MSA_DIR.glob("*.fas"))
    print(f"Found {len(msa_files)} MSA files\n")

    metadata = []
    for msa_path in sorted(msa_files):
        print(f"Processing: {msa_path.name}")
        try:
            pdb_id, chain_a, chain_b = parse_msa_filename(msa_path.name)
            pdb_path = STRUCTURES_DIR / f"{pdb_id}.pdb"

            if not download_pdb(pdb_id, pdb_path):
                continue

            len_a, len_b = get_chain_lengths_from_pdb(pdb_path, chain_a, chain_b)
            if len_a == 0 or len_b == 0:
                print(f"  Warning: Could not get chain lengths")
                continue

            chain_break_idx = get_chain_break_from_msa(msa_path, len_a)
            total_length = len_a + len_b
            exceeds_max = total_length > MAX_SEQ_LENGTH

            print(f"  Chains: {chain_a}({len_a}) + {chain_b}({len_b}) = {total_length}")
            if exceeds_max:
                print(f"  [EXCLUDED: >{MAX_SEQ_LENGTH} residues]")

            metadata.append({
                "msa_file": str(msa_path.relative_to(SCRIPT_DIR)),
                "pdb_file": str(pdb_path.relative_to(SCRIPT_DIR)),
                "pdb_id": pdb_id,
                "chain_a": chain_a,
                "chain_b": chain_b,
                "chain_break_idx": chain_break_idx,
                "len_chain_a": len_a,
                "len_chain_b": len_b,
                "total_length": total_length,
                "exceeds_max_length": exceeds_max
            })
        except Exception as e:
            print(f"  Error: {e}")

    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)

    included = [m for m in metadata if not m['exceeds_max_length']]
    excluded = [m for m in metadata if m['exceeds_max_length']]
    print(f"\n{'='*60}")
    print(f"Total: {len(metadata)} | Included: {len(included)} | Excluded: {len(excluded)}")
    print(f"Metadata saved to: {METADATA_FILE}")


if __name__ == "__main__":
    main()
