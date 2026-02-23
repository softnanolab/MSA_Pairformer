#!/usr/bin/env python3
"""
Shared utilities for MSA Pairformer benchmarking scripts.

This module provides common functions for:
- Downloading PDB structures from RCSB
- Extracting sequences from PDB chains
- Generating paired MSAs using ColabFold API
- Parsing and saving paired MSA files
"""

import urllib.request
import ssl
import time
import tarfile
import tempfile
import requests
from pathlib import Path
from typing import Tuple


# Constants
CONTACT_THRESHOLD = 8.0
MAX_SEQ_LENGTH = 1024

# Amino acid 3-letter to 1-letter mapping
CODE2AA = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",  # Selenomethionine -> Methionine
}


def download_pdb(pdb_id: str, output_path: Path) -> bool:
    """
    Download PDB structure from RCSB.

    Args:
        pdb_id: PDB identifier (e.g., "1EFP")
        output_path: Path where to save the PDB file

    Returns:
        True if download successful, False otherwise
    """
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
        print(f"  Error downloading PDB: {e}")
        return False


def extract_sequence_from_pdb(pdb_path: Path, chain_id: str) -> str:
    """
    Extract amino acid sequence from a PDB chain.

    Args:
        pdb_path: Path to PDB file
        chain_id: Chain identifier (e.g., "A")

    Returns:
        Single-letter amino acid sequence
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)

    sequence = []
    for model in structure:
        for chain in model:
            if chain.id != chain_id:
                continue
            for residue in chain:
                # Skip hetero atoms (water, ligands, etc.)
                if residue.id[0] != ' ':
                    continue
                # Must have CA atom to be a valid residue
                if 'CA' not in residue:
                    continue
                res_name = residue.resname
                if res_name in CODE2AA:
                    sequence.append(CODE2AA[res_name])
                else:
                    sequence.append('X')  # Unknown
        break  # Only first model

    return ''.join(sequence)


def extract_all_sequences_from_pdb(pdb_path: Path) -> dict:
    """
    Extract amino acid sequences from all chains in a PDB file.

    Args:
        pdb_path: Path to PDB file

    Returns:
        Dictionary mapping chain_id -> sequence
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)

    chains = {}
    for model in structure:
        for chain in model:
            sequence = []
            for residue in chain:
                # Skip hetero atoms (water, ligands, etc.)
                if residue.id[0] != ' ':
                    continue
                # Must have CA atom to be a valid residue
                if 'CA' not in residue:
                    continue
                res_name = residue.resname
                if res_name in CODE2AA:
                    sequence.append(CODE2AA[res_name])
                else:
                    sequence.append('X')  # Unknown
            if sequence:  # Only add non-empty chains
                chains[chain.id] = ''.join(sequence)
        break  # Only first model

    return chains


def generate_paired_msa(
    seq_a: str,
    seq_b: str,
    output_file: Path,
    prefix: str,
    host_url: str = "https://api.colabfold.com",
    genomic_distance: int = 1
) -> bool:
    """
    Generate paired MSA using ColabFold API.

    This mirrors the approach in the MSA_Pairformer notebook.
    Default genomic_distance=1 matches the notebook recommendations for paired MSA generation.

    Args:
        seq_a: First protein sequence
        seq_b: Second protein sequence
        output_file: Path where to save the paired MSA
        prefix: Prefix for sequence identifiers
        host_url: ColabFold API URL
        genomic_distance: Genomic distance parameter for pairing

    Returns:
        True if MSA generation successful, False otherwise
    """
    print(f"  Generating paired MSA via ColabFold...")

    # Create query with two sequences
    query = f">{prefix}_101\n{seq_a}\n>{prefix}_102\n{seq_b}\n"
    mode = f"paircomplete-pairfilterprox_{genomic_distance}"

    try:
        # Submit job
        response = requests.post(
            f'{host_url}/ticket/pair',
            data={'q': query, 'mode': mode},
            timeout=30
        )
        if response.status_code != 200:
            print(f"  Error submitting job: {response.text}")
            return False

        job_id = response.json()['id']
        print(f"  Job submitted: {job_id}")

        # Wait for completion
        while True:
            response = requests.get(f'{host_url}/ticket/{job_id}', timeout=30)
            status = response.json().get('status', 'UNKNOWN')
            if status == "COMPLETE":
                break
            elif status == "ERROR":
                print(f"  Job failed")
                return False
            print(f"  Status: {status}")
            time.sleep(5)

        # Download results
        with tempfile.TemporaryDirectory() as tmpdir:
            tar_path = Path(tmpdir) / f"{job_id}.tar.gz"
            response = requests.get(f'{host_url}/result/download/{job_id}', timeout=60)
            with open(tar_path, 'wb') as f:
                f.write(response.content)

            # Extract
            with tarfile.open(tar_path) as tar:
                tar.extractall(tmpdir)

            # Parse and save paired MSA
            pair_a3m = Path(tmpdir) / 'pair.a3m'
            if not pair_a3m.exists():
                print(f"  Error: pair.a3m not found")
                return False

            # Parse the paired A3M and stitch sequences
            parse_and_save_paired_msa(pair_a3m, output_file, len(seq_a), len(seq_b))

        return True

    except Exception as e:
        print(f"  Error generating MSA: {e}")
        import traceback
        traceback.print_exc()
        return False


def parse_and_save_paired_msa(a3m_path: Path, output_file: Path, len_a: int, len_b: int) -> None:
    """
    Parse paired A3M and save as simple FASTA with stitched sequences.

    Args:
        a3m_path: Path to paired A3M file from ColabFold
        output_file: Path where to save the processed MSA
        len_a: Length of first sequence
        len_b: Length of second sequence
    """
    # Separate MSAs by chain ID
    raw_msas = {}
    update_M = True
    M = None

    with open(a3m_path, 'r') as f:
        for line in f:
            if "\x00" in line:
                line = line.replace("\x00", "")
                update_M = True

            if line.startswith(">") and update_M:
                # Extract chain ID (101, 102, etc.)
                M = int(line[1:].rstrip().split('_')[-1])
                update_M = False
                if M not in raw_msas:
                    raw_msas[M] = []

            if M is not None:
                raw_msas[M].append(line.rstrip())

    # Parse each chain's MSA
    def parse_entries(lines):
        entries = []
        i = 0
        while i < len(lines):
            if lines[i].startswith('>'):
                header = lines[i]
                seq_lines = []
                i += 1
                while i < len(lines) and not lines[i].startswith('>'):
                    if lines[i].strip():
                        seq_lines.append(lines[i])
                    i += 1
                entries.append({'header': header, 'sequence': ''.join(seq_lines)})
            else:
                i += 1
        return entries

    seq_ids = sorted(raw_msas.keys())
    if len(seq_ids) < 2:
        raise ValueError(f"Expected 2 chains, got {len(seq_ids)}")

    parsed_msas = {sid: parse_entries(raw_msas[sid]) for sid in seq_ids}
    min_entries = min(len(parsed_msas[sid]) for sid in seq_ids)

    # Write stitched MSA
    with open(output_file, 'w') as f:
        for i in range(min_entries):
            if i == 0:
                header = f">query_len{len_a}_len{len_b}"
            else:
                # Combine headers
                headers = [parsed_msas[sid][i]['header'].lstrip('>') for sid in seq_ids]
                header = f">{'_'.join(headers)}"

            # Stitch sequences
            sequence = ''.join(parsed_msas[sid][i]['sequence'].replace('\x00', '') for sid in seq_ids)
            f.write(f"{header}\n{sequence}\n")

    print(f"  Saved {min_entries} sequences to {output_file}")
