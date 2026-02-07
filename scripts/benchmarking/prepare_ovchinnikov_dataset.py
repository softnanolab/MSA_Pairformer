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

import os
import json
import urllib.request
import ssl
import time
import hashlib
import tarfile
import tempfile
import requests
from pathlib import Path
from typing import Tuple, List, Optional

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
RAW_MSA_DIR = DATA_DIR / "raw_alignments"
STRUCTURES_DIR = DATA_DIR / "structures"
GENERATED_MSA_DIR = DATA_DIR / "generated_msas"
METADATA_FILE = DATA_DIR / "metadata.json"

MAX_SEQ_LENGTH = 1024  # Paper excludes >1024 for MSA Transformer comparison

# Amino acid 3-letter to 1-letter mapping
CODE2AA = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",  # Selenomethionine -> Methionine
}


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
        print(f"  Error downloading PDB: {e}")
        return False


def parse_msa_filename(filename: str) -> Tuple[str, str, str]:
    """Parse PDBID_ChainA_PDBID_ChainB.fas -> (pdb_id, chain_a, chain_b)"""
    name = Path(filename).stem
    parts = name.split('_')
    pdb_id = parts[0].upper()
    chain_a = parts[1]
    chain_b = parts[3]
    return pdb_id, chain_a, chain_b


def extract_sequence_from_pdb(pdb_path: Path, chain_id: str) -> str:
    """Extract amino acid sequence from a PDB chain."""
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
            _parse_and_save_paired_msa(pair_a3m, output_file, len(seq_a), len(seq_b))
        
        return True
        
    except Exception as e:
        print(f"  Error generating MSA: {e}")
        import traceback
        traceback.print_exc()
        return False


def _parse_and_save_paired_msa(a3m_path: Path, output_file: Path, len_a: int, len_b: int):
    """Parse paired A3M and save as simple FASTA with stitched sequences."""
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


def main():
    print("=" * 60)
    print("Preparing Benchmark Dataset")
    print("=" * 60)
    
    if not RAW_MSA_DIR.exists():
        print(f"Error: {RAW_MSA_DIR} not found.")
        print("Please download the dataset first. See README.md for instructions.")
        return
    
    STRUCTURES_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_MSA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get list of complexes from raw_alignments filenames
    msa_files = list(RAW_MSA_DIR.glob("*.fas"))
    print(f"Found {len(msa_files)} complexes\n")
    
    metadata = []
    for msa_path in sorted(msa_files):
        print(f"Processing: {msa_path.name}")
        try:
            pdb_id, chain_a, chain_b = parse_msa_filename(msa_path.name)
            pdb_path = STRUCTURES_DIR / f"{pdb_id}.pdb"
            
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
            output_msa = GENERATED_MSA_DIR / f"{pdb_id}_{chain_a}_{chain_b}.a3m"
            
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
                "msa_file": str(output_msa.relative_to(SCRIPT_DIR)),
                "pdb_file": str(pdb_path.relative_to(SCRIPT_DIR)),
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
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    included = [m for m in metadata if not m['exceeds_max_length']]
    excluded = [m for m in metadata if m['exceeds_max_length']]
    print(f"\n{'='*60}")
    print(f"Total: {len(metadata)} | Included: {len(included)} | Excluded: {len(excluded)}")
    print(f"Metadata saved to: {METADATA_FILE}")


if __name__ == "__main__":
    main()
