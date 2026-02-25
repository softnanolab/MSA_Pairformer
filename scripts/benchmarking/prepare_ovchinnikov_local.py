#!/usr/bin/env python3
"""
Prepare Ovchinnikov benchmark using local colabfold_search.

Two modes:
  --prepare-queries  Generate FASTA input for colabfold_search
  --convert          Convert colabfold_search output to MSA_Pairformer format

Workflow:
  1. python prepare_ovchinnikov_local.py --prepare-queries
  2. sbatch run_local_search.sh   (Slurm job, ~1-2h)
  3. python prepare_ovchinnikov_local.py --convert
  4. sbatch run_local_eval.sh     (GPU evaluation)
"""

import json
import argparse
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
METADATA_FILE = DATA_DIR / "metadata.json"
STRUCTURES_DIR = DATA_DIR / "structures"

LOCAL_QUERIES_FILE = DATA_DIR / "local_queries.fasta"
LOCAL_QUERY_ORDER_FILE = DATA_DIR / "local_query_order.json"
LOCAL_SEARCH_OUTPUT_DIR = DATA_DIR / "local_search_output"
LOCAL_MSA_DIR = DATA_DIR / "local_msas"
LOCAL_METADATA_FILE = DATA_DIR / "local_metadata.json"


def extract_sequence_from_pdb(pdb_path: Path, chain_id: str) -> str:
    """Extract amino acid sequence from a PDB chain."""
    from Bio.PDB import PDBParser

    CODE2AA = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
        "MSE": "M",
    }

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)

    sequence = []
    for model in structure:
        for chain in model:
            if chain.id != chain_id:
                continue
            for residue in chain:
                if residue.id[0] != ' ':
                    continue
                if 'CA' not in residue:
                    continue
                res_name = residue.resname
                sequence.append(CODE2AA.get(res_name, 'X'))
        break  # Only first model

    return ''.join(sequence)


def prepare_queries():
    """Generate colon-separated FASTA for colabfold_search complex queries."""
    with open(METADATA_FILE) as f:
        metadata = json.load(f)

    query_order = []

    with open(LOCAL_QUERIES_FILE, 'w') as f:
        for idx, entry in enumerate(metadata):
            pdb_id = entry['pdb_id']
            chain_a = entry['chain_a']
            chain_b = entry['chain_b']
            target_name = f"{pdb_id}_{chain_a}_{chain_b}"

            pdb_path = SCRIPT_DIR / entry['pdb_file']
            if not pdb_path.exists():
                print(f"  Skipping {target_name} - PDB not found: {pdb_path}")
                continue

            seq_a = extract_sequence_from_pdb(pdb_path, chain_a)
            seq_b = extract_sequence_from_pdb(pdb_path, chain_b)

            if not seq_a or not seq_b:
                print(f"  Skipping {target_name} - empty sequence")
                continue

            # Verify chain lengths match metadata
            if len(seq_a) != entry['len_chain_a'] or len(seq_b) != entry['len_chain_b']:
                print(f"  WARNING {target_name}: length mismatch - "
                      f"PDB({len(seq_a)},{len(seq_b)}) vs metadata({entry['len_chain_a']},{entry['len_chain_b']})")

            # ColabFold complex format: colon-separated chains
            f.write(f">{target_name}\n{seq_a}:{seq_b}\n")

            query_order.append({
                "index": len(query_order),
                "target_name": target_name,
                "pdb_id": pdb_id,
                "chain_a": chain_a,
                "chain_b": chain_b,
                "len_a": len(seq_a),
                "len_b": len(seq_b),
                "pdb_file": entry['pdb_file'],
                "exceeds_max_length": entry['exceeds_max_length'],
            })

            print(f"  [{len(query_order)-1}] {target_name}: {len(seq_a)}+{len(seq_b)}={len(seq_a)+len(seq_b)}")

    # Save query order mapping (colabfold_search names output files 0.a3m, 1.a3m, ...)
    with open(LOCAL_QUERY_ORDER_FILE, 'w') as f:
        json.dump(query_order, f, indent=2)

    print(f"\nWrote {len(query_order)} queries to {LOCAL_QUERIES_FILE}")
    print(f"Query order saved to {LOCAL_QUERY_ORDER_FILE}")
    print(f"\nNext: sbatch run_local_search.sh")


def convert_colabfold_complex_a3m(input_a3m: Path, output_fasta: Path, len_a: int, len_b: int):
    """
    Convert colabfold_search complex output to simple stitched FASTA.

    colabfold_search complex output format:
      #len_a,len_b\t1,1          (header with chain lengths)
      >101\t102                  (query headers, tab-separated)
      SEQA_SEQB                  (concatenated query sequence)
      >UniRef_A\tUniRef_B        (paired hit headers)
      seqA_seqB                  (concatenated paired sequence)
      >UniRef_A\t                (unpaired hit for chain A)
      seqA_gaps                  (chain A seq + gaps for chain B)
      >\tUniRef_B                (unpaired hit for chain B)
      gaps_seqB                  (gaps for chain A + chain B seq)

    Output: simple FASTA with >query_len{L1}_len{L2} header, matching API format.
    """
    with open(input_a3m) as f:
        lines = f.readlines()

    entries = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip('\n\r')

        # Skip the #lengths header
        if line.startswith('#'):
            i += 1
            continue

        if line.startswith('>'):
            header = line
            seq_parts = []
            i += 1
            while i < len(lines) and not lines[i].startswith('>') and not lines[i].startswith('#'):
                stripped = lines[i].rstrip('\n\r')
                if stripped:
                    seq_parts.append(stripped)
                i += 1
            sequence = ''.join(seq_parts)
            if sequence:
                entries.append((header, sequence))
        else:
            i += 1

    if not entries:
        raise ValueError(f"No sequences found in {input_a3m}")

    output_fasta.parent.mkdir(parents=True, exist_ok=True)

    with open(output_fasta, 'w') as f:
        for idx, (header, sequence) in enumerate(entries):
            if idx == 0:
                clean_header = f">query_len{len_a}_len{len_b}"
            else:
                # Replace tabs with underscores, strip empty parts
                parts = header.lstrip('>').split('\t')
                parts = [p.strip() for p in parts if p.strip()]
                clean_header = f">{'_'.join(parts)}"

            # Remove insertions (lowercase) for length verification
            upper_only = re.sub(r'[a-z]', '', sequence)
            expected_len = len_a + len_b
            if idx == 0 and len(upper_only) != expected_len:
                print(f"  WARNING: query length {len(upper_only)} != expected {expected_len}")

            f.write(f"{clean_header}\n{sequence}\n")

    return len(entries)


def convert_output():
    """Convert all colabfold_search outputs to MSA_Pairformer format."""
    if not LOCAL_QUERY_ORDER_FILE.exists():
        print(f"Error: {LOCAL_QUERY_ORDER_FILE} not found. Run --prepare-queries first.")
        return

    with open(LOCAL_QUERY_ORDER_FILE) as f:
        query_order = json.load(f)

    LOCAL_MSA_DIR.mkdir(parents=True, exist_ok=True)

    local_metadata = []
    converted = 0
    skipped = 0

    for entry in query_order:
        idx = entry['index']
        target_name = entry['target_name']

        # colabfold_search names output files by index
        input_a3m = LOCAL_SEARCH_OUTPUT_DIR / f"{idx}.a3m"

        if not input_a3m.exists():
            print(f"  [{idx}] {target_name}: output not found at {input_a3m}, skipping")
            skipped += 1
            continue

        output_fasta = LOCAL_MSA_DIR / f"{target_name}.a3m"
        len_a, len_b = entry['len_a'], entry['len_b']

        try:
            n_seqs = convert_colabfold_complex_a3m(input_a3m, output_fasta, len_a, len_b)
            print(f"  [{idx}] {target_name}: {n_seqs} sequences")
            converted += 1

            local_metadata.append({
                "msa_file": str(output_fasta.relative_to(SCRIPT_DIR)),
                "pdb_file": entry['pdb_file'],
                "pdb_id": entry['pdb_id'],
                "chain_a": entry['chain_a'],
                "chain_b": entry['chain_b'],
                "chain_break_idx": len_a,
                "len_chain_a": len_a,
                "len_chain_b": len_b,
                "total_length": len_a + len_b,
                "exceeds_max_length": entry['exceeds_max_length'],
            })
        except Exception as e:
            print(f"  [{idx}] {target_name}: ERROR - {e}")
            skipped += 1

    # Save local metadata
    with open(LOCAL_METADATA_FILE, 'w') as f:
        json.dump(local_metadata, f, indent=2)

    included = [m for m in local_metadata if not m['exceeds_max_length']]
    print(f"\nConverted: {converted} | Skipped: {skipped}")
    print(f"Total targets: {len(local_metadata)} | Evaluable (<=1024): {len(included)}")
    print(f"Metadata saved to {LOCAL_METADATA_FILE}")
    print(f"\nNext: sbatch run_local_eval.sh")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Ovchinnikov benchmark with local colabfold_search"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-queries", action="store_true",
                       help="Generate FASTA input for colabfold_search")
    group.add_argument("--convert", action="store_true",
                       help="Convert colabfold_search output to MSA_Pairformer format")
    args = parser.parse_args()

    if args.prepare_queries:
        print("=" * 60)
        print("Preparing queries for local colabfold_search")
        print("=" * 60)
        prepare_queries()
    elif args.convert:
        print("=" * 60)
        print("Converting colabfold_search output")
        print("=" * 60)
        convert_output()


if __name__ == "__main__":
    main()
