#!/usr/bin/env python3
"""Debug script to check ground truth contacts"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.benchmarking.evaluate_interface_contacts import (
    extract_interface_contacts,
    extract_all_contacts
)

pdb_path = Path("~/benchmarking_data/pdb_multimer_clustered_test/structures/7urv.pdb").expanduser()
chain_a = "C"
chain_b = "D"

print("=== Interface Contacts ===")
interface_matrix, len_a, len_b = extract_interface_contacts(pdb_path, chain_a, chain_b, 8.0)
print(f"Matrix shape: {interface_matrix.shape}")
print(f"Chain A length: {len_a}")
print(f"Chain B length: {len_b}")
print()

# Check interface region
interface_contacts = interface_matrix[:len_a, len_a:]
print(f"Interface block shape: {interface_contacts.shape}")
print(f"Interface contacts sum: {interface_contacts.sum()}")
print(f"Non-zero entries: {(interface_contacts > 0).sum()}")
print()

# Check matrix structure
print("Matrix structure:")
print(f"  Upper-left (A-A): sum={interface_matrix[:len_a, :len_a].sum()}")
print(f"  Upper-right (A-B): sum={interface_matrix[:len_a, len_a:].sum()}")
print(f"  Lower-left (B-A): sum={interface_matrix[len_a:, :len_a].sum()}")
print(f"  Lower-right (B-B): sum={interface_matrix[len_a:, len_a:].sum()}")
print()

print("=== All Contacts ===")
all_matrix, _, _ = extract_all_contacts(pdb_path, chain_a, chain_b, 8.0)
print(f"Matrix shape: {all_matrix.shape}")
print(f"Total contacts (upper triangle): {np.triu(all_matrix, k=1).sum()}")
print()

print("Matrix structure:")
print(f"  Upper-left (A-A): sum={np.triu(all_matrix[:len_a, :len_a], k=1).sum()}")
print(f"  Upper-right (A-B): sum={all_matrix[:len_a, len_a:].sum()}")
print(f"  Lower-left (B-A): sum={all_matrix[len_a:, :len_a].sum()}")
print(f"  Lower-right (B-B): sum={np.triu(all_matrix[len_a:, len_a:], k=1).sum()}")
