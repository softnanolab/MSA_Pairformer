#!/usr/bin/env python3
"""Debug P@K computation"""

import sys
import numpy as np
import torch
from pathlib import Path
from torch.nn.functional import one_hot

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d
from scripts.benchmarking.evaluate_interface_contacts import extract_interface_contacts

# Load model
device = torch.device('cuda:0')
model = MSAPairformer.from_pretrained(device=device).to(torch.bfloat16)
model.eval()

# Load MSA
msa_path = Path("~/benchmarking_data/pdb_multimer_clustered_test/msas/7urv_C_D.a3m").expanduser()
pdb_path = Path("~/benchmarking_data/pdb_multimer_clustered_test/structures/7urv.pdb").expanduser()
chain_break_idx = 218

# Get ground truth
interface_matrix, len_a, len_b = extract_interface_contacts(pdb_path, "C", "D", 8.0)
print(f"Ground truth interface contacts: {interface_matrix[:len_a, len_a:].sum()}")
print()

# Load and run model
msa_obj = MSA(
    msa_file_path=str(msa_path),
    max_seqs=512,
    max_length=10240,
    diverse_select_method="hhfilter",
)

msa_tokenized_t = msa_obj.diverse_tokenized_msa
msa_onehot_t = one_hot(msa_tokenized_t, num_classes=len(aa2tok_d)).unsqueeze(0).float().to(device)
mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tokenized_t.unsqueeze(0))
mask, msa_mask = mask.to(device), msa_mask.to(device)
full_mask, pairwise_mask = full_mask.to(device), pairwise_mask.to(device)

with torch.no_grad():
    with torch.amp.autocast(dtype=torch.bfloat16, device_type="cuda"):
        res = model.predict_confind_contacts(
            msa=msa_onehot_t.to(torch.bfloat16),
            mask=mask,
            msa_mask=msa_mask,
            full_mask=full_mask,
            pairwise_mask=pairwise_mask,
            complex_chain_break_indices=[[chain_break_idx]],
        )

predictions = res['predicted_confind_contacts'].squeeze().float().cpu().numpy()
print(f"Predictions shape: {predictions.shape}")
print()

# Extract interface predictions and targets
interface_preds = predictions[:len_a, len_a:].flatten()
interface_targets = interface_matrix[:len_a, len_a:].flatten()

k = int(interface_targets.sum())
print(f"K (number of true interface contacts): {k}")
print(f"Interface predictions shape: {interface_preds.shape}")
print(f"Interface targets shape: {interface_targets.shape}")
print()

# Get top K predictions
sorted_indices = np.argsort(interface_preds)[::-1][:k]
print(f"Top {k} prediction indices (first 10): {sorted_indices[:10]}")
print(f"Top {k} prediction values (first 10): {interface_preds[sorted_indices[:10]]}")
print()

# Check if any of the top K are true positives
true_positives = interface_targets[sorted_indices].sum()
print(f"True positives in top {k}: {true_positives}")
print(f"Precision@{k}: {true_positives / k}")
print()

# Check where the true positives actually are
true_contact_indices = np.where(interface_targets > 0)[0]
print(f"Number of true contacts: {len(true_contact_indices)}")
print(f"True contact indices (first 10): {true_contact_indices[:10]}")
print(f"Predictions at true contacts (first 10): {interface_preds[true_contact_indices[:10]]}")
print()

# Check overlap
true_in_topk = np.isin(true_contact_indices, sorted_indices)
print(f"True contacts in top {k} predictions: {true_in_topk.sum()}")
