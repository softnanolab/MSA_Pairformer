#!/usr/bin/env python3
"""Debug script to check predictions"""

import sys
import numpy as np
import torch
from pathlib import Path
from torch.nn.functional import one_hot

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d

# Load model
device = torch.device('cuda:0')
model = MSAPairformer.from_pretrained(device=device).to(torch.bfloat16)
model.eval()

# Load MSA
msa_path = Path("~/benchmarking_data/pdb_multimer_clustered_test/msas/7urv_C_D.a3m").expanduser()
chain_break_idx = 218

msa_obj = MSA(
    msa_file_path=str(msa_path),
    max_seqs=512,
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

# Run inference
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
print(f"Chain break at: {chain_break_idx}")
print(f"Total length: {msa_seq_len}")
print()

# Check interface region
len_a = chain_break_idx
len_b = msa_seq_len - chain_break_idx
interface_preds = predictions[:len_a, len_a:]

print(f"Interface predictions shape: {interface_preds.shape}")
print(f"Interface predictions min: {interface_preds.min()}")
print(f"Interface predictions max: {interface_preds.max()}")
print(f"Interface predictions mean: {interface_preds.mean()}")
print(f"Interface predictions std: {interface_preds.std()}")
print(f"Non-zero count: {(interface_preds > 0).sum()}")
print()

# Check overall predictions
print(f"Overall predictions min: {predictions.min()}")
print(f"Overall predictions max: {predictions.max()}")
print(f"Overall predictions mean: {predictions.mean()}")
print()

# Check if predictions are symmetric
is_symmetric = np.allclose(predictions, predictions.T, atol=1e-5)
print(f"Predictions symmetric: {is_symmetric}")
print()

# Sample some top predictions
flat_preds = interface_preds.flatten()
top_indices = np.argsort(flat_preds)[::-1][:10]
print("Top 10 interface predictions:")
for idx in top_indices:
    i = idx // len_b
    j = idx % len_b
    print(f"  ({i}, {j}): {flat_preds[idx]:.6f}")
