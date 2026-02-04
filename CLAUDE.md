# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MSA Pairformer is a protein language model that extracts evolutionary signals from Multiple Sequence Alignments (MSAs) to predict residue-residue interactions and perform variant effect prediction. The model uses a transformer-based architecture with bidirectional updates between MSA and pairwise representations.

## Development Environment

### Package Management
This project uses `uv` for dependency management. The virtual environment is in `.venv/`.

To activate the virtual environment:
```bash
venvon
```

To install dependencies:
```bash
pip install -e .
```

### Installing hhsuite
The project uses `hhfilter` from hhsuite for MSA subsampling. Default hhfilter qid is 30% (see commit a323b4f).

```bash
curl -fsSL https://github.com/soedinglab/hh-suite/releases/download/v3.3.0/hhsuite-3.3.0-SSE2-Linux.tar.gz | tar xz -C hhsuite
export PATH="$PATH:/path/to/hhsuite/bin:/path/to/hhsuite/scripts"
```

## Bash Guidelines

### IMPORTANT: Avoid commands that cause output buffering issues
- DO NOT pipe output through `head`, `tail`, `less`, or `more` when monitoring or checking command output
- DO NOT use `| head -n X` or `| tail -n X` to truncate output - these cause buffering problems
- Instead, let commands complete fully, or use `--max-lines` flags if the command supports them
- For log monitoring, prefer reading files directly rather than piping through filters

### When checking command output:
- Run commands directly without pipes when possible
- If you need to limit output, use command-specific flags (e.g., `git log -n 10` instead of `git log | head -10`)
- Avoid chained pipes that can cause output to buffer indefinitely

### Imperial CX3 HPC Cluster
If the working directory starts with `/rds/general/user/...`, the code is running on Imperial's CX3 HPC cluster login node. On this cluster:
- DO NOT run computationally intensive commands or scripts directly on the login node
- Before running any big command (model inference, training, heavy data processing), first run `pbssh` to connect to a resource node with GPU
- Only lightweight operations (file browsing, git commands, small edits) should be done on the login node

## Architecture

### Core Components

1. **MSAPairformer (model.py:238-586)**: Main model class with three components:
   - CoreModule: Stacked layers that bidirectionally update MSA and pairwise representations
   - LMHead: Language modeling head for MSA representation
   - Contact heads: Two separate heads for Cb-Cb contacts (layer 15) and ConFind contacts (layer 18)

2. **CoreModule (model.py:21-236)**: 22-layer stack (configurable via `depth` param) where each layer contains:
   - MSAPairWeightedAveraging: Updates MSA using pairwise relationships
   - OuterProduct: Updates pair representation using MSA (with query-biased attention)
   - PairwiseBlock: Triangle updates for pair representation

3. **Key Modules**:
   - `outer_product.py`: OuterProductMean with presoftmax differential attention and unsupervised sequence weighting
   - `pairwise_operations.py`: MSAPairWeightedAveraging and PairwiseBlock with triangle updates
   - `dataset.py`: MSA class for loading/preprocessing MSAs, token mappings (aa2tok_d, tok2aa_d)
   - `positional_encoding.py`: RelativePositionEncoding for pairwise features
   - `core.py`: Basic building blocks (LinearNoBias, Transition, SwiGLU, RMSNorm)

### Model Loading

Models are loaded from HuggingFace (yakiyama/MSA-Pairformer) with three weight files:
- `model.bin`: Main model weights
- `contact.bin`: Cb-Cb contact head (layer 15)
- `confind_contact.bin`: ConFind contact head (layer 18)

The `from_pretrained()` method supports local caching via `weights_dir` parameter to avoid re-downloading (see model.py:337-372).

### Data Flow

1. Input MSA → one-hot encoding (28 tokens including standard amino acids + gap/mask)
2. MSA projection → dim_msa (default 464)
3. Pairwise initialization → RelativePositionEncoding + token bonds
4. Iterative bidirectional updates through 22 layers:
   - MSA updated via pair-weighted averaging
   - Pairs updated via query-biased outer product
   - Pairs refined via triangle multiplicative updates
5. Output: MSA embeddings, pairwise embeddings, contact predictions

### Key Features

- **Query-biased attention**: Can be toggled via `turn_off_query_biasing()` / `turn_on_query_biasing()`
- **Sequence weighting**: Automatic via differential attention in OuterProduct
- **Contact prediction**: Two modes (Cb-Cb and ConFind) at different layers
- **Complex support**: Handles protein complexes via `complex_chain_break_indices`
- **Layer-specific outputs**: Can extract representations from specific layers via `return_msa_repr_layer_idx` and `return_pairwise_repr_layer_idx`

## Token Vocabulary

The model uses 28 tokens (see dataset.py:48-77):
- 20 standard amino acids (A-V)
- Special: X (unknown), B (D/N), Z (E/Q), U (Sec), O (Pyl)
- Structural: - (gap), <pad>, <mask>

ESM token conversion is handled via `convert_tokens_esm2pairformer()` (removes CLS token).

## Common Usage Patterns

### Basic Inference
```python
from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d

model = MSAPairformer.from_pretrained(device=device)
msa_obj = MSA(msa_file_path, max_seqs=512, diverse_select_method="hhfilter")
# Prepare tensors and run inference
```

### Contact Prediction Only
Use `predict_cb_contacts()` or `predict_confind_contacts()` methods to stop early at the appropriate layer for faster inference.

### Representation Extraction
Pass `return_msa_repr_layer_idx=[0, 10, 22]` or `return_pairwise_repr_layer_idx=[15, 18]` to extract intermediate representations.

## File Organization

- `MSA_Pairformer/`: Main package
  - `model.py`: MSAPairformer and CoreModule
  - `dataset.py`: MSA data handling and token mappings
  - `outer_product.py`: Query-biased outer product with differential attention
  - `pairwise_operations.py`: Triangle updates and pair-weighted averaging
  - `core.py`: Basic neural network components
  - `regression.py`: Contact prediction heads
  - `training_utils.py`: Training utilities
  - `utils.py`: General utilities
  - `plotting.py`: Visualization functions
  - `proteingym_utils.py`: ProteinGym benchmark utilities
- `notebooks/`: Example notebooks
- `data/`: Example MSA files
- `model_weights/`: Local model weight cache

## Important Implementation Details

- Default MSA depth: 512 sequences
- Default max_length: 10240 residues
- Model uses bfloat16 precision with torch.amp.autocast
- Differential attention lambda_init auto-computed per layer: `0.8 - 0.6 * exp(-0.3 * layer_idx)`
- Contact predictions use logistic regression heads on pairwise representations
- Triangle updates are row-major and column-major symmetric operations
