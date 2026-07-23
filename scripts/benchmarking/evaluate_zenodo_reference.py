#!/usr/bin/env python3
"""Reproduce the MSA Pairformer Figure 2A interface contact benchmark from the Zenodo deposit.

Scores both contact heads (layer-15 Cb and layer-18 ConFind) on identical inputs, so the
head axis is isolated in a single pass. The paper uses the Cb head; the ConFind head is
included only to quantify the difference.

Metric follows Figure 2A: P@K over the interface block, K = number of interface contacts
(Cb-Cb <= 8A) in the crystal structure, no tolerance.

Inputs come from Zenodo record 20603231 (MSA Pairformer analysis data):
  msas/<target>.a3m   paired alignments, header `>query_len<A>_len<B>`
  target_data.pkl     per target: contacts_a, cif_mask, msa_mask, chain_break, chain_data_d
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import one_hot
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from MSA_Pairformer.dataset import MSA, aa2tok_d, prepare_msa_masks  # noqa: E402
from MSA_Pairformer.model import MSAPairformer  # noqa: E402
from MSA_Pairformer.utils import get_p_at_k  # noqa: E402

HEADS = {
    "cb": ("predict_cb_contacts", "predicted_cb_contacts"),
    "confind": ("predict_confind_contacts", "predicted_confind_contacts"),
}
PAPER_MEDIAN_CB = 0.52
MAX_LEN_MSA_TRANSFORMER = 1024


def parse_chain_lengths(a3m_path: Path) -> tuple[int, int]:
    """Chain lengths from the Zenodo header `>query_len<A>_len<B>`."""
    header = a3m_path.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
    parts = [p for p in header.lstrip(">").split("_") if p.startswith("len")]
    if len(parts) != 2:
        raise ValueError(f"unexpected header in {a3m_path.name}: {header!r}")
    return int(parts[0][3:]), int(parts[1][3:])


def score_target(pred_msa_space: np.ndarray, entry: dict) -> tuple[float, int]:
    """Interface P@K, following Cell_2026_analysis_notebooks/Figure2/Figure2_MSAPairformer.ipynb.

    Prediction is masked into structure space with `msa_mask`, ground truth with
    `cif_mask`, and the chain split in that common space is `msa_mask[:chain_break].sum()`
    -- `chain_break` is an MSA-space index, so it is never used against `cif_mask`.
    Cropping instead of masking misaligns chain B on the 22-of-30 targets where the MSA is
    longer than the structure.
    """
    msa_mask = entry["msa_mask"].astype(bool)
    cif_mask = entry["cif_mask"].astype(bool)

    pred = pred_msa_space[np.ix_(msa_mask, msa_mask)]
    gt = entry["contacts_a"][np.ix_(cif_mask, cif_mask)]
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch after masking: {pred.shape} vs {gt.shape}")

    brk = int(msa_mask[: entry["chain_break"]].sum())
    gt_inter, pred_inter = gt[brk:, :brk], pred[brk:, :brk]
    k = int(gt_inter.sum())
    if k <= 0:
        return float("nan"), k
    return float(get_p_at_k(gt_inter, pred_inter, minsep=0, upper_triangle=False)), k


def run_heads(model, a3m: Path, break_msa: int, device, max_seqs: int,
              hhfilter_bin: str | None) -> tuple[dict[str, np.ndarray], int]:
    """Run every head on one MSA, returning raw MSA-space contact maps."""
    msa_obj = MSA(
        msa_file_path=str(a3m),
        max_seqs=max_seqs,
        max_length=8192,
        max_tokens=int(1e12),
        diverse_select_method="hhfilter",
        secondary_filter_method="greedy",
        hhfilter_kwargs={"binary": hhfilter_bin} if hhfilter_bin else {},
    )
    tok = msa_obj.diverse_tokenized_msa
    tok = tok if isinstance(tok, torch.Tensor) else torch.from_numpy(tok)
    tok = tok.long()

    onehot = one_hot(tok, num_classes=len(aa2tok_d)).unsqueeze(0).float().to(device)
    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(tok.unsqueeze(0))
    kwargs = dict(
        msa=onehot,
        mask=mask.to(device),
        msa_mask=msa_mask.to(device),
        full_mask=full_mask.to(device),
        pairwise_mask=pairwise_mask.to(device),
        complex_chain_break_indices=[[break_msa]],
    )

    out = {}
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else torch.autocast("cpu", enabled=False))
    with torch.no_grad(), autocast:
        for name, (fn, key) in HEADS.items():
            if not hasattr(model, fn):
                continue
            res = getattr(model, fn)(**kwargs)
            out[name] = res[key].squeeze().float().cpu().numpy()
    return out, tok.shape[1], msa_obj.n_diverse_seqs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zenodo-dir", required=True,
                    help="Figure2_heterooligomer_contact_prediction directory")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--hhfilter-bin", default=None)
    ap.add_argument("--max-seqs", type=int, default=512)
    ap.add_argument("--targets", default=None, help="comma-separated subset, for smoke tests")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    root = Path(args.zenodo_dir)
    targets = pickle.load(open(root / "target_data.pkl", "rb"))
    if args.targets:
        keep = {t.strip() for t in args.targets.split(",")}
        targets = {k: v for k, v in targets.items() if k in keep}
    print(f"targets: {len(targets)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    model = MSAPairformer.from_pretrained(device=device, weights_dir=args.weights_dir)
    model.eval()
    if hasattr(model, "turn_on_query_biasing"):
        model.turn_on_query_biasing()

    rows = []
    for name, entry in tqdm(sorted(targets.items()), desc="eval"):
        a3m = root / "msas" / f"{name}.a3m"
        if not a3m.exists():
            print(f"  MISSING msa {name}", flush=True)
            continue
        try:
            len_a, len_b = parse_chain_lengths(a3m)
            if len_a + len_b != len(entry["msa_mask"]):
                raise ValueError(
                    f"header {len_a}+{len_b} != msa_mask {len(entry['msa_mask'])}")

            preds, msa_len, depth = run_heads(
                model, a3m, len_a, device, args.max_seqs, args.hhfilter_bin)
            if msa_len != len_a + len_b:
                raise ValueError(f"tokenised width {msa_len} != header {len_a + len_b}")

            row = {
                "target": name,
                "len_a": len_a,
                "len_b": len_b,
                "struct_len": len(entry["cif_mask"]),
                "msa_len": msa_len,
                "msa_depth": int(depth),
                "exceeds_1024": len(entry["cif_mask"]) > MAX_LEN_MSA_TRANSFORMER,
            }
            for head, pred in preds.items():
                p, k = score_target(pred, entry)
                row[f"pak_{head}"] = p
                row["K"] = k
            if "cb" in preds and "confind" in preds:
                row["heads_identical"] = bool(
                    np.allclose(preds["cb"], preds["confind"], atol=1e-6))
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR {name}: {exc}", flush=True)

    if not rows:
        sys.exit("no results")

    df = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print("\n" + "=" * 64)
    print(f"{'subset':<28}{'n':>4}{'median':>10}{'mean':>10}")
    summary = {}
    for head in [h for h in HEADS if f"pak_{h}" in df]:
        col = df[f"pak_{head}"].dropna()
        sub = df.loc[~df["exceeds_1024"], f"pak_{head}"].dropna()
        print(f"{head + ' (all)':<28}{len(col):>4}{col.median():>10.4f}{col.mean():>10.4f}")
        print(f"{head + ' (<=1024)':<28}{len(sub):>4}{sub.median():>10.4f}{sub.mean():>10.4f}")
        summary[head] = {"n_all": len(col), "median_all": float(col.median()),
                         "mean_all": float(col.mean()), "n_le1024": len(sub),
                         "median_le1024": float(sub.median()),
                         "mean_le1024": float(sub.mean())}
    print("=" * 64)
    print(f"paper (Figure 2A, Cb head, 27 targets): median {PAPER_MEDIAN_CB}")
    if "cb" in summary and "confind" in summary:
        d = summary["cb"]["median_all"] - summary["confind"]["median_all"]
        print(f"head delta (cb - confind), median over all: {d:+.4f}")

    json.dump(summary, open(Path(args.output).with_suffix(".summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
