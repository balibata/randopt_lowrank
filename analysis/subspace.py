"""
Q2 Compression: are full-parameter top-K perturbations contained in a
low-rank LoRA subspace?

For each Linear weight W_l targeted by a candidate LoRA pattern, do a
truncated SVD on each top-K Δ and ask:
    overlap_l(Δ; r) = ‖U_r U_r^T Δ V_r V_r^T‖_F² / ‖Δ‖_F²
Wait — that's not quite right because Δ doesn't itself have a fixed
left/right basis. The cleaner formulation:

A LoRA-rank-r perturbation lives in the set
    S_r = { B A : A ∈ R^{r × d_in}, B ∈ R^{d_out × r} }
which is the set of d_out × d_in matrices with rank ≤ r. For a given Δ,
the best rank-r approximation is its truncated SVD, and

    overlap_l(Δ; r) = (Σ_{i=1..r} σ_i²) / (Σ_i σ_i²)

is exactly the fraction of Δ's Frobenius energy captured by the top-r
singular components — i.e., the fraction of Δ that the LoRA rank-r
hypothesis space can express.

If overlap_l ≈ 1 across the targeted layers for the top-K perturbations,
then "the high-scoring slice of the thicket lives in a layer-wise rank-r
subspace" is supported empirically.

Inputs:
    - parquet of full-param baseline records (with seeds + train_scores)
    - base model name
    - target_pattern (which layers count toward overlap)
    - rank list to sweep
    - K: how many top perturbations to analyze

Output:
    CSV: rows = (seed, layer, rank, overlap, sigma_resolved, train_score)
    JSON: aggregated summary

This script reads parquet records and re-generates Δθ on CPU using the
same FullGaussianStrategy logic. NO vLLM dependency.

Usage:
    python -m analysis.subspace \\
        --records results/baseline/records.parquet \\
        --base_model Qwen/Qwen2.5-3B-Instruct \\
        --target_pattern ATTN_QV \\
        --ranks 4,16,64,256 \\
        --top_k 50 \\
        --output_dir results/q2_compression/
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import torch


def _load_top_k_seeds(records_path: str, top_k: int, task: str | None = None) -> List[Dict]:
    """Read parquet, filter to strategy_type='full', sort by train_score desc,
    return top-K rows as dicts."""
    from experiments.records import read_all
    df = read_all(records_path)
    if df.empty:
        raise RuntimeError(f"No records at {records_path}")

    df = df[df["strategy_type"] == "full"]
    if task is not None:
        df = df[df["task"] == task]
    if df.empty:
        raise RuntimeError("No full-strategy records match filter")

    df = df.sort_values("train_score", ascending=False).head(top_k)
    return df.to_dict("records")


def _compile_target_matcher(pattern: str, total_layers: int | None = None):
    from perturbations.targeting import compile_target
    return compile_target(pattern, total_layers=total_layers)


def _detect_total_layers_hf(model) -> int:
    """Count distinct transformer layer indices in named_parameters."""
    pat = re.compile(r"\.layers\.(\d+)\.")
    max_idx = -1
    for n, _ in model.named_parameters():
        m = pat.search(n)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1 if max_idx >= 0 else 0


def _generate_full_delta(model, seed: int, sigma: float):
    """Generate Δθ via FullGaussianStrategy on CPU. Returns dict[name, Tensor]."""
    from perturbations.full import FullGaussianStrategy
    strat = FullGaussianStrategy({})
    deltas: Dict[str, torch.Tensor] = {}
    # We rebuild deltas (not in-place add) because the analysis only needs
    # Δθ itself. To keep memory tractable for 7B models we generate one
    # parameter at a time and only keep the targeted ones.
    for name, p in model.named_parameters():
        gen = torch.Generator(device=p.device)
        gen.manual_seed(int(seed))
        noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
        if not name.startswith(("visual.", "model.visual.")):
            deltas[name] = (sigma * noise).to(torch.float32)
        del noise
    return deltas


def _truncated_svd_energy(delta: torch.Tensor, ranks: List[int]) -> Dict[int, float]:
    """For a 2D tensor delta, compute fraction of Frobenius² in top-r
    singular values for each r in `ranks`. Returns {r: overlap}."""
    if delta.ndim != 2:
        return {r: float("nan") for r in ranks}
    # SVD on float32, CPU
    d = delta.to(torch.float32).cpu()
    # Use full_matrices=False; we only need singular values
    s = torch.linalg.svdvals(d)
    s2 = (s ** 2).numpy()
    total = float(s2.sum())
    if total == 0:
        return {r: 0.0 for r in ranks}
    out = {}
    for r in ranks:
        r_eff = min(r, len(s2))
        out[r] = float(s2[:r_eff].sum() / total)
    return out


def run_subspace_analysis(
    records_path: str,
    base_model: str,
    target_pattern: str,
    ranks: List[int],
    top_k: int,
    output_dir: str,
    task: str | None = None,
    device: str = "cpu",
) -> None:
    """Main entrypoint."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"[subspace] loading top-{top_k} full-strategy records from {records_path}")
    rows = _load_top_k_seeds(records_path, top_k, task=task)
    print(f"  found {len(rows)} candidate perturbations")

    print(f"[subspace] loading base model {base_model} (this can take a while)")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, low_cpu_mem_usage=True,
    )
    model.eval()
    if device != "cpu":
        model = model.to(device)

    n_layers = _detect_total_layers_hf(model)
    matcher = _compile_target_matcher(target_pattern, total_layers=n_layers)
    target_names = [n for n, p in model.named_parameters()
                    if matcher(n) and p.ndim == 2]
    print(f"[subspace] target_pattern={target_pattern} -> {len(target_names)} target layers")
    if not target_names:
        raise RuntimeError("No targeted layers; check target_pattern")

    # Per-seed × per-layer × per-rank table
    out_rows = []
    for ridx, row in enumerate(rows):
        seed = int(row["seed"])
        sigma = float(row["sigma_resolved"])
        print(f"  [{ridx + 1}/{len(rows)}] seed={seed} sigma={sigma:.4e} score={row['train_score']:.4f}")
        deltas = _generate_full_delta(model, seed, sigma)
        for name in target_names:
            d = deltas[name]
            overlaps = _truncated_svd_energy(d, ranks)
            for r, ov in overlaps.items():
                out_rows.append({
                    "seed": seed,
                    "sigma_resolved": sigma,
                    "train_score": float(row["train_score"]),
                    "layer": name,
                    "rank": int(r),
                    "overlap": float(ov),
                })
        # Free deltas before next iteration
        del deltas

    # Save
    csv_path = os.path.join(output_dir, "subspace_overlap.csv")
    import pandas as pd
    df = pd.DataFrame(out_rows)
    df.to_csv(csv_path, index=False)
    print(f"[subspace] wrote {csv_path}  ({len(df)} rows)")

    # Aggregate: median overlap by (rank, layer) and global mean
    summary = (
        df.groupby(["rank", "layer"])["overlap"]
          .agg(["mean", "median", "std", "count"])
          .reset_index()
    )
    summary.to_csv(os.path.join(output_dir, "subspace_overlap_summary.csv"), index=False)

    rank_summary = (
        df.groupby("rank")["overlap"]
          .agg(["mean", "median", "std"])
          .reset_index()
    )
    rank_summary.to_csv(os.path.join(output_dir, "rank_overlap.csv"), index=False)

    print("\n=== Median overlap by rank (averaged across layers) ===")
    print(rank_summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=str, required=True,
                        help="Path to parquet records (dir or .parquet).")
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--target_pattern", type=str, default="ATTN_QV")
    parser.add_argument("--ranks", type=str, default="4,16,64,256")
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--task", type=str, default=None,
                        help="Filter records to this task name.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Where to do the SVDs (cpu / cuda:0).")
    args = parser.parse_args()

    ranks = [int(x.strip()) for x in args.ranks.split(",")]

    run_subspace_analysis(
        records_path=args.records,
        base_model=args.base_model,
        target_pattern=args.target_pattern,
        ranks=ranks,
        top_k=args.top_k,
        output_dir=args.output_dir,
        task=args.task,
        device=args.device,
    )


if __name__ == "__main__":
    main()
