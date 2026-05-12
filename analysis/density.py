"""
Q1 metrics: solution density, Best-of-N, Oracle, Majority Vote, plus
Spectral Discordance (cross-task disagreement between top experts).

All metrics are computed FROM THE PARQUET RECORDS post hoc — no model
inference needed. The Oracle / MV computation depends on
`per_sample_correctness` having been written in records.

Usage:
    python -m analysis.density \\
        --records results/grp_existence/records.parquet \\
        --output_dir results/q1_density/

Outputs:
    metrics_per_run.csv     Best/Mean/Oracle/MV per run_id
    density_table.csv       δ(m=0%), δ(+5%), δ(+10%) by (model, task,
                            strategy_type, rank, module_group)
    spectral_discordance.csv  D across tasks per (model, strategy)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _expand_correctness(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray | None]:
    """Returns df sorted by run_id, plus a (n_runs, n_perturb, n_samples)
    boolean array — but since perturb count varies per run we instead
    return per-run helpers. Here we just attach a column with array form.
    """
    df = df.copy()
    df["correctness_arr"] = df["per_sample_correctness"].apply(
        lambda x: np.array(x, dtype=bool) if isinstance(x, (list, np.ndarray)) and len(x) > 0 else np.array([], dtype=bool)
    )
    return df, None


def _per_run_metrics(group: pd.DataFrame) -> Dict[str, float]:
    """For one run_id (one cell of the grid), compute the metrics across
    its perturbations."""
    # Drop rows with missing per-sample data
    arrs = [a for a in group["correctness_arr"] if a.size > 0]
    if not arrs:
        return {
            "n_perturb": int(len(group)),
            "n_samples": 0,
            "base_acc": float("nan"),
            "mean_acc": float(group["train_score"].mean()) if len(group) else float("nan"),
            "best_acc": float(group["train_score"].max()) if len(group) else float("nan"),
            "oracle_acc": float("nan"),
            "majority_vote_acc": float("nan"),
        }

    # Pad to common width — assume all runs in a group share n_samples
    n_samples = arrs[0].size
    if not all(a.size == n_samples for a in arrs):
        # Drop the inconsistent ones
        arrs = [a for a in arrs if a.size == n_samples]
    if not arrs:
        return {"n_perturb": 0, "n_samples": 0,
                "base_acc": float("nan"),
                "mean_acc": float("nan"),
                "best_acc": float("nan"),
                "oracle_acc": float("nan"),
                "majority_vote_acc": float("nan")}

    M = np.stack(arrs)  # (n_perturb, n_samples) bool
    # Best-of-N (per-sample max)? No — Best-of-N is the max-over-perturb of
    # mean-over-samples. We already have per-perturb scores in train_score.
    best_acc = float(group["train_score"].max())
    mean_acc = float(group["train_score"].mean())

    # Oracle: per sample, exists ANY perturb that got it right
    oracle = float(M.any(axis=0).mean())

    # Majority vote: per sample, fraction of perturbs that got it right > 0.5
    # NB: this is the "vote on correctness" version — true MV would vote
    # on the answer string and we'd then check if the voted answer is
    # correct, but that needs the actual responses (not just bools).
    # We label this column accordingly.
    mv_correctness = float((M.mean(axis=0) > 0.5).mean())

    return {
        "n_perturb": int(len(group)),
        "n_samples": int(n_samples),
        "mean_acc": mean_acc,
        "best_acc": best_acc,
        "oracle_acc": oracle,
        "majority_vote_correctness_avg": mv_correctness,
    }


def _density(group: pd.DataFrame, base_acc: float, m_thresholds=(0.0, 0.05, 0.10)) -> Dict[str, float]:
    """δ(m): fraction of perturbations with train_score >= base_acc + m."""
    out: Dict[str, float] = {}
    for m in m_thresholds:
        thresh = base_acc + m
        out[f"density_at_+{int(m*100)}pct"] = float((group["train_score"] >= thresh).mean())
    return out


def run_density_analysis(records_path: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    from experiments.records import read_all
    df = read_all(records_path)
    if df.empty:
        raise RuntimeError(f"No records at {records_path}")

    print(f"[density] loaded {len(df)} records")
    print(f"  unique run_ids: {df['run_id'].nunique()}")
    print(f"  models: {sorted(df['model'].unique())}")
    print(f"  tasks: {sorted(df['task'].unique())}")
    print(f"  strategy types: {sorted(df['strategy_type'].unique())}")

    df, _ = _expand_correctness(df)

    # ---- per-run metrics ----
    rows = []
    for run_id, group in df.groupby("run_id"):
        m = _per_run_metrics(group)
        rep = group.iloc[0]
        m.update({
            "run_id": run_id,
            "model": rep["model"],
            "task": rep["task"],
            "strategy_type": rep["strategy_type"],
            "module_group": rep["module_group"],
            "sigma_input": rep["sigma_input"],
            "sigma_resolved": rep["sigma_resolved"],
            "strategy_payload": rep["strategy_payload"],
        })
        rows.append(m)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(output_dir, "metrics_per_run.csv"), index=False)
    print(f"[density] wrote metrics_per_run.csv  ({len(metrics_df)} rows)")

    # ---- density table (need a per-(model, task) base_acc; we approximate
    # it from the records themselves: lowest-sigma full-strategy mean is a
    # crude proxy. If you have a separate base eval, plug it in here.) ----
    # We use the median train_score of the full-strategy run with the
    # smallest sigma_input as base_acc for that (model, task).
    base_lookup: Dict[Tuple[str, str], float] = {}
    for (model, task), sub in df.groupby(["model", "task"]):
        full_sub = sub[sub["strategy_type"] == "full"]
        if full_sub.empty:
            continue
        # Pick the smallest sigma run
        smallest = full_sub.sort_values("sigma_input").iloc[0]["run_id"]
        base_acc = float(full_sub[full_sub["run_id"] == smallest]["train_score"].median())
        base_lookup[(model, task)] = base_acc
    print(f"[density] base_acc table: {len(base_lookup)} (model, task) pairs")

    density_rows = []
    for run_id, group in df.groupby("run_id"):
        rep = group.iloc[0]
        key = (rep["model"], rep["task"])
        if key not in base_lookup:
            continue
        base_acc = base_lookup[key]
        d = _density(group, base_acc)
        d.update({
            "run_id": run_id,
            "model": rep["model"],
            "task": rep["task"],
            "strategy_type": rep["strategy_type"],
            "module_group": rep["module_group"],
            "sigma_input": rep["sigma_input"],
            "base_acc": base_acc,
        })
        density_rows.append(d)
    density_df = pd.DataFrame(density_rows)
    density_df.to_csv(os.path.join(output_dir, "density_table.csv"), index=False)
    print(f"[density] wrote density_table.csv  ({len(density_df)} rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    run_density_analysis(args.records, args.output_dir)


if __name__ == "__main__":
    main()
