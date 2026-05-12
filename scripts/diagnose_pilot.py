#!/usr/bin/env python3
"""
Pilot diagnostic — runs all sanity checks, computes Q1 metrics
(Mean/Best/Oracle/MV/density) per cell, and prints a scenario verdict
(A/B/C) telling you what to do next.

Usage:
    python scripts/diagnose_pilot.py \
        --records results/grp_existence_pilot/records.parts \
        --base_acc 0.73

If you ran the records under a different path, point --records at the
.parts/ dir (or the .parquet path from records_path in your YAML; we
auto-resolve to .parts/ if a .parquet path is passed).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_records(records_path: str) -> pd.DataFrame:
    """Resolve a parquet path / parts dir / single file -> DataFrame."""
    if records_path.endswith(".parquet") and os.path.isfile(records_path):
        return pd.read_parquet(records_path)
    if records_path.endswith(".parquet"):
        records_path = records_path[: -len(".parquet")] + ".parts"
    if os.path.isdir(records_path):
        parts = sorted(glob.glob(os.path.join(records_path, "part-*.parquet")))
        if not parts:
            parts = sorted(glob.glob(os.path.join(records_path, "part-*.jsonl")))
            if parts:
                return pd.concat([pd.read_json(p, lines=True) for p in parts], ignore_index=True)
        if not parts:
            raise FileNotFoundError(f"No part-*.parquet under {records_path}")
        return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    raise FileNotFoundError(records_path)


def unpack_rank(payload: str) -> float | None:
    try:
        return json.loads(payload).get("rank")
    except Exception:
        return None


# ----------------------------------------------------------------------
# Sanity checks (return list of (passed: bool, name: str, detail: str))
# ----------------------------------------------------------------------

def sanity_checks(df: pd.DataFrame, target_sigma: float = 0.005) -> List[Tuple[bool, str, str]]:
    out: List[Tuple[bool, str, str]] = []

    # 1. score range / NaN
    s = df["train_score"]
    bad_range = ((s < 0) | (s > 1)).sum()
    n_nan = s.isna().sum()
    ok = (bad_range == 0) and (n_nan == 0)
    out.append((ok, "train_score in [0,1] and no NaN",
                f"min={s.min():.3f} max={s.max():.3f} NaN={n_nan} oob={bad_range}"))

    # 2. per_sample length matches n_train_eval
    plen = df["per_sample_correctness"].map(len)
    ok = bool((plen == df["n_train_eval"]).all())
    out.append((ok, "per_sample_correctness length == n_train_eval",
                f"all_match={ok}"))

    # 3. train_score == mean(per_sample_correctness) exactly
    recomputed = df["per_sample_correctness"].map(lambda a: float(np.asarray(a).mean()))
    max_diff = (recomputed - s).abs().max()
    ok = max_diff < 1e-9
    out.append((ok, "train_score equals mean(per_sample) (exact)",
                f"max_abs_diff={max_diff:.2e}"))

    # 4. seeds unique within each (run_id, strategy, rank, module_group)
    cells = ["strategy_type", "rank", "module_group"]
    dup = False
    for keys, grp in df.groupby(cells, dropna=False):
        if grp["seed"].duplicated().any():
            dup = True
            break
    out.append((not dup, "no duplicate seeds within any cell",
                f"any_duplicates={dup}"))

    # 5. LoRA sigma_resolved scaling: σ ∝ 1/√rank
    lora = df[df["strategy_type"] == "lora"]
    if not lora.empty and lora["rank"].nunique() >= 2:
        per_rank = lora.groupby("rank")["sigma_resolved"].first().sort_index()
        r1, r2 = float(per_rank.index[0]), float(per_rank.index[-1])
        observed = float(per_rank.iloc[0] / per_rank.iloc[-1])
        expected = (r2 / r1) ** 0.5
        rel_err = abs(observed - expected) / expected
        ok = rel_err < 0.01
        out.append((ok, "σ_resolved ∝ 1/√rank (LoRA)",
                    f"σ(r={r1})/σ(r={r2})={observed:.4f} expected={expected:.4f} err={rel_err*100:.2f}%"))
    else:
        out.append((True, "σ_resolved scaling (skipped: <2 LoRA ranks)", ""))

    # 6. relative-Frobenius achieved per LoRA cell ≈ target_sigma
    for (st, rk, mg), grp in df.groupby(cells, dropna=False):
        if st != "lora":
            continue
        row = grp.iloc[0]
        wn = json.loads(row["weight_norm_per_layer"])
        dn = json.loads(row["delta_norm_per_layer"])
        ratios = np.array([
            dn[k] / wn[k] for k in dn
            if wn.get(k, 0) > 0 and dn[k] > 0
        ])
        if len(ratios) == 0:
            out.append((False, f"LoRA r={rk} mg={mg} layer-wise ratio computable", "no targeted layers"))
            continue
        mean_r = float(ratios.mean())
        within_tol = 0.5 * target_sigma <= mean_r <= 2.0 * target_sigma
        out.append((within_tol,
                    f"LoRA r={rk} mg={mg} layer-wise ratio ≈ {target_sigma}",
                    f"mean={mean_r:.4f} std={ratios.std():.4f} (target={target_sigma})"))

    return out


# ----------------------------------------------------------------------
# Q1 metrics + density at multiple thresholds
# ----------------------------------------------------------------------

def q1_metrics(df: pd.DataFrame, base_acc: float) -> pd.DataFrame:
    cells = ["strategy_type", "rank", "module_group"]
    rows = []
    for (st, rk, mg), grp in df.groupby(cells, dropna=False):
        M = np.stack(grp["per_sample_correctness"].map(np.asarray).values)
        # Stack rows (perturbations) × cols (samples) of bools
        mean_acc   = float(grp["train_score"].mean())
        std_acc    = float(grp["train_score"].std())
        best_acc   = float(grp["train_score"].max())
        worst_acc  = float(grp["train_score"].min())
        oracle_acc = float(M.any(axis=0).mean())
        mv_acc     = float((M.mean(axis=0) > 0.5).mean())

        rows.append({
            "strategy": st,
            "rank": rk,
            "mg": mg,
            "n_perturb": len(grp),
            "n_samples": M.shape[1],
            "base_acc": base_acc,
            "mean_acc": mean_acc,
            "std_acc": std_acc,
            "worst_acc": worst_acc,
            "best_acc": best_acc,
            "mv_acc": mv_acc,
            "oracle_acc": oracle_acc,
            "delta_0":  float((grp["train_score"] >= base_acc).mean()),
            "delta_5":  float((grp["train_score"] >= base_acc + 0.05).mean()),
            "delta_10": float((grp["train_score"] >= base_acc + 0.10).mean()),
            "frac_above_base": float((grp["train_score"] > base_acc).mean()),
            "frac_below_base": float((grp["train_score"] < base_acc).mean()),
        })
    return pd.DataFrame(rows).sort_values(["strategy", "rank", "mg"])


def print_metrics_table(metrics: pd.DataFrame) -> None:
    print(f"\n{'strat':6s} {'rank':>5s} {'mg':10s}  "
          f"{'mean':>7s} ±{'std':<5s} "
          f"{'best':>6s} {'oracle':>7s} {'mv':>6s}  "
          f"{'δ(0)':>6s} {'δ(+5)':>6s} {'δ(+10)':>7s}  "
          f"{'>base':>6s}")
    print("-" * 105)
    for _, r in metrics.iterrows():
        rk = "" if pd.isna(r["rank"]) else f"{int(r['rank'])}"
        print(f"{r['strategy']:6s} {rk:>5s} {r['mg']:10s}  "
              f"{r['mean_acc']:7.3f} ±{r['std_acc']:.3f} "
              f"{r['best_acc']:6.3f} {r['oracle_acc']:7.3f} {r['mv_acc']:6.3f}  "
              f"{r['delta_0']:6.2f} {r['delta_5']:6.2f} {r['delta_10']:7.2f}  "
              f"{r['frac_above_base']:6.2f}")


# ----------------------------------------------------------------------
# Scenario verdict
# ----------------------------------------------------------------------

def scenario_verdict(metrics: pd.DataFrame, base_acc: float) -> Tuple[str, List[str]]:
    """Return ("A"/"B"/"C"/"X", list of explanation lines)."""
    full = metrics[metrics["strategy"] == "full"]
    lora = metrics[metrics["strategy"] == "lora"].copy()
    notes: List[str] = []

    if full.empty:
        return "X", ["No 'full' baseline cell found — cannot compare."]
    if lora.empty:
        return "X", ["No 'lora' cells found — cannot evaluate the main method."]

    f = full.iloc[0]
    notes.append(
        f"full:   mean={f['mean_acc']:.3f} best={f['best_acc']:.3f} "
        f"oracle={f['oracle_acc']:.3f} δ(0)={f['delta_0']:.2f}"
    )

    # Aggregate LoRA stats: take the BEST lora cell across ranks
    best_lora_idx = lora["oracle_acc"].idxmax()
    L = lora.loc[best_lora_idx]
    rk = "" if pd.isna(L["rank"]) else f"r={int(L['rank'])}"
    notes.append(
        f"lora ({rk} {L['mg']}):  mean={L['mean_acc']:.3f} best={L['best_acc']:.3f} "
        f"oracle={L['oracle_acc']:.3f} δ(0)={L['delta_0']:.2f}"
    )

    # --- Decision tree ---

    # Failure mode first: LoRA is essentially noise
    lora_collapsed = (
        L["std_acc"] < 0.01                         # everyone same score
        or abs(L["mean_acc"] - base_acc) < 0.005    # mean ≈ base (didn't move)
        or L["oracle_acc"] - L["mean_acc"] < 0.02   # no diversity
    )
    if lora_collapsed:
        notes.append("LoRA shows ~no diversity / no movement from base.")
        notes.append("Likely cause: σ too small at this rank, or rank too small for this target_pattern.")
        return "C", notes

    # Routable BEFORE healthy: check whether per-perturb scores are
    # significantly worse than full but oracle is preserved. We look at
    # MEAN gap (not best gap), which is robust to oracle saturating at 1.
    mean_gap = f["mean_acc"] - L["mean_acc"]
    oracle_kept = L["oracle_acc"] >= 0.85 * f["oracle_acc"]
    routable = (mean_gap > 0.05) and oracle_kept
    if routable:
        notes.append(f"LoRA mean is {mean_gap*100:.1f}pp below full, BUT oracle preserved.")
        notes.append("This is the routable-thicket scenario; prioritize Q3 router probe.")
        return "B", notes

    # Healthy: LoRA roughly matches full
    lora_matches_full = (
        L["mean_acc"]   >= 0.95 * f["mean_acc"]
        and L["oracle_acc"] >= 0.90 * f["oracle_acc"]
    )
    if lora_matches_full:
        notes.append("LoRA reaches ≥95% of full's mean AND ≥90% of oracle. Q1 supported.")
        return "A", notes

    # Borderline / mixed
    notes.append("Neither clearly healthy nor clearly degenerate. Probably σ is in a transition zone.")
    return "C", notes


# ----------------------------------------------------------------------
# Recommendation block per scenario
# ----------------------------------------------------------------------

RECS = {
    "A": """\
=== SCENARIO A: Healthy thicket at low rank ===
LoRA reproduces full's headline numbers within 80%. Time to scale up.

Next steps (in order):
  1. Quick σ scan to confirm 0.005 is near the peak (NOT a local optimum):
       experiments/configs/sigma_scan.yaml   (8 σ × 2 strategies × 100 perturb)
  2. Q1 main grid Batch 1 (single model, 4 tasks, 5 strategies, 2 mg, 3 σ):
       experiments/configs/grp_existence.yaml — TRIM to ~120 cells, see README
  3. In parallel: Q2 offline subspace analysis on EXISTING baseline data
       (no GPU needed, runs on CPU)
""",
    "B": """\
=== SCENARIO B: Routable thicket — Q3 is the priority ===
LoRA's individual perturbations are weaker than full, BUT oracle is
preserved. This is the EXACT signal that says "different perturbations
solve different inputs". Path:

Next steps (in order):
  1. Implement analysis/router_probe.py (Week 5 plan, but accelerate now):
       - cache base model hidden states for the 100 train samples
       - train logistic probe x -> argmax_k(per_sample_correctness)
       - report routed_acc vs random/best/oracle/mv
  2. ONLY IF routed_acc >= 0.7 * oracle: expand grid to confirm.
  3. Don't bother with main grid until probe is positive — it would be
     compute spent on a phenomenon you haven't yet validated routes well.
""",
    "C": """\
=== SCENARIO C: σ is wrong (or rank too small) ===
LoRA didn't move enough from base, or all perturbations gave the same
score. Don't expand the grid — first find the right σ.

Next steps (in order):
  1. σ scan on this single cell (16 cells × 100 perturb = 1600 evals):
       experiments/configs/sigma_scan.yaml
       (sigma_target sweep: [1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2])
  2. Look at sigma vs (mean, std, oracle) plot — pick σ where std peaks
     (peak diversity).
  3. Then re-run pilot with that σ before any main grid.

Diagnostic to confirm σ is the issue (not rank):
  - If across rank ∈ {16, 64, 256} all collapse the same way → σ is the issue.
  - If rank=256 works but rank=16 doesn't → rank floor exists for this task.
""",
    "X": """\
=== INSUFFICIENT DATA ===
Pilot is missing one of: full strategy baseline, or any LoRA cell.
Re-check the YAML and rerun with at least:
   strategy: [{type: full}, {type: lora, rank: 64}]
""",
}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pilot diagnostic + scenario router")
    parser.add_argument(
        "--records", required=True,
        help="Path to records (parts/ dir, .parquet, or single .parquet file)."
    )
    parser.add_argument(
        "--base_acc", type=float, required=True,
        help="Independently measured base model accuracy on the SAME train samples "
             "the pilot evaluated. (NOT test acc.)"
    )
    parser.add_argument(
        "--target_sigma", type=float, default=0.005,
        help="The sigma_target you ran the pilot with (for ratio sanity check)."
    )
    parser.add_argument(
        "--output_csv", type=str, default=None,
        help="Optional: dump metrics to this CSV."
    )
    args = parser.parse_args()

    print(f"Loading records from {args.records!r}")
    df = load_records(args.records)
    df["rank"] = df["strategy_payload"].map(unpack_rank)

    print(f"\n{'='*60}")
    print(f"Records: {len(df)} rows from {df['run_id'].nunique()} runs")
    print(f"Cells:")
    for keys, grp in df.groupby(
        ["strategy_type", "rank", "module_group"], dropna=False
    ):
        print(f"  {keys}: {len(grp)} perturbations")
    print(f"base_acc (user-supplied): {args.base_acc}")
    print(f"target_sigma: {args.target_sigma}")

    # --- Sanity ---
    print(f"\n{'='*60}\nSANITY CHECKS\n{'='*60}")
    results = sanity_checks(df, target_sigma=args.target_sigma)
    n_failed = 0
    for ok, name, detail in results:
        flag = "PASS" if ok else "FAIL"
        print(f"  [{flag}]  {name}")
        if detail:
            print(f"          {detail}")
        if not ok:
            n_failed += 1
    if n_failed > 0:
        print(f"\n!!! {n_failed} sanity checks FAILED. Resolve before trusting metrics. !!!")
        # don't exit; still print metrics so user sees what's wrong

    # --- Q1 metrics ---
    print(f"\n{'='*60}\nQ1 METRICS (base_acc = {args.base_acc:.3f})\n{'='*60}")
    metrics = q1_metrics(df, base_acc=args.base_acc)
    print_metrics_table(metrics)

    if args.output_csv:
        metrics.to_csv(args.output_csv, index=False)
        print(f"\nWrote metrics to {args.output_csv}")

    # --- Verdict ---
    verdict, notes = scenario_verdict(metrics, args.base_acc)
    print(f"\n{'='*60}\nVERDICT\n{'='*60}")
    for line in notes:
        print(f"  {line}")
    print()
    print(RECS[verdict])

    sys.exit(0 if n_failed == 0 else 1)


if __name__ == "__main__":
    main()