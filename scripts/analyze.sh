#!/usr/bin/env bash
# Run all offline analyses on a parquet record store.
# Usage: bash scripts/analyze.sh <records-path> <output-dir> [base_model]
set -euo pipefail

cd "$(dirname "$0")/.."

RECORDS="${1:?usage: analyze.sh RECORDS OUT_DIR [BASE_MODEL]}"
OUT_DIR="${2:?usage: analyze.sh RECORDS OUT_DIR [BASE_MODEL]}"
BASE_MODEL="${3:-Qwen/Qwen2.5-3B-Instruct}"

mkdir -p "$OUT_DIR"

echo "=== Q1: density / Best-of-N / Oracle / MV ==="
python3 -m analysis.density --records "$RECORDS" --output_dir "$OUT_DIR/q1_density"

echo "=== Q2: subspace overlap (CPU; this can take an hour for 7B model) ==="
python3 -m analysis.subspace \
    --records "$RECORDS" \
    --base_model "$BASE_MODEL" \
    --target_pattern ATTN_QV \
    --ranks 4,16,64,256 \
    --top_k 50 \
    --output_dir "$OUT_DIR/q2_compression"

echo "=== Q3: router probe (STUB) ==="
echo "(skipping — fill in analysis/router_probe.py first)"

echo "Done. Outputs in $OUT_DIR/"
