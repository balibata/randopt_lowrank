#!/usr/bin/env bash
# Launch a grid experiment.
# Usage: bash scripts/run_grid.sh experiments/configs/grp_existence_pilot.yaml
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <path-to-config.yaml> [--dry_run] [--limit N]"
  exit 1
fi

CONFIG="$1"
shift || true

CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export HF_TOKEN="${HF_TOKEN:-}"
export VLLM_NO_USAGE_STATS=1

python3 -m experiments.runner --config "$CONFIG" "$@"
