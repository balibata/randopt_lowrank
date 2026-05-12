#!/usr/bin/env bash
# Single-run dev wrapper, mirrors local_run.sh but routes through the
# new --strategy_config path. Use this to debug a single (model, task,
# strategy, sigma) cell before launching a full grid.
#
# Usage:
#   bash scripts/dev_single_run.sh configs/dev/lora_r64_attn_qv.json gsm8k
set -euo pipefail
cd "$(dirname "$0")/.."

STRATEGY_CFG="${1:?usage: dev_single_run.sh STRATEGY_JSON DATASET}"
DATASET="${2:?usage: dev_single_run.sh STRATEGY_JSON DATASET}"

CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
TRAIN_DATA="${TRAIN_DATA:-data/${DATASET}/${DATASET}.json}"
TEST_DATA="${TEST_DATA:-data/${DATASET}/${DATASET}.json}"
SIGMA_MODE="${SIGMA_MODE:-match_relative_frobenius}"
SIGMA_VALUES="${SIGMA_VALUES:-0.005}"
POPULATION="${POPULATION:-50}"

TP=1
NUM_GPUS="$(awk -F',' '{print NF}' <<< "$CUDA_DEVICES")"
NUM_ENGINES=$((NUM_GPUS / TP))

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export HF_TOKEN="${HF_TOKEN:-}"
export VLLM_NO_USAGE_STATS=1

# NOTE: this assumes randopt.py has been patched per patches/randopt_patch.py.
python3 randopt.py \
  --dataset "$DATASET" \
  --train_data_path "$TRAIN_DATA" \
  --test_data_path "$TEST_DATA" \
  --model_name "$MODEL" \
  --strategy_config "$STRATEGY_CFG" \
  --sigma_mode "$SIGMA_MODE" \
  --sigma_values "$SIGMA_VALUES" \
  --num_engines "$NUM_ENGINES" \
  --tp "$TP" \
  --train_samples 200 \
  --precision bfloat16 \
  --population_size "$POPULATION" \
  --top_k_ratios "0.05,0.1" \
  --max_tokens 1024 \
  --global_seed 42 \
  --experiment_dir "results/dev_single_run"
