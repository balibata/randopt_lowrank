python3 randopt.py \
  --dataset gsm8k \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --train_data_path data/gsm8k/train.parquet \
  --test_data_path data/gsm8k/test.parquet \
  --train_samples 100 \
  --population_size 0 \
  --num_engines 4 --tp 1 \
  --experiment_dir results/base_only

