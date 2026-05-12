"""Smoke tests for experiments package.

These don't require vLLM/Ray — they verify config parsing, grid expansion,
and parquet round-trip work standalone.
"""

import json
import os
import tempfile

import pytest
import yaml

from experiments import GridConfig, RecordWriter, make_record, completed_seeds_per_run


_MINIMAL_YAML = """
experiment_id: smoke_test
output_dir: /tmp/smoke
parquet_path: /tmp/smoke_records.parquet
resume: true

grid:
  model:
    - "Qwen/Qwen2.5-1.5B-Instruct"
    - "Qwen/Qwen2.5-3B-Instruct"
  task:
    - {name: gsm8k, n_train: 200, n_test: 100}
    - {name: countdown, n_train: 200, n_test: 100}
  strategy:
    - {type: full}
    - {type: lora, rank: 16}
    - {type: lora, rank: 64}
  module_group:
    - ATTN_QV
    - MLP_ALL
  sigma_target: [0.001, 0.005]
  seed_offset: [0, 1]

per_run:
  population_size: 100
  sigma_mode: match_relative_frobenius
  top_k_ratios: [0.05, 0.1]
  precision: bfloat16

engines:
  num_engines: 4
  tp: 1
"""


def test_yaml_parsing_and_grid_expansion(tmp_path):
    yaml_path = tmp_path / "grid.yaml"
    yaml_path.write_text(_MINIMAL_YAML)

    grid = GridConfig.from_yaml(str(yaml_path))
    assert grid.experiment_id == "smoke_test"
    assert len(grid.models) == 2
    assert len(grid.strategies) == 3
    assert len(grid.module_groups) == 2

    runs = grid.expand()
    # Cardinality:
    #   2 models × 2 tasks × ((1 full × 1 module_group) + (2 lora × 2 module_groups)) ×
    #   2 sigmas × 2 seed_offsets
    # = 2 × 2 × (1 + 4) × 2 × 2 = 80 runs
    expected = 2 * 2 * (1 + 4) * 2 * 2
    assert len(runs) == expected, f"Expected {expected} runs, got {len(runs)}"

    # All run_ids must be unique
    run_ids = [r.run_id for r in runs]
    assert len(set(run_ids)) == len(run_ids), "Duplicate run_ids"

    # full strategy should always have module_group="_GLOBAL_"
    full_runs = [r for r in runs if r.strategy_config["type"] == "full"]
    assert all(r.module_group == "_GLOBAL_" for r in full_runs)

    # lora runs should have user-supplied module_group
    lora_runs = [r for r in runs if r.strategy_config["type"] == "lora"]
    assert all(r.module_group in {"ATTN_QV", "MLP_ALL"} for r in lora_runs)

    # The strategy's payload should have target_pattern set from module_group
    for r in lora_runs:
        assert r.strategy_config["payload"]["target_pattern"] == r.module_group


def test_tp_must_be_1(tmp_path):
    bad = yaml.safe_load(_MINIMAL_YAML)
    bad["engines"]["tp"] = 2
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="tp must be 1"):
        GridConfig.from_yaml(str(p))


def test_records_roundtrip(tmp_path):
    parquet_path = str(tmp_path / "test_records.parquet")
    writer = RecordWriter(parquet_path, flush_every=3)

    for i in range(7):
        rec = make_record(
            exp_id="smoke",
            run_id="run_001",
            config_hash="h" * 16,
            model="Qwen/Qwen2.5-1.5B-Instruct",
            task="gsm8k",
            tp=1,
            precision="bfloat16",
            strategy_type="lora",
            strategy_payload={"rank": 16, "target_pattern": "ATTN_QV"},
            strategy_fingerprint="abc12345",
            module_group="ATTN_QV",
            seed=1000 + i,
            sigma_input=0.005,
            sigma_resolved=0.0123,
            sigma_mode="match_relative_frobenius",
            latent_dim=12345,
            weight_norm_per_layer={"layer.0.q_proj.weight": 12.3},
            delta_norm_per_layer={"layer.0.q_proj.weight": 0.5},
            effective_norm_total=1.234,
            n_perturbed_params=98765,
            train_score=0.42 + 0.01 * i,
            n_train_eval=200,
            per_sample_correctness=[True, False, True, False] * 50,
            wall_seconds=12.3,
        )
        writer.append(rec)
    writer.close()

    # Resume: completed_seeds_per_run should report all 7 seeds
    done = completed_seeds_per_run(parquet_path)
    assert "run_001" in done
    assert done["run_001"] == set(range(1000, 1007))


def test_records_resume_after_partial(tmp_path):
    """If we write some records, then re-open, completed_seeds_per_run
    should reflect what's on disk so the runner can skip them."""
    parquet_path = str(tmp_path / "resume_records.parquet")

    with RecordWriter(parquet_path, flush_every=2) as w:
        for s in [100, 101, 102]:
            w.append(make_record(
                exp_id="x", run_id="rA", config_hash="x",
                model="m", task="t", tp=1, precision="bfloat16",
                strategy_type="full", strategy_payload={}, strategy_fingerprint="ff",
                module_group="_GLOBAL_", seed=s,
                sigma_input=1e-3, sigma_resolved=1e-3, sigma_mode="raw",
                latent_dim=1, weight_norm_per_layer={}, delta_norm_per_layer={},
                effective_norm_total=0.0, n_perturbed_params=1,
                train_score=0.0, n_train_eval=1, per_sample_correctness=[],
            ))

    done = completed_seeds_per_run(parquet_path)
    assert done["rA"] == {100, 101, 102}

    # Reopen and add more — counter should resume from where we left off
    with RecordWriter(parquet_path, flush_every=2) as w:
        w.append(make_record(
            exp_id="x", run_id="rA", config_hash="x",
            model="m", task="t", tp=1, precision="bfloat16",
            strategy_type="full", strategy_payload={}, strategy_fingerprint="ff",
            module_group="_GLOBAL_", seed=103,
            sigma_input=1e-3, sigma_resolved=1e-3, sigma_mode="raw",
            latent_dim=1, weight_norm_per_layer={}, delta_norm_per_layer={},
            effective_norm_total=0.0, n_perturbed_params=1,
            train_score=0.0, n_train_eval=1, per_sample_correctness=[],
        ))

    done = completed_seeds_per_run(parquet_path)
    assert done["rA"] == {100, 101, 102, 103}
