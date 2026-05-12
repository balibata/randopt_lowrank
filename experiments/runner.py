"""
Grid runner.

Walks the cartesian product of a GridConfig, runs randopt-style sampling
per (model, task, strategy, sigma, seed-band) cell, and appends one
record per perturbation to a unified parquet store.

Important: this module imports vLLM / Ray lazily inside `_run_one()` so
that the CLI / dry-run / analysis scripts can import it without those
heavy deps being installed.

Usage:
    python -m experiments.runner --config experiments/configs/grp_existence.yaml
    python -m experiments.runner --config grp_existence.yaml --dry_run
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import List

import numpy as np

from .config import GridConfig, RunConfig
from .records import RecordWriter, completed_seeds_per_run, make_record


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(log_path: str | None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


# ---------------------------------------------------------------------------
# Single-run executor (online, GPU)
# ---------------------------------------------------------------------------

def _seeds_for_run(run: RunConfig, base: int, step: int) -> List[int]:
    """Deterministic seed bank: base + offset*step + i, for i in [0, N)."""
    start = base + run.seed_offset * step
    return list(range(start, start + run.population_size))


def _run_one(
    run: RunConfig,
    grid_cfg: GridConfig,
    writer: RecordWriter,
    already_done_seeds: set,
    log: logging.Logger,
) -> None:
    """Execute a single grid cell.

    This function is the only place where vLLM/Ray is used. We lazy-import
    them so importing this module on a CPU box (e.g. for dry-run) works.
    """
    # ---- lazy heavy imports ----
    import json
    import ray
    import torch
    from vllm import SamplingParams
    from transformers import AutoTokenizer

    # Project-internal imports that depend on the user's existing layout.
    from data_handlers import get_dataset_handler  # noqa
    from engine import launch_engines, cleanup_engines  # noqa
    from perturbations import build_strategy, resolve_sigma, compute_weight_frobenius
    # ----

    log.info(f"=== run {run.run_id} ===")
    log.info(f"  model={run.model}  task={run.task.name}  strategy={run.strategy_config}")
    log.info(f"  sigma_input={run.sigma_input}  mode={run.sigma_mode}  module_group={run.module_group}")

    # Build strategy (no model needed yet; some payloads need total_layers,
    # which we set after model load below).
    strategy = build_strategy(run.strategy_config)

    # ---- data ----
    handler = get_dataset_handler(run.task.name)
    max_tokens = run.max_tokens_override or handler.default_max_tokens
    train_path = run.task.train_data_path or handler.default_train_path
    test_path = run.task.test_data_path or handler.default_test_path

    if train_path == test_path:
        all_data = handler.load_data(train_path, split="train", max_samples=None)
        train_datas = all_data[: run.task.n_train]
        if run.task.n_test is None:
            test_datas = all_data[run.task.n_train:]
        else:
            test_datas = all_data[run.task.n_train: run.task.n_train + run.task.n_test]
        if len(test_datas) < 50:
            log.warning(f"  Only {len(test_datas)} test samples; reusing all.")
            test_datas = all_data
    else:
        train_datas = handler.load_data(train_path, split="train", max_samples=run.task.n_train)
        test_datas = handler.load_data(test_path, split="test", max_samples=run.task.n_test)

    log.info(f"  train={len(train_datas)}  test={len(test_datas)}")

    # ---- ray init ----
    if os.environ.get("RAY_ADDRESS"):
        ray.init(address="auto", ignore_reinit_error=True)
    else:
        ray.init(address="local", ignore_reinit_error=True)

    # ---- engines ----
    engines, pgs = launch_engines(
        run.engines.num_engines,
        run.model,
        precision=run.precision,
        tensor_parallel_size=run.engines.tp,
    )

    try:
        # ---- tokenizer + prompts ----
        tokenizer = AutoTokenizer.from_pretrained(run.model)
        is_instruct = any(x in run.model.lower() for x in ["instruct", "chat", "-it"])

        def fmt(messages):
            if is_instruct and tokenizer.chat_template:
                return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            return "\n".join(m["content"] for m in messages) + "\n"

        train_prompts = [fmt(d["messages"]) for d in train_datas]
        sampling_params = SamplingParams(temperature=0.0, seed=42, max_tokens=max_tokens)

        # ---- sigma resolution + geometry inspection (driver-side) ----
        # We use a temporary CPU copy of the model's parameter SHAPES to do
        # the sigma math without round-tripping through vLLM. This is
        # already-computed information; we just need shapes & frobenius.
        # Easiest path: ask one engine for it via a worker RPC.
        param_info = ray.get(engines[0].collective_rpc.remote(
            "report_named_param_specs", args=()
        ))
        param_info = param_info[0]
        # param_info is a list of (name, shape_tuple, dtype_str, frobenius_fp32)
        # We reconstruct a minimal "named_params"-like list of dummy tensors so
        # strategies can introspect. Frobenius is precomputed on the worker.
        weight_norms = {n: f for (n, _shp, _dt, f) in param_info}

        # --- TEMP DEBUG: 确认参数名风格 ---
        attn_keys = [k for k in weight_norms if "self_attn" in k or "attn" in k]
        log.info(f"  [debug] total params: {len(weight_norms)}")
        log.info(f"  [debug] sample attn names: {attn_keys[:6]}")
        # --- END DEBUG ---
        
        # Build a list of (name, dummy_tensor) where the tensor only carries
        # shape/numel info — strategies' introspection methods only need
        # shape and ndim from p.
        class _Spec:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.ndim = len(shape)
                self._numel = int(np.prod(shape)) if len(shape) > 0 else 1
            def numel(self): return self._numel
            def detach(self): return self
            def to(self, *a, **kw): return self
            def norm(self, *a, **kw):
                # Not used here — we use weight_norms dict directly.
                raise RuntimeError("Use weight_norms dict, not Spec.norm()")

        spec_named = [(n, _Spec(shp)) for (n, shp, _dt, _f) in param_info]

        # If LoRA target_pattern is layer-range, set total_layers now.
        if hasattr(strategy, "update_total_layers"):
            n_layers = _detect_num_layers(spec_named)
            if n_layers is not None:
                strategy.update_total_layers(n_layers)

        # Compute sigma_resolved using the strategy's analytic energy.
        # We override the resolver's call to compute_weight_frobenius so it
        # uses the precomputed worker-side norms.
        sigma_resolved = _resolve_sigma_with_norms(
            strategy, spec_named, run.sigma_input, run.sigma_mode, weight_norms
        )
        log.info(f"  sigma_resolved={sigma_resolved:.6e}  (mode={run.sigma_mode})")

        # Geometry summary (logged once per run; per-perturbation delta_norm
        # comes from the worker if reported).
        latent_dim = strategy.latent_dim(spec_named)
        unit_layer_energy = strategy.expected_layer_frobenius_squared(spec_named, sigma=1.0)
        targeted_names = strategy.targets(spec_named)
        log.info(f"  latent_dim={latent_dim}  n_targeted_layers={len(targeted_names)}")

        # Predicted ΔW_l Frobenius per layer (for delta_norm_per_layer in records).
        # ‖ΔW_l‖_F = sigma_resolved * sqrt( unit_energy_l )
        import math
        predicted_delta_norms = {
            n: float(sigma_resolved * math.sqrt(e)) for n, e in unit_layer_energy.items()
        }
        effective_norm_total = float(
            sigma_resolved * math.sqrt(sum(unit_layer_energy.values()))
        )

        # ---- base eval ----
        base_outputs = ray.get(engines[0].generate.remote(train_prompts, sampling_params, use_tqdm=False))
        base_train, base_correct_per_sample = _score_with_per_sample(
            handler, base_outputs, train_datas
        )
        log.info(f"  base train acc = {base_train * 100:.2f}%")

        # ---- seed bank ----
        all_seeds = _seeds_for_run(run, grid_cfg.per_run_seed_base, grid_cfg.seed_step)
        pending_seeds = [s for s in all_seeds if s not in already_done_seeds]
        log.info(f"  seeds total={len(all_seeds)}  pending={len(pending_seeds)}")
        if not pending_seeds:
            log.info("  nothing to do; skipping.")
            return

        # ---- perturbation sampling loop ----
        E = run.engines.num_engines
        n_perturbed_params = sum(s.numel() for n, s in spec_named if n in targeted_names)

        for batch_start in range(0, len(pending_seeds), E):
            batch_seeds = pending_seeds[batch_start: batch_start + E]
            batch_idx = batch_start // E
            t0 = time.time()

            # Apply perturbation on each engine
            ray.get([
                engines[i].collective_rpc.remote(
                    "perturb_self_weights_v2",
                    args=(run.strategy_config, int(s), float(sigma_resolved), False),
                )
                for i, s in enumerate(batch_seeds)
            ])

            # Evaluate
            outputs = ray.get([
                engines[i].generate.remote(train_prompts, sampling_params, use_tqdm=False)
                for i in range(len(batch_seeds))
            ])

            # Restore
            ray.get([
                engines[i].collective_rpc.remote(
                    "perturb_self_weights_v2",
                    args=(run.strategy_config, int(s), float(sigma_resolved), True),  # negate=True restores
                )
                for i, s in enumerate(batch_seeds)
            ])

            # Score & write records
            for i, seed in enumerate(batch_seeds):
                acc, correctness = _score_with_per_sample(handler, outputs[i], train_datas)
                rec = make_record(
                    exp_id=run.experiment_id,
                    run_id=run.run_id,
                    config_hash=run.config_hash,
                    model=run.model,
                    task=run.task.name,
                    tp=run.engines.tp,
                    precision=run.precision,
                    strategy_type=strategy.type_name,
                    strategy_payload=strategy.payload,
                    strategy_fingerprint=strategy.fingerprint(),
                    module_group=run.module_group,
                    seed=seed,
                    sigma_input=run.sigma_input,
                    sigma_resolved=sigma_resolved,
                    sigma_mode=run.sigma_mode,
                    latent_dim=latent_dim,
                    weight_norm_per_layer=weight_norms,
                    delta_norm_per_layer=predicted_delta_norms,
                    effective_norm_total=effective_norm_total,
                    n_perturbed_params=n_perturbed_params,
                    train_score=acc,
                    n_train_eval=len(train_datas),
                    test_score=None,
                    n_test_eval=None,
                    per_sample_correctness=correctness,
                    task_scores=None,
                    wall_seconds=time.time() - t0,
                )
                writer.append(rec)

            log.info(
                f"  batch {batch_idx + 1}: seeds {batch_seeds[0]}..{batch_seeds[-1]} "
                f"in {time.time() - t0:.1f}s"
            )

        writer.flush()

    finally:
        cleanup_engines(engines, pgs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_num_layers(spec_named) -> int | None:
    """Detect transformer layer count from the param name list."""
    import re
    pat = re.compile(r"\.layers\.(\d+)\.")
    max_idx = -1
    for n, _ in spec_named:
        m = pat.search(n)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1 if max_idx >= 0 else None


def _resolve_sigma_with_norms(strategy, spec_named, sigma_input, sigma_mode, weight_norms):
    """Like perturbations.sigma.resolve_sigma but uses precomputed weight norms."""
    import math
    from perturbations import VALID_MODES

    if sigma_mode not in VALID_MODES:
        raise ValueError(f"Bad sigma_mode {sigma_mode!r}")

    if sigma_mode == "raw":
        return float(sigma_input)

    if sigma_mode == "match_applied_rms":
        D_full = sum(int(np.prod(s.shape)) for n, s in spec_named)
        unit_energy = strategy.expected_frobenius_squared(spec_named, sigma=1.0)
        if unit_energy <= 0:
            raise RuntimeError("zero unit energy")
        return math.sqrt((sigma_input ** 2) * D_full / unit_energy)

    if sigma_mode == "match_relative_frobenius":
        unit_layer_energy = strategy.expected_layer_frobenius_squared(spec_named, sigma=1.0)
        log_sigmas = []
        for name, energy in unit_layer_energy.items():
            if energy <= 0:
                continue
            wnorm = weight_norms.get(name, 0.0)
            if wnorm <= 0:
                continue
            sigma_l = sigma_input * wnorm / math.sqrt(energy)
            log_sigmas.append(math.log(max(sigma_l, 1e-30)))
        if not log_sigmas:
            raise RuntimeError("no targeted layers with positive norm")
        return math.exp(sum(log_sigmas) / len(log_sigmas))

    raise AssertionError("unreachable")


def _score_with_per_sample(handler, outputs, datas):
    """Return (mean_acc, [bool per sample]).

    Uses the handler's per-sample scoring path. Falls back to
    handler.postprocess_outputs for the mean if per-sample doesn't exist.
    """
    n = len(datas)
    correct = [False] * n
    for i in range(n):
        text = outputs[i].outputs[0].text
        ok = _per_sample_correct(handler, text, datas[i])
        correct[i] = bool(ok)
    return (sum(correct) / max(1, n), correct)


def _per_sample_correct(handler, response_text, sample):
    """Best-effort single-sample correctness using whatever the handler
    exposes. Different handlers expose different APIs; we try them in
    priority order.
    """
    gt = sample.get("ground_truth")
    # Path 1: handler exposes extract + check
    if hasattr(handler, "extract_answer_for_voting"):
        # Countdown returns a 3-tuple; others return a single answer.
        if handler.name == "countdown":
            numbers = sample.get("numbers")
            ans, valid, _ = handler.extract_answer_for_voting(response_text, numbers=numbers)
            if not valid:
                return False
        else:
            ans = handler.extract_answer_for_voting(response_text)
            if ans is None or ans == "":
                return False
        if hasattr(handler, "is_voted_answer_correct"):
            return bool(handler.is_voted_answer_correct(ans, gt))
        if hasattr(handler, "is_answer_correct"):
            formatted = handler.format_answer_for_check(ans) if hasattr(handler, "format_answer_for_check") else ans
            return bool(handler.is_answer_correct(formatted, gt))
    # Path 2: handler exposes a standalone score(text, gt)
    if hasattr(handler, "score_response"):
        return bool(handler.score_response(response_text, gt))
    # Path 3: minimal — re-run handler.postprocess on a singleton to derive 0/1
    class _O:
        def __init__(self, t):
            self.outputs = [type("X", (), {"text": t})()]
    acc = handler.postprocess_outputs([_O(response_text)], [sample])
    return bool(acc >= 0.5)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dry_run", action="store_true",
                        help="Expand grid and print summary; do not launch engines.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only the first N grid cells (debug).")
    args = parser.parse_args()

    grid = GridConfig.from_yaml(args.config)
    runs = grid.expand()

    log_path = grid.runner_log or os.path.join(grid.output_dir, "runner.log")
    _setup_logging(log_path)
    log = logging.getLogger("runner")

    log.info(f"experiment_id = {grid.experiment_id}")
    log.info(f"grid expanded to {len(runs)} runs")
    if args.limit:
        runs = runs[: args.limit]
        log.info(f"limited to first {len(runs)} runs")

    if args.dry_run:
        for r in runs:
            log.info(
                f"  run {r.run_id}: {r.model} | {r.task.name} | "
                f"{r.strategy_config} | mg={r.module_group} | sigma={r.sigma_input}"
            )
        return

    # Resume map
    done = completed_seeds_per_run(grid.parquet_path) if grid.resume else {}
    log.info(f"resume: {len(done)} runs have prior records")

    with RecordWriter(grid.parquet_path) as writer:
        for i, run in enumerate(runs):
            log.info(f"\n[{i + 1}/{len(runs)}] run_id={run.run_id}")
            already = done.get(run.run_id, set())
            try:
                _run_one(run, grid, writer, already, log)
            except Exception as e:
                log.exception(f"run {run.run_id} FAILED: {e}")
                # continue to next run
            writer.flush()


if __name__ == "__main__":
    main()
