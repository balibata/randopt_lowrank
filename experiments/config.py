"""
Experiment config schema (YAML <-> Python).

The YAML describes a *grid* (cartesian product of axes) of single runs.
Each axis is either a literal list or a dict-of-options. Runner expands
this into a list of RunConfig instances.

Schema:

experiment_id: str
output_dir: str             # for logs / per-run artifacts
parquet_path: str           # central record store; runner appends here
resume: bool                # default true
runner_log: str             # optional, defaults to <output_dir>/runner.log

grid:
  model: [list of model_name strings]
  task:  [list of {name, n_train, n_test} dicts]
  strategy: [list of {type, ...payload fields} dicts]
              # NB: each entry IS the strategy config the runner will pass
  module_group: [list of preset names]
              # ONLY applied when strategy.type == "lora" (and other layer-aware
              # strategies). For "full" and "random_proj", module_group is
              # ignored (a sentinel "_GLOBAL_" is used in records).
  sigma_target: [list of floats]     # per sigma_mode, see per_run
  seed_offset: [list of ints]        # 0/1/2 = three seed bands

per_run:
  population_size: int        # N perturbations to evaluate per run
  sigma_mode: str             # "match_relative_frobenius" (default), etc.
  top_k_ratios: [list of floats]
  precision: str              # "bfloat16"
  max_tokens_override: int | null

engines:
  num_engines: int
  tp: int                     # MUST be 1 for determinism

per_run_seed_base: int        # default 1000; actual seed = base + offset*step + i
seeds_per_run: int            # default = population_size
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TaskSpec:
    name: str
    n_train: int = 200
    n_test: Optional[int] = None
    train_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    max_tokens: Optional[int] = None


@dataclass
class EngineSpec:
    num_engines: int = 4
    tp: int = 1


@dataclass
class PerRunSpec:
    population_size: int = 500
    sigma_mode: str = "match_relative_frobenius"
    top_k_ratios: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1])
    precision: str = "bfloat16"
    max_tokens_override: Optional[int] = None


@dataclass
class RunConfig:
    """A single point in the grid -> a single randopt run."""

    experiment_id: str
    run_id: str                   # uuid-like; deterministically derived from config
    config_hash: str              # sha256 of the canonical run dict

    model: str
    task: TaskSpec

    strategy_config: Dict[str, Any]   # the strategy DICT (passed to build_strategy)
    module_group: str                 # logical label, "_GLOBAL_" for full/random_proj

    sigma_input: float
    sigma_mode: str

    population_size: int
    top_k_ratios: List[float]
    precision: str
    max_tokens_override: Optional[int]

    seed_offset: int

    engines: EngineSpec

    output_subdir: str            # under <output_dir>/<experiment_id>/<run_id>/

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["task"] = dataclasses.asdict(self.task)
        d["engines"] = dataclasses.asdict(self.engines)
        return d

    @staticmethod
    def canonical_hash(payload: Dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]


@dataclass
class GridConfig:
    experiment_id: str
    output_dir: str
    parquet_path: str
    resume: bool = True
    runner_log: Optional[str] = None

    # Grid axes
    models: List[str] = field(default_factory=list)
    tasks: List[TaskSpec] = field(default_factory=list)
    strategies: List[Dict[str, Any]] = field(default_factory=list)
    module_groups: List[str] = field(default_factory=lambda: ["_GLOBAL_"])
    sigma_targets: List[float] = field(default_factory=lambda: [0.005])
    seed_offsets: List[int] = field(default_factory=lambda: [0])

    per_run: PerRunSpec = field(default_factory=PerRunSpec)
    engines: EngineSpec = field(default_factory=EngineSpec)

    per_run_seed_base: int = 1000
    seed_step: int = 100_000     # offset i -> base seed = base + i*step

    # ---- loading ----

    @classmethod
    def from_yaml(cls, path: str) -> "GridConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "GridConfig":
        grid = raw.get("grid", {})
        per_run_raw = raw.get("per_run", {})
        engines_raw = raw.get("engines", {})

        tasks = [
            TaskSpec(**t) if isinstance(t, dict) else TaskSpec(name=t)
            for t in grid.get("task", [])
        ]
        strategies = list(grid.get("strategy", []))
        module_groups = list(grid.get("module_group", ["_GLOBAL_"]))

        per_run = PerRunSpec(**{k: v for k, v in per_run_raw.items() if v is not None})
        engines = EngineSpec(**engines_raw)

        if engines.tp != 1:
            raise ValueError(
                "engines.tp must be 1. TP > 1 breaks determinism across "
                "online/offline noise generation. See design doc §1."
            )

        return cls(
            experiment_id=raw["experiment_id"],
            output_dir=raw["output_dir"],
            parquet_path=raw["parquet_path"],
            resume=raw.get("resume", True),
            runner_log=raw.get("runner_log"),
            models=list(grid.get("model", [])),
            tasks=tasks,
            strategies=strategies,
            module_groups=module_groups,
            sigma_targets=[float(x) for x in grid.get("sigma_target", [0.005])],
            seed_offsets=[int(x) for x in grid.get("seed_offset", [0])],
            per_run=per_run,
            engines=engines,
            per_run_seed_base=int(raw.get("per_run_seed_base", 1000)),
            seed_step=int(raw.get("seed_step", 100_000)),
        )

    # ---- grid expansion ----

    def expand(self) -> List[RunConfig]:
        """Cartesian product expansion. Some axes interact:
           - module_group is only varied when the strategy is layer-aware
             (i.e. lora). For non-layer-aware strategies we emit one run
             with module_group="_GLOBAL_".
        """
        runs: List[RunConfig] = []

        for model, task, strat_raw, sigma, offset in itertools.product(
            self.models, self.tasks, self.strategies,
            self.sigma_targets, self.seed_offsets,
        ):
            strat_type = strat_raw.get("type")
            if strat_type == "lora":
                module_groups = self.module_groups
            else:
                # ignore module_group axis for non-layer-aware strategies
                module_groups = ["_GLOBAL_"]

            for mg in module_groups:
                strategy_cfg = self._materialize_strategy(strat_raw, mg)

                run_payload = {
                    "experiment_id": self.experiment_id,
                    "model": model,
                    "task": dataclasses.asdict(task),
                    "strategy": strategy_cfg,
                    "module_group": mg,
                    "sigma_input": sigma,
                    "sigma_mode": self.per_run.sigma_mode,
                    "population_size": self.per_run.population_size,
                    "top_k_ratios": self.per_run.top_k_ratios,
                    "precision": self.per_run.precision,
                    "max_tokens_override": self.per_run.max_tokens_override,
                    "seed_offset": offset,
                    "engines": dataclasses.asdict(self.engines),
                }
                run_id = RunConfig.canonical_hash(run_payload)
                output_subdir = (
                    f"{self.output_dir.rstrip('/')}/{self.experiment_id}/{run_id}"
                )

                runs.append(RunConfig(
                    experiment_id=self.experiment_id,
                    run_id=run_id,
                    config_hash=run_id,
                    model=model,
                    task=task,
                    strategy_config=strategy_cfg,
                    module_group=mg,
                    sigma_input=float(sigma),
                    sigma_mode=self.per_run.sigma_mode,
                    population_size=self.per_run.population_size,
                    top_k_ratios=list(self.per_run.top_k_ratios),
                    precision=self.per_run.precision,
                    max_tokens_override=self.per_run.max_tokens_override,
                    seed_offset=int(offset),
                    engines=self.engines,
                    output_subdir=output_subdir,
                ))
        return runs

    def _materialize_strategy(
        self,
        strategy_raw: Dict[str, Any],
        module_group: str,
    ) -> Dict[str, Any]:
        """Convert a grid strategy entry to a build_strategy() dict.

        Grid syntax (loose):
            {type: "full"}
            {type: "lora", rank: 64, target_pattern: "ATTN_QV"}
            {type: "lora", rank: 64}     # target_pattern fills from module_group
            {type: "random_proj", rank: 10000}

        Output (strict): {"type": ..., "payload": {...}}
        """
        s = dict(strategy_raw)
        t = s.pop("type")
        if t == "full":
            return {"type": "full", "payload": {}}
        if t == "lora":
            payload = dict(s)
            if "target_pattern" not in payload:
                if module_group == "_GLOBAL_":
                    payload["target_pattern"] = "ATTN_QV"
                else:
                    payload["target_pattern"] = module_group
            return {"type": "lora", "payload": payload}
        if t == "random_proj":
            return {"type": "random_proj", "payload": dict(s)}
        # Pass-through for unknown types — registry validates later.
        return {"type": t, "payload": dict(s)}
