"""
Unified record schema and parquet writer.

ONE record per perturbation evaluation. Records are appended to a single
parquet file (or a directory of part-* files for very large grids).

Schema design rationale (see design doc):
  - per_sample_correctness is List[bool]: enables Oracle/MV/Best
    re-computation across any K-subset post hoc.
  - sigma_input vs sigma_resolved: keeps both so we can compare across
    sigma_mode choices later.
  - {weight,delta}_norm_per_layer: dicts keyed by layer name; lets us
    verify normalization actually achieved its target.
  - strategy_payload is a JSON string (not a struct) — strategies have
    heterogeneous fields and parquet structs would break across types.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set

# pyarrow is the de-facto parquet backend for pandas / polars / DuckDB.
# Fallback to a JSONL writer if pyarrow isn't installed (so this module
# remains importable on minimal envs / CI).
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _HAVE_ARROW = True
except ImportError:
    _HAVE_ARROW = False


RECORD_FIELDS = [
    # Identity
    "exp_id", "run_id", "config_hash",
    # Model & task
    "model", "task", "tp", "precision",
    # Strategy
    "strategy_type", "strategy_payload", "strategy_fingerprint",
    "module_group",
    "seed",
    "sigma_input", "sigma_resolved", "sigma_mode",
    # Geometry
    "latent_dim",
    "weight_norm_per_layer",     # dict[str,float] -> JSON string
    "delta_norm_per_layer",      # dict[str,float] -> JSON string
    "effective_norm_total",
    "n_perturbed_params",
    # Evaluation
    "train_score", "n_train_eval",
    "test_score", "n_test_eval",
    "per_sample_correctness",    # List[bool] (train set)
    "task_scores",               # dict | None -> JSON string
    # Resources
    "wall_seconds", "ts",
]


def make_record(
    *,
    exp_id: str,
    run_id: str,
    config_hash: str,
    model: str,
    task: str,
    tp: int,
    precision: str,
    strategy_type: str,
    strategy_payload: Any,
    strategy_fingerprint: str,
    module_group: str,
    seed: int,
    sigma_input: float,
    sigma_resolved: float,
    sigma_mode: str,
    latent_dim: int,
    weight_norm_per_layer: Dict[str, float],
    delta_norm_per_layer: Dict[str, float],
    effective_norm_total: float,
    n_perturbed_params: int,
    train_score: float,
    n_train_eval: int,
    test_score: Optional[float] = None,
    n_test_eval: Optional[int] = None,
    per_sample_correctness: Optional[List[bool]] = None,
    task_scores: Optional[Dict[str, float]] = None,
    wall_seconds: float = 0.0,
    ts: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a single record dict matching the schema."""
    if ts is None:
        ts = datetime.now(timezone.utc).isoformat()

    if isinstance(strategy_payload, dict):
        strategy_payload_str = json.dumps(strategy_payload, sort_keys=True)
    else:
        strategy_payload_str = str(strategy_payload)

    return {
        "exp_id": str(exp_id),
        "run_id": str(run_id),
        "config_hash": str(config_hash),
        "model": str(model),
        "task": str(task),
        "tp": int(tp),
        "precision": str(precision),
        "strategy_type": str(strategy_type),
        "strategy_payload": strategy_payload_str,
        "strategy_fingerprint": str(strategy_fingerprint),
        "module_group": str(module_group),
        "seed": int(seed),
        "sigma_input": float(sigma_input),
        "sigma_resolved": float(sigma_resolved),
        "sigma_mode": str(sigma_mode),
        "latent_dim": int(latent_dim),
        "weight_norm_per_layer": json.dumps(weight_norm_per_layer, sort_keys=True),
        "delta_norm_per_layer": json.dumps(delta_norm_per_layer, sort_keys=True),
        "effective_norm_total": float(effective_norm_total),
        "n_perturbed_params": int(n_perturbed_params),
        "train_score": float(train_score),
        "n_train_eval": int(n_train_eval),
        "test_score": None if test_score is None else float(test_score),
        "n_test_eval": None if n_test_eval is None else int(n_test_eval),
        "per_sample_correctness": (
            list(per_sample_correctness) if per_sample_correctness is not None else []
        ),
        "task_scores": (
            json.dumps(task_scores, sort_keys=True) if task_scores else None
        ),
        "wall_seconds": float(wall_seconds),
        "ts": str(ts),
    }


# ---------------------------------------------------------------------------
# Append writer
# ---------------------------------------------------------------------------

class RecordWriter:
    """Append-only writer.

    Implementation: writes one parquet file per BATCH (we batch up to
    `flush_every` records in memory then flush as a numbered part file).
    A central directory `<parquet_path>/` holds part-XXXXXX.parquet files;
    if `parquet_path` ends in '.parquet' (single-file mode) we keep a
    sidecar dir and merge on close. JSONL fallback used if pyarrow
    isn't installed.
    """

    def __init__(self, parquet_path: str, flush_every: int = 50):
        self.parquet_path = parquet_path
        self.flush_every = max(1, int(flush_every))
        self._buffer: List[Dict[str, Any]] = []
        self._part_idx = 0
        self._closed = False

        if parquet_path.endswith(".parquet"):
            self._dir = parquet_path[:-len(".parquet")] + ".parts"
        else:
            self._dir = parquet_path
        os.makedirs(self._dir, exist_ok=True)

        # Resume: count existing parts so new ones get fresh names.
        existing = sorted(
            f for f in os.listdir(self._dir)
            if f.startswith("part-") and (f.endswith(".parquet") or f.endswith(".jsonl"))
        )
        if existing:
            last = existing[-1]
            try:
                self._part_idx = int(last.split("-")[1].split(".")[0]) + 1
            except Exception:
                self._part_idx = len(existing)

    def append(self, record: Dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("RecordWriter is closed.")
        self._buffer.append(record)
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        ext = "parquet" if _HAVE_ARROW else "jsonl"
        fname = os.path.join(self._dir, f"part-{self._part_idx:06d}.{ext}")
        if _HAVE_ARROW:
            table = pa.Table.from_pylist(self._buffer)
            pq.write_table(table, fname)
        else:
            with open(fname, "w") as f:
                for r in self._buffer:
                    f.write(json.dumps(r) + "\n")
        self._part_idx += 1
        self._buffer.clear()

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Resume helper: which run_ids x seeds are already written?
# ---------------------------------------------------------------------------

def completed_seeds_per_run(parquet_path: str) -> Dict[str, Set[int]]:
    """Scan all part files; return {run_id: {seeds_present}}.

    Used by runner.py to skip already-evaluated (run_id, seed) pairs.
    Safe to call when no parts exist yet -> returns {}.
    """
    if parquet_path.endswith(".parquet"):
        directory = parquet_path[:-len(".parquet")] + ".parts"
    else:
        directory = parquet_path
    if not os.path.isdir(directory):
        return {}

    out: Dict[str, Set[int]] = {}

    for fname in sorted(os.listdir(directory)):
        full = os.path.join(directory, fname)
        if fname.endswith(".parquet") and _HAVE_ARROW:
            try:
                table = pq.read_table(full, columns=["run_id", "seed"])
            except Exception:
                continue
            for run_id, seed in zip(
                table.column("run_id").to_pylist(),
                table.column("seed").to_pylist(),
            ):
                out.setdefault(run_id, set()).add(int(seed))
        elif fname.endswith(".jsonl"):
            with open(full) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    rid, sd = r.get("run_id"), r.get("seed")
                    if rid is not None and sd is not None:
                        out.setdefault(str(rid), set()).add(int(sd))
    return out


def read_all(parquet_path: str):
    """Load all records as a pandas DataFrame (for analysis scripts).

    Imports pandas lazily so this module stays importable without it.
    """
    import pandas as pd

    if parquet_path.endswith(".parquet"):
        directory = parquet_path[:-len(".parquet")] + ".parts"
    else:
        directory = parquet_path
    if not os.path.isdir(directory):
        return pd.DataFrame(columns=RECORD_FIELDS)

    frames = []
    for fname in sorted(os.listdir(directory)):
        full = os.path.join(directory, fname)
        if fname.endswith(".parquet") and _HAVE_ARROW:
            try:
                frames.append(pd.read_parquet(full))
            except Exception:
                continue
        elif fname.endswith(".jsonl"):
            try:
                frames.append(pd.read_json(full, lines=True))
            except Exception:
                continue
    if not frames:
        return pd.DataFrame(columns=RECORD_FIELDS)
    return pd.concat(frames, ignore_index=True)
