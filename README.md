# Low-Rank Thicket Discovery — Code Package

A drop-in extension to the RandOpt codebase that adds:

* a pluggable **PerturbationStrategy** abstraction (full / LoRA / random projection)
* layer-aware **σ normalization** (`raw` / `match_applied_rms` / `match_relative_frobenius`)
* a **grid runner** that expands cartesian YAML grids into per-cell randopt runs and appends to a unified parquet store
* **resume** support keyed on `(run_id, seed)`
* offline **analysis** modules (subspace overlap, density / Oracle / Best-of-N / MV)
* unit tests proving the new `full` strategy is byte-identical to the legacy `worker_extn.perturb_self_weights`.

The legacy CLI / scripts are **not** modified by this package. All additions
are new modules + small edits to two files (`worker_extn.py` and `randopt.py`),
with the old code paths preserved bit-for-bit.

---

## Layout

```
randopt_lowrank_pkg/
├── perturbations/           # NEW: drop-in strategy package
│   ├── base.py              # PerturbationStrategy ABC + helpers
│   ├── full.py              # Full Gaussian (legacy-compatible)
│   ├── lora.py              # Low-rank BA perturbation (the main method)
│   ├── random_proj.py       # Global random projection (ablation)
│   ├── targeting.py         # Module-pattern presets / regex
│   ├── sigma.py             # 3 σ-normalization modes
│   └── __init__.py          # build_strategy() factory
├── experiments/             # NEW: grid runner + parquet records
│   ├── config.py            # YAML schema + cartesian expansion
│   ├── records.py           # parquet writer/reader, resume helpers
│   ├── runner.py            # main grid driver (lazy-imports vLLM)
│   ├── configs/
│   │   ├── grp_existence.yaml          # Q1 main grid (~1248 cells)
│   │   ├── grp_existence_pilot.yaml    # 3 cells, end-to-end smoke
│   │   └── grp_specialization.yaml     # Q3 main grid
│   └── __init__.py
├── analysis/                # NEW: pure-CPU offline analysis
│   ├── subspace.py          # Q2: SVD overlap of full top-K vs LoRA subspace
│   ├── density.py           # Q1 metrics: δ(m), Best/Oracle/MV
│   ├── router_probe.py      # Q3: cheap probe (STUB)
│   ├── composition.py       # downstream (STUB)
│   └── __init__.py
├── scripts/
│   ├── run_grid.sh          # bash wrapper for experiments.runner
│   ├── analyze.sh           # bash wrapper for analysis.*
│   └── dev_single_run.sh    # debug single (strategy, sigma, task) cell
├── configs/dev/
│   └── lora_r64_attn_qv.json
├── tests/
│   ├── test_full_equivalence.py     # 25 tests, all pass
│   └── test_experiments_smoke.py    # 4 tests, all pass
└── patches/                 # NOT to be merged blindly — see "Integration"
    ├── worker_extn_v2_methods.py    # add to existing worker_extn.py
    └── randopt_patch.py             # add to existing randopt.py
```

---

## Integration into the existing RandOpt repo

There are three integration steps. Each is small. Steps 1 and 2 are
additive (no risk to existing baseline); step 3 is optional but
required for `scripts/dev_single_run.sh` to work.

### 1. Copy the new modules in

From your RandOpt repo root:

```bash
# unpack this package
cp -r randopt_lowrank_pkg/perturbations  ./
cp -r randopt_lowrank_pkg/experiments    ./
cp -r randopt_lowrank_pkg/analysis       ./
cp -r randopt_lowrank_pkg/tests          ./
cp -r randopt_lowrank_pkg/configs        ./
cp randopt_lowrank_pkg/scripts/run_grid.sh   scripts/
cp randopt_lowrank_pkg/scripts/analyze.sh    scripts/
cp randopt_lowrank_pkg/scripts/dev_single_run.sh scripts/
```

### 2. Patch `worker_extn.py`

Open `worker_extn.py`. Append the contents of
`patches/worker_extn_v2_methods.py` (the two methods between the
`# === BEGIN PATCH ===` and `# === END PATCH ===` markers) into the
existing `class WorkerExtension:` block. Do NOT modify any existing
methods.

After the patch, the worker exposes two new RPCs:

* `perturb_self_weights_v2(strategy_config, seed, sigma, negate=False)`
* `report_named_param_specs()`

Both are used by the new grid runner. The legacy `perturb_self_weights`
continues to work; nothing else changes.

### 3. (Optional) Patch `randopt.py`

If you want `scripts/dev_single_run.sh` (single-cell debug runs through
randopt.py with --strategy_config), apply the changes documented in
`patches/randopt_patch.py`. This adds two CLI flags and four small
helper functions. When `--strategy_config` is unset, behavior is
identical to the existing CLI.

If you only intend to use the grid runner (`scripts/run_grid.sh`), you
can SKIP step 3 — the runner doesn't go through `randopt.py`.

---

## Verifying the integration

```bash
# 1. The byte-equivalence test must pass. If it fails, do NOT trust the
#    new full-strategy results to compare against legacy.
python -m pytest tests/test_full_equivalence.py -v

# 2. The runner CLI works in dry-run mode (no GPU, no vLLM):
python -m experiments.runner \
    --config experiments/configs/grp_existence_pilot.yaml \
    --dry_run

# Expected output: lists 3 runs.

# 3. The legacy local_run.sh produces IDENTICAL results to before
#    (sanity check that nothing was disturbed):
bash scripts/local_run.sh   # compare results.json to a pre-patch baseline
```

---

## Running experiments

### Pilot (smallest sensible end-to-end)

```bash
bash scripts/run_grid.sh experiments/configs/grp_existence_pilot.yaml
```

3 runs × 50 perturbations = 150 evaluations. ~30–60 minutes on 4 GPUs.
Output: `results/grp_existence_pilot/records.parquet.parts/`.

### Q1 main grid

```bash
bash scripts/run_grid.sh experiments/configs/grp_existence.yaml
```

Default expansion = 1248 runs × 500 perturbations = 624K evaluations.
Trim axes (sigmas, seeds, modules) before launching the full thing.

### Q2 offline (no GPU needed)

```bash
python -m analysis.subspace \
    --records results/baseline_full/records.parquet \
    --base_model Qwen/Qwen2.5-3B-Instruct \
    --target_pattern ATTN_QV \
    --ranks 4,16,64,256 \
    --top_k 50 \
    --output_dir results/q2_compression/
```

Loads the base model on CPU, regenerates each top-K full-param Δθ,
computes truncated-SVD energy fractions on each targeted layer, writes
CSVs.

### Single-cell debug run

```bash
bash scripts/dev_single_run.sh configs/dev/lora_r64_attn_qv.json gsm8k
```

Routes through patched `randopt.py`. Skip if you didn't apply patch 3.

---

## Hard constraints (don't violate)

* **TP must be 1**. The grid runner enforces this; if you hand-patch
  `randopt.py` and use TP > 1, online and offline noise generation
  diverge — the byte-equivalence test cannot guard against this because
  it runs on CPU.
* **Don't touch `perturb_self_weights` (legacy)**. Every analysis
  comparing legacy top-K to new low-rank subspaces depends on it.
* **`per_sample_correctness` must be present in records** for Q1 Oracle
  / MV metrics. The runner writes it; if you write records by hand,
  include the bool list.
* **Strategy `payload` is JSON-stringified** in records so heterogeneous
  fields fit one parquet schema. Use `json.loads(rec["strategy_payload"])`
  in analysis code.

---

## Test coverage

```
tests/test_full_equivalence.py   25 tests
  - bit-identity vs legacy across 4 σ × 4 seeds = 16 cases
  - +then-undo restoration (4 cases)
  - LoRA pattern targeting
  - LoRA determinism across calls
  - Empirical vs analytic energy match (50 seeds, <10% rel err)
  - Factory and fingerprint stability

tests/test_experiments_smoke.py  4 tests
  - YAML grid expansion produces correct cardinality
  - TP != 1 raises
  - Records round-trip through parquet
  - Resume after partial write picks up correctly

Total: 29 / 29 passing on Python 3.12 + torch 2 + pyarrow.
```

---

## Open issues / future work

* `analysis/router_probe.py` and `analysis/composition.py` are stubs
  with the interface fixed but no implementation yet. Implement after
  Q1 / Q2 land (Week 5 of the timeline).
* `_per_sample_correct` in `experiments/runner.py` has a fallback path
  that re-runs `handler.postprocess_outputs` per sample. For some
  handlers this is a function call; for others it's an SLOW inference
  call. Verify each dataset handler exposes a fast per-sample API
  before launching large grids.
* `random_proj` allocates `(numel, rank)` projection matrices per
  parameter. For 7B models with `rank=10000` this is ~50 GB transient.
  Either keep `rank ≤ 1000` for random_proj, or refactor to streaming.
