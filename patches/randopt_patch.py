"""
Patch instructions for randopt.py
=================================

The grid runner (experiments/runner.py) is the primary path for
low-rank experiments. But it's still useful to invoke randopt.py
directly for debugging a single (strategy, sigma, model, task)
combination. To enable that, apply two minimal changes to randopt.py:

1) Add a CLI flag.

   In parse_args(), add:

       parser.add_argument(
           "--strategy_config", type=str, default=None,
           help="Path to JSON file describing the perturbation strategy. "
                "If unset, behavior is identical to the legacy full-Gaussian path."
       )
       parser.add_argument(
           "--sigma_mode", type=str, default="raw",
           choices=["raw", "match_applied_rms", "match_relative_frobenius"],
           help="How --sigma_values are interpreted. Only relevant when "
                "--strategy_config is set."
       )

2) Switch the perturbation call in run_sampling().

   Replace:

       ray.get([engines[i].collective_rpc.remote(
           "perturb_self_weights", args=(int(s), sig, False))
           for i, (s, sig) in enumerate(batch)])
       ...
       ray.get([engines[i].collective_rpc.remote(
           "restore_self_weights", args=(int(s), sig, False))
           for i, (s, sig) in enumerate(batch)])

   With the function shown below, which takes a `strategy_config` and a
   `sigma_resolved` (already normalized). When strategy_config is None,
   we fall through to the legacy RPCs unchanged — preserving exact
   backward compatibility.

The recommended diff is shown as a Python snippet below; copy the
helper into randopt.py near the top of run_sampling().

----------------------------------------------------------------
"""

# ============================================================
# Drop the helpers and the modified call sites below into randopt.py.
# ============================================================

import json
import math
from typing import Optional, Tuple


def _load_strategy_config(path: Optional[str]) -> Optional[dict]:
    if path is None:
        return None
    with open(path) as f:
        return json.load(f)


def _resolve_run_sigma(
    engines,
    strategy_config: Optional[dict],
    sigma_input: float,
    sigma_mode: str,
) -> float:
    """Resolve the sigma to actually pass to the workers.

    For legacy mode (strategy_config is None) we just return sigma_input.
    For the new path, we ask one engine for param specs, build the
    strategy on the driver, and run resolve_sigma against the spec list.
    """
    if strategy_config is None:
        return float(sigma_input)

    import ray
    import numpy as np
    from perturbations import build_strategy, VALID_MODES

    if sigma_mode not in VALID_MODES:
        raise ValueError(f"sigma_mode must be in {VALID_MODES}, got {sigma_mode!r}")

    if sigma_mode == "raw":
        return float(sigma_input)

    param_info = ray.get(engines[0].collective_rpc.remote(
        "report_named_param_specs", args=()
    ))
    weight_norms = {n: f for (n, _shp, _dt, f) in param_info}

    class _Spec:
        def __init__(self, shape):
            self.shape = tuple(shape)
            self.ndim = len(shape)
            self._n = int(np.prod(shape)) if shape else 1
        def numel(self): return self._n

    spec_named = [(n, _Spec(shp)) for (n, shp, _dt, _f) in param_info]
    strategy = build_strategy(strategy_config)
    if hasattr(strategy, "update_total_layers"):
        import re
        pat = re.compile(r"\.layers\.(\d+)\.")
        max_idx = -1
        for n, _ in spec_named:
            m = pat.search(n)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        if max_idx >= 0:
            strategy.update_total_layers(max_idx + 1)

    if sigma_mode == "match_applied_rms":
        D_full = sum(s.numel() for n, s in spec_named)
        unit_energy = strategy.expected_frobenius_squared(spec_named, sigma=1.0)
        return math.sqrt((sigma_input ** 2) * D_full / unit_energy)

    if sigma_mode == "match_relative_frobenius":
        unit_layer = strategy.expected_layer_frobenius_squared(spec_named, sigma=1.0)
        log_sigmas = []
        for name, energy in unit_layer.items():
            if energy <= 0:
                continue
            wnorm = weight_norms.get(name, 0.0)
            if wnorm <= 0:
                continue
            log_sigmas.append(math.log(max(sigma_input * wnorm / math.sqrt(energy), 1e-30)))
        if not log_sigmas:
            raise RuntimeError("no targeted layers")
        return math.exp(sum(log_sigmas) / len(log_sigmas))

    raise AssertionError("unreachable")


# Inside run_sampling(), replace the legacy 2-RPC pattern with this:

def _apply_perturb_batch(engines, batch_specs, strategy_config):
    """batch_specs is a list of (seed, sigma_resolved) tuples,
    one per engine in the batch."""
    import ray
    if strategy_config is None:
        # legacy
        return ray.get([
            engines[i].collective_rpc.remote(
                "perturb_self_weights", args=(int(s), float(sig), False))
            for i, (s, sig) in enumerate(batch_specs)
        ])
    return ray.get([
        engines[i].collective_rpc.remote(
            "perturb_self_weights_v2",
            args=(strategy_config, int(s), float(sig), False))
        for i, (s, sig) in enumerate(batch_specs)
    ])


def _restore_perturb_batch(engines, batch_specs, strategy_config):
    import ray
    if strategy_config is None:
        return ray.get([
            engines[i].collective_rpc.remote(
                "restore_self_weights", args=(int(s), float(sig), False))
            for i, (s, sig) in enumerate(batch_specs)
        ])
    # v2 uses negate=True on the SAME perturb call as the inverse
    return ray.get([
        engines[i].collective_rpc.remote(
            "perturb_self_weights_v2",
            args=(strategy_config, int(s), float(sig), True))
        for i, (s, sig) in enumerate(batch_specs)
    ])


# ============================================================
# Wire-up in main():
# ============================================================
#
#   args.strategy_config = _load_strategy_config(args.strategy_config)
#   ... after launch_engines(...) ...
#   if args.strategy_config is not None:
#       resolved_sigmas_for_each_input = {
#           sig_in: _resolve_run_sigma(engines, args.strategy_config, sig_in, args.sigma_mode)
#           for sig_in in args.sigma_list
#       }
#       # Then in run_sampling, pass `resolved_sigmas_for_each_input[sigma_input]`
#       # to _apply_perturb_batch / _restore_perturb_batch as the sigma. The
#       # original `sigma_list` becomes the "input" sigma; the resolved one is
#       # what actually goes to workers.
#
# This keeps the legacy code path bit-for-bit unchanged (when
# args.strategy_config is None), while enabling all new strategies and
# normalization modes when set.
