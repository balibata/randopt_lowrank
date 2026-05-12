"""
Sigma normalization.

Three modes (sigma_mode in YAML / strategy_config):

    "raw"
        sigma_resolved = sigma_input. No transform. Use for replicating
        existing baseline numbers.

    "match_applied_rms"
        Solve for sigma s.t. sqrt(E‖σ Δθ‖_F² / D_full) = sigma_input,
        where D_full = total parameter count of the model. This makes
        every variant deposit the same "average per-weight RMS shift".

    "match_relative_frobenius"   <-- DEFAULT
        Solve for sigma s.t. ‖σ ΔW_l‖_F / ‖W_l‖_F = sigma_input
        per targeted layer l (i.e., layer-wise relative perturbation).
        We pick the global sigma that minimizes the worst-case ratio
        deviation across layers; in practice for our strategies the
        ratio is the same across layers up to dim factors, and we
        report the ACTUAL achieved per-layer ratio in the record.

Records always store BOTH sigma_input and sigma_resolved, plus per-layer
delta_norm and weight_norm, so analyses can convert across modes ex post.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from .base import PerturbationStrategy


VALID_MODES = {"raw", "match_applied_rms", "match_relative_frobenius"}


def resolve_sigma(
    strategy: PerturbationStrategy,
    named_params,
    sigma_input: float,
    sigma_mode: str,
) -> float:
    """Return the actual sigma to pass into strategy.apply().

    `named_params` should be the iterable of (name, parameter). We
    materialize it inside each branch as needed.
    """
    if sigma_mode not in VALID_MODES:
        raise ValueError(f"Unknown sigma_mode {sigma_mode!r}, must be in {VALID_MODES}")

    if sigma_mode == "raw":
        return float(sigma_input)

    # We re-collect the param list once because strategies need to inspect it
    params_list = list(named_params)

    if sigma_mode == "match_applied_rms":
        # Want: sqrt( E[‖σ Δθ‖_F²] / D_full ) = sigma_input
        # i.e., E[‖σ Δθ‖_F²] = sigma_input² * D_full
        # E[‖σ Δθ‖_F²] = σ² * E[‖Δθ‖_F²|σ=1]
        # solve σ.
        D_full = sum(p.numel() for _, p in params_list)
        unit_energy = strategy.expected_frobenius_squared(params_list, sigma=1.0)
        if unit_energy <= 0:
            raise RuntimeError(
                f"Strategy {strategy.type_name} reports zero unit energy. "
                "It probably matches no parameters."
            )
        target_energy = (sigma_input ** 2) * D_full
        return math.sqrt(target_energy / unit_energy)

    if sigma_mode == "match_relative_frobenius":
        # Want: ‖σ ΔW_l‖_F / ‖W_l‖_F = sigma_input  for each targeted layer l.
        # That is σ² * E[‖ΔW_l‖_F² | σ=1] = sigma_input² * ‖W_l‖_F²
        # σ_l = sigma_input * ‖W_l‖_F / sqrt( E[‖ΔW_l‖_F² | σ=1] )
        # Different layers may want slightly different σ. We pick the
        # GEOMETRIC MEAN of the per-layer required σ's. This minimizes
        # the multiplicative deviation; in practice for LoRA / full /
        # random_proj the per-layer required σ's are nearly identical
        # because the noise-energy-per-element is uniform.
        unit_layer_energy = strategy.expected_layer_frobenius_squared(params_list, sigma=1.0)
        if not unit_layer_energy:
            raise RuntimeError(
                f"Strategy {strategy.type_name} reports no targeted layers."
            )
        weight_norms = compute_weight_frobenius(params_list, list(unit_layer_energy.keys()))
        log_sigmas: List[float] = []
        for name, energy in unit_layer_energy.items():
            if energy <= 0:
                continue
            wnorm = weight_norms[name]
            sigma_l = sigma_input * wnorm / math.sqrt(energy)
            log_sigmas.append(math.log(max(sigma_l, 1e-30)))
        if not log_sigmas:
            raise RuntimeError("All targeted layers have zero noise energy.")
        return math.exp(sum(log_sigmas) / len(log_sigmas))

    raise AssertionError("unreachable")


def compute_weight_frobenius(
    params_list,
    target_names,
) -> Dict[str, float]:
    """‖W_l‖_F for each named parameter in target_names."""
    name_to_param = dict(params_list)
    out: Dict[str, float] = {}
    for n in target_names:
        if n not in name_to_param:
            continue
        p = name_to_param[n]
        # Use float32 for the norm to avoid bf16/fp16 underflow.
        out[n] = float(p.detach().to(torch.float32).norm(p="fro").item())
    return out
