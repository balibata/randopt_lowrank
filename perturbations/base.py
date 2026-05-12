"""
Abstract base class for perturbation strategies.

A PerturbationStrategy is stateless (it only holds config / payload).
It is the single source of truth for "given (seed, sigma), what Δθ do we
add to the model?" for a particular variant (full Gaussian, LoRA, random
projection, ...).

Determinism contract:
    For a fixed (payload, seed, sigma, named_params spec), apply() must
    add the SAME Δθ across:
      - online vLLM run (worker_extn)
      - offline CPU regeneration (repro_seed / analysis)
    This is enforced by:
      1. Always seeding torch.Generator on the parameter's device with
         int(seed), once per parameter.
      2. Iterating named_parameters in the same order everywhere.
      3. Running with TP=1 only.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Dict, Iterable, List, Tuple, Any

import torch


# Type alias for the (name, parameter) iterator we operate on.
NamedParams = Iterable[Tuple[str, torch.nn.Parameter]]


class PerturbationStrategy(ABC):
    """Stateless strategy: payload fully determines behavior."""

    # Subclasses must set this to a stable string used in registry + payload.
    type_name: str = "abstract"

    def __init__(self, payload: Dict[str, Any]):
        # Keep a deep-copy semantically (json round-trip) so callers can't
        # mutate a strategy's config out from under us.
        self.payload: Dict[str, Any] = json.loads(json.dumps(payload))

    # -------- core operations --------

    @abstractmethod
    def apply(
        self,
        named_params: NamedParams,
        seed: int,
        sigma: float,
        sign: float = 1.0,
    ) -> None:
        """In-place add `sign * sigma * Δ(seed)` to each parameter that
        this strategy targets. Must be deterministic in (seed, sigma)."""

    # -------- introspection (used for sigma scaling and logging) --------

    @abstractmethod
    def latent_dim(self, named_params: NamedParams) -> int:
        """Effective dimension of the latent noise vector z that
        parameterizes Δθ. Used for `match_latent_norm` sigma mode and
        for logging."""

    @abstractmethod
    def expected_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> float:
        """Closed-form (or analytic upper bound) of E[‖σ · Δθ‖_F²].

        Used for `match_applied_rms` sigma mode without needing to
        actually materialize the perturbation. Subclasses should compute
        this analytically (it's the same function as 'how much energy
        does a unit-σ perturbation deposit').

        For all our strategies the noise is i.i.d. N(0,1) at the latent
        level, so this is determined entirely by the geometry of the
        targeted weights and the linear map z -> Δθ.
        """

    @abstractmethod
    def expected_layer_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> Dict[str, float]:
        """Per-target-layer E[‖σ · ΔW_l‖_F²].

        Used for `match_relative_frobenius` sigma mode (the default),
        which solves for sigma s.t. ‖ΔW_l‖_F / ‖W_l‖_F = c per layer.
        """

    @abstractmethod
    def targets(self, named_params: NamedParams) -> List[str]:
        """Names of parameters this strategy actually perturbs.
        (Embedding / lm_head / non-target layers are excluded.)"""

    # -------- convenience --------

    def fingerprint(self) -> str:
        """Stable hash of the payload, for record-grouping and resume."""
        canonical = json.dumps(
            {"type": self.type_name, "payload": self.payload},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def to_record(self) -> Dict[str, Any]:
        """Serializable record of this strategy for the parquet schema."""
        return {
            "strategy_type": self.type_name,
            "strategy_payload": json.dumps(self.payload, sort_keys=True),
            "strategy_fingerprint": self.fingerprint(),
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(payload={self.payload})"


# ---------------------------------------------------------------------------
# Helpers shared by concrete strategies
# ---------------------------------------------------------------------------

def make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a torch.Generator seeded with `seed` on the right device.

    Note: we manual_seed PER PARAMETER inside concrete strategies. This is
    because torch.randn's RNG state advances by the number of elements
    drawn, and we want each parameter's noise to be a deterministic
    function of (seed, parameter index in the iteration). Re-seeding per
    param with the same seed gives "noise(seed, param) = first
    p.numel() draws from N(0,1) under that seed", which is exactly what
    the existing perturb_self_weights does (see worker_extn.py).
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def collect_target_named_params(
    named_params: NamedParams,
    matcher,
) -> List[Tuple[str, torch.nn.Parameter]]:
    """Filter named_params with a callable matcher(name) -> bool.

    We materialize to a list because we iterate it multiple times (once
    for sigma normalization, once for application) and `model.named_parameters()`
    is a generator.
    """
    return [(n, p) for (n, p) in named_params if matcher(n)]
