"""
Full-parameter Gaussian perturbation.

Δθ_p = randn(p.shape; gen(seed))   for each parameter p (excluding visual).

This MUST be byte-equivalent to the existing
    worker_extn.WorkerExtension.perturb_self_weights(seed, sigma)
when sigma_mode == "raw" and the targeting matches (visual encoder
excluded). An equivalence test in tests/ guards this.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from .base import PerturbationStrategy, NamedParams, make_generator
from .targeting import _VISUAL_PREFIXES


class FullGaussianStrategy(PerturbationStrategy):
    """Full-parameter i.i.d. Gaussian. Excludes visual encoder."""

    type_name = "full"

    def __init__(self, payload=None):
        super().__init__(payload or {})
        # No knobs. Allow `perturb_visual: true` to override visual exclusion.
        self.perturb_visual: bool = bool(self.payload.get("perturb_visual", False))

    # -------- targeting --------

    def _matches(self, name: str) -> bool:
        if self.perturb_visual:
            return True
        return not name.startswith(_VISUAL_PREFIXES)

    def targets(self, named_params: NamedParams) -> List[str]:
        return [n for n, _ in named_params if self._matches(n)]

    # -------- core apply --------

    def apply(
        self,
        named_params: NamedParams,
        seed: int,
        sigma: float,
        sign: float = 1.0,
    ) -> None:
        scale = float(sigma) * float(sign)
        # Iterate in the SAME order as worker_extn.perturb_self_weights:
        # named_parameters() default order. Re-seed per parameter, mirroring
        # the existing implementation exactly. This is what keeps us
        # byte-equivalent to the legacy code.
        for name, p in named_params:
            gen = make_generator(p.device, seed)
            noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
            if self._matches(name):
                p.data.add_(scale * noise)
            del noise
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # -------- introspection --------

    def latent_dim(self, named_params: NamedParams) -> int:
        # Full Gaussian: latent z has dim = total perturbed numel
        return sum(p.numel() for n, p in named_params if self._matches(n))

    def expected_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> float:
        # E[‖σ · randn(shape)‖_F²] = σ² * numel
        s2 = float(sigma) ** 2
        return s2 * sum(p.numel() for n, p in named_params if self._matches(n))

    def expected_layer_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> Dict[str, float]:
        s2 = float(sigma) ** 2
        out: Dict[str, float] = {}
        for n, p in named_params:
            if self._matches(n):
                out[n] = s2 * p.numel()
        return out
