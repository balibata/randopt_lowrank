"""
LoRA-style random low-rank perturbation (the main method).

For each targeted Linear weight W ∈ R^{d_out × d_in}:

    A ~ randn(r, d_in)       (drawn from gen(seed))
    B ~ randn(d_out, r)
    Δ = sigma * (B @ A)
    W' = W + Δ

A and B are NOT trained. They are sampled fresh per (seed, layer) and used
as a structured Gaussian perturbation that lives on a low-dim subspace.

Determinism:
    Within a single apply() call, we reseed torch.Generator at the start
    of each targeted parameter (mirroring the existing per-param reseed
    in FullGaussianStrategy). Within that param, A and B are drawn in
    that order from the same generator. So:
        same seed + same param shape + same payload + same iteration order
        ==> same Δ (across online vLLM and offline CPU regen).

Energy bookkeeping (used by sigma normalization):
    For W of shape (d_out, d_in) and rank r,
    Δ_ij = σ * Σ_k B_ik A_kj
    Each entry is a sum of r independent products of N(0,1)*N(0,1).
    E[Δ_ij²] = σ² * r       (independent products contribute σ_B² σ_A²·r=r)
    E[‖Δ‖_F²] = σ² * r * d_out * d_in
"""

from __future__ import annotations

import re
from typing import Dict, List

import torch

from .base import PerturbationStrategy, NamedParams, make_generator
from .targeting import compile_target


class LoRARandomStrategy(PerturbationStrategy):
    """W' = W + σ · BA, with B,A ~ N(0,1), not trained."""

    type_name = "lora"

    def __init__(self, payload):
        super().__init__(payload)
        self.rank: int = int(self.payload["rank"])
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {self.rank}")
        self.target_pattern: str = self.payload.get("target_pattern", "ATTN_QV")
        # total_layers needed only for layer-range patterns; leave None and
        # require the caller to set it via update_total_layers if used.
        self._total_layers = self.payload.get("total_layers")
        self._matcher = compile_target(
            self.target_pattern, total_layers=self._total_layers
        )

    def update_total_layers(self, total_layers: int) -> None:
        """Allow the engine to set total_layers for layer-range patterns
        after the model is loaded."""
        if self._total_layers is None and "@" in self.target_pattern:
            self._total_layers = total_layers
            self.payload["total_layers"] = total_layers
            self._matcher = compile_target(
                self.target_pattern, total_layers=total_layers
            )

    # -------- targeting --------

    def _is_eligible(self, name: str, p: torch.nn.Parameter) -> bool:
        # LoRA only makes sense on 2D weight matrices.
        if p.ndim != 2:
            return False
        return self._matcher(name)

    def targets(self, named_params: NamedParams) -> List[str]:
        return [n for n, p in named_params if self._is_eligible(n, p)]

    # -------- core apply --------

    def apply(
        self,
        named_params: NamedParams,
        seed: int,
        sigma: float,
        sign: float = 1.0,
    ) -> None:
        scale = float(sigma) * float(sign)
        r = self.rank
        for name, p in named_params:
            if not self._is_eligible(name, p):
                continue
            d_out, d_in = p.shape
            gen = make_generator(p.device, seed)
            # IMPORTANT: A first, then B. Both with the SAME seed-derived
            # generator. This order is part of the determinism contract.
            A = torch.randn(
                (r, d_in), dtype=p.dtype, device=p.device, generator=gen
            )
            B = torch.randn(
                (d_out, r), dtype=p.dtype, device=p.device, generator=gen
            )
            # Compute Δ = B @ A in fp32 to avoid fp16 underflow at small σ,
            # then cast back. This costs a transient fp32 buffer of (d_out, d_in).
            delta = torch.matmul(B.to(torch.float32), A.to(torch.float32))
            p.data.add_((scale * delta).to(p.dtype))
            del A, B, delta
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # -------- introspection --------

    def latent_dim(self, named_params: NamedParams) -> int:
        # Latent z has size = sum over targeted layers of (r*d_in + d_out*r).
        total = 0
        for name, p in named_params:
            if self._is_eligible(name, p):
                d_out, d_in = p.shape
                total += self.rank * d_in + d_out * self.rank
        return total

    def expected_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> float:
        # E[‖σ BA‖_F²] = σ² · r · d_out · d_in   (per layer)
        s2 = float(sigma) ** 2
        total = 0.0
        for name, p in named_params:
            if self._is_eligible(name, p):
                d_out, d_in = p.shape
                total += s2 * self.rank * d_out * d_in
        return total

    def expected_layer_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> Dict[str, float]:
        s2 = float(sigma) ** 2
        out: Dict[str, float] = {}
        for name, p in named_params:
            if self._is_eligible(name, p):
                d_out, d_in = p.shape
                out[name] = s2 * self.rank * d_out * d_in
        return out
