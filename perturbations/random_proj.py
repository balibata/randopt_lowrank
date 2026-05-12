"""
Global random-projection perturbation (ablation, not main method).

Δθ = σ · P @ z,  where z ∈ R^r is sampled from N(0, I_r) and P ∈ R^{D × r}
is a fixed-per-(seed, payload) random projection matrix.

Two payload modes:
    payload = {"rank": r, "projection": "fresh"}
        P is freshly sampled per seed. This tests "are random low-dim
        subspaces around θ generically thicket-like?"
    payload = {"rank": r, "projection": "fixed", "fixed_seed": K}
        P is a fixed matrix (sampled once with seed K), and only z varies.
        This tests "does *one specific* low-dim subspace contain the thicket?"

We implement P as block-diagonal across parameters (each parameter gets its
own P_p ∈ R^{numel(p) × r}) for memory reasons. The "rank r" is the same
across all parameters; this preserves the rank-r intent while keeping the
projection materialization tractable.

Energy bookkeeping:
    Δθ_p = σ · P_p · z   (per parameter)
    With P_p having i.i.d. N(0,1) entries and z ~ N(0,I_r),
    E[‖Δθ_p‖²] = σ² · numel(p) · r
"""

from __future__ import annotations

from typing import Dict, List

import torch

from .base import PerturbationStrategy, NamedParams, make_generator
from .targeting import _VISUAL_PREFIXES


class RandomProjectionStrategy(PerturbationStrategy):
    """Global rank-r random projection."""

    type_name = "random_proj"

    def __init__(self, payload):
        super().__init__(payload)
        self.rank: int = int(self.payload["rank"])
        if self.rank <= 0:
            raise ValueError(f"random_proj rank must be > 0, got {self.rank}")
        self.projection: str = self.payload.get("projection", "fresh")
        if self.projection not in {"fresh", "fixed"}:
            raise ValueError(f"projection must be 'fresh' or 'fixed', got {self.projection!r}")
        if self.projection == "fixed":
            if "fixed_seed" not in self.payload:
                raise ValueError("projection='fixed' requires payload['fixed_seed'].")
            self.fixed_seed: int = int(self.payload["fixed_seed"])
        else:
            self.fixed_seed = None
        self.perturb_visual: bool = bool(self.payload.get("perturb_visual", False))

    def _matches(self, name: str) -> bool:
        if self.perturb_visual:
            return True
        return not name.startswith(_VISUAL_PREFIXES)

    def targets(self, named_params: NamedParams) -> List[str]:
        return [n for n, _ in named_params if self._matches(n)]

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
            if not self._matches(name):
                continue
            n_p = p.numel()
            # Generator for the projection matrix P_p
            if self.projection == "fixed":
                gen_P = make_generator(p.device, self.fixed_seed)
            else:
                # Per-(seed, param) projection. We derive a per-param sub-seed
                # by hashing the param name into the seed; in practice we just
                # reseed once per param with the run seed (mirroring full).
                gen_P = make_generator(p.device, seed)
            # Generator for z. To make z independent of P (so changing seed
            # changes z but not the fixed P), use a different sub-seed for z.
            # We use 2*seed+1 as a simple bijection.
            gen_z = make_generator(p.device, 2 * int(seed) + 1)

            # P_p has shape (n_p, r). For very large parameters this can be
            # memory-heavy; we compute Δ = P_p @ z without materializing the
            # full P_p when possible by streaming columns. For now we
            # materialize since we keep r small (<= 1e5 across whole model
            # is what we test, but per-parameter r <= 1e4 is realistic).
            # Note: r is global rank, but here we apply rank-r per param.
            P_p = torch.randn(
                (n_p, r), dtype=torch.float32, device=p.device, generator=gen_P
            )
            z = torch.randn(
                (r,), dtype=torch.float32, device=p.device, generator=gen_z
            )
            delta_flat = P_p @ z  # (n_p,)
            del P_p
            delta = delta_flat.view(p.shape)
            p.data.add_((scale * delta).to(p.dtype))
            del z, delta_flat, delta
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def latent_dim(self, named_params: NamedParams) -> int:
        # Latent z has dim = rank, but applied per-param. The "effective"
        # latent across the whole model is r * (#targeted params).
        n_targets = sum(1 for n, _ in named_params if self._matches(n))
        return self.rank * n_targets

    def expected_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> float:
        s2 = float(sigma) ** 2
        total = 0.0
        for name, p in named_params:
            if self._matches(name):
                total += s2 * p.numel() * self.rank
        return total

    def expected_layer_frobenius_squared(
        self,
        named_params: NamedParams,
        sigma: float,
    ) -> Dict[str, float]:
        s2 = float(sigma) ** 2
        out: Dict[str, float] = {}
        for name, p in named_params:
            if self._matches(name):
                out[name] = s2 * p.numel() * self.rank
        return out
