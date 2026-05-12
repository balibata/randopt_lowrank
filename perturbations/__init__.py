"""
Perturbation strategy registry.

Usage:
    from perturbations import build_strategy

    strategy = build_strategy({
        "type": "lora",
        "payload": {"rank": 64, "target_pattern": "ATTN_QV"},
    })
    strategy.apply(model.named_parameters(), seed=42, sigma=0.005)
"""

from typing import Any, Dict, Type

from .base import PerturbationStrategy
from .full import FullGaussianStrategy
from .lora import LoRARandomStrategy
from .random_proj import RandomProjectionStrategy
from .sigma import resolve_sigma, VALID_MODES, compute_weight_frobenius
from .targeting import compile_target, list_presets, PRESETS


_REGISTRY: Dict[str, Type[PerturbationStrategy]] = {
    "full": FullGaussianStrategy,
    "lora": LoRARandomStrategy,
    "random_proj": RandomProjectionStrategy,
}


def build_strategy(config: Dict[str, Any]) -> PerturbationStrategy:
    """Build a strategy from a config dict.

    config = {
        "type": "lora",
        "payload": {...}    # type-specific
    }
    """
    if "type" not in config:
        raise ValueError("strategy config must include 'type'")
    t = config["type"]
    if t not in _REGISTRY:
        raise ValueError(
            f"Unknown strategy type {t!r}. Known: {sorted(_REGISTRY.keys())}"
        )
    payload = config.get("payload", {})
    return _REGISTRY[t](payload)


def list_strategies():
    return sorted(_REGISTRY.keys())


__all__ = [
    "PerturbationStrategy",
    "FullGaussianStrategy",
    "LoRARandomStrategy",
    "RandomProjectionStrategy",
    "build_strategy",
    "list_strategies",
    "resolve_sigma",
    "VALID_MODES",
    "compute_weight_frobenius",
    "compile_target",
    "list_presets",
    "PRESETS",
]
