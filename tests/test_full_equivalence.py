"""
Equivalence test: FullGaussianStrategy must produce IDENTICAL Δθ to the
legacy worker_extn.WorkerExtension.perturb_self_weights().

Why: the legacy path is what produced all baseline records. If our new
strategy framework deviates by even one bit, every "compression" analysis
that compares legacy top-K to LoRA subspaces will be wrong.

How: we simulate the legacy noise generator on a small toy module (no
vLLM dependency) and compare against FullGaussianStrategy.apply().

Run:
    pytest tests/test_full_equivalence.py -v
"""

import math
import pytest
import torch
import torch.nn as nn

from perturbations import build_strategy
from perturbations.full import FullGaussianStrategy


def _legacy_perturb(model, seed, sigma):
    """Bit-equivalent re-implementation of worker_extn.perturb_self_weights:

        for name, p in model.named_parameters():
            gen = torch.Generator(device=p.device).manual_seed(int(seed))
            noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
            if not name.startswith(("visual.", "model.visual.")):
                p.data.add_(scale * noise)

    Reproduces the loop from worker_extn.py exactly.
    """
    scale = float(sigma)
    for name, p in model.named_parameters():
        gen = torch.Generator(device=p.device)
        gen.manual_seed(int(seed))
        noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
        if not name.startswith(("visual.", "model.visual.")):
            p.data.add_(scale * noise)


class _ToyTransformer(nn.Module):
    """Mimics enough of an LLM to exercise the matcher correctly."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(100, 32)
        # Mimic Qwen-ish naming for one "layer"
        self.layers = nn.ModuleDict({
            "0": nn.ModuleDict({
                "self_attn": nn.ModuleDict({
                    "q_proj": nn.Linear(32, 32, bias=False),
                    "k_proj": nn.Linear(32, 32, bias=False),
                    "v_proj": nn.Linear(32, 32, bias=False),
                    "o_proj": nn.Linear(32, 32, bias=False),
                }),
                "mlp": nn.ModuleDict({
                    "gate_proj": nn.Linear(32, 64, bias=False),
                    "up_proj": nn.Linear(32, 64, bias=False),
                    "down_proj": nn.Linear(64, 32, bias=False),
                }),
            }),
        })
        self.lm_head = nn.Linear(32, 100, bias=False)


@pytest.fixture
def toy_model():
    torch.manual_seed(0)
    m = _ToyTransformer().to(torch.float32)
    # Initialize with non-trivial values so additive errors show up
    for p in m.parameters():
        with torch.no_grad():
            p.uniform_(-0.1, 0.1)
    return m


def _clone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _max_abs_diff(a_state, b_state):
    diffs = []
    for k in a_state:
        d = (a_state[k] - b_state[k]).abs().max().item()
        diffs.append((k, d))
    return diffs


@pytest.mark.parametrize("seed", [0, 1, 42, 12345])
@pytest.mark.parametrize("sigma", [1e-4, 1e-3, 5e-3, 1e-2])
def test_full_strategy_matches_legacy(toy_model, seed, sigma):
    """The strategy and the legacy loop must produce identical state."""
    state_before = _clone_state(toy_model)

    # Apply legacy
    _legacy_perturb(toy_model, seed, sigma)
    legacy_state = _clone_state(toy_model)

    # Reset
    toy_model.load_state_dict(state_before)

    # Apply strategy
    strat = FullGaussianStrategy({})
    strat.apply(list(toy_model.named_parameters()), seed=seed, sigma=sigma)
    new_state = _clone_state(toy_model)

    diffs = _max_abs_diff(legacy_state, new_state)
    worst = max(d for _, d in diffs)
    assert worst == 0.0, f"strategy != legacy (max abs diff = {worst:.2e}). Per-key: {diffs}"


@pytest.mark.parametrize("seed", [7, 100])
@pytest.mark.parametrize("sigma", [5e-3, 1e-2])
def test_full_strategy_reverse_undoes(toy_model, seed, sigma):
    """Apply once with sign=+1, then with sign=-1, expect bit-identity."""
    before = _clone_state(toy_model)
    strat = FullGaussianStrategy({})
    named = list(toy_model.named_parameters())

    strat.apply(named, seed=seed, sigma=sigma, sign=+1.0)
    strat.apply(named, seed=seed, sigma=sigma, sign=-1.0)

    after = _clone_state(toy_model)
    worst = max(d for _, d in _max_abs_diff(before, after))
    # Note: floating point ops are not exactly invertible across rounding.
    # For fp32 with σ * randn this is dominated by ULP-scale noise.
    assert worst < 1e-6, f"+then- did not restore: max diff {worst:.2e}"


def test_lora_only_perturbs_target_pattern(toy_model):
    """LoRA with ATTN_QV must leave non-target weights untouched."""
    from perturbations.lora import LoRARandomStrategy

    before = _clone_state(toy_model)
    strat = LoRARandomStrategy({"rank": 4, "target_pattern": "ATTN_QV"})
    strat.apply(list(toy_model.named_parameters()), seed=0, sigma=0.01)
    after = _clone_state(toy_model)

    for k in before:
        d = (before[k] - after[k]).abs().max().item()
        is_target = ("q_proj.weight" in k) or ("v_proj.weight" in k)
        if is_target:
            assert d > 0, f"{k} should have changed"
        else:
            assert d == 0.0, f"{k} should NOT have changed (max diff {d:.2e})"


def test_lora_determinism(toy_model):
    """Same (seed, sigma, payload) -> same Δ across two calls."""
    from perturbations.lora import LoRARandomStrategy

    state0 = _clone_state(toy_model)
    strat = LoRARandomStrategy({"rank": 8, "target_pattern": "ATTN_QV"})

    # Run 1
    strat.apply(list(toy_model.named_parameters()), seed=42, sigma=0.005)
    state1 = _clone_state(toy_model)
    # Reset
    toy_model.load_state_dict(state0)
    # Run 2 (fresh strategy instance)
    strat2 = LoRARandomStrategy({"rank": 8, "target_pattern": "ATTN_QV"})
    strat2.apply(list(toy_model.named_parameters()), seed=42, sigma=0.005)
    state2 = _clone_state(toy_model)

    worst = max(d for _, d in _max_abs_diff(state1, state2))
    assert worst == 0.0, f"LoRA not deterministic across calls: max diff {worst:.2e}"


def test_lora_energy_matches_analytic(toy_model):
    """Empirical ‖Δ‖_F² should match strategy.expected_frobenius_squared
    within Monte-Carlo error.

    With σ=1, ‖Δ‖_F² is a sum of independent terms, and for r=4 over a
    32x32 matrix this has small variance. Average over 50 seeds.
    """
    from perturbations.lora import LoRARandomStrategy

    rank = 4
    sigma = 1.0
    strat = LoRARandomStrategy({"rank": rank, "target_pattern": "ATTN_QV"})
    state0 = _clone_state(toy_model)

    energies = []
    for seed in range(50):
        toy_model.load_state_dict(state0)
        strat.apply(list(toy_model.named_parameters()), seed=seed, sigma=sigma)
        delta_sq = 0.0
        s_after = _clone_state(toy_model)
        for k in state0:
            d = s_after[k] - state0[k]
            delta_sq += float((d ** 2).sum().item())
        energies.append(delta_sq)
    empirical = sum(energies) / len(energies)

    analytic = strat.expected_frobenius_squared(
        list(toy_model.named_parameters()), sigma=sigma
    )
    rel_err = abs(empirical - analytic) / max(analytic, 1.0)
    # 50 seeds, low rank, tight matrices: expect <10% relative error.
    assert rel_err < 0.10, f"energy mismatch: empirical={empirical:.3f}, analytic={analytic:.3f}, rel_err={rel_err:.3f}"


def test_build_strategy_factory():
    """Registry round-trips the basic types."""
    s = build_strategy({"type": "full", "payload": {}})
    assert s.type_name == "full"

    s = build_strategy({"type": "lora", "payload": {"rank": 16}})
    assert s.type_name == "lora"
    assert s.rank == 16

    s = build_strategy({"type": "random_proj", "payload": {"rank": 100}})
    assert s.type_name == "random_proj"
    assert s.rank == 100

    with pytest.raises(ValueError):
        build_strategy({"type": "definitely_not_a_strategy"})


def test_strategy_fingerprint_stable():
    s1 = build_strategy({"type": "lora", "payload": {"rank": 64, "target_pattern": "ATTN_QV"}})
    s2 = build_strategy({"type": "lora", "payload": {"target_pattern": "ATTN_QV", "rank": 64}})
    assert s1.fingerprint() == s2.fingerprint(), \
        "fingerprint must be invariant to payload key order"
