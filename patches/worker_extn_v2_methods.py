# Apply by appending the methods below to the existing
# `class WorkerExtension:` in worker_extn.py.
#
# These are ADDITIVE — old methods (perturb_self_weights, restore_self_weights,
# update_weights_from_seeds, etc.) are NOT modified. The legacy CLI continues
# to work bit-for-bit.
#
# What we add:
#   - perturb_self_weights_v2(strategy_config, seed, sigma, negate=False)
#       The general-purpose perturbation entrypoint driven by a strategy
#       payload. When type=="full" and negate==False, this should produce
#       the SAME weights as the legacy perturb_self_weights(seed, sigma).
#       This is enforced by tests/test_full_equivalence.py.
#
#   - report_named_param_specs()
#       Returns a list of (name, shape_tuple, dtype_str, frobenius_fp32)
#       entries — used by the runner to do sigma normalization without
#       another roundtrip.

# === BEGIN PATCH (paste below the existing methods of WorkerExtension) ====


def perturb_self_weights_v2(self, strategy_config, seed, sigma, negate=False):
    """Generic perturbation driven by a strategy payload.

    Args:
        strategy_config: dict like {"type": "lora", "payload": {...}}.
                         Must be JSON-serializable; Ray will pickle it.
        seed: int
        sigma: float — the *resolved* sigma (caller already applied
               sigma_mode normalization).
        negate: if True, apply -sigma instead of +sigma. Used to UNDO a
                prior perturbation with the same (strategy, seed, sigma).
    """
    import torch as _torch
    from perturbations import build_strategy

    self._set_seed(seed)  # mirror legacy: also sets python/numpy/torch global RNGs
    strategy = build_strategy(strategy_config)

    # If LoRA's pattern is layer-range, set total_layers from this model now.
    if hasattr(strategy, "update_total_layers"):
        # Detect from named_parameters
        import re
        pat = re.compile(r"\.layers\.(\d+)\.")
        max_idx = -1
        for name, _ in self.model_runner.model.named_parameters():
            m = pat.search(name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        if max_idx >= 0:
            strategy.update_total_layers(max_idx + 1)

    sign = -1.0 if negate else 1.0

    # Visual-encoder skipping is handled INSIDE strategies that care about it
    # (FullGaussianStrategy, RandomProjectionStrategy). LoRA further restricts
    # to 2D weights matching its pattern. So we just hand over the full
    # named_parameters iterator.
    named = list(self.model_runner.model.named_parameters())
    strategy.apply(named, seed=int(seed), sigma=float(sigma), sign=sign)

    if _torch.cuda.is_available():
        _torch.cuda.synchronize()
    _torch.cuda.empty_cache()
    return True


def report_named_param_specs(self):
    """Return [(name, shape_tuple, dtype_str, frobenius_fp32)] for every
    parameter in this engine's model. Caller uses this to do sigma math
    without round-tripping the full weights.
    """
    import torch as _torch
    out = []
    for name, p in self.model_runner.model.named_parameters():
        with _torch.no_grad():
            fnorm = float(p.detach().to(_torch.float32).norm(p="fro").item())
        out.append((name, tuple(p.shape), str(p.dtype), fnorm))
    return out


# === END PATCH =============================================================
