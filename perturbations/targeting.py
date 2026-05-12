"""
Named regex presets for selecting which parameters to perturb.

Why regex (not module lists): we want the same target_pattern token to work
across Qwen / Llama / OLMo without maintaining 3x lookup tables. Regex on
the fully-qualified parameter name is a thin, stable interface.

Usage:
    matcher = compile_target("ATTN_QV")
    if matcher("model.layers.5.self_attn.q_proj.weight"):
        ...
"""

from __future__ import annotations

import re
from typing import Callable, List, Tuple

# Visual encoder prefixes for VL models — always excluded (matches existing
# worker_extn._VISUAL_PREFIXES behavior).
_VISUAL_PREFIXES: Tuple[str, ...] = ("visual.", "model.visual.")


# ---------------------------------------------------------------------------
# Named presets. These cover Qwen2.5 / Llama-3 / OLMo3 naming. If you add a
# new model family, verify the param names with model.named_parameters() and
# extend the regex if needed.
# ---------------------------------------------------------------------------

PRESETS = {
    # Attention only
    "ATTN_QV":     r".*\.self_attn\.(q_proj|v_proj)\.weight$",
    "ATTN_QKV":    r".*\.self_attn\.(q_proj|k_proj|v_proj)\.weight$",
    "ATTN_ALL":    r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",

    # MLP only
    "MLP_GATE_UP": r".*\.mlp\.(gate_proj|up_proj)\.weight$",
    "MLP_ALL":     r".*\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",

    # Combined
    "ATTN_AND_MLP": (
        r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
        r"|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
    ),

    # All Linear weights inside transformer blocks (excludes embedding /
    # lm_head / norms). This is the most permissive linear-only target.
    "ALL_LINEAR_BLOCK": (
        r".*\.layers\.\d+\.(self_attn|mlp)\..*\.weight$"
    ),
}


def _layer_index_pattern(condition: str) -> str:
    """Build a regex that fires only on a layer-index range.

    `condition` is a string like 'last_25pct' or 'first_50pct' or
    'middle_50pct'. Layer count is read from the matched name itself,
    so we precompile a wrapper that does layer-aware filtering at call
    time. This is implemented as a callable matcher rather than a pure
    regex because it depends on total layer count.
    """
    raise NotImplementedError(
        "Layer-range presets are implemented in compile_target() directly."
    )


def compile_target(
    pattern_or_preset: str,
    total_layers: int | None = None,
    base_module_pattern: str = "ATTN_ALL",
) -> Callable[[str], bool]:
    """Return a matcher fn(name) -> bool.

    Accepts:
      - a preset key from PRESETS (e.g. "ATTN_QV")
      - a raw regex string (anything containing chars beyond [A-Z_0-9])
      - a layer-range descriptor: "LAST_25PCT@ATTN_ALL", "FIRST_50PCT@MLP_ALL",
        "MIDDLE_50PCT@ATTN_AND_MLP". Requires total_layers.

    Visual encoder is always excluded.
    """
    # Strip visual encoder always
    def _not_visual(name: str) -> bool:
        return not name.startswith(_VISUAL_PREFIXES)

    # Layer-range form: "LAST_25PCT@ATTN_ALL"
    if "@" in pattern_or_preset:
        range_spec, base_key = pattern_or_preset.split("@", 1)
        range_spec = range_spec.upper()
        if total_layers is None:
            raise ValueError(
                f"Layer-range target {pattern_or_preset!r} requires total_layers."
            )
        if base_key not in PRESETS:
            raise ValueError(f"Unknown base preset {base_key!r}")
        base_re = re.compile(PRESETS[base_key])
        layer_re = re.compile(r".*\.layers\.(\d+)\.")
        layer_set = _resolve_layer_range(range_spec, total_layers)

        def matcher(name: str) -> bool:
            if not _not_visual(name):
                return False
            if not base_re.match(name):
                return False
            m = layer_re.match(name)
            if not m:
                return False
            return int(m.group(1)) in layer_set
        return matcher

    # Named preset
    if pattern_or_preset in PRESETS:
        regex = re.compile(PRESETS[pattern_or_preset])
    else:
        # Treat as raw regex
        regex = re.compile(pattern_or_preset)

    def matcher(name: str) -> bool:
        return _not_visual(name) and bool(regex.match(name))

    return matcher


def _resolve_layer_range(spec: str, total: int) -> set:
    """Convert e.g. 'LAST_25PCT' with total=32 -> {24, 25, ..., 31}."""
    spec = spec.upper().strip()

    pct_match = re.match(r"^(FIRST|LAST|MIDDLE)_(\d+)PCT$", spec)
    if pct_match:
        side, pct = pct_match.group(1), int(pct_match.group(2))
        n = max(1, round(total * pct / 100))
        if side == "FIRST":
            return set(range(0, n))
        if side == "LAST":
            return set(range(total - n, total))
        # MIDDLE
        start = (total - n) // 2
        return set(range(start, start + n))

    # Explicit form: "LAYERS_5_TO_10"
    explicit = re.match(r"^LAYERS_(\d+)_TO_(\d+)$", spec)
    if explicit:
        a, b = int(explicit.group(1)), int(explicit.group(2))
        return set(range(a, b + 1))

    raise ValueError(f"Unrecognized layer range spec: {spec!r}")


def list_presets() -> List[str]:
    return sorted(PRESETS.keys())
