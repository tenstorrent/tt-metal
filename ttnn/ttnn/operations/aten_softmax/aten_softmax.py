# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_softmax — PyTorch's softmax family (`_softmax`, `_safe_softmax`, `_log_softmax`) as ONE native TTNN program.

Registry model (see eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(), then the public entry
point. INVALID lives in eval/golden_tests/aten_softmax/feature_spec.py, not here.

The operation is the native C++ ttnn.aten_softmax (ttnn/cpp/ttnn/operations/aten_softmax): it checks this support
contract, selects the regime and builds the program, refusing inputs outside the contract with the same exceptions.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the prompt: feature_spec.py's expected tags come from this code)
# ---------------------------------------------------------------------------

TILE = 32
LONG_ROW_TILES = 128


def _canonical_dim(shape, dim):
    """dim as an index into shape, torch's rule: -rank <= dim < rank."""
    rank = len(shape)
    if not -rank <= dim < rank:
        raise ValueError(f"aten_softmax: dim {dim} out of range for a rank-{rank} x")
    return dim % rank


def tag_dim_kind(inputs, axes):
    """last | second_last | outer: where a row lies in x's tiles."""
    shape, dim = inputs
    d = _canonical_dim(shape, dim)
    if d == len(shape) - 1:
        return "last"
    if d == len(shape) - 2:
        return "second_last"
    return "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    shape, _ = inputs
    h = shape[-2] if len(shape) > 1 else 1
    return "tile_aligned" if shape[-1] % TILE == 0 and h % TILE == 0 else "non_aligned"


def tag_row_length(inputs, axes):
    """short | long: long when a row spans more than LONG_ROW_TILES tiles. Reads axes["dim_kind"]."""
    shape, dim = inputs
    n = shape[_canonical_dim(shape, dim)]
    tiles = n if axes["dim_kind"] == "outer" else -(-n // TILE)
    return "long" if tiles > LONG_ROW_TILES else "short"


INPUT_TAGGERS = {"dim_kind": tag_dim_kind, "alignment": tag_alignment, "row_length": tag_row_length}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — every mode, float32 and bfloat16, every dim kind, aligned or not, short and long rows.
# ---------------------------------------------------------------------------

MODES = ("softmax", "safe_softmax", "log_softmax")  # the contract's valid modes (ValueError outside)

SUPPORTED = {
    "mode": ["softmax", "safe_softmax", "log_softmax"],
    "dtype": [ttnn.float32, ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "half_to_float": [False],
    "dim_kind": ["last", "second_last", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
    "row_length": ["short", "long"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: every cell of the SUPPORTED rectangle runs on a built regime.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _check_contract(x, dim, mode, half_to_float, memory_config):
    """Contract errors (ValueError, never NotImplementedError): raised before any support check."""
    if mode not in MODES:
        raise ValueError(f"aten_softmax: mode must be one of {MODES}, got {mode!r}")
    if half_to_float:
        raise ValueError("aten_softmax: half_to_float=True needs a float16 input (CUDA only in torch); not valid here")
    shape = tuple(x.shape)
    if len(shape) == 0:
        raise ValueError("aten_softmax: x must have rank >= 1 (pass a 0-dim tensor as shape (1,))")
    _canonical_dim(shape, dim)  # raises ValueError when dim is out of range
    if x.memory_config().is_sharded():
        raise ValueError("aten_softmax: a sharded x is not valid (interleaved DRAM or L1 only)")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_softmax: a sharded output memory_config is not valid (interleaved DRAM or L1 only)")


def _tag(x, dim, mode, half_to_float):
    axes = {
        "mode": mode,
        "dtype": x.dtype,
        "layout": x.layout,
        "half_to_float": half_to_float,
    }
    inputs = (tuple(x.shape), dim)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    return axes


def validate(x, dim, *, mode="softmax", half_to_float=False, memory_config=None):
    """Contract (ValueError), then SUPPORTED per axis (UnsupportedAxisValue), then EXCLUSIONS (ExcludedCell).

    Checks a call without dispatching it (the C++ op checks the same itself). Returns the tagged axes dict."""
    _check_contract(x, dim, mode, half_to_float, memory_config)
    axes = _tag(x, dim, mode, half_to_float)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_softmax: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_softmax: unsupported combination (refinement candidate): {exc}")

    return axes


# ---------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------

aten_softmax = ttnn.aten_softmax
