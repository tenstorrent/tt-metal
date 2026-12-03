# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_typecast — torch's ``x.to(dst)`` (ATen ``_to_copy`` / ``copy_`` between dtypes) as one fused program.

x holds src's values in src's holder (torch-tt on ttnn's convention); the output holds ``x.to(dst)``'s values in
dst's holder. Every call is exactly one ``ttnn.generic_op`` dispatch — also for ``src == dst``, which is a copy into a
freshly allocated buffer.

Registry model (see eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(). INVALID lives in
eval/golden_tests/aten_typecast/feature_spec.py (empty for this op) and is deliberately not declared here.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_typecast_program_descriptor import create_program_descriptor, select_recipe

# The nine torch dtype names the op accepts for src and dst (exactly feature_spec.TARGET["src"]).
DTYPES = ("float32", "bfloat16", "float8_e4m3fn", "bool", "int64", "int32", "int16", "int8", "uint8")

# torch-tt on ttnn's holder for every torch dtype.
HOLDER = {
    "float32": ttnn.float32,
    "bfloat16": ttnn.bfloat16,
    "bool": ttnn.bfloat16,
    "float8_e4m3fn": ttnn.bfloat16,
    "int64": ttnn.int32,
    "int32": ttnn.int32,
    "int16": ttnn.int32,
    "int8": ttnn.int32,
    "uint8": ttnn.int32,
}


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """x's last two dims both multiples of 32 -> "tile_aligned"; a rank-1 (W,) counts as (1, W)."""
    shape = list(inputs[0])
    W = shape[-1] if len(shape) >= 1 else 1
    H = shape[-2] if len(shape) >= 2 else 1
    if H % 32 == 0 and W % 32 == 0:
        return "tile_aligned"
    return "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "src": ["float32", "bfloat16", "float8_e4m3fn", "bool", "int64", "int32", "int16", "int8", "uint8"],
    "dst": ["float32", "bfloat16", "float8_e4m3fn", "bool", "int64", "int32", "int16", "int8", "uint8"],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 3b. PROPERTIES
# ---------------------------------------------------------------------------

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(x, *, src, dst, memory_config=None):
    # Contract violations (ValueError) come before support refusals.
    if src not in DTYPES:
        raise ValueError(f"aten_typecast: src={src!r} is not one of {DTYPES}")
    if dst not in DTYPES:
        raise ValueError(f"aten_typecast: dst={dst!r} is not one of {DTYPES}")
    if x.dtype != HOLDER[src]:
        raise ValueError(f"aten_typecast: x.dtype={x.dtype} is not src {src!r}'s holder {HOLDER[src]}")

    axes = {
        "src": src,
        "dst": dst,
        "layout": x.layout,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((list(x.shape),), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_typecast: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_typecast: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_typecast(
    x: ttnn.Tensor,
    *,
    src: str,
    dst: str,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """torch's ``x.to(dst)`` on a TILE tensor held in src's holder; returns a new tensor in dst's holder."""
    validate(x, src=src, dst=dst, memory_config=memory_config)

    device = x.device()
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)),
        HOLDER[dst],
        ttnn.TILE_LAYOUT,
        device,
        memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )

    descriptor = create_program_descriptor(x, output, select_recipe(src, dst))
    # Exactly one dispatch on every path (the output tensor is last).
    return ttnn.generic_op([x, output], descriptor)
