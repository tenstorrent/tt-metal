# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_unary — PyTorch's elementwise unary math on device tensors, one fused program per call.

    aten_unary(x, *, op, memory_config=None) -> ttnn.Tensor

y = f_op(x) per element with torch's results (float32 math, one round-to-nearest-even into bfloat16), x's shape and
dtype, TILE, zeros in the output's tile padding. One native dispatch per call: reader -> compute -> writer, the op's
SFPU function selected at compile time (one compute variant per op).

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() below drive both the
runtime gate and the golden harness's xfail decisions. INVALID lives in eval/golden_tests/aten_unary/feature_spec.py.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_unary_program_descriptor import TILE_DIM, create_program_descriptor

# The op's contract (validate rows 1-3): every op name, the dtypes, and the ops torch defines on int32.
OPS = (
    "neg",
    "abs",
    "relu",
    "square",
    "rsqrt",
    "sqrt",
    "reciprocal",
    "exp",
    "log",
    "sigmoid",
    "silu",
    "tanh",
    "gelu",
    "gelu_tanh",
    "erf",
    "cos",
    "sin",
)
INT32_OPS = ("neg", "abs", "relu", "square")
CONTRACT_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.int32)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """x's last two dims both multiples of 32 -> "tile_aligned"; a rank-1 (W,) is (1, W) and rank 0 is (1, 1), so
    both are "non_aligned"."""
    shape = list(inputs[0])
    if len(shape) < 2:
        return "non_aligned"
    if shape[-1] % TILE_DIM == 0 and shape[-2] % TILE_DIM == 0:
        return "tile_aligned"
    return "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — Phase 0: the exact family in bfloat16, tile-aligned (full_tile_stream regime)
#    R1: + float32 and int32 (int32: integer SFPU variants, exact two's-complement wraparound)
#    R2: + non_aligned (edge_tile_stream: face-granular reads of edge tiles, writer zero-fills their padding in place)
#    R4: + rsqrt, sqrt, reciprocal, exp, sigmoid, silu (float-only compute variants; int32 x these is INVALID)
#    R5: + cos, sin, tanh, gelu_tanh, gelu, erf, log (float-only compute variants): SUPPORTED["op"] == TARGET["op"]
# ---------------------------------------------------------------------------

SUPPORTED = {
    "op": list(OPS),
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _default_tile_padding(logical_dim: int) -> int:
    return TILE_DIM * max(1, -(-logical_dim // TILE_DIM))


def _check_contract(x, op, memory_config):
    """Validation rows 1-5: ValueError, never NotImplementedError (torch-tt on ttnn falls back on the latter)."""
    # 1. op name
    if not isinstance(op, str) or op not in OPS:
        raise ValueError(f"aten_unary: op={op!r} is not one of {list(OPS)}")
    # 2. dtype
    if x.dtype not in CONTRACT_DTYPES:
        raise ValueError(f"aten_unary: x.dtype={x.dtype} is not bfloat16, float32 or int32")
    # 3. int32 only with the integer ops (torch computes the others in float: the caller casts first)
    if x.dtype == ttnn.int32 and op not in INT32_OPS:
        raise ValueError(f"aten_unary: op={op!r} is not defined on int32 (only {list(INT32_OPS)}); cast x to float")
    # 4. interleaved only
    if not ttnn.is_tensor_storage_on_device(x):
        raise ValueError("aten_unary: x must be on device")
    if x.memory_config().is_sharded():
        raise ValueError("aten_unary: a sharded x is not accepted (interleaved only)")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_unary: a sharded output memory_config is not accepted (interleaved only)")
    # 5. TILE layout geometry: 32x32 tiles with the default tile padding
    if x.layout == ttnn.TILE_LAYOUT:
        tile_shape = list(x.tile.tile_shape)
        if tile_shape != [TILE_DIM, TILE_DIM]:
            raise ValueError(f"aten_unary: tile shape {tile_shape} is not 32x32")
        shape = list(x.shape)
        padded = list(x.padded_shape)
        H = shape[-2] if len(shape) >= 2 else 1
        W = shape[-1] if len(shape) >= 1 else 1
        padded_H = padded[-2] if len(padded) >= 2 else 1
        padded_W = padded[-1] if len(padded) >= 1 else 1
        if [padded_H, padded_W] != [_default_tile_padding(H), _default_tile_padding(W)]:
            raise ValueError(
                f"aten_unary: x's padded shape {padded} is not the default tile padding of its shape {shape}"
            )


def validate(x, *, op, memory_config=None):
    _check_contract(x, op, memory_config)

    axes = {
        "op": op,
        "dtype": x.dtype,
        "layout": x.layout,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((list(x.shape),), axes)

    # 6. SUPPORTED — per-axis
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_unary: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    # 7. EXCLUSIONS — cell-level inside SUPPORTED
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_unary: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_unary(x: ttnn.Tensor, *, op: str, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor:
    """torch's elementwise unary `op` on x: x's shape and dtype, TILE, zeros in the output's tile padding."""
    validate(x, op=op, memory_config=memory_config)

    output_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    # Always a fresh buffer. allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(
        x.shape,
        x.dtype,
        ttnn.TILE_LAYOUT,
        x.device(),
        output_memory_config,
    )

    program_descriptor = create_program_descriptor(x, output, op)
    # Output tensor last.
    return ttnn.generic_op([x, output], program_descriptor)
