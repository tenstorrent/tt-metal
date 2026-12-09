# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_binary — torch.add / sub / mul / div on device with torch's CPU results.

    out = a + alpha * b   (add)        out = a * b   (mul)
    out = a - alpha * b   (sub)        out = a / b   (div)

`b` is a tensor right-aligned broadcastable to a's shape, or a Python number. The operation is the native C++
ttnn.aten_binary (ttnn/cpp/ttnn/operations/aten_binary): ONE device program (reader + compute + writer), which
checks this support contract itself and refuses with the same exceptions; a broadcast operand is never expanded
in DRAM. This file keeps the contract tables, validate() for checking a call without dispatching, and the entry.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() below are the single
source of truth for both the runtime gate and the golden harness's xfail decisions. INVALID lives in
eval/golden_tests/aten_binary/feature_spec.py, not here.
"""

from __future__ import annotations

import math
import numbers

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

TILE_DIM = 32
MAX_B_LEAD_GROUPS = 4  # the reader's broadcast-walker lead groups (device/kernels/aten_binary_args.hpp)


def pad_b_shape(a_shape, b_shape):
    """b's shape padded with leading 1s to a's rank (torch's right-aligned broadcast)."""
    a_shape, b_shape = tuple(a_shape), tuple(b_shape)
    return (1,) * (len(a_shape) - len(b_shape)) + b_shape


def merged_lead_groups(a_shape, b_shape):
    """a's leading dims merged into [a_extent, b_broadcast] groups (extent-1 dims dropped)."""
    a_shape = tuple(a_shape)
    a_leads = a_shape[:-2] if len(a_shape) >= 2 else ()
    b_leads = pad_b_shape(a_shape, b_shape)[: len(a_leads)]
    groups = []
    for ad, bd in zip(a_leads, b_leads):
        if ad == 1:
            continue
        bcast = bd == 1
        if groups and groups[-1][1] == bcast:
            groups[-1][0] *= ad
        else:
            groups.append([ad, bcast])
    return groups


OPS = ("add", "sub", "mul", "div")

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
# Largest finite value per float dtype (torch's alpha overflow check).
_FLOAT_MAX = {ttnn.float32: 3.4028234663852886e38, ttnn.bfloat16: 3.3895313892515355e38}


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs = (a_shape, b_shape); b_shape is None for a Python-number b.
# ---------------------------------------------------------------------------


def tag_broadcast(inputs, axes):
    """ "scalar" | "none" | "col" | "row" (feature_spec.py docstring)."""
    a_shape, b_shape = inputs
    if b_shape is None or math.prod(b_shape) == 1:
        return "scalar"
    if tuple(b_shape) == tuple(a_shape):
        return "none"
    if b_shape[-1] == 1 and a_shape[-1] != 1:
        return "col"
    return "row"


def tag_alignment(inputs, axes):
    """ "tile_aligned" iff a's last two dims (rank 1: its only dim) are multiples of 32."""
    a_shape = inputs[0]
    dims = tuple(a_shape[-2:]) if len(a_shape) >= 2 else tuple(a_shape)
    return "tile_aligned" if all(d % TILE_DIM == 0 for d in dims) else "non_aligned"


INPUT_TAGGERS = {
    "broadcast": tag_broadcast,
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — fp32 / bf16 / int32 add/sub/mul/div (int32 div is INVALID), equal shapes, any alignment.
#    non_aligned: the Phase 0 geometry is per-image ceil(H/32) x ceil(W/32) and elementwise lanes never mix,
#    so a partial tile's padding lanes only ever feed padding lanes (verifier: bit-exact vs torch on rank-1..4
#    shapes with H and/or W unaligned, no kernel change — op_design.md R3 "lift the refusal").
#    div: the compute kernel already selects DivBinary (op_code 3; fp32-DEST Newton-refined quotient); verifier
#    measured ulp_p99 = 1 (helpers.DIV_TOLERANCES), x/0 = +-inf, 0/0 = nan, no kernel change (op_design.md R4).
#    bfloat16 (Refinement 1): fp32 DEST compute + explicit RNE Typecast before the pack = torch CPU's result.
#    int32 (Refinement 1): Add/Sub/MulIntBinary<Int32> in Int32 DEST, two's-complement wraparound.
#    alpha != 1 with a tensor b (Refinement 1): one fused MAD a + alpha*b (float) / a + alpha*b mod 2^32 (int32).
#    broadcast row / col / scalar (Refinement 2), every dtype and op, natively inside the one program (b is never
#    expanded in DRAM; op_design.md "Regimes"): stream_bcast_index (leading-dim broadcast: b page per a tile from the
#    reader's walker), stream_bcast_expanded ROW / COL / SCALAR (intra-tile broadcast: the reader expands one cached
#    b tile in L1), scalar_arg (Python number: a DEST fill; alpha folds into it for int32, stays a fused Addcmul for
#    floats). "scalar" covers both a Python number and a one-element tensor.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "op": ["add", "sub", "mul", "div"],
    "dtype": [ttnn.float32, ttnn.bfloat16, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "broadcast": ["none", "row", "col", "scalar"],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — cells inside cartesian(SUPPORTED) refused for now.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _is_sharded(memory_config) -> bool:
    return memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def _check_contract(a, b, op, alpha):
    """Contract errors (ValueError): calls torch itself would reject or that mean something else."""
    if op not in OPS:
        raise ValueError(f"aten_binary: op must be one of {OPS}, got {op!r}")
    if not isinstance(a, ttnn.Tensor):
        raise ValueError(f"aten_binary: a must be a ttnn.Tensor, got {type(a).__name__}")
    a_shape = tuple(a.shape)
    if len(a_shape) < 1:
        raise ValueError("aten_binary: a must have rank >= 1")

    if isinstance(b, ttnn.Tensor):
        if b.dtype != a.dtype:
            raise ValueError(f"aten_binary: b.dtype {b.dtype} != a.dtype {a.dtype} (cast first)")
        if b.layout != a.layout:
            raise ValueError(f"aten_binary: b.layout {b.layout} != a.layout {a.layout}")
        if b.device() != a.device():
            raise ValueError("aten_binary: a and b must be on the same device")
        b_shape = tuple(b.shape)
        if len(b_shape) > len(a_shape):
            raise ValueError(f"aten_binary: b's rank {len(b_shape)} exceeds a's rank {len(a_shape)}")
        for bd, ad in zip(pad_b_shape(a_shape, b_shape), a_shape):
            if bd != ad and bd != 1:
                raise ValueError(f"aten_binary: b of shape {b_shape} is not broadcastable to a's shape {a_shape}")
    elif isinstance(b, numbers.Number) and not isinstance(b, complex):
        if a.dtype == ttnn.int32:
            if not isinstance(b, numbers.Integral):
                raise ValueError(f"aten_binary: int32 needs an integral Python b, got {b!r}")
            if not (_INT32_MIN <= int(b) <= _INT32_MAX):
                raise ValueError(f"aten_binary: Python b {b} is outside the int32 range")
        else:
            try:
                float(b)
            except OverflowError:  # a Python int beyond the double range (torch: "Overflow when unpacking long")
                raise ValueError(f"aten_binary: Python b {b} does not fit a double") from None
    else:
        raise ValueError(f"aten_binary: b must be a ttnn.Tensor or a Python number, got {type(b).__name__}")

    if alpha != 1 and op in ("mul", "div"):
        raise ValueError(f"aten_binary: alpha is only defined for add/sub, got alpha={alpha!r} with op={op!r}")
    if a.dtype == ttnn.int32:
        if op == "div":
            raise ValueError("aten_binary: int32 div is true division (float result); cast to float first")
        if not isinstance(alpha, numbers.Integral):
            raise ValueError(f"aten_binary: int32 needs an integral alpha, got {alpha!r}")
        if not (_INT32_MIN <= int(alpha) <= _INT32_MAX):
            raise ValueError(f"aten_binary: alpha {alpha} is outside the int32 range")
        if op == "sub" and int(alpha) == _INT32_MIN:
            # torch's sub is add(a, b, -alpha); -(-2^31) does not fit int32 and torch raises.
            raise ValueError("aten_binary: int32 sub with alpha = -2^31 overflows -alpha (torch raises)")
    elif alpha != 1 and a.dtype in _FLOAT_MAX:
        # torch converts alpha to the tensor's scalar type with an overflow check (inf and nan pass).
        try:
            alpha_f = float(alpha)
            overflows = math.isfinite(alpha_f) and abs(alpha_f) > _FLOAT_MAX[a.dtype]
        except OverflowError:  # a Python int beyond the double range
            overflows = True
        if overflows:
            raise ValueError(f"aten_binary: alpha {alpha!r} overflows {a.dtype} (torch raises)")


def validate(a, b, *, op, alpha=1, memory_config=None):
    # (1) Contract errors -> ValueError.
    _check_contract(a, b, op, alpha)

    # (2) Support refusals — axes built the same way the golden harness builds them.
    b_shape = list(b.shape) if isinstance(b, ttnn.Tensor) else None
    axes = {"op": op, "dtype": a.dtype, "layout": a.layout}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((list(a.shape), b_shape), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_binary: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_binary: unsupported combination (refinement candidate): {exc}")

    # Placement / mechanism refusals.
    if _is_sharded(a.memory_config()) or (isinstance(b, ttnn.Tensor) and _is_sharded(b.memory_config())):
        raise UnsupportedAxisValue("aten_binary: sharded inputs are not supported (interleaved only)")
    if _is_sharded(memory_config):
        raise UnsupportedAxisValue("aten_binary: a sharded output memory_config is not supported")
    for t in (a, b) if isinstance(b, ttnn.Tensor) else (a,):
        if tuple(t.tile.tile_shape) != (TILE_DIM, TILE_DIM):
            raise UnsupportedAxisValue(f"aten_binary: only 32x32 tiles are supported, got {t.tile.tile_shape}")
    if b_shape is not None and len(merged_lead_groups(tuple(a.shape), tuple(b_shape))) > MAX_B_LEAD_GROUPS:
        raise UnsupportedAxisValue(
            f"aten_binary: more than {MAX_B_LEAD_GROUPS} merged leading broadcast groups "
            f"for a{tuple(a.shape)} and b{tuple(b_shape)}"
        )


# ---------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------

aten_binary = ttnn.aten_binary
