# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_pool: PyTorch's pooling over the last nd dims of a channels-first TILE tensor.

One native device program per call (ttnn.generic_op). Phase 0 builds the `separable_gather`
regime for 2-D max pooling, values only, bfloat16, windows inside tile-aligned planes
(op_design.md: Blocking Model). Refinement 1 adds the edges: non-aligned planes (tile padding masked to the max
identity on the way in, zeroed on the way out) and padded / dilated windows (identity tile-rows the padding,
ceil_mode overhang and dilation taps read). Refinement 2 adds the 32-bit datapath: return_indices (torch's int32 flat
indices) and float32 / int32 values, through a torch-rule compare-select fold on raw bits in 32-bit DEST. Refinement 4
adds 3-D pools (regime `depth_fold`): one output plane (n, c, od) per block, its depth taps folded after H. Refinement 5
adds mode avg: float32 window sums on the vector unit, times torch's reciprocal divisor (count_include_pad,
divisor_override), bfloat16 rounded once to nearest even. Refinement 7 adds the adaptive modes: an axis whose bins
[floor(i n / o), ceil((i + 1) n / o)) are clipped uniform windows is pooled as such (the global pool included); a ragged
axis (regime `ragged_restride`) is re-strided in L1 to its largest bin, with identity rows past each shorter bin. Refinement 8
(perf) adds the regime `global_window` for averages over whole planes of at most 16 x 16 (e.g. ResNet-50's global pool):
trimmed per-plane reads, a vector-unit sum per packed plane slot, and zero-bodied output tiles. The registry
declarations below are the single source of truth for what the op supports today; validate() gates every call on them.
"""

from __future__ import annotations

import numbers

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_pool_program_descriptor import create_program_descriptor

MODES = ("max", "avg", "adaptive_avg", "adaptive_max")

# ---------------------------------------------------------------------------
# Geometry (the prompt's reference code, verbatim)
# ---------------------------------------------------------------------------

TILE = 32


def _out_size(n, k, s, p, d, ceil_mode):
    """torch's pooling_output_shape for one pooled dim; in ceil mode the last window must start inside the input or
    its left padding."""
    o = (n + 2 * p - d * (k - 1) - 1 + (s - 1 if ceil_mode else 0)) // s + 1
    if ceil_mode and (o - 1) * s >= n + p:
        o -= 1
    return o


def output_shape(inputs):
    """torch's output shape: x's leading dims, then one size per pooled dim."""
    x_shape, geometry = inputs
    if len(geometry) == 1:  # adaptive: (output_size,)
        pooled = tuple(geometry[0])
    else:
        kernel, stride, padding, dilation, ceil_mode = geometry
        nd = len(kernel)
        pooled = tuple(
            _out_size(n, k, s, p, d, ceil_mode)
            for n, k, s, p, d in zip(x_shape[-nd:], kernel, stride, padding, dilation)
        )
    return tuple(x_shape[: -len(pooled)]) + pooled


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (the prompt's reference code, verbatim)
# ---------------------------------------------------------------------------


def tag_nd(inputs, axes):
    """2d | 3d: how many trailing dims of x are pooled."""
    return f"{len(inputs[1][0])}d"


def tag_window(inputs, axes):
    """inside | padded | dilated | ragged: how the windows meet the input's edges."""
    x_shape, geometry = inputs
    if len(geometry) == 1:  # adaptive: equal, evenly spaced windows when every output size divides its input size
        pooled = geometry[0]
        return "inside" if all(n % o == 0 for n, o in zip(x_shape[-len(pooled) :], pooled)) else "ragged"
    kernel, stride, padding, dilation, ceil_mode = geometry
    if any(d > 1 for d in dilation):
        return "dilated"
    nd = len(kernel)
    out = output_shape(inputs)[-nd:]
    past_end = any((o - 1) * s + k > n for n, k, s, o in zip(x_shape[-nd:], kernel, stride, out))
    return "padded" if any(p > 0 for p in padding) or past_end else "inside"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims and the output's last two dims are multiples of 32 (no tile padding)."""
    x_shape = inputs[0]
    out = output_shape(inputs)
    return "tile_aligned" if all(v % TILE == 0 for v in (*x_shape[-2:], *out[-2:])) else "non_aligned"


INPUT_TAGGERS = {"nd": tag_nd, "window": tag_window, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — 2-D and 3-D max, avg, adaptive_avg and adaptive_max, TILE; values and (max modes) indices; bfloat16,
#    float32, int32 (max); inside, padded, dilated (max) and ragged (adaptive) windows on tile-aligned and non-aligned
#    planes (Phase 0 + Refinements 1, 2, 4, 5, 7). One entry per TARGET axis of eval/golden_tests/aten_pool/feature_spec.py.
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Refinement 5: avg (AVG_BF16 / AVG_F32; int32 averages are a ValueError, torch's INVALID). Refinement 7: the
    # adaptive modes (adaptive_avg on AVG_*, adaptive_max on MAX_*; int32 adaptive pools are a ValueError too).
    "mode": ["max", "avg", "adaptive_avg", "adaptive_max"],
    "return_indices": [False, True],  # Refinement 2: torch's int32 indices
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],  # Refinement 2: the 32-bit datapath
    "layout": [ttnn.TILE_LAYOUT],
    "nd": ["2d", "3d"],  # Refinement 4: 3-D pools (depth_fold)
    "window": ["inside", "padded", "dilated", "ragged"],  # Refinement 1: padded / dilated; Refinement 7: ragged bins
    "alignment": ["tile_aligned", "non_aligned"],  # Refinement 1: planes with tile padding
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# Contract checks (ValueError, never NotImplementedError)
# ---------------------------------------------------------------------------


def _is_int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _int_seq(value, name, nd=None):
    """A list/tuple of ints (of length nd when given), else ValueError."""
    if not isinstance(value, (list, tuple)) or not all(_is_int(v) for v in value):
        raise ValueError(f"aten_pool: {name} must be a sequence of ints, got {value!r}")
    if nd is not None and len(value) != nd:
        raise ValueError(f"aten_pool: {name} must have {nd} ints (one per pooled dim), got {value!r}")
    return tuple(int(v) for v in value)


def _is_sharded(memory_config):
    return memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def canonical_geometry(
    x_shape,
    *,
    mode,
    kernel_size=None,
    stride=None,
    padding=None,
    dilation=None,
    ceil_mode=False,
    divisor_override=None,
    output_size=None,
):
    """Check the geometry arguments (ValueError) and return the canonical geometry tuple:
    (kernel, stride, padding, dilation, ceil_mode) for max / avg, (output_size,) for the adaptive modes."""
    if mode in ("max", "avg"):
        if kernel_size is None:
            raise ValueError(f"aten_pool: mode {mode!r} needs kernel_size")
        if output_size is not None:
            raise ValueError(f"aten_pool: mode {mode!r} takes no output_size")
        kernel = _int_seq(kernel_size, "kernel_size")
        nd = len(kernel)
        if nd not in (2, 3):
            raise ValueError(f"aten_pool: kernel_size must have 2 or 3 ints (nd = 2 or 3), got {kernel_size!r}")
        stride_t = (
            kernel
            if stride is None or (isinstance(stride, (list, tuple)) and len(stride) == 0)
            else (_int_seq(stride, "stride", nd))
        )
        padding_t = (0,) * nd if padding is None else _int_seq(padding, "padding", nd)
        dilation_t = (1,) * nd if dilation is None else _int_seq(dilation, "dilation", nd)
        if any(k < 1 for k in kernel):
            raise ValueError(f"aten_pool: kernel_size must be >= 1, got {kernel!r}")
        if any(s < 1 for s in stride_t):
            raise ValueError(f"aten_pool: stride must be >= 1, got {stride_t!r}")
        if any(p < 0 or p > k // 2 for p, k in zip(padding_t, kernel)):
            raise ValueError(f"aten_pool: padding must be in [0, kernel_size // 2], got {padding_t!r}")
        if any(d < 1 for d in dilation_t):
            raise ValueError(f"aten_pool: dilation must be >= 1, got {dilation_t!r}")
        if mode == "avg":
            if any(d != 1 for d in dilation_t):
                raise ValueError("aten_pool: avg has no dilation")
            if divisor_override is not None and (not _is_int(divisor_override) or divisor_override == 0):
                raise ValueError(f"aten_pool: divisor_override must be a non-zero int, got {divisor_override!r}")
        elif divisor_override is not None:
            raise ValueError("aten_pool: divisor_override is for mode 'avg' only")
        if not isinstance(ceil_mode, bool):
            raise ValueError(f"aten_pool: ceil_mode must be a bool, got {ceil_mode!r}")
        geometry = (kernel, stride_t, padding_t, dilation_t, bool(ceil_mode))
    else:  # adaptive
        if output_size is None:
            raise ValueError(f"aten_pool: mode {mode!r} needs output_size")
        given = [
            name
            for name, v in (
                ("kernel_size", kernel_size),
                ("stride", stride),
                ("padding", padding),
                ("dilation", dilation),
                ("divisor_override", divisor_override),
            )
            if v is not None
        ]
        if given:
            raise ValueError(f"aten_pool: mode {mode!r} takes no {', '.join(given)}")
        out = _int_seq(output_size, "output_size")
        nd = len(out)
        if nd not in (2, 3):
            raise ValueError(f"aten_pool: output_size must have 2 or 3 ints, got {output_size!r}")
        if any(o < 1 for o in out):
            raise ValueError(f"aten_pool: output_size must be >= 1, got {out!r}")
        geometry = (out,)

    if len(x_shape) not in (nd + 1, nd + 2):
        raise ValueError(f"aten_pool: x of rank {len(x_shape)} for a {nd}-D pool (needs rank {nd + 1} or {nd + 2})")
    if any(v == 0 for v in x_shape):
        raise ValueError(f"aten_pool: x has a dim of size 0: {x_shape}")
    if len(geometry) == 5 and any(o < 1 for o in output_shape((x_shape, geometry))[-nd:]):
        raise ValueError(f"aten_pool: output size is too small for x {x_shape} and geometry {geometry}")
    return geometry


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    x,
    *,
    mode,
    kernel_size=None,
    stride=None,
    padding=None,
    dilation=None,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
    output_size=None,
    return_indices=False,
    memory_config=None,
):
    """Contract checks (ValueError), then the registry gate (SUPPORTED, then EXCLUSIONS).
    Returns (axes, geometry, x_shape)."""
    # --- contract: ValueError ---
    if mode not in MODES:
        raise ValueError(f"aten_pool: mode must be one of {MODES}, got {mode!r}")
    if not isinstance(x, ttnn.Tensor):
        raise ValueError(f"aten_pool: x must be a ttnn.Tensor, got {type(x).__name__}")
    if x.dtype not in (ttnn.bfloat16, ttnn.float32, ttnn.int32):
        raise ValueError(f"aten_pool: x must be held in bfloat16, float32 or int32, got {x.dtype}")
    if not isinstance(return_indices, bool):
        raise ValueError(f"aten_pool: return_indices must be a bool, got {return_indices!r}")
    if not isinstance(count_include_pad, bool):
        raise ValueError(f"aten_pool: count_include_pad must be a bool, got {count_include_pad!r}")
    if return_indices and mode in ("avg", "adaptive_avg"):
        raise ValueError(f"aten_pool: mode {mode!r} has no indices")
    if x.dtype == ttnn.int32 and mode != "max":
        raise ValueError(f"aten_pool: mode {mode!r} takes float x only (torch refuses integer {mode} pools)")
    if x.is_sharded():
        raise ValueError("aten_pool: x must be interleaved (DRAM or L1), not sharded")
    if _is_sharded(memory_config):
        raise ValueError("aten_pool: memory_config must be interleaved, not sharded")

    x_shape = tuple(int(v) for v in x.shape)
    geometry = canonical_geometry(
        x_shape,
        mode=mode,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
        divisor_override=divisor_override,
        output_size=output_size,
    )

    # --- registry gate ---
    axes = {
        "mode": mode,
        "return_indices": return_indices,
        "dtype": x.dtype,
        "layout": x.layout,
    }
    inputs = (x_shape, geometry)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_pool: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_pool: unsupported combination (refinement candidate): {exc}")
    return axes, geometry, x_shape


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_pool(
    x: ttnn.Tensor,
    *,
    mode: str,
    kernel_size=None,
    stride=None,
    padding=None,
    dilation=None,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override=None,
    output_size=None,
    return_indices: bool = False,
    memory_config: ttnn.MemoryConfig = None,
):
    """PyTorch's pooling over x's last nd dims (see op_design.md). One device program per call."""
    axes, geometry, x_shape = validate(
        x,
        mode=mode,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
        output_size=output_size,
        return_indices=return_indices,
        memory_config=memory_config,
    )

    out_shape = output_shape((x_shape, geometry))
    out_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    device = x.device()
    # allocate_tensor_on_device takes positional args only.
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(out_shape)), x.dtype, ttnn.TILE_LAYOUT, device, out_memory_config
    )
    out_idx = None
    if return_indices:
        out_idx = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(out_shape)), ttnn.int32, ttnn.TILE_LAYOUT, device, out_memory_config
        )
    program_descriptor = create_program_descriptor(
        x,
        out,
        x_shape=x_shape,
        geometry=geometry,
        axes=axes,
        out_idx=out_idx,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )
    if out_idx is None:
        # The output tensor must be last.
        return ttnn.generic_op([x, out], program_descriptor)
    # One dispatch writes both outputs (pre-allocated, last in the list).
    ttnn.generic_op([x, out_idx, out], program_descriptor)
    return out, out_idx
