# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_empty — allocate a new device tensor with unspecified content.

Design: op_design.md (binding). The op is the degenerate case of the blocking
model: zero work units, so there is NO device program, NO kernel, NO CB and NO
program descriptor. A call validates on the host, then makes one
``ttnn.allocate_tensor_on_device`` call (replicated over every device of the
mesh) and returns. Spec rules forbid launching a program, writing/reading any
page, host<->device transfers, waiting on the device, or delegating to an
existing creation op (ttnn.empty / zeros / full / ...).
"""

from __future__ import annotations

import ttnn
from ttnn import decorators as _ttnn_decorators

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

_TILE = 32


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs is (scenario,), scenario = {"shape", "dtype",
#    "layout", "memory_config"}.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_out_scheme(inputs, axes):
    mc = inputs[0]["memory_config"]
    if mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return "width_sharded"
    return "interleaved"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "out_scheme": tag_out_scheme,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
#    "width_sharded" added at verification (drift fix): it is the same
#    allocation call with the caller's L1 width-sharded memory_config; c3
#    verified on device (exact shard spec, zero programs).
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "out_scheme": ["interleaved", "width_sharded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    # No device program exists: zero cores, zero CBs.
    "multi_core": {"value": False, "source": "declared"},
}


# ---------------------------------------------------------------------------
# Malformed-request checks (ValueError, before the support check)
# ---------------------------------------------------------------------------


def _check_request(shape, device, memory_config):
    # (a) shape: list/tuple of exactly 4 ints (not bool), each >= 1
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError(f"g6_empty: shape must be a list/tuple of 4 ints, got {shape!r}")
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"g6_empty: every dimension of shape must be an int >= 1, got {shape!r}")

    # (b) device: an open mesh device
    if not isinstance(device, ttnn.MeshDevice):
        raise ValueError(f"g6_empty: device must be a ttnn.MeshDevice, got {type(device).__name__}")

    # (c) memory_config: DRAM interleaved or L1 width-sharded with a shard spec
    if not isinstance(memory_config, ttnn.MemoryConfig):
        raise ValueError(f"g6_empty: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")
    bt, ml = memory_config.buffer_type, memory_config.memory_layout
    is_dram_interleaved = bt == ttnn.BufferType.DRAM and ml == ttnn.TensorMemoryLayout.INTERLEAVED
    is_l1_width_sharded = bt == ttnn.BufferType.L1 and ml == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    if not (is_dram_interleaved or is_l1_width_sharded):
        raise ValueError(f"g6_empty: memory_config must be DRAM interleaved or L1 width-sharded, got ({bt}, {ml})")

    # (d) width-sharded: the shard spec must cover the tile-padded shape exactly
    if is_l1_width_sharded:
        spec = memory_config.shard_spec
        if spec is None:
            raise ValueError("g6_empty: L1 width-sharded memory_config has no shard spec")
        d0, d1, d2, d3 = shape
        shard_h, shard_w = (int(x) for x in spec.shape)
        padded_h = d0 * d1 * (-(-d2 // _TILE)) * _TILE
        if shard_h != padded_h:
            raise ValueError(f"g6_empty: shard height {shard_h} != padded height {padded_h} for shape {tuple(shape)}")
        num_cores = spec.grid.num_cores()
        if shard_w * num_cores != d3:
            raise ValueError(
                f"g6_empty: shard width {shard_w} x {num_cores} cores != last dimension {d3} for shape {tuple(shape)}"
            )


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _validate_generic(shape, dtype, layout, device, memory_config):
    """The reference gate: malformed-request ValueErrors, then the registry walk
    (every INPUT_TAGGER, SUPPORTED per axis, EXCLUSIONS per cell)."""
    _check_request(shape, device, memory_config)

    inputs = ({"shape": tuple(shape), "dtype": dtype, "layout": layout, "memory_config": memory_config},)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_empty: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_empty: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Host fast path (Refinement 1). The whole cost of this op is host Python, so
# validate() is made cheap without changing a single verdict:
#
#  * Fast checks: an inlined, attribute-read-once version of _check_request +
#    the three taggers + SUPPORTED. It only ever ACCEPTS; anything it does not
#    positively accept falls through to _validate_generic, so every ValueError /
#    UnsupportedAxisValue / ExcludedCell is raised by the same code, in the same
#    order, as before. _FAST_PATH_OK switches it off if the registry's taggers
#    change; a non-empty EXCLUSIONS switches it off per call.
#
#  * Accepted-request memo: the verdict of the checks above is a pure function
#    of (shape value, dtype, layout, memory_config value) plus the device type
#    and the registry lists. A request whose value was accepted before is
#    accepted again after re-checking the device type and SUPPORTED (identity
#    `in` on the lists, ~30 ns). The memo also holds the derived TensorSpec —
#    pure metadata; building it costs ~1 us and handing a prebuilt spec to the
#    TensorSpec overload of allocate_tensor_on_device saves ~0.7 us (DRAM) /
#    ~2 us (c3) inside the binding. This is NOT a result cache: every call still
#    allocates new storage on every device (spec rule 3); only the description
#    of that storage is reused.
#
#    Key safety: dims must be exact ints (so 1.0 / True never alias 1); dtype
#    and layout are keyed by identity (nanobind enum members are singletons;
#    Enum.__hash__ costs ~0.16 us); the memory config is keyed by VALUE through
#    a private copy (the caller's MemoryConfig can be mutated in place through
#    its live shard_spec reference, so the caller's object is never stored).
#    MemoryConfig ==/hash cover every field (shard spec, nd shard spec,
#    per-core / range-lockstep allocation flags).
# ---------------------------------------------------------------------------

_MESH_DEVICE = ttnn.MeshDevice
_MEMORY_CONFIG = ttnn.MemoryConfig
_DRAM_INTERLEAVED = ttnn.DRAM_MEMORY_CONFIG
_L1 = ttnn.BufferType.L1
_WIDTH_SHARDED = ttnn.TensorMemoryLayout.WIDTH_SHARDED
_FAST_PATH_OK = set(INPUT_TAGGERS) == {"dtype", "layout", "out_scheme"} and (
    INPUT_TAGGERS["dtype"] is tag_dtype
    and INPUT_TAGGERS["layout"] is tag_layout
    and INPUT_TAGGERS["out_scheme"] is tag_out_scheme
)

_ACCEPTED = {}  # (shape tuple, id(dtype), id(layout), MemoryConfig copy) -> (TensorSpec, out_scheme)
_ACCEPTED_MAX = 64  # production issues 11 distinct requests; bound against unbounded growth


def _remember(key_shape, dtype, layout, memory_config, out_scheme):
    """Derive the TensorSpec of an accepted request; memoize it if the memory
    config can be copied exactly (else just return the fresh spec)."""
    spec = ttnn.TensorSpec(key_shape, dtype, layout, memory_config)
    mc_copy = _MEMORY_CONFIG(memory_config.memory_layout, memory_config.buffer_type, memory_config.shard_spec)
    if mc_copy == memory_config:
        if len(_ACCEPTED) >= _ACCEPTED_MAX:
            _ACCEPTED.clear()
        _ACCEPTED[(key_shape, id(dtype), id(layout), mc_copy)] = (spec, out_scheme)
    return spec


def validate(shape, *, dtype, layout, device, memory_config):
    """Raise ValueError for a malformed request, then UnsupportedAxisValue /
    ExcludedCell per the registry. On success, return the TensorSpec of the
    allocation (the parameters validation derived)."""
    if _FAST_PATH_OK and not EXCLUSIONS:
        t = type(shape)
        if (t is tuple or t is list) and len(shape) == 4:
            d0, d1, d2, d3 = shape
            if (
                type(d0) is type(d1) is type(d2) is type(d3) is int  # exact int: rejects bool / float
                and type(memory_config) is _MEMORY_CONFIG
                and (type(device) is _MESH_DEVICE or isinstance(device, _MESH_DEVICE))
            ):
                key_shape = shape if t is tuple else (d0, d1, d2, d3)
                hit = _ACCEPTED.get((key_shape, id(dtype), id(layout), memory_config))
                if hit is not None:
                    if (
                        dtype in SUPPORTED["dtype"]
                        and layout in SUPPORTED["layout"]
                        and hit[1] in SUPPORTED["out_scheme"]
                    ):
                        return hit[0]
                elif (
                    d0 > 0
                    and d1 > 0
                    and d2 > 0
                    and d3 > 0
                    and dtype in SUPPORTED["dtype"]
                    and layout in SUPPORTED["layout"]
                ):
                    # first sight of this value: the inlined _check_request + taggers
                    if memory_config == _DRAM_INTERLEAVED:
                        scheme = "interleaved"
                    elif memory_config.memory_layout == _WIDTH_SHARDED and memory_config.buffer_type == _L1:
                        scheme = None
                        spec = memory_config.shard_spec
                        if spec is not None:
                            shard_h, shard_w = spec.shape
                            if shard_h == d0 * d1 * (-(-d2 // _TILE)) * _TILE and shard_w * spec.num_cores() == d3:
                                scheme = "width_sharded"
                    else:
                        scheme = None
                    if scheme is not None and scheme in SUPPORTED["out_scheme"]:
                        return _remember(key_shape, dtype, layout, memory_config, scheme)
    _validate_generic(shape, dtype, layout, device, memory_config)
    return ttnn.TensorSpec(tuple(shape), dtype, layout, memory_config)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

# ``ttnn.allocate_tensor_on_device`` is a Python FastOperation wrapper around
# the nanobind function; the wrapper adds ~1 us of bookkeeping that only does
# something when graph python-IO recording, slow/comparison/logging runtime
# mode, or trace-allocation tracking is on. When all are off, call the bound
# C++ function directly (same TensorSpec overload, same allocation); otherwise
# go through the wrapper so its instrumentation still sees the call.
# Bound lazily on first call: this module can be imported while ttnn itself is
# still initializing (ttnn.graph / ttnn.CONFIG not yet attributes).
_ALLOC_WRAPPED = None
_ALLOC_RAW = None
_ALLOC_RAW_OK = None  # None = not bound yet; tests may force False
_CONFIG = None
_is_python_io_recording = None


def _bind_alloc():
    global _ALLOC_WRAPPED, _ALLOC_RAW, _ALLOC_RAW_OK, _CONFIG, _is_python_io_recording
    _ALLOC_WRAPPED = ttnn.allocate_tensor_on_device
    _ALLOC_RAW = getattr(_ALLOC_WRAPPED, "function", None)
    _CONFIG = ttnn.CONFIG
    _is_python_io_recording = ttnn.graph.is_python_io_recording_enabled
    if _ALLOC_RAW_OK is None:
        _ALLOC_RAW_OK = _ALLOC_RAW is not None and not getattr(_ttnn_decorators, "TRACE_ALLOC_TRACKING", True)


def g6_empty(shape, *, dtype, layout, device, memory_config):
    spec = validate(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    # One allocation of `spec` (shape, dtype, layout and the caller's
    # memory_config, unchanged), replicated over every device of the mesh. No
    # program, no write, no wait. New storage on every call (no tensor cache,
    # no pool).
    if _ALLOC_WRAPPED is None:
        _bind_alloc()
    if (
        _ALLOC_RAW_OK
        and _CONFIG.enable_fast_runtime_mode
        and not _CONFIG.enable_comparison_mode
        and not _CONFIG.enable_logging
        and not _is_python_io_recording()
    ):
        return _ALLOC_RAW(spec, device)
    return _ALLOC_WRAPPED(spec, device)
