# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_empty — allocate a new device tensor with unspecified content.

Design: op_design.md (binding). The op is the degenerate case of the blocking
model: zero work units, so there is NO device program, NO kernel, NO CB and NO
program descriptor. A call validates on the host, then makes one
``ttnn.allocate_tensor_on_device`` call (replicated over every device of the
mesh) and returns. Spec rules forbid launching a program, writing/reading any
page, host<->device transfers, waiting on the device, or delegating to an
existing creation op (ttnn.empty / zeros / full / ...).

Refinement 2: the op takes every call form of ttnn.empty — signature
gen_empty(shape, dtype=bfloat16, layout=ROW_MAJOR, device, memory_config=DRAM),
positional or keyword, every dtype / layout / rank / placement, zero-volume
shapes — with the same result and the same error kinds. The spec spelling
(shape + all four keywords) keeps the spec's Validation ValueErrors; see the
"Refinement 2" block below.
"""

from __future__ import annotations

import operator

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


_OUT_SCHEME_BY_LAYOUT = {
    ttnn.TensorMemoryLayout.INTERLEAVED: "interleaved",
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "height_sharded",
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: "width_sharded",
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: "block_sharded",
    ttnn.TensorMemoryLayout.ND_SHARDED: "nd_sharded",
}


def tag_out_scheme(inputs, axes):
    return _OUT_SCHEME_BY_LAYOUT[inputs[0]["memory_config"].memory_layout]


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

#    Refinement 2 widened every axis to what ttnn.empty takes (its docstring
#    and black-box calls): every dtype, both layouts, every memory layout in
#    DRAM or L1. Combinations the allocator itself rejects (BFLOAT8_B /
#    BFLOAT4_B on ROW_MAJOR, a shard grid that does not fit, ...) raise the
#    allocator's RuntimeError, exactly as ttnn.empty does — they are not
#    support refusals.
SUPPORTED = {
    "dtype": [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int8,
        ttnn.int32,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "out_scheme": ["interleaved", "height_sharded", "width_sharded", "block_sharded", "nd_sharded"],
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


def _check_request(shape, device, memory_config, layout=None):
    # (a) shape: list/tuple of exactly 4 ints (not bool), each >= 1
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError(f"gen_empty: shape must be a list/tuple of 4 ints, got {shape!r}")
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"gen_empty: every dimension of shape must be an int >= 1, got {shape!r}")

    # (b) device: an open mesh device
    if not isinstance(device, ttnn.MeshDevice):
        raise ValueError(f"gen_empty: device must be a ttnn.MeshDevice, got {type(device).__name__}")

    # (c) memory_config: DRAM interleaved or L1 width-sharded with a shard spec
    if not isinstance(memory_config, ttnn.MemoryConfig):
        raise ValueError(f"gen_empty: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")
    bt, ml = memory_config.buffer_type, memory_config.memory_layout
    is_dram_interleaved = bt == ttnn.BufferType.DRAM and ml == ttnn.TensorMemoryLayout.INTERLEAVED
    is_l1_width_sharded = bt == ttnn.BufferType.L1 and ml == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    if not (is_dram_interleaved or is_l1_width_sharded):
        raise ValueError(f"gen_empty: memory_config must be DRAM interleaved or L1 width-sharded, got ({bt}, {ml})")

    # (d) width-sharded: the shard spec must cover the tile-padded shape exactly
    if is_l1_width_sharded:
        spec = memory_config.shard_spec
        if spec is None:
            raise ValueError("gen_empty: L1 width-sharded memory_config has no shard spec")
        d0, d1, d2, d3 = shape
        shard_h, shard_w = (int(x) for x in spec.shape)
        rows = d2 if layout == ttnn.ROW_MAJOR_LAYOUT else (-(-d2 // _TILE)) * _TILE
        padded_h = d0 * d1 * rows
        if shard_h != padded_h:
            raise ValueError(f"gen_empty: shard height {shard_h} != padded height {padded_h} for shape {tuple(shape)}")
        num_cores = spec.grid.num_cores()
        if shard_w * num_cores != d3:
            raise ValueError(
                f"gen_empty: shard width {shard_w} x {num_cores} cores != last dimension {d3} for shape {tuple(shape)}"
            )


def _check_enum_types(dtype, layout):
    # ttnn.empty's binding refuses a non-DataType / non-Layout with TypeError.
    if not isinstance(dtype, ttnn.DataType):
        raise TypeError(f"gen_empty: dtype must be a ttnn.DataType, got {type(dtype).__name__}")
    if not isinstance(layout, ttnn.Layout):
        raise TypeError(f"gen_empty: layout must be a ttnn.Layout, got {type(layout).__name__}")


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _validate_generic(shape, dtype, layout, device, memory_config):
    """The reference gate: malformed-request ValueErrors, then the registry walk
    (every INPUT_TAGGER, SUPPORTED per axis, EXCLUSIONS per cell)."""
    _check_request(shape, device, memory_config, layout)
    _check_enum_types(dtype, layout)

    inputs = ({"shape": tuple(shape), "dtype": dtype, "layout": layout, "memory_config": memory_config},)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_empty: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_empty: unsupported combination (refinement candidate): {exc}")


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
_ROW_MAJOR = ttnn.ROW_MAJOR_LAYOUT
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


# ---------------------------------------------------------------------------
# Refinement 2 — every ttnn.empty call form.
#
# ttnn.empty's one binding is
#     empty(shape: Sequence[int], dtype=bfloat16, layout=ROW_MAJOR, device
#           (required), memory_config=DRAM_MEMORY_CONFIG)
# (positional-or-keyword, no output-tensor argument). Black-box calls show its
# result is exactly an allocation of TensorSpec(tuple(shape), dtype, layout,
# memory_config): same shape, padded shape, dtype, layout, memory config and
# storage, zero programs; the allocator's own TT_FATALs (BFLOAT8_B on
# ROW_MAJOR, a shard grid that does not fit, a sharded config with no shard
# spec) surface as the same RuntimeError; argument-binding mismatches (shape
# not a sequence of non-negative ints, None for an enum / device / config,
# a missing device, an unknown keyword) are TypeError.
#
# Two call forms, told apart by how the call is spelled:
#   * the SPEC form — shape plus all four keywords dtype=, layout=, device=,
#     memory_config= (the op's Phase 0 signature, the production call): the
#     spec's Validation section stays binding there (ValueError for a shape
#     that is not four positive ints, a placement that is neither DRAM
#     interleaved nor L1 width-sharded, a non-covering width shard) — the
#     immutable acceptance test and the golden suite pin it. Its fast path and
#     memo (Refinement 1) are unchanged.
#   * every other spelling (positional arguments, omitted defaults) — the
#     ttnn.empty contract above, with the same results and error kinds.
#
# Refinement 3 narrows the spec form to the spec's own domain: a plain
# ``list`` / ``tuple`` shape (the type the spec's signature declares) with the
# spec's dtype/layout cell (bfloat16, TILE) — exactly the requests the spec's
# Validation section, the acceptance test and the golden refusals talk about.
# Every other all-keyword call (a ttnn.Shape / torch.Size shape, any other
# dtype or layout, in any keyword order) takes the ttnn.empty contract, so
# e.g. gen_empty(ttnn.Shape([50]), dtype=, layout=, device=, memory_config=)
# answers like ttnn.empty. ``_shape_dims`` is the one shape normalisation of
# every ttnn.empty-contract path.
# ---------------------------------------------------------------------------

_UNSET = object()
_ARG_NAMES = ("dtype", "layout", "device", "memory_config")


def _bind_ttnn_form(args, dtype, layout, device, memory_config):
    """Bind a ttnn.empty-style call (shape already taken) to its four
    parameters, applying ttnn.empty's defaults; TypeError like a binding."""
    if len(args) > 4:
        raise TypeError(f"gen_empty() takes from 1 to 5 positional arguments but {len(args) + 1} were given")
    values = [dtype, layout, device, memory_config]
    for i, value in enumerate(args):
        if values[i] is not _UNSET:
            raise TypeError(f"gen_empty() got multiple values for argument '{_ARG_NAMES[i]}'")
        values[i] = value
    dtype, layout, device, memory_config = values
    if device is _UNSET:
        raise TypeError("gen_empty() missing 1 required argument: 'device'")
    return (
        ttnn.bfloat16 if dtype is _UNSET else dtype,
        ttnn.ROW_MAJOR_LAYOUT if layout is _UNSET else layout,
        device,
        _DRAM_INTERLEAVED if memory_config is _UNSET else memory_config,
    )


def _shape_dims(shape):
    """Sequence[int] -> tuple of non-negative Python ints (uint32), as the
    binding converts it: any non-string sequence (tuple, list, ttnn.Shape,
    torch.Size, ...) of integers (bool and numpy ints included through
    __index__); floats, strings, negatives are TypeError."""
    if isinstance(shape, (str, bytes, dict)) or not (hasattr(shape, "__len__") and hasattr(shape, "__getitem__")):
        raise TypeError(f"gen_empty: shape must be a sequence of ints, got {type(shape).__name__}")
    dims = []
    for d in shape:
        try:
            v = operator.index(d)
        except TypeError:
            raise TypeError(f"gen_empty: every dimension of shape must be an int, got {d!r}") from None
        if v < 0 or v > 0xFFFFFFFF:
            raise TypeError(f"gen_empty: every dimension of shape must be a uint32, got {v}")
        dims.append(v)
    return tuple(dims)


def _validate_ttnn_form(shape, dtype, layout, device, memory_config):
    """The ttnn.empty contract: binding-type TypeErrors, then the registry walk,
    then the TensorSpec (whose construction raises the allocator's
    RuntimeError for a combination ttnn.empty also rejects)."""
    dims = _shape_dims(shape)
    _check_enum_types(dtype, layout)
    if not isinstance(device, _MESH_DEVICE):
        raise TypeError(f"gen_empty: device must be a ttnn.MeshDevice, got {type(device).__name__}")
    if not isinstance(memory_config, _MEMORY_CONFIG):
        raise TypeError(f"gen_empty: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")

    inputs = ({"shape": dims, "dtype": dtype, "layout": layout, "memory_config": memory_config},)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_empty: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_empty: unsupported combination (refinement candidate): {exc}")
    return ttnn.TensorSpec(dims, dtype, layout, memory_config)


_SPEC_DTYPE = ttnn.bfloat16
_SPEC_LAYOUT = ttnn.TILE_LAYOUT


def _is_ttnn_form(shape, args, dtype, layout, device, memory_config):
    """True unless the call is the spec form: shape + all four keywords, the
    shape a plain list/tuple, dtype bfloat16 and layout TILE (the spec's cell,
    where its Validation ValueErrors are pinned)."""
    t = type(shape)
    return (
        args
        or device is _UNSET
        or memory_config is _UNSET
        or dtype is not _SPEC_DTYPE
        or layout is not _SPEC_LAYOUT
        or (t is not tuple and t is not list)
    )


def validate(shape, *args, dtype=_UNSET, layout=_UNSET, device=_UNSET, memory_config=_UNSET):
    """Spec form (shape + all four keywords): raise ValueError for a malformed
    request, then UnsupportedAxisValue / ExcludedCell per the registry. Any
    other spelling: the ttnn.empty contract (_validate_ttnn_form). On success,
    return the TensorSpec of the allocation (the parameters validation
    derived)."""
    if _is_ttnn_form(shape, args, dtype, layout, device, memory_config):
        return _validate_ttnn_form(shape, *_bind_ttnn_form(args, dtype, layout, device, memory_config))
    return _validate_spec(shape, dtype, layout, device, memory_config)


def _validate_spec(shape, dtype, layout, device, memory_config):
    """validate() of the spec form (Phase 0 / Refinement 1, unchanged)."""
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
                            rows = d2 if layout == _ROW_MAJOR else (-(-d2 // _TILE)) * _TILE
                            if shard_h == d0 * d1 * rows and shard_w * spec.num_cores() == d3:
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


def gen_empty(shape, *args, dtype=_UNSET, layout=_UNSET, device=_UNSET, memory_config=_UNSET):
    """gen_empty(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device,
    memory_config=ttnn.DRAM_MEMORY_CONFIG) — every call form of ttnn.empty
    (positional or keyword, defaults applied). See the Refinement 2 block."""
    t = type(shape)
    if (
        args
        or device is _UNSET
        or memory_config is _UNSET
        or dtype is not _SPEC_DTYPE
        or layout is not _SPEC_LAYOUT
        or (t is not tuple and t is not list)
    ):  # == _is_ttnn_form(...), inlined on the host hot path
        # validate() for a ttnn.empty spelling (bind once, then the same gate)
        bound = _bind_ttnn_form(args, dtype, layout, device, memory_config)
        spec = _validate_ttnn_form(shape, *bound)
        device = bound[2]
    else:
        # validate() for the spec spelling, called directly (host hot path)
        spec = _validate_spec(shape, dtype, layout, device, memory_config)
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
