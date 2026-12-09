# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_empty_like: a newly allocated device tensor like ``input_tensor``.

Design (op_design.md, regime R-alloc): the result's values are unspecified, so
the minimal correct work is zero. The op is one host-side allocation from
``input_tensor.spec`` (shape, dtype, layout, full MemoryConfig incl. shard spec)
on ``input_tensor.device()``. No program descriptor, no kernel, no device
dispatch, no read of x's data. Every call allocates a fresh buffer (no pooling).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — project off the scenario dict
#    {"input_shape", "dtype", "layout", "memory": "<BUF>/<SCHEME>"}
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_in_buffer(inputs, axes):
    return inputs[0]["memory"].split("/", 1)[0].lower()


def tag_in_scheme(inputs, axes):
    return inputs[0]["memory"].split("/", 1)[1].lower()


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "in_buffer": tag_in_buffer,
    "in_scheme": tag_in_scheme,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (== feature_spec TARGET on every axis)
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Refinement 2: every dtype / layout / placement ttnn.empty_like accepts
    # (its docstring table + black-box calls). The pairs the native op refuses
    # (BFLOAT8_B / BFLOAT4_B with ROW_MAJOR, a shard spec that does not fit the
    # shape) are refused by TensorSpec construction with the same RuntimeError,
    # not by the registry.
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
    "in_buffer": ["dram", "l1"],
    "in_scheme": ["interleaved", "height_sharded", "width_sharded", "block_sharded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_BUFFER_NAME = {ttnn.BufferType.DRAM: "DRAM", ttnn.BufferType.L1: "L1"}


def _memory_string(memory_config):
    """Same form as axes.memory_string: "DRAM/INTERLEAVED", "L1/WIDTH_SHARDED", ..."""
    buffer = _BUFFER_NAME.get(memory_config.buffer_type, str(memory_config.buffer_type))
    layout = memory_config.memory_layout
    scheme = getattr(layout, "name", None) or str(layout).split(".")[-1]
    return f"{buffer}/{scheme}"


def _check_cell(spec):
    """Full registry check from a TensorSpec: taggers -> SUPPORTED -> EXCLUSIONS.

    Returns None when the cell is supported, else the SupportRefusal to raise.
    """
    scenario = {
        "input_shape": tuple(int(d) for d in spec.shape),
        "dtype": spec.dtype,
        "layout": spec.layout,
        "memory": _memory_string(spec.memory_config),
    }
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            return UnsupportedAxisValue(f"gen_empty_like: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            return ExcludedCell(f"gen_empty_like: unsupported combination (refinement candidate): {exc}")
    return None


# Per-cell verdict cache. The whole op is a host allocation, so validate() is a
# large share of its cost (op_design.md, Perf lamps). The verdict depends only
# on what the taggers read -- dtype, layout and the memory string (buffer type +
# memory layout); no tagger reads the shape (the spec forbids a size/rank axis)
# -- so it is cached per (dtype, layout, buffer_type, memory_layout). Every call
# still validates: a miss runs the full tagger path once, a hit re-raises the
# cached refusal.
#
# Cost (Refinement 1): these four are Python ``enum.Enum`` members, whose
# ``__hash__`` is Python-level (~0.19 us each), so a tuple-of-enums dict key cost
# ~0.65 us per call in hashing alone. Enum members are process-lifetime
# singletons (``spec.dtype is spec.dtype``), so their ``id()`` is a stable,
# collision-free identity: the key is the tuple of the four ids (C-level int
# hashes). The enum objects themselves are kept in the value so the ids can
# never be recycled while the entry exists.
_VERDICTS = {}

# Last-input-spec fast path (Refinement 1, extended in Refinement 2). TensorSpec
# has a C++ content ``__eq__`` (~60 ns) but an identity ``__hash__``, so it
# cannot key a dict; it can be compared against the most recent input spec of a
# call without overrides that passed the full checks. The output spec of such a
# call is a pure function of the input spec (see _output_spec), so an equal input
# spec has the identical output spec and (supported) verdict. Only supported
# results are stored; any override, refusal or differing spec takes the full path.
_last_input_spec = None
_last_output_spec = None


def _output_spec(spec, dtype, layout, memory_config):
    """The spec ttnn.empty_like allocates: the input's logical shape with the
    (possibly overridden) dtype, layout and memory config, and the default tile.

    Measured black-box (Refinement 2): the native op does NOT carry the input's
    tile shape or padded shape over -- a (16, 32)-tile input yields a 32x32-tile
    output, padded from the logical shape -- so the spec is rebuilt, never copied.
    TensorSpec construction raises the same RuntimeError the native op raises
    for an illegal pair (BFLOAT8_B / BFLOAT4_B with ROW_MAJOR, a shard spec that
    does not fit the shape) and the same TypeError for a wrong argument type.
    """
    if memory_config is None:
        memory_config = spec.memory_config
    elif not isinstance(memory_config, ttnn.MemoryConfig):
        # TensorSpec's other overloads would coerce e.g. an int into a
        # TensorMemoryLayout; the native op rejects it with a TypeError.
        raise TypeError(
            f"gen_empty_like: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}"
        )
    if layout is None:
        layout = spec.layout
    elif not isinstance(layout, ttnn.Layout):
        raise TypeError(f"gen_empty_like: layout must be a ttnn.Layout, got {type(layout).__name__}")
    return ttnn.TensorSpec(spec.shape, spec.dtype if dtype is None else dtype, layout, memory_config=memory_config)


def _verdict(out_spec):
    memory_config = out_spec.memory_config
    dtype = out_spec.dtype
    layout = out_spec.layout
    buffer_type = memory_config.buffer_type
    memory_layout = memory_config.memory_layout
    key = (id(dtype), id(layout), id(buffer_type), id(memory_layout))
    try:
        return _VERDICTS[key][0]
    except KeyError:
        refusal = _check_cell(out_spec)
        _VERDICTS[key] = (refusal, dtype, layout, buffer_type, memory_layout)
        return refusal


# Input rank contract. The golden suite (eval/golden_tests/gen_empty_like,
# test_regression.py::test_rank3_raises -- read-only, the external benchmark)
# pins "input_tensor not of rank 4" as a refused call. Refinement 2 first widened
# the op to ranks 0-8 (what ttnn.empty_like answers), which regressed that
# prior-passing golden cell; the debug pass restores the rank-4 contract. Every
# ttnn unit-test call of ttnn.empty_like is rank 4, so they stay answered.
SUPPORTED_RANK = 4


def _check_rank(spec):
    rank = len(spec.shape)
    if rank != SUPPORTED_RANK:
        raise ValueError(f"gen_empty_like: input_tensor must be of rank {SUPPORTED_RANK}, got rank {rank}")


def validate(tensor, dtype=None, layout=None, device=None, memory_config=None):
    """Raise for an unsupported call; return (output_spec, device, topology).

    ``topology`` is the input's tensor topology when the input is a device tensor
    (the native op keeps it), else None (a fresh allocation's default topology,
    which is what the native op returns for a host input given a ``device``).
    The entry point allocates from exactly these reads, so each binding crossing
    is paid once per call.
    """
    global _last_input_spec, _last_output_spec
    if not isinstance(tensor, ttnn.Tensor):
        raise TypeError(f"gen_empty_like: tensor must be a ttnn.Tensor, got {type(tensor).__name__}")
    # A host-storage tensor has no device (``device()`` is None).
    input_device = tensor.device()
    if device is None:
        # Refinement 3: a host input with no ``device=`` gets a HOST tensor back
        # (ttnn.empty_like's contract, pinned by ttnn's
        # test_creation.py::test_empty_like_host_tensor); ``device`` stays None and
        # the entry point allocates on the host. NOTE: this contradicts the
        # read-only golden test_regression.py::test_host_tensor_raises (Phase-0
        # "device tensors only" contract), which needs a human update.
        device = input_device
    topology = None if input_device is None else tensor.tensor_topology()

    spec = tensor.spec
    if dtype is None and layout is None and memory_config is None:
        if spec == _last_input_spec:
            # Only rank-4 specs are ever stored, so the rank gate is already passed.
            return _last_output_spec, device, topology
        _check_rank(spec)
        out_spec = _output_spec(spec, None, None, None)
        refusal = _verdict(out_spec)
        if refusal is not None:
            raise type(refusal)(*refusal.args)
        _last_input_spec, _last_output_spec = spec, out_spec
        return out_spec, device, topology

    _check_rank(spec)
    out_spec = _output_spec(spec, dtype, layout, memory_config)
    refusal = _verdict(out_spec)
    if refusal is not None:
        raise type(refusal)(*refusal.args)
    return out_spec, device, topology


def _allocate_on_host(spec):
    """A host tensor of exactly ``spec`` (Refinement 3: host input, no device).

    ``ttnn.allocate_tensor_on_host`` needs a MeshDevice, which a host-only call
    does not have, so the host buffer is built by the ttnn.Tensor constructor
    from a zero host array of the logical shape (values are unspecified; zeros
    keep the int / block-float conversions well defined). The constructor applies
    the dtype, the layout (tilizing and padding to the default tile, as the
    rebuilt spec does) and the memory config. Host only: no device, no program,
    no upload.
    """
    import torch

    return ttnn.Tensor(
        torch.zeros(tuple(spec.shape), dtype=torch.float32), spec.dtype, None, spec.layout, spec.memory_config
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def gen_empty_like(tensor, *, dtype=None, layout=None, device=None, memory_config=None):
    """Same call surface as ``ttnn.empty_like``: ``tensor`` positional or keyword,
    every other argument keyword-only, each defaulting to the input's own."""
    spec, device, topology = validate(tensor, dtype, layout, device, memory_config)
    if device is None:
        return _allocate_on_host(spec)
    # One fresh allocation on the target device: zero device programs (values
    # are unspecified, so the minimal correct work is none -- op_design.md).
    output = ttnn.allocate_tensor_on_device(spec, device)
    if topology is not None:
        # Metadata only: the native op keeps a device input's topology, while a
        # bare allocation gets the default (MeshShape([1, 1]) replicate here).
        output.update_tensor_topology(topology)
    return output
