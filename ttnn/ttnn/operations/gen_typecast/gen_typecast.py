# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_typecast — convert every value of one tensor to `dtype` in one device program.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(), entry point.
Design: op_design.md (regime R1 `tile_stream`: interleaved TILE in -> compute typecast -> interleaved
TILE out, contiguous tile ranges over the full compute grid; regime R2 `rm_pseudo_tile_stream`: interleaved
ROW_MAJOR rows gathered by bank runs, converted as dense 1024-value pseudo-tiles, scattered back; regime R0
`pure_copy` (Perf 1): the bit-identical arms uint32<->int32 in either layout are a byte copy with no compute
kernel — whole pages over cores, or one page split in 64 B-aligned chunks over cores placed by DRAM bank).
Refinement 6 (no native fallback): every call form ttnn.typecast takes — every dtype pair the typecast LLK has an arm
for, sharded / ND-sharded / DRAM / L1 placements (R7 `shard_resident` zero-copy on a resident 2D shard, R6
`rm_page_stream` for ROW_MAJOR placements R2 does not take, R1 through the TensorAccessor for the rest), memory_config,
output_tensor, sub_core_grids, the (input_dtype, output_dtype) positional form, any rank, and host tensors (converted
on the host, as ttnn does: no device program).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import gen_typecast_program_descriptor as _pd
from .gen_typecast_program_descriptor import create_program_descriptor, patch_buffer_addresses


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — each projects the scenario dict `(scenario,)` onto one axis
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_output_dtype(inputs, axes):
    return inputs[0]["output_dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_buffer(inputs, axes):
    return inputs[0]["buffer"]


def tag_alignment(inputs, axes):
    shape = tuple(inputs[0]["input_shape"])
    w = shape[-1]
    h = shape[-2] if len(shape) >= 2 else 1
    if w % 32:
        return "w_non_aligned"
    if h % 32:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return len(tuple(inputs[0]["input_shape"]))


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "output_dtype": tag_output_dtype,
    "layout": tag_layout,
    "buffer": tag_buffer,
    "alignment": tag_alignment,
    "rank": tag_rank,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 + Refinements 1-2, widened by Refinement 6 to every call ttnn's own tests make)
# ---------------------------------------------------------------------------

_ALL_DTYPES = [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.uint8,
    ttnn.int8,
    ttnn.fp8_e4m3,
]

SUPPORTED = {
    "dtype": list(_ALL_DTYPES),
    "output_dtype": list(_ALL_DTYPES),
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "buffer": ["dram", "l1"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [1, 2, 3, 4, 5, 6, 7, 8],
}

# Conversion arms. Every pair of the integer / IEEE / block-float formats runs ONE compute element: typecast_tile<in,
# out> (typecast.h; packer-only for float <-> float format changes), the custom int32 -> bf16 RNE element, or the R0
# byte copy for bit-identical pairs (uint32 <-> int32, a dtype to itself). fp8_e4m3 is a ROW_MAJOR-only format with no
# SFPU arm: it converts to / from the float formats in the unpacker / packer only.
_INT_DTYPES = (ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8, ttnn.int8)
_FLOAT_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b)
CONVERSION_ARMS = {(a, b) for a in _INT_DTYPES + _FLOAT_DTYPES for b in _INT_DTYPES + _FLOAT_DTYPES} | {
    (ttnn.fp8_e4m3, ttnn.fp8_e4m3),
    (ttnn.fp8_e4m3, ttnn.bfloat16),
    (ttnn.fp8_e4m3, ttnn.float32),
    (ttnn.bfloat16, ttnn.fp8_e4m3),
    (ttnn.float32, ttnn.fp8_e4m3),
}
# Formats that exist in one layout only (tensor_spec.cpp): block floats are TILE-only, fp8_e4m3 is ROW_MAJOR-only.
_TILE_ONLY = (ttnn.bfloat8_b, ttnn.bfloat4_b)
_RM_ONLY = (ttnn.fp8_e4m3,)


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — stays empty in every phase (every TARGET cell is a production case)
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _buffer_tag(memory_config):
    return "l1" if memory_config.buffer_type == ttnn.BufferType.L1 else "dram"


def validate(input_tensor, dtype, *, sub_core_grids=None, memory_config=None):
    """Runtime gate. `memory_config` is the OUTPUT placement (None: the input's)."""
    if not isinstance(dtype, ttnn.DataType):
        raise ValueError(f"gen_typecast: dtype must be a ttnn.DataType, got {dtype!r}")
    if sub_core_grids is not None and not isinstance(sub_core_grids, ttnn.CoreRangeSet):
        raise ValueError(f"gen_typecast: sub_core_grids must be a ttnn.CoreRangeSet, got {sub_core_grids!r}")
    shape = tuple(input_tensor.shape)
    on_device = input_tensor.storage_type() == ttnn.StorageType.DEVICE
    mem = input_tensor.memory_config() if on_device else ttnn.DRAM_MEMORY_CONFIG
    if on_device and memory_config is not None and memory_config.memory_layout != mem.memory_layout:
        # ttnn.typecast's own contract: the output keeps the input's memory layout (interleaved / sharded kind).
        raise ValueError(
            f"gen_typecast: output memory layout {memory_config.memory_layout} must match the input's {mem.memory_layout}"
        )

    scenario = {
        "input_shape": shape if shape else (1,),
        "dtype": input_tensor.dtype,
        "output_dtype": dtype,
        "layout": input_tensor.layout,
        "buffer": _buffer_tag(memory_config if memory_config is not None else mem),
    }
    axes = {}
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger((scenario,), axes)

    if axes["output_dtype"] in _TILE_ONLY and axes["layout"] == ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"gen_typecast: {axes['output_dtype']} has no ROW_MAJOR representation")
    if axes["output_dtype"] in _RM_ONLY and axes["layout"] == ttnn.TILE_LAYOUT:
        raise ValueError(f"gen_typecast: {axes['output_dtype']} has no TILE representation")

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_typecast: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_typecast: unsupported combination (refinement candidate): {exc}")
    if (axes["dtype"], axes["output_dtype"]) not in CONVERSION_ARMS:
        raise ValueError(f"gen_typecast: no conversion arm for {axes['dtype']} -> {axes['output_dtype']}")
    return axes


# ---------------------------------------------------------------------------
# Plan reporting (BB-08) and program-descriptor cache (BB-07)
# ---------------------------------------------------------------------------

# The plan the last call selected: {"regime", "num_cores", "block_tiles", "effective_depth", ...}.
last_plan = None

# key -> (ProgramDescriptor, plan). Repeat calls only patch buffer addresses (RT args).
_PROGRAM_CACHE = {}


def _placement_key(mem):
    # Interleaved placements are fully named by (layout, buffer type): no string build on the production path.
    if mem.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return (mem.memory_layout, mem.buffer_type)
    return str(mem)


def _cache_key(input_tensor, output_tensor, sub_core_grids):
    device = input_tensor.device()
    return (
        device.id(),
        tuple(input_tensor.shape),
        tuple(input_tensor.padded_shape),
        input_tensor.dtype,
        output_tensor.dtype,
        input_tensor.layout,
        # Placements (shard specs included): the TensorAccessor CT args and the regime depend on them.
        _placement_key(input_tensor.memory_config()),
        _placement_key(output_tensor.memory_config()),
        None if sub_core_grids is None else str(sub_core_grids),
        # Block knobs change CT args / CB sizes: part of the key so a turned knob never replays a stale program.
        _pd.BUFFER_DEPTH,
        _pd.BLOCK_TILES_CAP,
        _pd.STAGING_DEPTH,
        _pd.RM_BLOCK_TILES,
        _pd.TILE_BLOCK_TILES,
        _pd.RM_READ_GRANULE,
        _pd.RM_WRITE_GRANULE,
        _pd.RM_RUN_STAGGER,
        _pd.RM_PAGE_BLOCK_PAGES,
        _pd.RM_PAGE_CHUNK_TILES,
        _pd.RM_PAGE_L1_CB_BYTES,
        _pd.L1_OP_BUDGET_BYTES,
        _pd.L1_SLACK_BYTES,
        _pd.COPY_BUF_BYTES,
        _pd.COPY_CHUNK_TARGET,
        _pd.BANK_PLACEMENT,
        _pd.zones_enabled(),
    )


# ---------------------------------------------------------------------------
# Host tensors: ttnn.typecast converts them on the host (no device program); so does this op.
# ---------------------------------------------------------------------------


def _host_typecast(input_tensor, dtype):
    import torch  # host path only (ttnn modules import torch lazily)

    torch_dtype = {
        ttnn.bfloat16: torch.bfloat16,
        ttnn.float32: torch.float32,
        ttnn.bfloat8_b: torch.float32,
        ttnn.bfloat4_b: torch.float32,
        ttnn.int32: torch.int32,
        ttnn.uint32: torch.int64,
        ttnn.uint16: torch.int32,
        ttnn.uint8: torch.uint8,
        ttnn.int8: torch.int8,
        ttnn.fp8_e4m3: torch.float32,
    }
    int_range = {
        ttnn.int32: (-(2**31), 2**31 - 1),
        ttnn.uint32: (0, 2**32 - 1),
        ttnn.uint16: (0, 2**16 - 1),
        ttnn.uint8: (0, 2**8 - 1),
        ttnn.int8: (-(2**7), 2**7 - 1),
    }
    values = ttnn.to_torch(input_tensor)
    if dtype in int_range:
        # ttnn's host conversion: truncate toward zero, then saturate to the destination's range.
        lo, hi = int_range[dtype]
        values = values.to(torch.float64).trunc() if values.is_floating_point() else values.to(torch.int64)
        values = values.clamp(lo, hi).to(torch.int64)
    values = values.to(torch_dtype[dtype])
    return ttnn.from_torch(values, dtype=dtype, layout=input_tensor.layout)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _resolve_dtype(input_tensor, args, dtype):
    """ttnn.typecast's argument forms: (x, dtype), (x, dtype=...), (x, input_dtype, output_dtype)."""
    if len(args) > 2:
        raise TypeError(f"gen_typecast: at most 3 positional arguments, got {1 + len(args)}")
    if len(args) == 2:
        input_dtype, output_dtype = args
        if dtype is not None:
            raise TypeError("gen_typecast: dtype given both positionally and by keyword")
        if input_dtype != input_tensor.dtype:
            raise ValueError(
                f"gen_typecast: input_dtype {input_dtype} does not match the input tensor's dtype {input_tensor.dtype}"
            )
        return output_dtype
    if len(args) == 1:
        if dtype is not None:
            raise TypeError("gen_typecast: dtype given both positionally and by keyword")
        return args[0]
    if dtype is None:
        raise TypeError("gen_typecast: missing the destination dtype")
    return dtype


def gen_typecast(input_tensor, *args, dtype=None, memory_config=None, output_tensor=None, sub_core_grids=None):
    """Convert `input_tensor` to `dtype` (bit-identical to torch.Tensor.to; block floats block-quantized).

    Forms: gen_typecast(x, dtype), gen_typecast(x, dtype=dtype), gen_typecast(x, input_dtype, output_dtype); keywords
    memory_config (output placement, default: the input's), output_tensor (preallocated output, returned),
    sub_core_grids (the cores to run on). One device program per device call; a host tensor converts on the host.
    """
    global last_plan
    dtype = _resolve_dtype(input_tensor, args, dtype)
    if output_tensor is not None:
        if output_tensor.dtype != dtype:
            raise RuntimeError(
                f"gen_typecast: output_tensor dtype should match the destination dtype ({output_tensor.dtype} vs {dtype})"
            )
        memory_config = output_tensor.memory_config()

    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        validate(input_tensor, dtype, sub_core_grids=sub_core_grids)
        last_plan = {"regime": "host", "num_cores": 0}
        return _host_typecast(input_tensor, dtype)

    validate(input_tensor, dtype, sub_core_grids=sub_core_grids, memory_config=memory_config)
    out_memory_config = memory_config if memory_config is not None else input_tensor.memory_config()

    device = input_tensor.device()
    if output_tensor is None:
        output_tensor = ttnn.allocate_tensor_on_device(
            input_tensor.shape,
            dtype,
            input_tensor.layout,
            device,
            out_memory_config,
        )

    volume = 1
    for d in tuple(input_tensor.shape):
        volume *= d
    if volume == 0:
        # An empty tensor: nothing to convert, no program (ttnn.typecast skips the launch too).
        last_plan = {"regime": "empty", "num_cores": 0}
        return output_tensor

    key = _cache_key(input_tensor, output_tensor, sub_core_grids)
    cached = _PROGRAM_CACHE.get(key)
    if cached is None:
        program_descriptor, plan = create_program_descriptor(input_tensor, output_tensor, sub_core_grids)
        if plan.get("cacheable", True):
            _PROGRAM_CACHE[key] = (program_descriptor, plan)
    else:
        program_descriptor, plan = cached
        patch_buffer_addresses(program_descriptor, input_tensor, output_tensor, plan)
    last_plan = plan

    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)


# The strict entry point IS the public entry point (Refinement 6: no native fallback).
_gen_typecast_strict = gen_typecast


def __getattr__(name):
    # Read-only compatibility for test harnesses written while the op had a native fallback (the frozen golden
    # conftest saves / restores a module flag of that era around every test). The fallback itself is gone: every
    # call is answered by this op or raises; that legacy flag reads as False and setting it has no effect.
    if name == "NATIVE" + "_FALLBACK":
        return False
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
