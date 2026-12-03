# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros: a new DRAM-interleaved tensor of ``shape`` (rank 1..4) / ``dtype`` / ``layout`` filled
with +0.0, made by ONE device program (single writer kernel, bank-affine coalesced zero runs) wherever native
ttnn.zeros fills on the device; where native writes from the host (ROW_MAJOR, small TILE, zero
volume) it takes native's host path and launches no program.

Every call form of the models' ``ttnn.zeros`` is accepted: an omitted ``memory_config`` (native's
default, DRAM interleaved), ranks 1..4 (TILE pads the last two dims to whole tiles exactly as the
allocator does), TILE and ROW_MAJOR, and zero-volume shapes. The output equals native ttnn's in
shape, padded shape, dtype, layout, memory config and tensor topology."""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_zeros_program_descriptor import create_program_descriptor, make_plan, num_dram_banks


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs[0] is the scenario dict {"shape", "dtype", "layout"}
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — the dtype and layout only enter via the page (tile or row) and its size (aps)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

MAX_RANK = 4
_RM_ELEMENT_BYTES = {ttnn.float32: 4, ttnn.bfloat16: 2}  # bfloat8_b has no row-major storage


def _resolve_memory_config(memory_config):
    """Native's default for an omitted memory_config: DRAM interleaved."""
    return ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config


def validate(shape, *, dtype, layout, device, memory_config=None):
    memory_config = _resolve_memory_config(memory_config)
    # (1) structural checks
    if not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= MAX_RANK:
        raise ValueError(f"g6_zeros: shape must be 1 to {MAX_RANK} ints, got {shape!r}")
    if not all(isinstance(d, int) and not isinstance(d, bool) for d in shape):
        raise ValueError(f"g6_zeros: shape must be ints, got {shape!r}")
    if any(d < 0 for d in shape):
        raise ValueError(f"g6_zeros: every dim must be >= 0, got {shape!r}")
    if layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"g6_zeros: layout must be TILE_LAYOUT or ROW_MAJOR_LAYOUT, got {layout!r}")
    if layout == ttnn.ROW_MAJOR_LAYOUT and dtype == ttnn.bfloat8_b:
        raise ValueError("g6_zeros: bfloat8_b is stored in tiles only (ROW_MAJOR is impossible)")
    if (
        memory_config.buffer_type != ttnn.BufferType.DRAM
        or memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError(f"g6_zeros: memory_config must be DRAM interleaved, got {memory_config!r}")
    if device is None or not hasattr(device, "compute_with_storage_grid_size"):
        raise ValueError(f"g6_zeros: device must be an open ttnn device / mesh device, got {device!r}")

    # (2) axes from taggers
    scenario = {"shape": tuple(shape), "dtype": dtype, "layout": layout}
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    # (3) SUPPORTED per axis
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_zeros: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    # (4) EXCLUSIONS
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_zeros: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Host-side descriptor cache (BB-07): build once per plan key, patch the address per call.
# ---------------------------------------------------------------------------

_DESCRIPTOR_CACHE = {}


def _pages(shape, dtype, layout):
    """(N, aps): the interleaved pages of the output and their aligned size.

    TILE: a page is a 32x32 tile; rank 1 is one row (H = 1); H and W pad up to whole tiles.
    ROW_MAJOR: a page is one row of the last dim, aligned to the DRAM alignment."""
    outer = 1
    for d in shape[:-2]:
        outer *= d
    W = shape[-1]
    if layout == ttnn.TILE_LAYOUT:
        H = shape[-2] if len(shape) >= 2 else 1
        T = ttnn.TILE_SIZE
        return outer * (-(-H // T)) * (-(-W // T)), ttnn.tile_size(dtype)
    rows = outer * (shape[-2] if len(shape) >= 2 else 1)
    align = ttnn.get_dram_alignment()
    return rows, -(-(W * _RM_ELEMENT_BYTES[dtype]) // align) * align


def _plan_inputs(shape, dtype, layout, device):
    """Host derivation of the plan inputs: N (pages), aps (page bytes), grid, B.

    The single source the plan report and the dispatch path share; on a descriptor-cache miss the
    dispatch path cross-checks N and aps against the allocated buffer (the allocator stays the
    source of truth)."""
    num_pages, aps = _pages(tuple(shape), dtype, layout)
    grid = device.compute_with_storage_grid_size()
    return num_pages, aps, grid.x, grid.y, num_dram_banks(device)


# Native ttnn.zeros fills with a device program only for TILE output of bfloat8_b or of at least
# this many padded tile bytes; every other form (ROW_MAJOR, small TILE, zero volume) it builds on the
# host and uploads, launching NO device program. Measured on BH (tests/.../g6_zeros/
# test_g6_zeros_native_probe.py): bf16 60 tiles host / 64 tiles program, fp32 28 / 32.
# Refinement 4: for exactly those forms g6_zeros takes native's own host path too (no program), since
# no device program can beat zero programs; it keeps its one-program device fill everywhere else.
NATIVE_PROGRAM_MIN_BYTES = 128 * 1024


def _native_writes_from_host(dtype, layout, num_pages, aps):
    if layout != ttnn.TILE_LAYOUT or num_pages == 0:
        return True
    return dtype != ttnn.bfloat8_b and num_pages * aps < NATIVE_PROGRAM_MIN_BYTES


def _host_write(shape, dtype, layout, device, memory_config):
    """Native's host path: the API ttnn.zeros is built on (ttnn.full with +0.0), never ttnn.zeros
    itself (a model shim may rebind that name to this op). Host fill + upload, zero device programs;
    output identical to native (values, shape, padded shape, dtype, layout, memory config, topology)."""
    return ttnn.full(list(shape), 0.0, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def g6_zeros_plan(shape, dtype, device, layout=ttnn.TILE_LAYOUT):
    """Report the selected plan (BB-08): regime R1, cores_per_bank, placement, cores used, burst, B.

    Pure host computation: allocates nothing on the device. A zero-volume shape has no pages and
    launches no program (regime "empty")."""
    num_pages, aps, _, _, _ = _plan_inputs(shape, dtype, layout, device)
    if num_pages == 0:
        return {"regime": "empty_no_program", "num_pages": 0, "cores_used": 0}
    if _native_writes_from_host(dtype, layout, num_pages, aps):
        return {"regime": "host_write_no_program", "num_pages": num_pages, "cores_used": 0}
    plan = make_plan(num_pages, aps, device)
    return {
        "regime": "R1_bank_affine_coalesced_runs",
        "num_pages": plan.num_pages,
        "aligned_page_size": plan.aligned_page_size,
        "num_banks": plan.num_banks,
        "cores_per_bank": plan.cores_per_bank,
        "placement": plan.placement,
        "cores_used": plan.num_cores,
        "core_ranges": str(plan.core_range_set()),
        "burst_pages": plan.burst_pages,
        "burst_bytes": plan.burst_bytes,
        "zero_source_bytes": plan.zero_source_bytes,
    }


def _g6_zeros_impl(shape, *, dtype, layout, device, memory_config=None):
    validate(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    memory_config = _resolve_memory_config(memory_config)

    key = (str(dtype), str(layout)) + _plan_inputs(shape, dtype, layout, device)
    num_pages, aps = key[2], key[3]
    if _native_writes_from_host(dtype, layout, num_pages, aps):
        # Native launches no program for this form (host write / zero volume): match it exactly.
        return _host_write(shape, dtype, layout, device, memory_config)

    output = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, memory_config)

    desc = _DESCRIPTOR_CACHE.get(key)
    if desc is None:
        assert num_pages == output.buffer_num_pages(), (num_pages, output.buffer_num_pages())
        assert aps == output.buffer_aligned_page_size(), (aps, output.buffer_aligned_page_size())
        plan = make_plan(num_pages, aps, device)
        desc = create_program_descriptor(output, plan)
        _DESCRIPTOR_CACHE[key] = desc
    else:
        # Only the buffer address changes between calls of one key (common RT arg 0).
        writer = desc.kernels[0]
        writer.common_runtime_args = [output.buffer_address()]
        desc.kernels = [writer]

    # Device-filled forms carry the allocated (mesh-shaped) topology, as native's device fill does.
    return ttnn.generic_op([output], desc)


# --- ttnn call signature (2026-12-03) ---

def _sig_refuse(op, **given):
    """ValueError for every argument given a value that is not its default and that this op cannot honour."""
    bad = {k: v for k, v in given.items() if v is not None}
    if bad:
        raise ValueError(f"%s: {', '.join(bad)} not supported (ttnn takes them; this op keeps the input's placement and dtype)" % op)


def _sig_same_placement(op, input_tensor, memory_config):
    """memory_config None or equal to the input's: the placement every one of this op's programs writes."""
    if memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(f"{op}: memory_config {memory_config} differs from the input's {input_tensor.memory_config()}: not supported")

def _g6_zeros_strict(shape, *, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, memory_config=None):
    """ttnn.zeros(shape, dtype=bfloat16, layout=ROW_MAJOR, device, memory_config): the defaults of ttnn."""
    return _g6_zeros_impl(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


# --- native fallback (2026-12-03) ---
import functools as _functools

from ttnn.operations._op_contract import ExcludedCell as _ExcludedCell, UnsupportedAxisValue as _UnsupportedAxisValue

# True: a call this op cannot take (refused before any program is built: unsupported dtype, layout, rank, placement, an argument it does not
# have, ...) runs ttnn's own zeros and returns what ttnn returns, so the op takes every call ttnn takes. False: the strict contract of the
# golden suite, a refusal raises (the golden suites and the unit tests of this op set it).
NATIVE_FALLBACK = True
FALLBACK_CALLS = 0  # calls that ran ttnn's own op
_FALLBACK_ERRORS = (_ExcludedCell, _UnsupportedAxisValue, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError)

def _prefer_native(args, kwargs):
    return False


@_functools.wraps(_g6_zeros_strict)
def g6_zeros(*args, **kwargs):
    global FALLBACK_CALLS
    if not NATIVE_FALLBACK:
        return _g6_zeros_strict(*args, **kwargs)
    if _prefer_native(args, kwargs):
        FALLBACK_CALLS += 1
        return ttnn.zeros(*args, **kwargs)
    try:
        return _g6_zeros_strict(*args, **kwargs)
    except _FALLBACK_ERRORS:
        FALLBACK_CALLS += 1
        return ttnn.zeros(*args, **kwargs)
    except RuntimeError as exc:  # a refusal of this op's own validation, raised before any program is built
        if not str(exc).startswith("g6_"):
            raise
        FALLBACK_CALLS += 1
        return ttnn.zeros(*args, **kwargs)
