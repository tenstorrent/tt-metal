# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros: the ttnn.zeros call (shape, dtype=None, layout=None, device=None, memory_config=None), answered by this op
alone for every call form native takes (no fallback to ttnn.zeros).

Where native ttnn.zeros fills on the device -- an interleaved (DRAM or L1) TILE tensor of bfloat8_b with
non-zero volume, or of float32 / bfloat16 with at least 128 KiB of padded tile bytes -- g6_zeros runs ONE device
program (single writer kernel, bank-affine coalesced zero runs). Every other form native builds on the host and
uploads, launching no program (ROW_MAJOR, integer dtypes, bfloat4_b, small TILE, zero volume, sharded placement,
or no device: a host tensor); g6_zeros takes that same host path, so the output equals native's in values, shape,
padded shape, dtype, layout, memory config and tensor topology. Any rank (0 and above) and any shape form (list,
tuple, torch.Size, ttnn.Shape) is accepted."""

from __future__ import annotations

import torch
import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_zeros_program_descriptor import create_program_descriptor, make_plan, num_banks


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
    # Every dtype ttnn.zeros documents. float32 / bfloat16 / bfloat8_b may be filled by the device program;
    # the integer dtypes and bfloat4_b are always written from the host, as native does.
    "dtype": [
        ttnn.float32,
        ttnn.bfloat16,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int8,
        ttnn.int32,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_RM_ELEMENT_BYTES = {  # ROW_MAJOR element sizes (plan report only: every ROW_MAJOR form is a host write)
    ttnn.float32: 4,
    ttnn.bfloat16: 2,
    ttnn.uint8: 1,
    ttnn.uint16: 2,
    ttnn.uint32: 4,
    ttnn.int8: 1,
    ttnn.int32: 4,
}
_BLOCK_FLOAT = (ttnn.bfloat8_b, ttnn.bfloat4_b)  # stored in tiles only

# native's defaults for an omitted argument
DEFAULT_DTYPE = ttnn.bfloat16
DEFAULT_LAYOUT = ttnn.ROW_MAJOR_LAYOUT


def _resolve_memory_config(memory_config):
    """Native's default for an omitted memory_config: DRAM interleaved."""
    return ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config


def _as_dims(shape):
    """The shape as a tuple of ints: list, tuple, torch.Size and ttnn.Shape are all accepted."""
    if isinstance(shape, (int, str, bytes)) or not hasattr(shape, "__iter__"):
        raise TypeError(f"g6_zeros: shape must be a sequence of ints, got {shape!r}")
    dims = tuple(shape)
    if not all(isinstance(d, int) and not isinstance(d, bool) for d in dims):
        raise TypeError(f"g6_zeros: shape must be ints, got {shape!r}")
    return dims


def validate(shape, *, dtype, layout, device, memory_config=None):
    memory_config = _resolve_memory_config(memory_config)
    # (1) structural checks
    shape = _as_dims(shape)
    if any(d < 0 for d in shape):
        raise ValueError(f"g6_zeros: every dim must be >= 0, got {shape!r}")
    if layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"g6_zeros: layout must be TILE_LAYOUT or ROW_MAJOR_LAYOUT, got {layout!r}")
    if layout == ttnn.ROW_MAJOR_LAYOUT and dtype in _BLOCK_FLOAT:
        raise ValueError(f"g6_zeros: {dtype} is stored in tiles only (ROW_MAJOR is impossible)")
    if not isinstance(memory_config, ttnn.MemoryConfig):
        raise ValueError(f"g6_zeros: memory_config must be a ttnn.MemoryConfig, got {memory_config!r}")
    if device is not None and not hasattr(device, "compute_with_storage_grid_size"):
        raise ValueError(f"g6_zeros: device must be None (host tensor) or an open ttnn device, got {device!r}")

    # (2) axes from taggers
    scenario = {"shape": shape, "dtype": dtype, "layout": layout}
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


def _pages(shape, dtype, layout, buffer_type=ttnn.BufferType.DRAM):
    """(N, aps): the interleaved pages of the output and their aligned size.

    TILE: a page is a 32x32 tile; rank 0 is one element and rank 1 one row (H = 1); H and W pad up to whole
    tiles. ROW_MAJOR: a page is one row of the last dim, aligned to the buffer type's alignment."""
    shape = tuple(shape)
    outer = 1
    for d in shape[:-2]:
        outer *= d
    W = shape[-1] if len(shape) >= 1 else 1
    H = shape[-2] if len(shape) >= 2 else 1
    if layout == ttnn.TILE_LAYOUT:
        T = ttnn.TILE_SIZE
        return outer * (-(-H // T)) * (-(-W // T)), ttnn.tile_size(dtype)
    align = ttnn.get_dram_alignment() if buffer_type == ttnn.BufferType.DRAM else ttnn.get_l1_alignment()
    return outer * H, -(-(W * _RM_ELEMENT_BYTES[dtype]) // align) * align


def _plan_inputs(shape, dtype, layout, device, buffer_type=ttnn.BufferType.DRAM):
    """Host derivation of the plan inputs: N (pages), aps (page bytes), grid, B.

    The single source the plan report and the dispatch path share; on a descriptor-cache miss the
    dispatch path cross-checks N and aps against the allocated buffer (the allocator stays the
    source of truth)."""
    num_pages, aps = _pages(tuple(shape), dtype, layout, buffer_type)
    grid = device.compute_with_storage_grid_size()
    return num_pages, aps, grid.x, grid.y, num_banks(device, buffer_type)


# Native ttnn.zeros fills with a device program only for an interleaved (DRAM or L1) TILE output of bfloat8_b
# with non-zero volume, or of float32 / bfloat16 with at least this many padded tile bytes; every other form
# (ROW_MAJOR, integer dtypes, bfloat4_b, small TILE, zero volume, sharded, no device) it builds on the host and
# uploads, launching NO device program. Measured on BH (tests/.../g6_zeros/test_g6_zeros_native_probe.py and
# the Refinement 5 probes): bf16 60 tiles host / 64 tiles program, fp32 28 / 32, the same in L1; int32 / uint32
# / uint16 / bfloat4_b and every sharded placement host at any size.
# Refinement 4: for exactly those forms g6_zeros takes native's own host path too (no program), since
# no device program can beat zero programs; it keeps its one-program device fill everywhere else.
NATIVE_PROGRAM_MIN_BYTES = 128 * 1024
_DEVICE_FILL_DTYPES = (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b)


def _native_writes_from_host(dtype, layout, num_pages, aps, memory_config=None, device=True):
    if device is None or layout != ttnn.TILE_LAYOUT or num_pages == 0 or dtype not in _DEVICE_FILL_DTYPES:
        return True
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return True
    return dtype != ttnn.bfloat8_b and num_pages * aps < NATIVE_PROGRAM_MIN_BYTES


def _host_write(shape, dtype, layout, device, memory_config):
    """Native's host path: the API ttnn.zeros is built on (ttnn.full with +0.0). Host fill (+ upload when a
    device is given), zero device programs; output identical to native (values, shape, padded shape, dtype,
    layout, memory config, topology). memory_config is passed as the caller gave it (None included)."""
    return ttnn.from_torch(
        torch.zeros([int(d) for d in shape], dtype=torch.float32),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )


def g6_zeros_plan(shape, dtype, device, layout=ttnn.TILE_LAYOUT, memory_config=None):
    """Report the selected plan (BB-08): regime R1, cores_per_bank, placement, cores used, burst, B.

    Pure host computation: allocates nothing on the device. A zero-volume shape has no pages and
    launches no program (regime "empty")."""
    mc = _resolve_memory_config(memory_config)
    num_pages, aps, _, _, _ = _plan_inputs(_as_dims(shape), dtype, layout, device, mc.buffer_type)
    if num_pages == 0:
        return {"regime": "empty_no_program", "num_pages": 0, "cores_used": 0}
    if _native_writes_from_host(dtype, layout, num_pages, aps, mc, device):
        return {"regime": "host_write_no_program", "num_pages": num_pages, "cores_used": 0}
    plan = make_plan(num_pages, aps, device, buffer_type=mc.buffer_type)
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


def g6_zeros(shape, dtype=None, layout=None, device=None, memory_config=None):
    """The ttnn.zeros signature (shape, dtype=None, layout=None, device=None, memory_config=None): native's signature and defaults
    (bfloat16, ROW_MAJOR, host tensor when no device, DRAM interleaved when no memory_config)."""
    dims = _as_dims(shape)
    dtype = DEFAULT_DTYPE if dtype is None else dtype
    layout = DEFAULT_LAYOUT if layout is None else layout
    validate(dims, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    mc = _resolve_memory_config(memory_config)

    if device is None:
        return _host_write(dims, dtype, layout, None, memory_config)
    key = (str(dtype), str(layout), str(mc.buffer_type)) + _plan_inputs(dims, dtype, layout, device, mc.buffer_type)
    num_pages, aps = key[3], key[4]
    if _native_writes_from_host(dtype, layout, num_pages, aps, mc, device):
        # Native launches no program for this form (host write / zero volume / sharded): match it exactly.
        return _host_write(dims, dtype, layout, device, memory_config)

    output = ttnn.allocate_tensor_on_device(ttnn.Shape(list(dims)), dtype, layout, device, mc)

    desc = _DESCRIPTOR_CACHE.get(key)
    if desc is None:
        assert num_pages == output.buffer_num_pages(), (num_pages, output.buffer_num_pages())
        assert aps == output.buffer_aligned_page_size(), (aps, output.buffer_aligned_page_size())
        plan = make_plan(num_pages, aps, device, buffer_type=mc.buffer_type)
        desc = create_program_descriptor(output, plan)
        _DESCRIPTOR_CACHE[key] = desc
    else:
        # Only the buffer address changes between calls of one key (common RT arg 0).
        writer = desc.kernels[0]
        writer.common_runtime_args = [output.buffer_address()]
        desc.kernels = [writer]

    # Device-filled forms carry the allocated (mesh-shaped) topology, as native's device fill does.
    return ttnn.generic_op([output], desc)


# There is no native fallback: g6_zeros above answers every call itself or raises. This constant is inert; it
# remains only because eval/golden_tests/g6_zeros/conftest.py (read-only to this run) still saves and restores it
# in an autouse fixture. Delete it together with that fixture.
NATIVE_FALLBACK = False
