# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros: the ttnn.zeros call (shape, dtype=None, layout=None, device=None, memory_config=None), answered by this op
alone for every call form native takes (no fallback to ttnn.zeros).

Every call with a device and non-zero volume runs ONE device program of this op (single writer kernel): every
byte of a zero tensor is zero for every dtype and layout, so the writer only needs the page count and page size.
Interleaved (DRAM or L1) outputs use the bank-affine coalesced runs (R1); sharded outputs (height / width /
block, L1 or DRAM) write one contiguous run per shard through the sharded TensorAccessor. Nothing is ever
created on the host and uploaded (Refinement 7). Zero volume allocates and launches nothing. Without a device
the call returns a host tensor (nothing is written to a device). The output equals native's in values, shape,
padded shape, dtype, layout, memory config and tensor topology. Any rank (0 and above) and any shape form (list,
tuple, torch.Size, ttnn.Shape) is accepted."""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_zeros_program_descriptor import create_program_descriptor, make_plan, make_sharded_plan, num_banks
from .g6_zeros_sub_devices import allowed_writer_cores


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
    # Every dtype ttnn.zeros documents; every one is filled by the device program (all bytes zero).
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

_RM_ELEMENT_BYTES = {  # ROW_MAJOR element sizes (the ROW_MAJOR page is a row of these)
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


def _plan_inputs(shape, dtype, layout, device, memory_config):
    """Host derivation of the plan inputs: N (pages), aps (page bytes), grid, B.

    The single source the plan report and the dispatch path share; on a descriptor-cache miss the
    dispatch path cross-checks N and aps against the allocated buffer (the allocator stays the
    source of truth)."""
    buffer_type = memory_config.buffer_type
    num_pages, aps = _pages(tuple(shape), dtype, layout, buffer_type)
    if _is_sharded(memory_config) and num_pages:
        Hp, Wp, sr, sc = _shard_geometry(shape, layout, memory_config)
        num_pages = Hp * Wp
        if layout == ttnn.ROW_MAJOR_LAYOUT:  # sharded ROW_MAJOR page: one row of the shard width
            align = ttnn.get_dram_alignment() if buffer_type == ttnn.BufferType.DRAM else ttnn.get_l1_alignment()
            aps = -(-(memory_config.shard_spec.shape[1] * _RM_ELEMENT_BYTES[dtype]) // align) * align
    grid = device.compute_with_storage_grid_size()
    return num_pages, aps, grid.x, grid.y, num_banks(device, buffer_type)


# Native ttnn.zeros fills with a device program only for an interleaved (DRAM or L1) TILE output of bfloat8_b
# with non-zero volume, or of float32 / bfloat16 with at least this many padded tile bytes; every other form
# native builds on the host and uploads, and that tensor carries a 1-D replicate topology (MeshShape([1])) where a
# device allocation carries the device's mesh-shaped one. Measured on BH (test_g6_zeros_native_probe.py and the
# Refinement 5 probes): bf16 60 tiles host / 64 tiles program, fp32 28 / 32, the same in L1; integer dtypes,
# bfloat4_b and every sharded placement host at any size.
# Refinement 7: g6_zeros fills every one of those forms with its own device program too (no host write); this
# gate now only decides which topology (host metadata) the output carries, so it equals native's.
NATIVE_PROGRAM_MIN_BYTES = 128 * 1024
_NATIVE_DEVICE_FILL_DTYPES = (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b)


def _native_topology_is_1d(dtype, layout, num_pages, aps, memory_config):
    if layout != ttnn.TILE_LAYOUT or num_pages == 0 or dtype not in _NATIVE_DEVICE_FILL_DTYPES:
        return True
    if memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return True
    return dtype != ttnn.bfloat8_b and num_pages * aps < NATIVE_PROGRAM_MIN_BYTES


def _is_sharded(memory_config):
    return memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def _shard_geometry(shape, layout, memory_config):
    """(Hp, Wp, sr, sc): the 2-D page grid of the tensor and the extent of one shard in pages.

    TILE: page = one 32x32 tile, physical height = outer * H rounded up to whole tiles. ROW_MAJOR: page = one
    row of the shard width (a whole row when height sharded)."""
    shape = tuple(shape)
    outer = 1
    for d in shape[:-2]:
        outer *= d
    W = shape[-1] if len(shape) >= 1 else 1
    H = shape[-2] if len(shape) >= 2 else 1
    sh, sw = memory_config.shard_spec.shape
    if layout == ttnn.TILE_LAYOUT:
        T = ttnn.TILE_SIZE
        return outer * (-(-H // T)), -(-W // T), sh // T, sw // T
    return outer * H, -(-W // sw), sh, 1


def g6_zeros_plan(shape, dtype, device, layout=ttnn.TILE_LAYOUT, memory_config=None):
    """Report the selected plan (BB-08): regime R1, cores_per_bank, placement, cores used, burst, B.

    Pure host computation: allocates nothing on the device. A zero-volume shape has no pages and
    launches no program (regime "empty")."""
    mc = _resolve_memory_config(memory_config)
    num_pages, aps, _, _, _ = _plan_inputs(_as_dims(shape), dtype, layout, device, mc)
    if num_pages == 0:
        return {"regime": "empty_no_program", "num_pages": 0, "cores_used": 0}
    allowed = allowed_writer_cores(device)
    if _is_sharded(mc):
        plan = make_sharded_plan(
            _shard_geometry(_as_dims(shape), layout, mc), num_pages, aps, mc, device, allowed_cores=allowed
        )
        return {
            "regime": "sharded_shard_runs",
            "num_pages": plan.num_pages,
            "aligned_page_size": plan.aligned_page_size,
            "num_shards": len(plan.shard_first_pages),
            "pages_per_shard": plan.pages_per_shard,
            "cores_used": plan.num_cores,
            "core_ranges": str(plan.core_range_set()),
            "burst_bytes": plan.burst_bytes,
            "zero_source_bytes": plan.zero_source_bytes,
        }
    plan = make_plan(num_pages, aps, device, buffer_type=mc.buffer_type, allowed_cores=allowed)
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


# Per-call fast path (Refinement 7: keep host time per call as low as the device program allows). A call whose
# raw arguments were validated and planned before reuses that entry: no validate(), no plan derivation, no
# ttnn.Shape / topology construction -- only allocate, stamp the cached topology, patch the address, dispatch.
# Key: the raw arguments (element types included, so a bool dim never aliases a validated int dim), the device, and
# the writer cores a loaded sub-device manager allows (None without one, Refinement 8).
_CALL_CACHE = {}


def _call_key(shape, dtype, layout, device, memory_config, allowed):
    try:
        dims = tuple(shape)
        key = (dims, tuple(map(type, dims)), dtype, layout, id(device), memory_config, allowed)
        hash(key)
        return key
    except TypeError:
        return None  # unhashable argument: take the full path every time


def _build_entry(shape, dtype, layout, device, memory_config, allowed=None):
    """Full path: validate, derive the plan inputs, and return the call entry
    [ttnn_shape, dtype, layout, mc, topology_1d_or_None, descriptor_or_None, writer_or_None, plan_key]."""
    dims = _as_dims(shape)
    dtype = DEFAULT_DTYPE if dtype is None else dtype
    layout = DEFAULT_LAYOUT if layout is None else layout
    validate(dims, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    mc = _resolve_memory_config(memory_config)
    key = (str(dtype), str(layout), str(mc)) + _plan_inputs(dims, dtype, layout, device, mc)
    if allowed is not None:  # one sub-device's cores (Refinement 8); without a manager the key is unchanged
        key += (allowed,)
    topology = None
    if _native_topology_is_1d(dtype, layout, key[3], key[4], mc):
        topology = _1d_topology(device)
    return [ttnn.Shape(list(dims)), dtype, layout, mc, topology, None, None, key, dims]


_TOPOLOGY_1D = {}


def _1d_topology(device):
    """Native's host-upload topology: 1-D replicate over the device's mesh coordinates (host metadata only)."""
    topology = _TOPOLOGY_1D.get(id(device))
    if topology is None:
        topology = _TOPOLOGY_1D[id(device)] = _make_1d_topology(device)
    return topology


def _make_1d_topology(device):
    probe = ttnn.allocate_tensor_on_device(ttnn.Shape([1]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device)
    coords = list(probe.tensor_topology().mesh_coords())
    ttnn.deallocate(probe)
    return ttnn.TensorTopology(ttnn.MeshShape([len(coords)]), [ttnn.PlacementReplicate()], coords)


def g6_zeros(shape, dtype=None, layout=None, device=None, memory_config=None):
    """The ttnn.zeros signature (shape, dtype=None, layout=None, device=None, memory_config=None): native's signature and defaults
    (bfloat16, ROW_MAJOR, host tensor when no device, DRAM interleaved when no memory_config)."""
    if device is None:
        dims = _as_dims(shape)
        dtype = DEFAULT_DTYPE if dtype is None else dtype
        layout = DEFAULT_LAYOUT if layout is None else layout
        validate(dims, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
        # No device: the host tensor native returns (nothing is written to a device).
        import torch  # host-only path: the one host-built result allowed (no device, nothing uploaded)

        return ttnn.from_torch(torch.zeros([int(d) for d in dims], dtype=torch.float32), dtype=dtype, layout=layout)

    # A loaded sub-device manager confines the program to ONE sub-device (Refinement 8); None = the whole grid.
    allowed = allowed_writer_cores(device)
    call_key = _call_key(shape, dtype, layout, device, memory_config, allowed)
    entry = _CALL_CACHE.get(call_key) if call_key is not None else None
    if entry is None:
        entry = _build_entry(shape, dtype, layout, device, memory_config, allowed)
        if call_key is not None:
            _CALL_CACHE[call_key] = entry
    ttnn_shape, dtype, layout, mc, topology, desc, writer = entry[:7]

    output = ttnn.allocate_tensor_on_device(ttnn_shape, dtype, layout, device, mc)
    if topology is not None:
        output.update_tensor_topology(topology)

    if desc is None:
        num_pages = output.buffer_num_pages()
        if num_pages == 0:
            return output  # zero volume: nothing to write, no program (as native)
        key, dims = entry[7], entry[8]
        desc = _DESCRIPTOR_CACHE.get(key)
        if desc is None:
            aps = output.buffer_aligned_page_size()
            assert num_pages == key[3], (key[3], num_pages)
            assert aps == key[4], (key[4], aps)
            if _is_sharded(mc):
                plan = make_sharded_plan(
                    _shard_geometry(dims, layout, mc), num_pages, aps, mc, device, allowed_cores=allowed
                )
            else:
                plan = make_plan(num_pages, aps, device, buffer_type=mc.buffer_type, allowed_cores=allowed)
            desc = create_program_descriptor(output, plan)
            _DESCRIPTOR_CACHE[key] = desc
        writer = desc.kernels[0]
        entry[5], entry[6] = desc, writer

    # Only the buffer address changes between calls of one key (common RT arg 0).
    writer.common_runtime_args = [output.buffer_address()]
    desc.kernels = [writer]
    return ttnn.generic_op([output], desc)


# There is no native fallback: g6_zeros above answers every call itself or raises. This constant is inert; it
# remains only because eval/golden_tests/g6_zeros/conftest.py (read-only to this run) still saves and restores it
# in an autouse fixture. Delete it together with that fixture.
NATIVE_FALLBACK = False
