# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_concat: what ttnn.concat returns for (tensors, dim, groups=...) on device tensors in one program, bit for bit.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() gate the
call; the entry point dispatches exactly one generic_op. Calls the production regimes take (rank 3-4,
interleaved, bf16/fp32/bfloat8_b, ...: _takes_page_regimes) run page_copy / row_gather / page_push
(g6_concat_program_descriptor.py); every other call ttnn.concat takes runs the assemble regime
(g6_concat_assemble.py). No call runs a native ttnn op.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import g6_concat_assemble as assemble
from . import g6_concat_program_descriptor as program_descriptor
from .g6_concat_program_descriptor import K_MAX, TILE_DIM, build_plan, build_program, canonical_dim


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — `inputs` is the scenario dict of eval/golden_tests/g6_concat/axes.py:
#    {"shapes", "dim", "dtype", "layout", "input_buffers", "memory_config"}.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs["dtype"]


def tag_layout(inputs, axes):
    return inputs["layout"]


def tag_concat_dim(inputs, axes):
    rank = len(inputs["shapes"][0])
    d = canonical_dim(inputs["dim"], rank)
    if d == rank - 1:
        return "w"
    if d == rank - 2:
        return "h"
    return "outer"


def tag_alignment(inputs, axes):
    shapes = [([1] + list(s)) if len(s) == 1 else list(s) for s in inputs["shapes"]]
    if any(s[-1] % TILE_DIM != 0 for s in shapes):
        return "w_non_aligned"
    if any(s[-2] % TILE_DIM != 0 for s in shapes):
        return "h_non_aligned"
    return "tile_aligned"


def tag_input_buffer(inputs, axes):
    buffers = set(inputs["input_buffers"])
    if buffers == {"dram"}:
        return "dram"
    if buffers == {"l1"}:
        return "l1"
    return "mixed"


def tag_output_buffer(inputs, axes):
    return "l1" if inputs["memory_config"] == "l1" else "dram"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "concat_dim": tag_concat_dim,
    "alignment": tag_alignment,
    "input_buffer": tag_input_buffer,
    "output_buffer": tag_output_buffer,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.int32, ttnn.uint32, ttnn.uint8],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "concat_dim": ["outer", "h", "w"],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
    "input_buffer": ["dram", "l1", "mixed"],
    "output_buffer": ["dram", "l1"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # None. bfloat8_b row joins and row-major last-dim joins (the deferred row_gather_bfp8 /
    # stick_gather_row_major regimes of op_design.md) run the assemble regime.
]


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _buffer_name(buffer_type):
    return "l1" if buffer_type == ttnn.BufferType.L1 else "dram"


def scenario_of_call(tensors, dim=0, *, memory_config=None):
    """The golden scenario dict of a call (same construction as axes.py:scenario_of_call)."""
    out_l1 = memory_config is not None and memory_config.buffer_type == ttnn.BufferType.L1
    return {
        "shapes": [list(t.shape) for t in tensors],
        "dim": dim,
        "dtype": tensors[0].dtype,
        "layout": tensors[0].layout,
        "input_buffers": [_buffer_name(t.memory_config().buffer_type) for t in tensors],
        "memory_config": "l1" if out_l1 else None,
    }


MAX_RANK = 8
_GROUPS_DIM_ERROR = "g6_concat: groups > 1 joins along the last dim only"


def _canonical_groups(groups):
    """ttnn refuses groups <= 0; None and 1 are a plain concat."""
    if groups is None:
        return 1
    if groups <= 0:
        raise RuntimeError(f"g6_concat: groups must be greater than 0, got {groups}")
    return int(groups)


def _validate_structure(tensors, dim, memory_config, groups=1):
    if not isinstance(tensors, (list, tuple)) or len(tensors) == 0:
        raise ValueError("g6_concat: tensors must be a non-empty list of device tensors")
    for t in tensors:
        if not isinstance(t, ttnn.Tensor) or not ttnn.is_tensor_storage_on_device(t):
            raise ValueError("g6_concat: every input must be a ttnn.Tensor on device")
    shapes = [list(t.shape) for t in tensors]
    rank = len(shapes[0])
    if not 1 <= rank <= MAX_RANK:
        raise ValueError(f"g6_concat: rank must be 1..{MAX_RANK}, got {rank}")
    if any(len(s) != rank for s in shapes):
        raise ValueError(f"g6_concat: inputs differ in rank: {shapes}")
    if any(t.dtype != tensors[0].dtype for t in tensors):
        raise ValueError("g6_concat: inputs differ in dtype")
    if any(t.layout != tensors[0].layout for t in tensors):
        raise ValueError("g6_concat: inputs differ in layout")
    if tensors[0].layout == ttnn.TILE_LAYOUT and any(list(t.tile.tile_shape) != [TILE_DIM, TILE_DIM] for t in tensors):
        raise ValueError("g6_concat: TILE inputs must use 32x32 tiles")
    if tensors[0].dtype not in assemble.ELEM_BYTES:
        raise ValueError(f"g6_concat: dtype {tensors[0].dtype} is not supported")
    if not isinstance(dim, int) or not -rank <= dim < rank:
        raise ValueError(f"g6_concat: dim {dim} outside [{-rank}, {rank - 1}]")
    d = canonical_dim(dim, rank)
    for s in shapes:
        if any(s[i] != shapes[0][i] for i in range(rank) if i != d):
            raise ValueError(f"g6_concat: sizes differ outside dim {d}: {shapes}")
    groups = _canonical_groups(groups)
    if groups > 1:
        if any(
            t.memory_config().is_sharded() and t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in tensors
        ):
            raise RuntimeError("g6_concat: Groups > 1 is not supported for DRAM-sharded concat")
        if len(tensors) != 2:
            raise ValueError("g6_concat: groups > 1 takes exactly two inputs")
        if d != rank - 1:
            raise ValueError(_GROUPS_DIM_ERROR)
        if any(s[-1] % groups for s in shapes):
            raise ValueError(f"g6_concat: every last dim must divide into {groups} groups: {shapes}")


def validate(tensors, dim=0, *, memory_config=None, groups=1):
    _validate_structure(tensors, dim, memory_config, groups)

    scenario = scenario_of_call(tensors, dim, memory_config=memory_config)
    axes = {}
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger(scenario, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_concat: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_concat: unsupported combination (refinement candidate): {exc}")

    # ttnn.concat returns bfloat16, not bfloat8_b, for a plain bfloat8_b join along one of the two tile
    # dims where some input's extent is not a tile multiple (it re-tiles through bfloat16). This op keeps
    # the input dtype on every path, so it refuses that call rather than return another dtype.
    rank = len(tensors[0].shape)
    d = canonical_dim(dim, rank)
    if (
        tensors[0].dtype == ttnn.bfloat8_b
        and _canonical_groups(groups) == 1
        and rank >= 2
        and d >= rank - 2
        and any(t.shape[d] % TILE_DIM for t in tensors)
    ):
        raise ExcludedCell("g6_concat: bfloat8_b join off the tile grid (ttnn.concat returns bfloat16 there)")


# The production regimes (page_copy, page_copy_row_major, row_gather, page_push) take exactly the calls
# this op took before the assemble regime existed; every program they build stays as it was.
_PAGE_REGIME_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b)


def _takes_page_regimes(tensors, d, memory_config, groups, sub_core_grids):
    rank = len(tensors[0].shape)
    if rank not in (3, 4) or groups != 1 or sub_core_grids is not None or len(tensors) > K_MAX:
        return False
    if tensors[0].dtype not in _PAGE_REGIME_DTYPES:
        return False
    if any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in tensors):
        return False
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    shapes = [list(t.shape) for t in tensors]
    if any(size == 0 for s in shapes for size in s):
        return False
    if any(s[-1] % TILE_DIM != 0 for s in shapes):
        return False
    if tensors[0].layout == ttnn.ROW_MAJOR_LAYOUT and d == rank - 1:
        return False
    if tensors[0].dtype == ttnn.bfloat8_b and d == rank - 2 and any(s[-2] % TILE_DIM != 0 for s in shapes):
        return False
    return True


# ---------------------------------------------------------------------------
# Program cache (BB-07): one plan + descriptor per key; a hit only rewrites buffer addresses.
# ---------------------------------------------------------------------------

_PROGRAM_CACHE = {}


def _aliasing(tensors):
    """For each input, the index of the first input backed by the same buffer (concat([x, x]) and concat([a, b]) get programs of their own,
    as ttnn.concat's cache does: an input table frozen from one pattern must not serve the other)."""
    addresses = [t.buffer_address() for t in tensors]
    return tuple(addresses.index(a) for a in addresses)


def _cache_key(tensors, d, output_memory_config, device):
    grid = device.compute_with_storage_grid_size()
    return (
        "g6_concat",
        _aliasing(tensors),
        device.id(),
        tuple(tuple(t.shape) for t in tensors),
        d,
        str(tensors[0].dtype),
        str(tensors[0].layout),
        tuple(str(t.memory_config().buffer_type) for t in tensors),
        str(output_memory_config.buffer_type),
        str(output_memory_config.memory_layout),
        (grid.x, grid.y),
        program_descriptor.blocking_knobs(),
    )


def _output_memory_config(memory_config):
    return memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG


def _cached_plan(tensors, d, output_memory_config, device):
    key = _cache_key(tensors, d, output_memory_config, device)
    entry = _PROGRAM_CACHE.get(key)
    plan = entry.plan if entry is not None else build_plan(tensors, d, output_memory_config, device)
    return key, entry, plan


def g6_concat_plan(tensors, dim=0, *, memory_config=None, groups=1, sub_core_grids=None):
    """The plan a call selects (regime, cores, block, CB bytes, per-core role); dispatches nothing."""
    validate(tensors, dim, memory_config=memory_config, groups=groups)
    d = canonical_dim(dim, len(tensors[0].shape))
    groups = _canonical_groups(groups)
    if _takes_page_regimes(tensors, d, memory_config, groups, sub_core_grids):
        _, _, plan = _cached_plan(list(tensors), d, _output_memory_config(memory_config), tensors[0].device())
        return plan.report()
    output = _allocate_output(tensors, d, memory_config)
    live = [t for t in tensors if math.prod(t.shape) > 0]
    plan = assemble.build_assemble_plan(
        live, list(output.shape), d, groups, output, sub_core_grids, tensors[0].device()
    )
    output.deallocate()
    return plan.report()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _out_shape(tensors, d):
    out = list(tensors[0].shape)
    out[d] = sum(t.shape[d] for t in tensors)
    return out


def _allocate_output(tensors, d, memory_config):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(_out_shape(tensors, d)),
        tensors[0].dtype,
        tensors[0].layout,
        tensors[0].device(),
        _output_memory_config(memory_config),
    )


def _page_regime_concat(tensors, d, memory_config):
    device = tensors[0].device()
    output_memory_config = _output_memory_config(memory_config)

    key, entry, plan = _cached_plan(tensors, d, output_memory_config, device)

    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(plan.out_shape),
        tensors[0].dtype,
        tensors[0].layout,
        device,
        output_memory_config,
    )

    if entry is None:
        entry = build_program(plan, tensors, output, hash(key) & 0xFFFFFFFFFFFFFFFF)
        _PROGRAM_CACHE[key] = entry
    descriptor = entry.bind(tensors, output)

    return ttnn.generic_op([*tensors, output], descriptor)


def _assemble_key(tensors, d, groups, output, sub_core_grids, device):
    return (
        "g6_concat_assemble",
        _aliasing(tensors),
        device.id(),
        tuple(tuple(t.shape) for t in tensors),
        tuple(tuple(t.padded_shape) for t in tensors),
        d,
        groups,
        str(tensors[0].dtype),
        str(tensors[0].layout),
        tuple(str(t.memory_config()) for t in tensors),
        str(output.memory_config()),
        str(sub_core_grids),
        (assemble.ASSEMBLE_BLOCK_BYTES, assemble.ASSEMBLE_DEPTH),
    )


def _assemble_concat(tensors, d, groups, memory_config, sub_core_grids, output):
    device = tensors[0].device()
    live = [t for t in tensors if math.prod(t.shape) > 0]
    if output is None:
        output = _allocate_output(tensors, d, memory_config)
    if not live or math.prod(output.shape) == 0:
        return output  # nothing to move: ttnn.concat launches no program either
    key = _assemble_key(live, d, groups, output, sub_core_grids, device)
    entry = _PROGRAM_CACHE.get(key)
    if entry is None:
        plan = assemble.build_assemble_plan(live, list(output.shape), d, groups, output, sub_core_grids, device)
        entry = assemble.build_assemble_program(plan, live, output, hash(key) & 0xFFFFFFFFFFFFFFFF)
        _PROGRAM_CACHE[key] = entry
    descriptor = entry.bind(live, output)
    return ttnn.generic_op([*live, output], descriptor)


def g6_concat(tensors, dim=0, *, memory_config=None, output_tensor=None, groups=1, sub_core_grids=None):
    """The output of ttnn.concat for (tensors, dim, memory_config=, output_tensor=, groups=, sub_core_grids=), one program."""
    validate(tensors, dim, memory_config=memory_config, groups=groups)
    tensors = list(tensors)
    d = canonical_dim(dim, len(tensors[0].shape))
    groups = _canonical_groups(groups)
    if output_tensor is not None:
        if (
            list(output_tensor.shape) != _out_shape(tensors, d)
            or output_tensor.dtype != tensors[0].dtype
            or output_tensor.layout != tensors[0].layout
        ):
            raise ValueError("g6_concat: output_tensor does not match the output's shape, dtype and layout")
        memory_config = output_tensor.memory_config()
    elif _takes_page_regimes(tensors, d, memory_config, groups, sub_core_grids):
        return _page_regime_concat(tensors, d, memory_config)
    return _assemble_concat(tensors, d, groups, memory_config, sub_core_grids, output_tensor)
