# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_pad: constant padding (low and high per dim) of a tensor of any rank, with ttnn.pad's call forms.

Every call is answered by this module, with at most one device program (op_design.md):
  (none)            -- all padding zero: the input itself; a zero-volume output: a fresh tensor, no program.
  extension_band    -- TILE, the output fits the input's tile grid (only dims -2 / -1 grow, inside the last tile
                       row / column): c is written into the newly logical band IN PLACE and the output is a
                       metadata-only view of the input's storage (what ttnn.pad returns there).
  new_storage_tiles -- every other TILE call: each output tile is assembled once in L1 (input tile + edge patch,
                       or a pure fill tile) and written once.
  new_storage_rows  -- ROW_MAJOR: each output page chunk is assembled once in L1 (source bytes at their offset,
                       c around them) and written once.
Input and output may be interleaved or sharded (height / width / block / ND, DRAM or L1): the kernels address
both through TensorAccessor, so any placement pair is one program. sub_core_grids restricts the worker cores.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_pad_program_descriptor import (
    RT_ADDR,
    RT_FILL_BITS,
    RT_PATCH_BITS,
    build_extension_descriptor,
    build_new_storage_descriptor,
    build_rows_descriptor,
    build_typecast_descriptor,
)

TILE = 32
FACE = 16
MAX_DIMS = 8  # g6_pad_common.hpp G6_MAX_DIMS
L1_BUDGET_BYTES = 1347776  # BB-05: L1 the model leaves to the op on every core


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS  (inputs = (s,), s = scenario dict)
# ---------------------------------------------------------------------------


def _pairs(shape, padding):
    """(low, high) for every dim: the padding pairs apply to the trailing dims."""
    pairs = [(int(p[0]), int(p[1])) for p in padding]
    return [(0, 0)] * (len(shape) - len(pairs)) + pairs


def _hw(shape):
    shape = list(shape)
    return ([1] + shape)[-2:] if len(shape) < 2 else shape[-2:]


def tag_alignment(inputs, axes):
    s = inputs[0]
    H, W = _hw(s["shape"])
    if W % TILE != 0:
        return "w_non_aligned"
    if H % TILE != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return len(inputs[0]["shape"])


def tag_padded_dims(inputs, axes):
    s = inputs[0]
    pairs = _pairs(s["shape"], s["padding"])
    grow = [lo + hi > 0 for lo, hi in pairs]
    grow = ([False] + grow)[-2:] if len(grow) < 2 else grow[-2:]
    hh, hw = grow
    if hh and hw:
        return "hw"
    if hh:
        return "h"
    if hw:
        return "w"
    return "leading"


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_memory_config(inputs, axes):
    return inputs[0]["memory_config"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "memory_config": tag_memory_config,
    "alignment": tag_alignment,
    "rank": tag_rank,
    "padded_dims": tag_padded_dims,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Refinement 4: every dtype ttnn.pad takes (bfloat8_b is TILE only: a ROW_MAJOR bfloat8_b tensor cannot exist).
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b],
    # Refinement 1: ROW_MAJOR via the new_storage_rows regime.
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    # buffer type of the input; interleaved or sharded (Refinement 4: any shard spec, through TensorAccessor).
    "memory_config": ["dram", "l1"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    # Refinement 4: rank 1..8 (leading dims merged where unpadded, N-dim walk of up to 8 dims).
    "rank": [1, 2, 3, 4, 5, 6, 7, 8],
    "padded_dims": ["leading", "h", "w", "hw"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# Block knobs (tunables; each defined once here, every dependent quantity derives from them)
# ---------------------------------------------------------------------------

KNOBS = {
    # Fewest work units (band tiles / output tiles) a core gets: ncores = min(grid, ceil(N / this)).
    "min_units_per_core": 1,
    # extension_band: number of DM RISC lanes the per-core band range is split across (1 or 2).
    # Measured (BH, 110 cores): 2 lanes p2 14.0 -> 11.9 us, p3 5.8 -> 5.0, p4 12.0 -> 9.8.
    "band_lanes": 2,
    # extension_band: band tiles per block (0 = whole per-lane range, the design's Phase 0 value).
    "band_block_tiles": 0,
    # extension_band rmw mode (column band / bfloat8_b): tiles read-patched-written per block (L1 slots per lane).
    "band_rmw_block_tiles": 8,
    # new_storage_tiles: output tiles per block (0 = whole per-core range, clamped by the L1 cap).
    # Refinement 2 (p1 fp32 [5,12,128,128], 110 cores, ~14 tiles/core): 2-tile blocks at depth 2 overlap
    # the read of block k+1 with the store of block k (29.3 -> ~27.4 us alone; whole range = no overlap).
    "block_tiles": 2,
    # new_storage_*: block_tiles applies only when a core holds >= this many units; below it a core runs
    # its whole range as one block (RM [1,1,196,196], 3 units/core: 1.50 us whole vs 1.63 us at block 2).
    "pipeline_min_units": 8,
    # new_storage_tiles / new_storage_rows: cb_input_tiles depth in blocks (clamped to blocks per core).
    "input_depth_blocks": 2,
    # new_storage_*: rotate each core's unit walk so concurrent cores start on different DRAM/L1 banks
    # (0 = in-order walk, the byte-identical Phase 0 schedule; 1 = start core i on bank i mod n_banks).
    "bank_stagger": 1,
    # bytes of a writer's fill page written by RISC stores; the rest is grown by local NoC doubling copies.
    # 4096 = whole tile page by RISC (the Phase 0 schedule). Multiple of 64.
    "fill_seed_bytes": 256,
    # new_storage_*: NoC of the reader (RISCV_1) and of the writer (RISCV_0). 0 / 1 is the Reader/Writer
    # ConfigDescriptor default (reads on NoC0, writes on NoC1).
    "reader_noc": 0,
    "writer_noc": 1,
    # new_storage_*: how output units are split across cores (Refinement 3, load balance).
    # 0 = equal-count contiguous ranges (split_work_to_cores; the Refinement 2 schedule);
    # 1 = cost-weighted contiguous ranges (copy_cost per source-bearing unit, fill_cost per fill-only one);
    # 2 = two segments per core -- a slice of the source-bearing dim-0 region and a slice of the rest.
    "split_mode": 0,
    # new_storage_*: 1 = the writer issues every fill-only unit of its range before block 0.
    "fill_upfront": 0,
    # Relative per-unit costs used by split_mode 1 / 2 (integers).
    "copy_cost": 2,
    "fill_cost": 1,
    # new_storage_rows: bytes per row chunk (0 = auto: split each output page into enough 64 B-aligned
    # chunks that pages x chunks covers the grid, never below min_row_chunk_bytes, capped by L1).
    "row_chunk_bytes": 0,
    # new_storage_rows: smallest chunk the auto split will cut (per-unit NoC/handshake overhead floor).
    "min_row_chunk_bytes": 1024,
    # bfloat8_b TILE input with a nonzero value (Refinement 11): 1 = three g6_pad programs, the way ttnn.pad
    # does it and ttnn's test_pad_with_program_cache counts (cast to bfloat16, the pad, cast back);
    # 0 = one program padding the block-float tiles directly (re-quantising partly padded face rows).
    "bf8b_round_trip": 1,
}

DRAM_READ_ALIGN = 64  # Blackhole DRAM read alignment: every row-chunk offset / CB slot is a multiple
L1_ALIGN = 16  # Blackhole L1 NoC alignment


# ---------------------------------------------------------------------------
# Call parsing and argument validation (ttnn.pad's two call forms and its refusals)
# ---------------------------------------------------------------------------

_INT_RANGE = {
    ttnn.int32: (-(2**31), 2**31 - 1),
    ttnn.uint32: (0, 2**32 - 1),
    ttnn.uint16: (0, 2**16 - 1),
}
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.uint16: 2048, ttnn.float32: 4096, ttnn.int32: 4096, ttnn.uint32: 4096}
_TILE_BYTES[ttnn.bfloat8_b] = 1088


def _is_pair_list(padding):
    return all(isinstance(p, (list, tuple)) for p in padding)


def _as_int_list(seq, what):
    try:
        out = [int(v) for v in seq]
    except (TypeError, ValueError):
        raise ValueError(f"g6_pad: {what} must hold ints, got {seq!r}")
    for v, src in zip(out, seq):
        if isinstance(src, bool) or (isinstance(src, float) and not float(src).is_integer()):
            raise ValueError(f"g6_pad: {what} must hold ints, got {seq!r}")
    return out


def _parse_call(input_tensor, args, kwargs):
    """-> (pairs: full-rank [(low, high)], value, use_multicore, memory_config, sub_core_grids). Forms:
    (t, padding, value) and (t, output_padded_shape, input_tensor_start, value); any argument positional or keyword."""
    kw = dict(kwargs)
    use_multicore = kw.pop("use_multicore", True)
    memory_config = kw.pop("memory_config", None)
    sub_core_grids = kw.pop("sub_core_grids", None)
    kw.pop("queue_id", None)
    named = {k: kw.pop(k) for k in ("padding", "value", "output_padded_shape", "input_tensor_start") if k in kw}
    if kw:
        raise TypeError(f"g6_pad() got unexpected keyword arguments {sorted(kw)}")
    if not isinstance(input_tensor, ttnn.Tensor):
        raise ValueError("g6_pad: input_tensor must be a ttnn.Tensor")
    in_shape = list(input_tensor.shape)
    rank = len(in_shape)
    pos = list(args)
    first = pos[0] if pos else named.get("padding", named.get("output_padded_shape"))
    shape_form = "output_padded_shape" in named or "input_tensor_start" in named
    if not shape_form and first is not None and not isinstance(first, (int, float)):
        seq = list(first)
        shape_form = len(seq) > 0 and not _is_pair_list(seq)
    names = ("output_padded_shape", "input_tensor_start", "value") if shape_form else ("padding", "value")
    if len(pos) > len(names):
        raise TypeError(f"g6_pad() takes at most {1 + len(names)} positional arguments ({1 + len(pos)} given)")
    bound = {}
    for name, v in zip(names, pos):
        if name in named:
            raise TypeError(f"g6_pad() got multiple values for argument '{name}'")
        bound[name] = v
    for name, v in named.items():
        if name not in names:
            raise TypeError(f"g6_pad() got an unexpected keyword argument '{name}' in this call form")
        bound[name] = v
    if "value" not in bound or bound["value"] is None:
        raise TypeError("g6_pad() missing the padding value")
    value = bound["value"]
    if shape_form:
        if "output_padded_shape" not in bound or "input_tensor_start" not in bound:
            raise TypeError("g6_pad() needs output_padded_shape and input_tensor_start")
        out_shape = _as_int_list(list(bound["output_padded_shape"]), "output_padded_shape")
        start = _as_int_list(list(bound["input_tensor_start"]), "input_tensor_start")
        if len(out_shape) > rank or len(start) != len(out_shape):
            raise RuntimeError("ttnn.pad: padding len can't be larger than input tensor rank")
        k = len(out_shape)
        pairs = [(s, o - s - i) for s, o, i in zip(start, out_shape, in_shape[rank - k :])]
    else:
        padding = bound.get("padding")
        if padding is None or not hasattr(padding, "__iter__"):
            raise ValueError("g6_pad: padding must be a list or tuple of (low, high) pairs")
        seq = list(padding)
        if not seq:
            raise ValueError("g6_pad: padding must hold at least one (low, high) pair")
        for p in seq:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError(f"g6_pad: each padding entry must be a (low, high) pair, got {p!r}")
        pairs = [tuple(_as_int_list(p, "padding")) for p in seq]
        if len(pairs) > rank:
            raise RuntimeError("ttnn.pad: padding len can't be larger than input tensor rank")
    for lo, hi in pairs:
        if lo < 0 or hi < 0:
            raise ValueError(f"g6_pad: padding must be >= 0, got {(lo, hi)!r}")
    return _pairs(in_shape, pairs), value, use_multicore, memory_config, sub_core_grids


def _check_arguments(input_tensor, pairs, value, use_multicore, sub_core_grids):
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_pad: input_tensor must be on device")
    if input_tensor.layout == ttnn.TILE_LAYOUT and any(lo != 0 for lo, _ in pairs):
        raise RuntimeError("ttnn.pad: on device tile padding does not support front padding")
    if sub_core_grids is not None and not use_multicore:
        raise RuntimeError("ttnn.pad: sub_core_grids is only supported when use_multicore is True")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"g6_pad: value must be an int or a float, got {type(value).__name__}")
    rng = _INT_RANGE.get(input_tensor.dtype)
    if rng is not None:
        if math.isnan(float(value)) or not (rng[0] <= value <= rng[1]):
            raise ValueError(f"g6_pad: value {value!r} out of range for dtype {input_tensor.dtype}")


def _memory_tag(input_tensor):
    return "l1" if input_tensor.memory_config().buffer_type == ttnn.BufferType.L1 else "dram"


def validate(input_tensor, padding, value=0.0, use_multicore=True, sub_core_grids=None):
    """Registry gate: argument checks, then SUPPORTED per axis, then EXCLUSIONS. `padding` = (low, high) pairs."""
    if not isinstance(input_tensor, ttnn.Tensor):
        raise ValueError("g6_pad: input_tensor must be a ttnn.Tensor")
    if len(padding) > len(input_tensor.shape):
        raise RuntimeError("ttnn.pad: padding len can't be larger than input tensor rank")
    pairs = _pairs(input_tensor.shape, [tuple(_as_int_list(p, "padding")) for p in padding])
    for lo, hi in pairs:
        if lo < 0 or hi < 0:
            raise ValueError(f"g6_pad: padding must be >= 0, got {(lo, hi)!r}")
    _check_arguments(input_tensor, pairs, value, use_multicore, sub_core_grids)

    s = {
        "shape": list(input_tensor.shape),
        "padding": [list(p) for p in pairs],
        "value": value,
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory_config": _memory_tag(input_tensor),
    }
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((s,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_pad: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_pad: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Fill value
# ---------------------------------------------------------------------------


def fill_bits_of(value, dtype):
    """32-bit pattern of c = value converted to dtype (bf16: RNE as torch; integers: truncation of the value as
    ttnn.pad takes it, a float32; bfloat8_b: (e << 8) | sign/7-bit mantissa of the bf16 value)."""
    import torch

    if dtype == ttnn.bfloat16:
        b = int(torch.tensor(value, dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF
        return (b << 16) | b
    if dtype == ttnn.float32:
        return int(torch.tensor(value, dtype=torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
    if dtype == ttnn.bfloat8_b:
        b = int(torch.tensor(value, dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF
        e = (b >> 7) & 0xFF
        if e == 0:
            return 0
        mant = ((b >> 15) << 7) | 0x40 | ((b & 0x7F) >> 1)
        return (e << 8) | mant
    v = int(value) if abs(value) <= 2**24 else int(torch.tensor(value, dtype=torch.float32).item())
    if dtype == ttnn.uint16:
        return ((v & 0xFFFF) << 16) | (v & 0xFFFF)
    return v & 0xFFFFFFFF


def _fill_granule(dtype):
    """Element size of the RISC fill stores (bfloat8_b fills whole 32-bit words)."""
    return {ttnn.bfloat16: 2, ttnn.uint16: 2}.get(dtype, 4)


# ---------------------------------------------------------------------------
# Output placement (ttnn.pad's rule)
# ---------------------------------------------------------------------------


def _output_memory_config(input_tensor, out_shape, memory_config):
    """memory_config if given, else the input's. A height-sharded ROW_MAJOR (TILE) input whose last dim grows gets a
    new shard spec: [ceil(rows / cores), new width] ([input shard height, new padded width])."""
    if memory_config is not None:
        return memory_config
    mc = input_tensor.memory_config()
    in_shape = list(input_tensor.shape)
    if (
        mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        and mc.shard_spec is not None
        and out_shape[-1] != in_shape[-1]
    ):
        spec = mc.shard_spec
        ncores = spec.grid.num_cores()
        if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
            out_row_bytes = out_shape[-1] * input_tensor.element_size()
            if out_row_bytes % L1_ALIGN != 0:
                raise RuntimeError(
                    f"ttnn.pad: output page size {out_row_bytes} B of a height-sharded row-major output is not "
                    f"{L1_ALIGN} B-aligned"
                )
            rows = math.prod(out_shape[:-1])
            shard = [-(-rows // ncores), out_shape[-1]]
        else:
            shard = [spec.shape[0], -(-out_shape[-1] // TILE) * TILE]
        return ttnn.MemoryConfig(mc.memory_layout, mc.buffer_type, ttnn.ShardSpec(spec.grid, shard, spec.orientation))
    return mc


# ---------------------------------------------------------------------------
# Plans (single source of truth for every block knob and derived geometry)
# ---------------------------------------------------------------------------


def _padded_past_grid(input_tensor):
    """TILE input with a tile-aligned logical H/W whose padded shape holds more tiles than the logical one."""
    if input_tensor.layout != ttnn.TILE_LAYOUT:
        return False
    H, W = _hw(list(input_tensor.shape))
    pH, pW = _hw(list(input_tensor.padded_shape))
    return H % TILE == 0 and W % TILE == 0 and (pH > max(H, TILE) or pW > max(W, TILE))


def single_core_quirks(input_tensor, pairs, value, use_multicore):
    """ttnn.pad's own single-core (use_multicore=False) behaviour, which g6_pad reproduces bit for bit there
    (Refinement 10; the multicore default keeps torch's semantics):
      * ROW_MAJOR: every low padding amount is written after the data (data first, then low + high of c;
        tenstorrent/tt-metal#56323) -> the pairs become (0, low + high);
      * float32: c is the bf16 (RNE) of value written twice into each 32-bit element (#54223).
    -> (pairs, fill_bits or None to keep fill_bits_of(value, dtype))."""
    if use_multicore:
        return pairs, None
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        pairs = [(0, lo + hi) for lo, hi in pairs]
    fill_bits = fill_bits_of(value, ttnn.bfloat16) if input_tensor.dtype == ttnn.float32 else None
    return pairs, fill_bits


def select_regime(input_tensor, out_shape, pairs):
    in_shape = list(input_tensor.shape)
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        return "new_storage_rows"
    # ttnn.pad's view: the output fits the input's (exact) tile grid and no leading dim grows. bfloat8_b is never
    # a view there (ttnn.pad takes it through new storage).
    if input_tensor.dtype != ttnn.bfloat8_b:
        in_padded = list(input_tensor.padded_shape)
        H, W = _hw(in_shape)
        oH, oW = _hw(out_shape)
        lead_grow = any(lo or hi for lo, hi in pairs[:-2])
        exact_grid = in_padded[-2] == -(-H // TILE) * TILE and in_padded[-1] == -(-W // TILE) * TILE
        fits = oH <= in_padded[-2] and oW <= in_padded[-1]
        if not lead_grow and exact_grid and fits:
            return "extension_band"
    return "new_storage_tiles"


def _merge_dims(out_ext, in_ext, low, stride, n_fixed):
    """Merge dim k+1 into dim k when dim k+1 is unpadded (low 0, in == out) and drop extent-1 dims, among the
    leading len - n_fixed dims (the trailing n_fixed are kept as they are)."""
    n_lead = len(out_ext) - n_fixed
    dims = [[out_ext[k], in_ext[k], low[k], stride[k]] for k in range(len(out_ext))]
    lead = [d for d in dims[:n_lead] if d[0] != 1]
    merged = []
    for d in lead:
        if merged and d[2] == 0 and d[0] == d[1]:
            o, i, l, s = merged[-1]
            merged[-1] = [o * d[0], i * d[0], l * d[0], d[3]]
        else:
            merged.append(d)
    dims = merged + dims[n_lead:]
    assert len(dims) <= MAX_DIMS, f"g6_pad: walk needs {len(dims)} dims > {MAX_DIMS}"
    return [list(col) for col in zip(*dims)] if dims else [[], [], [], []]


def _strides(extents):
    out, acc = [], 1
    for e in reversed(extents):
        out.append(acc)
        acc *= e
    return list(reversed(out))


def _geometry(out_ext, in_ext, low, stride):
    D = len(out_ext)
    pad = MAX_DIMS - D
    return {
        "ndims": D,
        "out_ext": list(out_ext) + [1] * pad,
        "in_ext": list(in_ext) + [1] * pad,
        "low": list(low) + [0] * pad,
        "in_stride": list(stride) + [0] * pad,
    }


def geometry_ct(g):
    return [g["ndims"]] + g["out_ext"] + g["in_ext"] + g["low"] + g["in_stride"]


def _common_plan(input_tensor, out_shape, value, knobs, sub_core_grids):
    dtype = input_tensor.dtype
    grid = input_tensor.device().compute_with_storage_grid_size()
    grid_cores = sub_core_grids.num_cores() if sub_core_grids is not None else grid.x * grid.y
    return {
        "dtype": dtype,
        "bfp8": dtype == ttnn.bfloat8_b,
        "elem_bytes": _fill_granule(dtype),
        "fill_bits": fill_bits_of(value, dtype),
        # new_storage_tiles edge-patch value and whether it gets its own page (single_core_quirks).
        "patch_bits": fill_bits_of(value, dtype),
        "split_patch_page": False,
        "grid_cores": grid_cores,
        "sub_core_grids": sub_core_grids,
        "min_units_per_core": knobs["min_units_per_core"],
        "bank_stagger": knobs["bank_stagger"],
        "fill_seed_bytes": knobs["fill_seed_bytes"],
        "pipeline_min_units": knobs["pipeline_min_units"],
        "reader_noc": knobs["reader_noc"],
        "writer_noc": knobs["writer_noc"],
        "split_mode": knobs["split_mode"],
        "fill_upfront": knobs["fill_upfront"],
        "copy_cost": knobs["copy_cost"],
        "fill_cost": knobs["fill_cost"],
        "block_tiles": knobs["block_tiles"],
        "input_depth_blocks": knobs["input_depth_blocks"],
    }


def _band_segments(row_begin, row_end, row_bytes, face_bytes):
    """Coalesced (offset, bytes) runs covering rows [row_begin, row_end) of one tile, all four faces."""
    runs = []
    top = (row_begin, min(row_end, FACE))
    bot = (max(row_begin, FACE) - FACE, row_end - FACE)
    for face, (a, b) in ((0, top), (1, top), (2, bot), (3, bot)):
        if b > a:
            runs.append([face * face_bytes + a * row_bytes, (b - a) * row_bytes])
    merged = []
    for off, ln in runs:
        if merged and merged[-1][0] + merged[-1][1] == off:
            merged[-1][1] += ln
        else:
            merged.append([off, ln])
    return [tuple(m) for m in merged]


def make_plan(input_tensor, out_shape, pairs, value, knobs, sub_core_grids=None, regime=None):
    in_shape = list(input_tensor.shape)
    regime = regime or select_regime(input_tensor, out_shape, pairs)
    plan = _common_plan(input_tensor, out_shape, value, knobs, sub_core_grids)
    plan["regime"] = regime
    dtype = input_tensor.dtype

    if regime == "extension_band":
        in_padded = list(input_tensor.padded_shape)
        tile_bytes = _TILE_BYTES[dtype]
        in_tiles_h, in_tiles_w = in_padded[-2] // TILE, in_padded[-1] // TILE
        n_slices = math.prod(in_padded[:-2])
        H, W = _hw(in_shape)
        oH, oW = _hw(out_shape)
        edge_row = H % TILE if oH > H else 0
        edge_col = W % TILE if oW > W else 0
        rmw = bool(edge_col) or plan["bfp8"]
        plan.update(tile_bytes=tile_bytes, in_tiles_h=in_tiles_h, in_tiles_w=in_tiles_w, rmw=rmw)
        plan["edge_row"], plan["edge_col"] = edge_row, edge_col
        if rmw:
            units = (in_tiles_w if edge_row else 0) + ((in_tiles_h - (1 if edge_row else 0)) if edge_col else 0)
            plan["n_units"] = n_slices * units
            plan["band_segments"] = []
            plan["band_block_tiles"] = max(1, knobs["band_rmw_block_tiles"])
        else:
            elem = input_tensor.element_size()
            row_bytes, face_bytes = FACE * elem, FACE * FACE * elem
            row_begin = edge_row
            row_end = oH - TILE * (in_tiles_h - 1)
            assert 1 <= row_begin < row_end <= TILE, (row_begin, row_end)
            plan["n_units"] = n_slices * in_tiles_w
            plan["band_segments"] = _band_segments(row_begin, row_end, row_bytes, face_bytes)
            plan["band_block_tiles"] = knobs["band_block_tiles"]
        plan["band_lanes"] = knobs["band_lanes"]
    elif regime == "new_storage_tiles":
        tile_bytes = _TILE_BYTES[dtype]
        r = len(in_shape)
        in_padded = list(input_tensor.padded_shape)
        H, W = _hw(in_shape)
        oH, oW = _hw(out_shape)
        pH, pW = in_padded[-2], in_padded[-1]
        lead_in = in_shape[:-2] if r >= 2 else []
        lead_out = out_shape[:-2] if r >= 2 else []
        out_ext = list(lead_out) + [-(-oH // TILE), -(-oW // TILE)]
        in_ext = list(lead_in) + [-(-H // TILE), -(-W // TILE)]
        if _padded_past_grid(input_tensor):
            # ttnn.pad's quirk on an input padded past its tile grid (a tile-aligned logical shape whose padded
            # shape holds extra tiles): every tile of the padded grid is a source tile, copied whole -- stale
            # tile-padding values included. Refinement 10 (test_pad_codegen_declines_input_padded_past_tile_grid).
            in_ext[-2:] = [pH // TILE, pW // TILE]
        stride = _strides(list(lead_in) + [pH // TILE, pW // TILE])
        low = [0] * len(out_ext)
        out_ext, in_ext, low, stride = _merge_dims(out_ext, in_ext, low, stride, 2)
        plan["geometry"] = _geometry(out_ext, in_ext, low, stride)
        plan["tile_bytes"] = tile_bytes
        plan["n_units"] = math.prod(out_ext)
        plan["edge_row"] = H % TILE
        plan["edge_col"] = W % TILE
        depth = max(1, knobs["input_depth_blocks"])
        plan["block_tiles_cap"] = max(1, (L1_BUDGET_BYTES - tile_bytes) // (depth * tile_bytes))
    else:  # new_storage_rows: unit = (output row, page chunk)
        A = DRAM_READ_ALIGN
        elem = input_tensor.element_size()
        r = len(in_shape)
        rows_in = in_shape[:-1] if r >= 2 else [1]
        rows_out = out_shape[:-1] if r >= 2 else [1]
        rows_low = [lo for lo, _ in pairs[:-1]] if r >= 2 else [0]
        in_row_bytes = in_shape[-1] * elem
        out_row_bytes = out_shape[-1] * elem
        plan["in_row_bytes"] = in_row_bytes
        plan["out_row_bytes"] = out_row_bytes
        plan["lw"] = pairs[-1][0] * elem
        plan["src_align"] = (
            DRAM_READ_ALIGN if input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM else L1_ALIGN
        )
        n_rows = math.prod(rows_out)
        depth = max(1, knobs["input_depth_blocks"])
        plan["out_rows"] = n_rows
        plan["rows_geom"] = (rows_out, rows_in, rows_low)
        plan["chunk_knobs"] = (knobs["row_chunk_bytes"], knobs["min_row_chunk_bytes"], depth, A)
    plan["ncores"] = min(plan["grid_cores"], max(1, -(-plan.get("n_units", 1) // max(1, knobs["min_units_per_core"]))))
    return plan


def finish_rows_plan(plan, input_tensor, output):
    """Rows geometry that depends on the output's page size (allocated by then)."""
    rows_out, rows_in, rows_low = plan["rows_geom"]
    chunk_knob, min_chunk, depth, A = plan["chunk_knobs"]
    out_row_bytes, in_row_bytes = plan["out_row_bytes"], plan["in_row_bytes"]
    out_page_bytes = min(output.buffer_page_size(), out_row_bytes) if out_row_bytes else 1
    in_page_bytes = min(input_tensor.buffer_page_size(), in_row_bytes) if in_row_bytes else 1
    out_pages_per_row = max(1, -(-out_row_bytes // out_page_bytes))
    in_pages_per_row = max(1, -(-in_row_bytes // in_page_bytes))
    n_pages = plan["out_rows"] * out_pages_per_row
    # L1 (BB-05): fill page + depth slots of one unit + the reader's staging slot must fit -> largest chunk.
    chunk_cap = (L1_BUDGET_BYTES // (2 + depth) - A) // A * A
    chunk = chunk_knob
    if not chunk:
        splits = -(-plan["grid_cores"] // n_pages)
        chunk = -(-out_page_bytes // splits)
        chunk = max(chunk, min_chunk)
    chunk = -(-chunk // A) * A
    chunk = min(chunk, chunk_cap)
    if chunk >= out_page_bytes:
        chunk = out_page_bytes  # whole page per unit
    cpp = -(-out_page_bytes // chunk)
    units_per_row = out_pages_per_row * cpp
    row_stride = _strides(rows_in)
    out_ext, in_ext, low, stride = _merge_dims(
        list(rows_out) + [units_per_row], list(rows_in) + [units_per_row], list(rows_low) + [0], row_stride + [0], 1
    )
    plan.update(
        out_page_bytes=out_page_bytes,
        in_page_bytes=in_page_bytes,
        out_pages_per_row=out_pages_per_row,
        in_pages_per_row=in_pages_per_row,
        row_chunk_bytes=chunk,
        cpp=cpp,
        slot_bytes=-(-chunk // A) * A,
        geometry=_geometry(out_ext, in_ext, low, stride),
        n_units=plan["out_rows"] * units_per_row,
    )
    plan["block_tiles_cap"] = max(1, (L1_BUDGET_BYTES - 2 * plan["slot_bytes"] - A) // (depth * plan["slot_bytes"]))
    plan["ncores"] = min(plan["grid_cores"], -(-plan["n_units"] // max(1, plan["min_units_per_core"])))
    return plan


def make_typecast_plan(src, dst, knobs, sub_core_grids=None):
    """Every tile of dst's padded tile grid read from the same tile of src (identity walk) -- the typecast
    programs of the bfloat8_b round trip. Blocks / cores / stagger come from the same knobs as new_storage_tiles."""
    plan = _common_plan(src, list(dst.shape), 0, knobs, sub_core_grids)
    plan["split_mode"] = 0  # no fill-only units to balance
    plan["regime"] = "typecast"
    plan["bfp8"] = dst.dtype == ttnn.bfloat8_b  # the writer's (unused) fill page is in dst's format
    plan["elem_bytes"] = _fill_granule(dst.dtype)
    sp, dp = list(src.padded_shape), list(dst.padded_shape)
    sH, sW = _hw(sp)
    dH, dW = _hw(dp)
    ext = list(dp[:-2]) + [dH // TILE, dW // TILE]
    stride = _strides(list(sp[:-2]) + [sH // TILE, sW // TILE])
    ext, in_ext, low, stride = _merge_dims(ext, list(ext), [0] * len(ext), stride, 2)
    plan["geometry"] = _geometry(ext, in_ext, low, stride)
    plan["tile_bytes"], plan["out_tile_bytes"] = _TILE_BYTES[src.dtype], _TILE_BYTES[dst.dtype]
    plan["n_units"] = math.prod(ext)
    depth = max(1, knobs["input_depth_blocks"])
    per_tile = plan["tile_bytes"] + plan["out_tile_bytes"]
    plan["block_tiles_cap"] = max(1, (L1_BUDGET_BYTES - plan["out_tile_bytes"]) // (depth * per_tile))
    plan["ncores"] = min(plan["grid_cores"], max(1, -(-plan["n_units"] // max(1, knobs["min_units_per_core"]))))
    return plan


# ---------------------------------------------------------------------------
# Program cache (BB-07): structure keyed by everything structural; per-call values patched into RT args on a hit.
# ---------------------------------------------------------------------------

_CACHE = {}
last_plan = None


def _cache_key(regime, input_tensor, out_shape, pairs, out_mc, sub_core_grids, knobs):
    grid = input_tensor.device().compute_with_storage_grid_size()
    return (
        regime,
        tuple(input_tensor.shape),
        tuple(input_tensor.padded_shape),
        tuple(out_shape),
        tuple(pairs),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        str(out_mc),
        str(sub_core_grids),
        (grid.x, grid.y),
        tuple(sorted(knobs.items())),
    )


def _patch(desc, patches, addr, fill_bits, patch_bits=None):
    for k, x, y in patches:
        args = desc.kernels[k].runtime_args[x][y]
        args[RT_ADDR] = addr
        if fill_bits is not None:
            args[RT_FILL_BITS] = fill_bits
        if patch_bits is not None:
            args[RT_PATCH_BITS] = patch_bits


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _typecast(src, dtype, memory_config, sub_core_grids, knobs):
    """One g6_pad program: src cast tile by tile to dtype, same logical / padded shape, in memory_config."""
    dst = ttnn.allocate_tensor_on_device(src.shape, dtype, ttnn.TILE_LAYOUT, src.device(), memory_config)
    key = ("typecast",) + _cache_key("typecast", src, list(src.shape), (), memory_config, sub_core_grids, knobs)
    key += (dtype, tuple(dst.padded_shape))
    entry = _CACHE.get(key)
    if entry is None:
        plan = make_typecast_plan(src, dst, knobs, sub_core_grids)
        desc, patches = build_typecast_descriptor(plan, src, dst)
        entry = _CACHE[key] = (plan, desc, patches)
    plan, desc, (patches_in, patches_out) = entry
    _patch(desc, patches_in, src.buffer_address(), None)
    _patch(desc, patches_out, dst.buffer_address(), None)
    return ttnn.generic_op([src, dst], desc)


def _bf8b_round_trip(input_tensor, pairs, value, use_multicore, memory_config, sub_core_grids, knobs):
    """bfloat8_b TILE pad with a nonzero value as ttnn.pad runs it: three g6_pad programs -- cast to bfloat16, the
    bfloat16 pad, cast back (Refinement 11). Each is its own cached program, hit by every later call."""
    out_shape = [d + lo + hi for d, (lo, hi) in zip(list(input_tensor.shape), pairs)]
    out_mc = _output_memory_config(input_tensor, out_shape, memory_config)
    wide = _typecast(input_tensor, ttnn.bfloat16, input_tensor.memory_config(), sub_core_grids, knobs)
    padded = g6_pad(
        wide, pairs, value, use_multicore=use_multicore, memory_config=out_mc, sub_core_grids=sub_core_grids
    )
    out = _typecast(padded, ttnn.bfloat8_b, out_mc, sub_core_grids, knobs)
    is_view = padded.buffer_address() == wide.buffer_address()  # the bfloat16 pad answered with a view of wide
    ttnn.deallocate(wide)
    if not is_view:
        ttnn.deallocate(padded)
    return out


def g6_pad(input_tensor, *args, **kwargs):
    """The two call forms of ttnn.pad: g6_pad(input_tensor, padding, value, *, use_multicore, memory_config,
    sub_core_grids) and g6_pad(input_tensor, output_padded_shape, input_tensor_start, value, *, ...), any argument
    positional or keyword.
    use_multicore=False keeps ttnn.pad's single-core output quirks (single_core_quirks); the program still spreads
    over the grid / sub_core_grids."""
    global last_plan
    pairs, value, use_multicore, memory_config, sub_core_grids = _parse_call(input_tensor, args, kwargs)
    validate(input_tensor, pairs, value, use_multicore, sub_core_grids)

    in_shape = list(input_tensor.shape)
    out_shape = [d + lo + hi for d, (lo, hi) in zip(in_shape, pairs)]
    if not any(lo or hi for lo, hi in pairs):
        # Every padding amount is zero: ttnn.pad returns the input tensor itself, launching no program.
        return input_tensor
    dtype, layout = input_tensor.dtype, input_tensor.layout
    knobs = dict(KNOBS)
    if (
        dtype == ttnn.bfloat8_b
        and value != 0
        and knobs["bf8b_round_trip"]
        and math.prod(out_shape) != 0
        and math.prod(in_shape) != 0
    ):
        return _bf8b_round_trip(input_tensor, pairs, value, use_multicore, memory_config, sub_core_grids, knobs)
    pairs, quirk_bits = single_core_quirks(input_tensor, pairs, value, use_multicore)
    regime = select_regime(input_tensor, out_shape, pairs)
    exact_bits = fill_bits_of(value, dtype)
    # ttnn.pad's single-core float32 quirk applies to whole fill pages (fill-only tiles / rows); the in-tile edge
    # patches and the in-place band keep the exact value.
    fill_bits = exact_bits if quirk_bits is None else quirk_bits
    quirk = quirk_bits is not None

    if regime == "extension_band":
        # Metadata-only view of the input's storage at the output logical shape, same padded shape (verified
        # under ttnn.graph capture to add zero program nodes and keep the buffer address); placement stays the
        # input's whatever memory_config asks, as for ttnn.pad's view.
        output = _metadata_view(input_tensor, out_shape, input_tensor.padded_shape)
        key = _cache_key(regime, input_tensor, out_shape, pairs, None, sub_core_grids, knobs)
        entry = _CACHE.get(key)
        if entry is None:
            plan = make_plan(input_tensor, out_shape, pairs, value, knobs, sub_core_grids, regime)
            desc, patches = build_extension_descriptor(plan, output)
            entry = _CACHE[key] = (plan, desc, patches)
        plan, desc, patches = entry
        _patch(desc, patches, output.buffer_address(), exact_bits)
        last_plan = plan
        return ttnn.generic_op([output], desc)

    out_mc = _output_memory_config(input_tensor, out_shape, memory_config)
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), dtype, layout, input_tensor.device(), out_mc)
    if math.prod(out_shape) == 0:
        return output  # nothing to write
    if math.prod(in_shape) == 0:
        raise ValueError("g6_pad: a zero-volume input padded to a non-empty output is not supported")
    key = _cache_key(regime, input_tensor, out_shape, pairs, out_mc, sub_core_grids, knobs) + (quirk,)
    entry = _CACHE.get(key)
    if entry is None:
        plan = make_plan(input_tensor, out_shape, pairs, value, knobs, sub_core_grids, regime)
        plan["split_patch_page"] = quirk
        plan["fill_bits"] = fill_bits
        if regime == "new_storage_rows":
            finish_rows_plan(plan, input_tensor, output)
            desc, patches = build_rows_descriptor(plan, input_tensor, output)
        else:
            desc, patches = build_new_storage_descriptor(plan, input_tensor, output)
        entry = _CACHE[key] = (plan, desc, patches)
    plan, desc, (patches_in, patches_out) = entry
    _patch(desc, patches_in, input_tensor.buffer_address(), None)
    _patch(desc, patches_out, output.buffer_address(), fill_bits, exact_bits if regime == "new_storage_tiles" else None)
    last_plan = plan
    return ttnn.generic_op([input_tensor, output], desc)


# --- metadata views, without a native ttnn op ---------------------------------------------------------------------------
# tt::tt_metal::view, bound as ttnn._ttnn.tensor.experimental_tensor_view (the tt-metal change in this op's outside.patch):
# the input's buffer and tensor topology under a new (logical, padded) spec, no device program. This is what ttnn.view
# returns: the padded shape of a TILE tensor is the logical shape with its last two dims up to the tile, of a ROW_MAJOR
# tensor the logical shape itself.
_tensor_view = getattr(ttnn._ttnn.tensor, "experimental_tensor_view", None)


def _metadata_view(input_tensor, out_shape, padded_shape=None):
    out_shape = [int(d) for d in out_shape]
    if padded_shape is None:
        padded = list(out_shape)
        if input_tensor.layout == ttnn.TILE_LAYOUT:
            tile_h, tile_w = (int(d) for d in input_tensor.tile.tile_shape)
            while len(padded) < 2:
                padded.insert(0, 1)
            padded[-2] = -(-padded[-2] // tile_h) * tile_h
            padded[-1] = -(-padded[-1] // tile_w) * tile_w
    else:
        padded = [int(d) for d in padded_shape]
    if out_shape == [int(d) for d in input_tensor.shape] and padded == [int(d) for d in input_tensor.padded_shape]:
        return input_tensor
    if _tensor_view is None:
        raise RuntimeError(
            "g6_pad: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/g6_pad/outside.patch; the library's setup applies it)"
        )
    return _tensor_view(input_tensor, ttnn.Shape(out_shape), ttnn.Shape(padded))
