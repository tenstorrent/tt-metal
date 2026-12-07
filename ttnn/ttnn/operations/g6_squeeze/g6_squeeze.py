# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_squeeze(input_tensor, dim=None) — answers every ttnn.squeeze call itself (Refinement 4).

Semantics (ttnn.squeeze's public contract, black-box): `dim` is None (squeeze every size-1 dim), an
int, or a sequence of ints; every listed dim must lie in [-rank, rank-1] (rank 0 behaves as rank 1)
and appear once, else RuntimeError; a listed dim whose size is not 1 is ignored. The result is the
input under the squeezed shape, same dtype / layout / memory config.

Three plans, one per call (never more than one device program, never a native ttnn op):
- "view"    (Perf 1): the output's pages are the input's pages in the same order — ROW_MAJOR with the
            last dim unchanged, TILE with the last two dims unchanged, or a zero-volume tensor. No
            program: the output is the input's own buffer under the new shape
            (ttnn._ttnn.tensor.experimental_tensor_view). Covers every production case.
- "gather"  : the last dim (ROW_MAJOR) or the last two dims (TILE) change, so pages must be rebuilt:
            one generic_op program, reader gathers the needed bytes of each output page into L1,
            writer stores whole pages. Modes: RM element gather, TILE row move, TILE column gather.
- "host"    : a host-tensor input is answered on the host (stock returns a host tensor too).
"""

from __future__ import annotations

import operator
from pathlib import Path

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# BB-08: the plan is chosen per call (view when the storage condition holds — every production case).
PLAN = "view"
PLANS = ("view", "gather", "host")

KERNEL_DIR = Path(__file__).parent / "kernels"

# Gather-plan knobs (one source of truth; the kernels derive everything from the CT args below).
RM_CHUNK_BYTES_MAX = 16 * 1024  # largest RM output chunk (one unit) staged in L1
RM_CHUNK_ALIGN_BYTES = 64  # chunk boundaries stay 64 B multiples (DRAM / L1 write alignment)
GATHER_SLOTS = 1024  # 64 B scratch slots per reader barrier (TILE column gather: one tile per barrier)
OUT_CB_DEPTH = 2  # output-unit double buffer (reader assembles unit k+1 while writer stores unit k)
_SLOT_BYTES = 64

_DEVICE = ttnn.StorageType.DEVICE
_TILE = ttnn.TILE_LAYOUT
_view = ttnn._ttnn.tensor.experimental_tensor_view

_MODE_RM_GATHER, _MODE_TILE_ROWS, _MODE_TILE_COL = 0, 1, 2
_FMT = {ttnn.bfloat8_b: 1, ttnn.bfloat4_b: 2}
_ESIZE = {
    ttnn.bfloat16: 2,
    ttnn.uint16: 2,
    ttnn.float32: 4,
    ttnn.int32: 4,
    ttnn.uint32: 4,
    ttnn.uint8: 1,
}
# The gather plan moves these dtypes; stock's page-rebuilding path refuses uint8 the same way.
_GATHER_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b, ttnn.bfloat4_b)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_layout(inputs, axes):
    """The scenario's layout (each production case comes in exactly one layout)."""
    return inputs[0]["layout"]


INPUT_TAGGERS = {
    "layout": tag_layout,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.int32,
        ttnn.uint32,
        ttnn.uint16,
        ttnn.uint8,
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


def _dims_list(dim):
    """`dim` as a list of ints (None -> None), with stock's argument-type refusals (TypeError)."""
    if dim is None:
        return None
    if isinstance(dim, (list, tuple)):
        return [_as_int(d) for d in dim]
    return [_as_int(dim)]


def _as_int(d):
    """An int-like dim (int, bool, numpy integer); anything else is stock's TypeError."""
    try:
        return operator.index(d)
    except TypeError:
        raise TypeError(f"g6_squeeze(): incompatible function arguments: dim {d!r} is not an int") from None


def _squeezed_dims(shape, dim):
    """Canonical, sorted set of dims to drop (stock: out-of-range / repeated -> RuntimeError)."""
    n = len(shape)
    dims = _dims_list(dim)
    if dims is None:
        return [i for i in range(n) if shape[i] == 1]
    r = max(n, 1)  # a rank-0 tensor takes dims as a rank-1 one
    seen = set()
    for d in dims:
        if not (-r <= d < r):
            raise RuntimeError(f"Dimension out of range (expected to be in range of [{-r},{r - 1}], but got {d})")
        c = d + r if d < 0 else d
        if c in seen:
            raise RuntimeError(f"dim {c} appears multiple times in the list of dims")
        seen.add(c)
    return sorted(c for c in seen if c < n and shape[c] == 1)


def _registry_gate(dtype, layout):
    if dtype not in SUPPORTED["dtype"]:
        raise UnsupportedAxisValue(f"g6_squeeze: dtype={dtype!r} not in SUPPORTED {SUPPORTED['dtype']}")
    if layout not in SUPPORTED["layout"]:
        raise UnsupportedAxisValue(f"g6_squeeze: layout={layout!r} not in SUPPORTED {SUPPORTED['layout']}")
    if EXCLUSIONS:
        axes = {"dtype": dtype, "layout": layout}
        for exc in EXCLUSIONS:
            if all(axes.get(k) == v for k, v in exc.items()):
                raise ExcludedCell(f"g6_squeeze: unsupported combination (refinement candidate): {exc}")


def validate(input_tensor, dim=None):
    """Gate the call; return the sorted canonical dims that are dropped."""
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"g6_squeeze(): incompatible function arguments: input_tensor of type {type(input_tensor)}")
    shape = input_tensor.shape
    dropped = _squeezed_dims([shape[i] for i in range(len(shape))], dim)
    _registry_gate(input_tensor.dtype, input_tensor.layout)
    return dropped


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _last2(dims):
    """(H, W) of a logical shape list, rank < 2 padded with leading 1s."""
    d = [1, 1] + list(dims)
    return d[-2], d[-1]


def _padded(out_dims, layout, tile):
    if layout == _TILE:
        th, tw = tile
        d = list(out_dims) if len(out_dims) >= 2 else ([1] * (2 - len(out_dims)) + list(out_dims))
        d[-2] = -(-d[-2] // th) * th
        d[-1] = -(-d[-1] // tw) * tw
        return d
    return list(out_dims) if out_dims else [1]


def _is_view(in_dims, out_dims, layout):
    vol = 1
    for s in in_dims:
        vol *= s
    if vol == 0:
        return True
    if layout == _TILE:
        return _last2(in_dims) == _last2(out_dims)
    return _last2(in_dims)[1] == _last2(out_dims)[1]


def _work_split(device, units):
    grid = device.compute_with_storage_grid_size()
    _, all_cores, g1, g2, n1, n2 = ttnn.split_work_to_cores(grid, units, row_wise=True)
    assignment, start = [], 0
    for group, per_core in ((g1, n1), (g2, n2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignment.append((core, start, per_core))
            start += per_core
    return all_cores, assignment


def _gather_program(x, out, in_dims, out_dims):
    """One program: reader gathers each output unit into L1, writer stores it (see kernel headers)."""
    device = x.device()
    dtype, layout = x.dtype, x.layout
    fmt = _FMT.get(dtype, 0)
    esize = _ESIZE.get(dtype, 2)  # bfp: the column gather assembles bfloat16 tiles
    H_in, W_in = _last2(in_dims)
    H_out, W_out = _last2(out_dims)
    vol = 1
    for s in out_dims:
        vol *= s
    p = [0] * 6
    if layout == _TILE:
        unit_bytes = out.buffer_aligned_page_size()
        units = out.buffer_num_pages()
        Ht_out, Wt_out = -(-H_out // 32), -(-W_out // 32)
        if W_out == W_in:  # H == 1 squeezed: row move
            mode = _MODE_TILE_ROWS
            p[:3] = [Wt_out, Ht_out, H_out]
        else:  # W == 1 squeezed: column gather
            mode = _MODE_TILE_COL
            p[:6] = [W_out, Wt_out, H_out, Ht_out, H_in, -(-H_in // 32)]
        writer_p = [0, unit_bytes, esize, 0, 0, 1, 1, 1]
    else:  # ROW_MAJOR, input last dim 1 squeezed
        mode = _MODE_RM_GATHER
        sticks = vol // W_out
        grid = device.compute_with_storage_grid_size()
        cores = grid.x * grid.y
        align_e = RM_CHUNK_ALIGN_BYTES // esize
        # Coarsest chunk that fills the grid, capped by the L1 staging budget.
        want = -(-(W_out * sticks) // cores)
        chunk = min(-(-max(want, 1) // align_e) * align_e, RM_CHUNK_BYTES_MAX // esize)
        page_e = out.buffer_page_size() // esize  # W_out, or the shard width of a width-sharded output
        ppr = -(-W_out // page_e)
        if chunk >= W_out:
            chunk = W_out
        if ppr > 1:  # a chunk must not cross an output page
            chunk = page_e
        cps = -(-W_out // chunk)
        units = sticks * cps
        unit_bytes = -(-chunk * esize // 16) * 16
        p[:3] = [W_out, chunk, cps]
        writer_p = [1, unit_bytes, esize, W_out, chunk, cps, page_e, ppr]

    all_cores, assignment = _work_split(device, units)
    slots = GATHER_SLOTS
    cbs = [
        ttnn.CBDescriptor(
            total_size=OUT_CB_DEPTH * unit_bytes,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=dtype, page_size=unit_bytes)],
        ),
        ttnn.CBDescriptor(
            total_size=(slots + 1) * _SLOT_BYTES,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint8, page_size=(slots + 1) * _SLOT_BYTES)
            ],
        ),
    ]
    bfp_pack = mode == _MODE_TILE_COL and fmt != 0  # decode to bfloat16, packer re-blocks to bfp
    if bfp_pack:
        gathered_bytes = 32 * 32 * 2
        cbs.append(
            ttnn.CBDescriptor(
                total_size=OUT_CB_DEPTH * gathered_bytes,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=gathered_bytes)
                ],
            )
        )
    reader_ct = [mode, fmt, esize, unit_bytes, *p, slots]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = list(writer_p)
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    in_addr, out_addr = x.buffer_address(), out.buffer_address()
    for core, start, n in assignment:
        reader_rt[core.x][core.y] = [in_addr, start, n]
        writer_rt[core.x][core.y] = [out_addr, start, n]
        compute_rt[core.x][core.y] = [n]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_squeeze_gather_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_squeeze_unit_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    if bfp_pack:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_squeeze_bfp_pack.cpp"),
                core_ranges=all_cores,
                compile_time_args=[],
                runtime_args=compute_rt,
                config=ttnn.ComputeConfigDescriptor(),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def _sharded_out_mem(x, mem, in_dims, out_dims):
    """Output memory config of a page-rebuilding squeeze of a sharded input (stock's rule, black-box).

    The output is spread evenly over the input's grid on the sharded axis: HEIGHT -> shard height
    ceil(H / cores), full width; WIDTH -> full height, ceil(W / cores); BLOCK -> per grid axis, and
    the grid shrinks to the shards used (H, W: the output's 2D padded height and width; TILE shard
    dims round up to whole tiles). A shard spanning the full height is labelled WIDTH_SHARDED."""
    ss = mem.shard_spec
    rnd = (lambda v: -(-v // 32) * 32) if x.layout == _TILE else (lambda v: v)
    H_out, W_out = _last2(out_dims)
    full_w = rnd(W_out)
    full_h = rnd(H_out)
    for s in out_dims[:-2]:
        full_h *= s
    grid = ss.grid
    kind = mem.memory_layout
    if kind == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        box = grid.bounding_box()
        gx, gy = box.end.x - box.start.x + 1, box.end.y - box.start.y + 1
        if ss.orientation != ttnn.ShardOrientation.ROW_MAJOR:
            gx, gy = gy, gx
        out_h, out_w = rnd(-(-full_h // gy)), rnd(-(-full_w // gx))
        ny, nx = -(-full_h // out_h), -(-full_w // out_w)
        if ss.orientation != ttnn.ShardOrientation.ROW_MAJOR:
            nx, ny = ny, nx
        grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(box.start, ttnn.CoreCoord(box.start.x + nx - 1, box.start.y + ny - 1))}
        )
    else:
        cores = grid.num_cores()
        if kind == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            out_h, out_w = rnd(-(-full_h // cores)), full_w
        else:
            out_h, out_w = full_h, rnd(-(-full_w // cores))
        kind = ttnn.TensorMemoryLayout.WIDTH_SHARDED if out_h >= full_h else ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    return ttnn.MemoryConfig(kind, mem.buffer_type, ttnn.ShardSpec(grid, [out_h, out_w], ss.orientation))


def _gather(x, in_dims, out_dims):
    dtype = x.dtype
    if dtype not in _GATHER_DTYPES:
        raise RuntimeError("Can only work with bfloat16/float32 or int32/uint32 tensors")
    if x.layout == _TILE and list(x.tile.tile_shape) != [32, 32]:
        # Known gap (Refinement 4 changelog): the gather kernels assume 32x32 tiles / 16x16 faces.
        raise RuntimeError(f"g6_squeeze: page-rebuilding squeeze of a {list(x.tile.tile_shape)} tile tensor")
    mem = x.memory_config()
    if mem.is_sharded():
        mem = _sharded_out_mem(x, mem, in_dims, out_dims)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_dims), dtype, x.layout, x.device(), mem)
    return ttnn.generic_op([x, out], _gather_program(x, out, in_dims, out_dims))


def _host(x, out_dims):
    t = ttnn.to_torch(x)
    kwargs = {"dtype": x.dtype, "layout": x.layout}
    if x.layout == _TILE:
        kwargs["tile"] = x.tile
    return ttnn.from_torch(t.reshape(out_dims), **kwargs)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _leading_ones(shape, d):
    for i in range(d):
        if shape[i] != 1:
            return False
    return True


def g6_squeeze(input_tensor: ttnn.Tensor, dim=None) -> ttnn.Tensor:
    # Hot path (every production case, Perf 1 host budget): one int dim of size 1, all dims up to it
    # equal to 1, outside the page dims -> drop a leading 1 with Shape.to_rank, no Shape iteration.
    if type(dim) is int and type(input_tensor) is ttnn.Tensor:
        shape = input_tensor.shape
        n = len(shape)
        if -n <= dim < n and input_tensor.storage_type() == _DEVICE:
            d = dim + n if dim < 0 else dim
            layout = input_tensor.layout
            if shape[d] == 1 and d < n - (2 if layout == _TILE else 1) and _leading_ones(shape, d):
                _registry_gate(input_tensor.dtype, layout)
                logical = shape.to_rank(n - 1)
                padded = input_tensor.padded_shape.to_rank(n - 1) if layout == _TILE else logical
                return _view(input_tensor, logical, padded)
    dropped = validate(input_tensor, dim)
    shape = input_tensor.shape
    n = len(shape)
    on_device = input_tensor.storage_type() == _DEVICE
    if not dropped:  # identity: the input's own buffer under its own shape
        if not on_device:
            return _host(input_tensor, [shape[i] for i in range(n)])
        return _view(input_tensor, shape, input_tensor.padded_shape)
    layout = input_tensor.layout
    in_dims = [shape[i] for i in range(n)]
    drop = set(dropped)
    out_dims = [in_dims[i] for i in range(n) if i not in drop]
    if not on_device:
        return _host(input_tensor, out_dims)
    if _is_view(in_dims, out_dims, layout):
        tile = input_tensor.tile.tile_shape if layout == _TILE else None
        return _view(input_tensor, ttnn.Shape(out_dims), ttnn.Shape(_padded(out_dims, layout, tile)))
    return _gather(input_tensor, in_dims, out_dims)
