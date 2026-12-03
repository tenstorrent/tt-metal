# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_expand program descriptor — regime R1 (op_design.md, Blocking Model).

Knobs (each defined once here; every dependent quantity derives from them):
  grid          — core grid fed to split_work_to_cores
  COL_BLOCK_CAP — L1 clamp on col_block (broadcast tiles resident per fetch block)
  col_block     — min(max_cols_per_core, COL_BLOCK_CAP), one CT arg to the reader
  bcast_depth   — blocks of col_block pages in cb_bcast_tiles (1 when one block per core)
  row_fetch_bytes — max(32, DRAM alignment): bytes fetched at offsets 0 and FACE_BYTES of a page

The descriptor is cached per geometry (BB-07): a repeat call only refreshes the two
buffer addresses, which are common runtime args.
"""

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_H = 32
TILE_W = 32
FACE_ROWS = 16
COL_BLOCK_CAP = 64  # tiles (128 KiB of bf16) — L1 clamp on col_block
REGIME = "R1-colmajor-row0fetch"
REGIME_R2 = "R2-colgroup-mcast"
# Replication mechanism (perf lamp): rows per face the reader RISC-V builds before local NoC
# doubling copies take over; 2 * FACE_ROWS = all rows by RISC-V stores (no NoC copies).
REPLICATE_CPU_ROWS = 16
# Core placement (perf lamp): range k of the column-major order goes to core
# ordered[(k * CORE_ORDER_STRIDE) % num_cores] (stride made coprime with num_cores). 1 = the
# split's own row-wise order; a larger stride spreads the cores of one column (= one DRAM bank
# when Wt % num_banks == 0) over the grid instead of clustering them on one NoC row.
CORE_ORDER_STRIDE = 1
# Write issue (perf lamp): the reader (NCRISC, NoC0) writes the last
# (seg_len * READER_WRITE_EIGHTHS) // 8 tiles of every column segment; the writer the rest.
# 0 = all writes on the writer (BRISC, NoC1).
READER_WRITE_EIGHTHS = 4
# Grid size (perf lamp "grid synchronization"): the split uses
#   target = min(grid cores, MAX_CORES, ceil(total_tiles / MIN_TILES_PER_CORE))
# cores, taken row-wise (full NoC rows first) from the device grid. None / 1 = whole grid.
MAX_CORES = 80  # measured on W=512 (Refinement 1): 80 → ~2.31 µs vs 110 → ~2.49 µs
MIN_TILES_PER_CORE = 1
# Broadcast-tile build (perf lamp "replicate on the critical path", Refinement 2): an output tile
# is [F0 F1 F0 F1]. 1 = build faces 0/1 only in a 1 KiB slot and write every output page as two
# 1 KiB writes from it (no faces 0/1 -> 2/3 copy, half the slot); 0 = build the whole 2 KiB tile
# and write it as one page.
HALF_TILE = 1
# Row-0 fetch requests per column (design lamp "row-fetch request count"): 2 = row_fetch_bytes at
# offsets 0 and FACE_BYTES; 1 = one read of FACE_BYTES + row_fetch_bytes from offset 0.
ROW_FETCH_REQUESTS = 2
# Replicate NoC topology (with REPLICATE_CPU_ROWS < FACE_ROWS): 0 = doubling (one barrier per
# level); 1 = fan-out (each remaining chunk read from the CPU-built prefix, one barrier total).
REPLICATE_NOC_FANOUT = 0
# Replicate split across the two data-movement RISCs: 1 = the writer (BRISC) fetches + builds
# face 1 (3) while the reader (NCRISC) builds face 0 (2), local semaphore handoff. Applies only
# when the build is pure RISC-V (REPLICATE_CPU_ROWS >= FACE_ROWS) and each core has one block of
# columns (no slot reuse); otherwise the reader builds the whole slot.
REPLICATE_SPLIT = 1
SEM_FACE1_BUILT = 0
# Regime R2 (Refinement 3): column-group placement + multicast of the broadcast slot.
#   COL_GROUP_SPLIT = 1 — place g = min(Ht, split_cores // num_cols) cores per output column
#     (column-major core order, so a group is a vertical run of the grid), each core inside one
#     column. Applies only when g >= 2; otherwise R1's linear split is used.
#   COL_GROUP_MCAST = 1 (needs COL_GROUP_SPLIT) — only the first core of each group (injector) fetches
#     + replicates; it multicasts the finished slot to the other g-1 cores (ttnn.Mcast / McastArgs).
#     0 with COL_GROUP_SPLIT = 1 is the diagnostic "same placement, every core fetches" variant.
COL_GROUP_SPLIT = 1
COL_GROUP_MCAST = 0
# Core order of the R2 groups: False = column-major (a group is a vertical run of one grid column,
# a single multicast rectangle when the grid height is a multiple of g); True = row-major (R1's own
# order; groups that wrap a grid row become 2 rectangles).
COL_GROUP_ROW_WISE = True
MCAST_PREFIX = "bcast_mcast"
SEM_MCAST_FIRST = 1  # mcast semaphores are allocated from here (SEM_FACE1_BUILT is 0)
ROLE_SELF, ROLE_INJECTOR, ROLE_RECEIVER = 0, 1, 2

CB_BCAST_TILES = 0  # broadcast tiles: row 0 fetched + replicated in place; also the write source

_cache = {}


def _div_up(a, b):
    return (a + b - 1) // b


def _split_core_count(grid, total_tiles):
    """Single source of the grid-size knob: cores offered to the work split."""
    target = grid.x * grid.y
    if MAX_CORES is not None:
        target = min(target, MAX_CORES)
    target = min(target, _div_up(total_tiles, MIN_TILES_PER_CORE))
    return max(1, target)


def _ordered_cores(core_group):
    return list(ttnn.corerange_to_cores(core_group, row_wise=True))


def _build(input_tensor, output_tensor, grid):
    in_shape = list(input_tensor.shape)
    out_shape = list(output_tensor.shape)
    n_img = out_shape[0] * out_shape[1]
    Wt = _div_up(out_shape[3], TILE_W)
    Ht = _div_up(out_shape[2], TILE_H)
    num_cols = n_img * Wt
    total_tiles = num_cols * Ht
    assert input_tensor.buffer_num_pages() == num_cols, (input_tensor.buffer_num_pages(), num_cols, in_shape)
    assert output_tensor.buffer_num_pages() == total_tiles

    page_size = input_tensor.buffer_page_size()
    assert output_tensor.buffer_page_size() == page_size
    elem_size = input_tensor.element_size()
    face_bytes = FACE_ROWS * FACE_ROWS * elem_size  # 512 B for bf16
    face_row_bytes = FACE_ROWS * elem_size  # 32 B for bf16
    row_fetch_bytes = max(face_row_bytes, ttnn.get_dram_alignment())
    assert row_fetch_bytes <= face_bytes

    # ---- Work split: column-major linear order over output tiles ----
    split_cores = _split_core_count(grid, total_tiles)
    group_size = min(Ht, split_cores // num_cols) if COL_GROUP_SPLIT else 0
    mcast = None
    if group_size >= 2:
        # R2 placement: core k = col * group_size + i owns segment i of column col.
        num_cores = num_cols * group_size
        all_cores = ttnn.num_cores_to_corerangeset(num_cores, grid, COL_GROUP_ROW_WISE)
        cores = list(ttnn.corerange_to_cores(all_cores, row_wise=COL_GROUP_ROW_WISE))
        assert len(cores) == num_cores
        seg_base, seg_rem = divmod(Ht, group_size)
        assignments = []  # (core, start_t, n_t, role)
        for col in range(num_cols):
            off = 0
            for i in range(group_size):
                n_t = seg_base + (1 if i < seg_rem else 0)
                role = ROLE_SELF if not COL_GROUP_MCAST else (ROLE_INJECTOR if i == 0 else ROLE_RECEIVER)
                assignments.append((cores[col * group_size + i], col * Ht + off, n_t, role))
                off += n_t
        stride = 1
        if COL_GROUP_MCAST:
            mcast = ttnn.Mcast(
                input_tensor.device(),
                ttnn.McastConfig(handshake=False),
                all_cores,
                group_size,
                ttnn.McastFixedSenderConfig(sender_index=0),
                ttnn.McastCoreOrder.RowMajor if COL_GROUP_ROW_WISE else ttnn.McastCoreOrder.ColumnMajor,
            )
    else:
        group_size = 0
        split_grid = ttnn.num_cores_to_corerangeset(split_cores, grid, True)
        (num_cores, all_cores, core_group_1, core_group_2, n_g1, n_g2) = ttnn.split_work_to_cores(
            split_grid, total_tiles, row_wise=True
        )
        range_sizes = []
        for group, n_t in ((core_group_1, n_g1), (core_group_2, n_g2)):
            if n_t == 0:
                continue
            range_sizes += [n_t] * len(_ordered_cores(group))
        cores = _ordered_cores(all_cores)
        assert len(cores) == len(range_sizes) == num_cores
        stride = CORE_ORDER_STRIDE
        while math.gcd(stride, num_cores) != 1:
            stride += 1
        assignments = []
        start_t = 0
        for k, n_t in enumerate(range_sizes):
            assignments.append((cores[(k * stride) % num_cores], start_t, n_t, ROLE_SELF))
            start_t += n_t
    assert sum(a[2] for a in assignments) == total_tiles

    max_cols_per_core = max((s + n - 1) // Ht - s // Ht + 1 for _, s, n, _r in assignments)
    col_block = min(max_cols_per_core, COL_BLOCK_CAP)
    num_col_blocks_max = _div_up(max_cols_per_core, col_block)
    bcast_depth = 1 if num_col_blocks_max == 1 else 2
    replicate_split = int(bool(REPLICATE_SPLIT) and REPLICATE_CPU_ROWS >= FACE_ROWS and num_col_blocks_max == 1)

    # ---- CB ----
    slot_bytes = page_size // 2 if HALF_TILE else page_size  # one CB page = one broadcast slot
    cb_bcast_tiles = ttnn.CBDescriptor(
        total_size=bcast_depth * col_block * slot_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_BCAST_TILES,
                data_format=input_tensor.dtype,
                page_size=slot_bytes,
            )
        ],
    )

    # ---- Kernels ----
    reader_ct_args = [
        CB_BCAST_TILES,
        Ht,
        col_block,
        page_size,
        row_fetch_bytes,
        face_bytes,
        face_row_bytes,
        REPLICATE_CPU_ROWS,
        READER_WRITE_EIGHTHS,
        Wt,
        int(bool(HALF_TILE)),
        ROW_FETCH_REQUESTS,
        int(bool(REPLICATE_NOC_FANOUT)),
        replicate_split,
        SEM_FACE1_BUILT,
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer_ct_args = [
        CB_BCAST_TILES,
        Ht,
        Wt,
        page_size,
        READER_WRITE_EIGHTHS,
        int(bool(HALF_TILE)),
        replicate_split,
        SEM_FACE1_BUILT,
        face_bytes,
        face_row_bytes,
        row_fetch_bytes,
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer_ct_args.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core, s, n, role in assignments:
        reader_rt[core.x][core.y] = [s, n, role]
        writer_rt[core.x][core.y] = [s, n, role]

    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_expand_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address(), output_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_expand_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address(), input_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )

    descriptor = ttnn.ProgramDescriptor(
        semaphores=[ttnn.SemaphoreDescriptor(id=SEM_FACE1_BUILT, core_ranges=all_cores, initial_value=0)],
        cbs=[cb_bcast_tiles],
    )
    if mcast is not None:
        # Each core owns one column => its slot is the CB base on every core (same landing address).
        assert num_col_blocks_max == 1
        mcast.attach(descriptor, MCAST_PREFIX, [reader_kernel], SEM_MCAST_FIRST)
    else:
        ttnn.attach_absent_mcast(reader_kernel, MCAST_PREFIX)
    descriptor.kernels = [reader_kernel, writer_kernel]
    plan = {
        "regime": REGIME_R2 if mcast is not None else REGIME,
        "num_cores": num_cores,
        "total_tiles": total_tiles,
        "Ht": Ht,
        "Wt": Wt,
        "col_block": col_block,
        "bcast_depth": bcast_depth,
        "row_fetch_bytes": row_fetch_bytes,
        "max_cols_per_core": max_cols_per_core,
        "replicate_cpu_rows": REPLICATE_CPU_ROWS,
        "core_order_stride": stride,
        "reader_write_eighths": READER_WRITE_EIGHTHS,
        "split_cores": split_cores,
        "max_cores": MAX_CORES,
        "min_tiles_per_core": MIN_TILES_PER_CORE,
        "half_tile": int(bool(HALF_TILE)),
        "slot_bytes": slot_bytes,
        "row_fetch_requests": ROW_FETCH_REQUESTS,
        "replicate_noc_fanout": int(bool(REPLICATE_NOC_FANOUT)),
        "replicate_split": replicate_split,
        "col_group_size": group_size,
        "col_group_mcast": int(mcast is not None),
        "col_group_row_wise": int(bool(COL_GROUP_ROW_WISE)),
    }
    return descriptor, plan


def get_program(input_tensor, output_tensor):
    """Return (ProgramDescriptor, plan); built once per geometry, addresses refreshed per call."""
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    key = (
        device.id(),
        tuple(input_tensor.shape),
        tuple(output_tensor.shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        str(output_tensor.memory_config()),
        (grid.x, grid.y),
    )
    entry = _cache.get(key)
    if entry is None:
        entry = _build(input_tensor, output_tensor, grid)
        _cache[key] = entry
    descriptor, plan = entry
    kernels = descriptor.kernels
    kernels[0].common_runtime_args = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    kernels[1].common_runtime_args = [output_tensor.buffer_address(), input_tensor.buffer_address()]
    descriptor.kernels = kernels
    return descriptor, plan


# ---------------------------------------------------------------------------
# Regime RG (Refinement 4): every call outside R1 — any rank, 2- or 4-byte dtype, TILE or ROW_MAJOR,
# any expanded dim. Output pages (tiles / sticks) are walked in a permuted order with the expanded
# dims innermost, so each run of R = prod(expanded extents) pages ("segment") shares one source page:
# the reader fetches + builds it once (last-two-dim broadcast in place in L1), the writer writes it R
# times — R1's column trick, generalized. The linear split of that order over the grid is R1's too.
# ---------------------------------------------------------------------------

REGIME_RG = "RG-generic-strided"
CB_GENERIC_PAGES = 0
# Block knob: L1 budget of one block of slots (segments); the CB holds two blocks so the reader's
# fetch + build of block b+1 overlaps the writer's writes of block b.
GENERIC_BLOCK_BYTES = 64 * 1024
# Grid-size knob: the split uses at most ceil(output bytes / GENERIC_MIN_BYTES_PER_CORE) cores
# (1 = whole grid whenever there are enough pages).
GENERIC_MIN_BYTES_PER_CORE = 1
GENERIC_MAX_DIMS = 8  # == MAX_DIMS of g6_expand_generic_{reader,writer}.cpp


def _round_up(a, b):
    return _div_up(a, b) * b


def _merge(dims):
    """Merge adjacent (extent, src_stride, out_stride) dims that walk contiguously in both tensors."""
    merged = []
    for e, s, o in dims:
        if merged and merged[-1][1] == e * s and merged[-1][2] == e * o:
            merged[-1] = (merged[-1][0] * e, s, o)
        else:
            merged.append((e, s, o))
    return merged


def generic_unit_dims(in_shape, out_shape, is_tile):
    """(outer, inner, in_pages, out_pages, bcast_h, bcast_w).

    outer: [(extent, src_stride, out_stride)] of the dims that move the source page; inner: the same
    for the expanded dims (src_stride 0), walked innermost. Size-1 dims dropped, contiguous merged."""
    rank = len(out_shape)
    inp = [1] * (rank - len(in_shape)) + list(in_shape)
    out = list(out_shape)
    if len(out) < 2:
        out, inp = [1] * (2 - len(out)) + out, [1] * (2 - len(inp)) + inp
    bcast_w = int(inp[-1] == 1 and out[-1] > 1)
    if is_tile:
        bcast_h = int(inp[-2] == 1 and out[-2] > 1)
        unit_out = out[:-2] + [_div_up(out[-2], TILE_H), _div_up(out[-1], TILE_W)]
        unit_in = inp[:-2] + [_div_up(inp[-2], TILE_H), _div_up(inp[-1], TILE_W)]
    else:
        bcast_h = 0
        unit_out, unit_in = out[:-1], inp[:-1]
    n = len(unit_out)
    src_strides, out_strides = [0] * n, [0] * n
    acc_in = acc_out = 1
    for k in range(n - 1, -1, -1):
        src_strides[k] = 0 if unit_in[k] == 1 else acc_in
        out_strides[k] = acc_out
        acc_in *= unit_in[k]
        acc_out *= unit_out[k]
    dims = [(e, s, o) for e, s, o in zip(unit_out, src_strides, out_strides) if e > 1]
    outer = _merge([d for d in dims if d[1] != 0])
    inner = _merge([d for d in dims if d[1] == 0])
    return outer, inner, acc_in, acc_out, bcast_h, bcast_w


def _build_generic(input_tensor, output_tensor, grid):
    is_tile = input_tensor.layout == ttnn.TILE_LAYOUT
    in_shape = list(input_tensor.shape)
    out_shape = list(output_tensor.shape)
    outer, inner, in_pages, total, bcast_h, bcast_w = generic_unit_dims(in_shape, out_shape, is_tile)
    walk = outer + inner or [(1, 0, 0)]
    if len(walk) > GENERIC_MAX_DIMS:
        raise RuntimeError(f"g6_expand: {len(walk)} non-mergeable page dims exceed {GENERIC_MAX_DIMS}")
    seg_len = math.prod(e for e, _, _ in inner)
    assert math.prod(e for e, _, _ in walk) == total
    assert input_tensor.buffer_num_pages() == in_pages, (input_tensor.buffer_num_pages(), in_pages, in_shape)
    assert output_tensor.buffer_num_pages() == total, (output_tensor.buffer_num_pages(), total, out_shape)

    elem_size = input_tensor.element_size()
    in_page_bytes = input_tensor.buffer_page_size()
    out_page_bytes = output_tensor.buffer_page_size()
    align = max(ttnn.get_dram_alignment(), ttnn.get_l1_alignment())
    slot_bytes = _round_up(max(in_page_bytes, out_page_bytes, 4), align)

    split_cores = max(1, min(grid.x * grid.y, _div_up(total * out_page_bytes, GENERIC_MIN_BYTES_PER_CORE)))
    grid_set = ttnn.num_cores_to_corerangeset(split_cores, grid, True)
    (num_cores, all_cores, core_group_1, core_group_2, n_g1, n_g2) = ttnn.split_work_to_cores(
        grid_set, total, row_wise=True
    )
    ranges = []
    start = 0
    for group, n in ((core_group_1, n_g1), (core_group_2, n_g2)):
        if n == 0:
            continue
        for core in _ordered_cores(group):
            ranges.append((core, start, n))
            start += n
    assert start == total
    max_segs = max((s + n - 1) // seg_len - s // seg_len + 1 for _, s, n in ranges)
    block = max(1, min(max_segs, GENERIC_BLOCK_BYTES // slot_bytes))

    cb = ttnn.CBDescriptor(
        total_size=2 * block * slot_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_GENERIC_PAGES, data_format=input_tensor.dtype, page_size=slot_bytes)
        ],
    )
    reader_ct = [
        CB_GENERIC_PAGES,
        int(is_tile),
        elem_size,
        in_page_bytes,
        slot_bytes,
        bcast_h,
        bcast_w,
        out_shape[-1] if out_shape else 1,
        block,
        len(outer),
        seg_len,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct = [CB_GENERIC_PAGES, out_page_bytes, slot_bytes, block, len(walk), seg_len]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core, s, n in ranges:
        reader_rt[core.x][core.y] = [s, n]
        writer_rt[core.x][core.y] = [s, n]
    reader_dims = [v for e, s, _ in outer for v in (e, s)]
    writer_dims = [v for e, _, o in walk for v in (e, o)]

    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_expand_generic_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()] + reader_dims,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_expand_generic_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()] + writer_dims,
        config=ttnn.WriterConfigDescriptor(),
    )
    descriptor = ttnn.ProgramDescriptor(kernels=[reader_kernel, writer_kernel], semaphores=[], cbs=[cb])
    plan = {
        "regime": REGIME_RG,
        "num_cores": num_cores,
        "total_pages": total,
        "outer": outer,
        "inner": inner,
        "seg_len": seg_len,
        "bcast_h": bcast_h,
        "bcast_w": bcast_w,
        "block": block,
        "slot_bytes": slot_bytes,
    }
    return descriptor, plan, (reader_dims, writer_dims)


def get_generic_program(input_tensor, output_tensor):
    """Regime RG: (ProgramDescriptor, plan); built once per geometry, addresses refreshed per call."""
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    key = (
        "RG",
        device.id(),
        tuple(input_tensor.shape),
        tuple(output_tensor.shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        str(output_tensor.memory_config()),
        (grid.x, grid.y),
    )
    entry = _cache.get(key)
    if entry is None:
        entry = _build_generic(input_tensor, output_tensor, grid)
        _cache[key] = entry
    descriptor, plan, (reader_dims, writer_dims) = entry
    kernels = descriptor.kernels
    kernels[0].common_runtime_args = [input_tensor.buffer_address()] + reader_dims
    kernels[1].common_runtime_args = [output_tensor.buffer_address()] + writer_dims
    descriptor.kernels = kernels
    return descriptor, plan
