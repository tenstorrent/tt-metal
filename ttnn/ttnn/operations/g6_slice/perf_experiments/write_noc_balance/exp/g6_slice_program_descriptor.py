# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""ProgramDescriptor for g6_slice: one reader (NCRISC/NoC0) and one writer (BRISC/NoC1) per core.

Begins and buffer addresses are runtime args (common to every core); shapes, block size and
regime flags are compile-time args. The descriptor is built once per plan-cache key and a hit
rewrites only the two buffer-address slots (`patch_address`).
"""

import os
from pathlib import Path

import ttnn

# write_noc_balance experiment: per-core NoC policy. A core in the "swapped" group reads on NoC1 and writes on
# NoC0; the others read on NoC0 and write on NoC1 (the op's default). Env G6X_POLICY picks the group.
G6X_POLICY = os.environ.get("G6X_POLICY", "base")
# G6X_DYN=1: one reader + one writer (one lean kernel) in DM_DYNAMIC_NOC mode, NoC per core as a runtime arg,
# instead of two kernel groups with dedicated NoCs.
G6X_DYN = os.environ.get("G6X_DYN", "0") == "1"


# Recommended policy (kmod3g64): in programs with >= G6X_MIN_CORES cores, every 3rd core of the assignment order
# reads on NoC1 and writes on NoC0. Fewer cores: every core on the default NoCs (one kernel group, base program).
G6X_MIN_CORES = 64


def _swapped(x, y, k, gx, gy, n=None):
    p = G6X_POLICY
    if p == "kmod3g64":
        return n is not None and n >= G6X_MIN_CORES and k % 3 == 0
    if p == "base":
        return False
    if p == "samesplit":  # control: two kernel groups (k % 3), both on the default NoCs
        return k % 3 == 0
    if p == "swap":
        return True
    if p == "col":
        return x % 2 == 1
    if p == "row":
        return y % 2 == 1
    if p == "checker":
        return (x + y) % 2 == 1
    if p == "k2":
        return k % 2 == 1
    if p == "xeast":
        return x >= gx // 2
    if p == "xwest":
        return x < gx // 2
    if p == "ysouth":
        return y >= gy // 2
    if p == "ynorth":
        return y < gy // 2
    if p.startswith("xset:"):  # xset:1,3,5 -> those logical columns swapped
        return x in {int(v) for v in p[5:].split("_")}
    if p.startswith("kmod:"):  # kmod:4 -> every 4th core in assignment order
        return k % int(p[5:]) == 0
    if p.startswith("xymod:"):  # xymod:4 -> (x + 2y) % 4 == 0, a diagonal lattice of 1/4 of the grid
        return (x + 2 * y) % int(p[6:]) == 0
    if p.startswith("yset:"):
        return y in {int(v) for v in p[5:].split("_")}
    raise ValueError(f"G6X_POLICY={p!r}")


KERNEL_DIR = Path(__file__).parent / "kernels"

FACE_DIM = 16  # face height/width of a 32x32 tile (g6_slice::FACE_DIM in g6_slice_runs.hpp)

CB_SLICE_PAGES = 0  # staging pages: reader -> writer
CB_RIGHT_COL_TILE = 1  # col_realign only: right input tile column, reader-private scratch
CB_X_SHARD = 2  # shard_gather only: x's local shard, zero copy (read in place by the reader)
CB_OUT_SHARD = 3  # shard_gather only: out's local shard, zero copy (stored into by the writer)

# Common runtime-arg slot of each kernel's buffer address (patched on a plan-cache hit).
READER_X_ADDR_SLOT = 0
READER_STARTS_ADDR_SLOT = 8  # device_begin_copy: the starts tensor (0 in host-list programs)
WRITER_OUT_ADDR_SLOT = 0
READER_KERNEL_INDEX = 0
WRITER_KERNEL_INDEX = 1


# --- Run lists (Perf 1, shift_runs): built here, packed into common runtime args, replayed by the kernels -------
# A 32x32 tile is four 16x16 faces stored face by face (0: rows 0-15 / cols 0-15, 1: rows 0-15 / cols 16-31,
# 2: rows 16-31 / cols 0-15, 3: rows 16-31 / cols 16-31), row-major inside a face. A run is
# (src_tile, src_offset, dst_offset, bytes); src_tile 1 = the input tile below the upper one.
TILE_DIM = 32
MAX_RUNS = 8  # g6_slice::MAX_RUNS
RUN_LIST_WORDS = 1 + 2 * MAX_RUNS  # g6_slice::RUN_LIST_WORDS
COL_HALF_LEFT, COL_HALF_RIGHT, COL_HALF_BOTH = 1, 2, 3
# Reader spans of one tile with the same shift merge across a junk gap of up to READ_MERGE_GAP bytes: one 544-B
# read beats 2 x 32 B (the DRAM request count is what costs; w1390 9.3 -> 6.5 us). 2048 regressed fp32 narrow
# columns (710: 1.196x); 496 is flat there. Writer runs widen to WRITE_ALIGN-byte destination boundaries over
# padding (whole DRAM write atoms: w1390 10.8 -> 6.3 us); writer runs are not merged.
READ_MERGE_GAP = 496
WRITE_ALIGN = 64


def _append_run(runs, src_tile, src, dst, nbytes):
    if runs:
        t, s0, d0, b0 = runs[-1]
        if t == src_tile and s0 + b0 == src and d0 + b0 == dst:
            runs[-1] = (t, s0, d0, b0 + nbytes)
            return
    runs.append((src_tile, src, dst, nbytes))


def _face_offset(row, col_half, face_row_bytes):
    return ((row // FACE_DIM) * 2 + col_half) * FACE_DIM * face_row_bytes + (row % FACE_DIM) * face_row_bytes


def _row_band(runs, src_tile, r0, r1, halves, face_row_bytes):
    """Rows [r0, r1) of a tile, at their natural positions in source and destination."""
    for half in range(2):
        a, b = max(r0, half * FACE_DIM), min(r1, (half + 1) * FACE_DIM)
        if a >= b:
            continue
        for col_half in range(2):
            if halves & (1 << col_half):
                at = _face_offset(a, col_half, face_row_bytes)
                _append_run(runs, src_tile, at, at, (b - a) * face_row_bytes)


def _fetch_runs(off, rv, halves, face_row_bytes):
    """Reader: the bands of input rows that output rows [0, rv) draw from, landed at their natural positions."""
    runs = []
    upper = min(TILE_DIM - off, rv)
    _row_band(runs, 0, off, off + upper, halves, face_row_bytes)
    _row_band(runs, 1, 0, rv - upper, halves, face_row_bytes)
    return runs


def _store_runs(off, rv, halves, face_row_bytes):
    """Writer: output rows [0, rv) from staging rows (i + off) mod 32, split at face boundaries and the wrap."""
    runs, i = [], 0
    while i < rv:
        s = (i + off) % TILE_DIM
        rows = min(rv - i, FACE_DIM - i % FACE_DIM, FACE_DIM - s % FACE_DIM)
        for col_half in range(2):
            if halves & (1 << col_half):
                _append_run(
                    runs,
                    0,
                    _face_offset(s, col_half, face_row_bytes),
                    _face_offset(i, col_half, face_row_bytes),
                    rows * face_row_bytes,
                )
        i += rows
    return runs


def _overlaps(runs, skip, lo, hi):
    return any(k not in skip and r[2] < hi and lo < r[2] + r[3] for k, r in enumerate(runs))


def _merge_spans(runs, max_gap):
    """Merge two runs of one tile with the same src->dst shift when the destination gap between them is <= max_gap
    and lands on no other run's destination (junk staging bytes / output padding)."""
    runs = list(runs)
    merged = max_gap > 0
    while merged:
        merged = False
        for i in range(len(runs)):
            for j in range(len(runs)):
                ta, sa, da, ba = runs[i]
                tb, sb, db, bb = runs[j]
                if i == j or ta != tb or sb < sa + ba or db - sb != da - sa or db < da:
                    continue
                if db - (da + ba) > max_gap or _overlaps(runs, (i, j), da + ba, db):
                    continue
                runs[i] = (ta, sa, da, db + bb - da)
                del runs[j]
                merged = True
                break
            if merged:
                break
    return runs


def _align_spans(runs, align, page_bytes):
    """Widen each run outward to `align`-byte destination boundaries over bytes no other run writes."""
    out = []
    for i, (t, s, d, b) in enumerate(runs):
        lo, hi = d // align * align, (d + b + align - 1) // align * align
        grow_lo, grow_hi = d - lo, hi - (d + b)
        if grow_lo and s >= grow_lo and not _overlaps(runs, (i,), lo, d):
            s, d, b = s - grow_lo, d - grow_lo, b + grow_lo
        if (
            grow_hi
            and s + b + grow_hi <= page_bytes
            and hi <= page_bytes
            and not _overlaps(runs, (i,), hi - grow_hi, hi)
        ):
            b += grow_hi
        out.append((t, s, d, b))
    return out


def _pack_runs(runs):
    assert len(runs) <= MAX_RUNS, runs
    words = [len(runs)]
    for t, s, d, b in runs:
        words += [s | (d << 16), b | (t << 16)]
    return words + [0] * (RUN_LIST_WORDS - len(words))


def _run_lists(plan, page_bytes, row_runs, w_shift, left_half_last_col):
    """(reader words, writer words): 6 reader lists (fetch full / last, right full / last, narrow full / last) and
    4 writer lists (store full / last, narrow full / last); empty lists when the program moves whole pages."""
    reader, writer = [[]] * 6, [[]] * 4
    if row_runs or left_half_last_col:
        frb = page_bytes // (4 * FACE_DIM)  # 16- or 32-bit tiles only (row_runs / col_realign / narrow column)
        off, c, rv = plan["row_offset_in_tile"], plan["col_offset_in_tile"], plan["rows_last_tile_row"]
        left = COL_HALF_RIGHT if w_shift and c >= FACE_DIM else COL_HALF_BOTH
        right = COL_HALF_LEFT if c <= FACE_DIM else COL_HALF_BOTH
        off_n, rv_n = (off, rv) if row_runs else (0, TILE_DIM)
        reader = [
            _fetch_runs(off, TILE_DIM, left, frb),
            _fetch_runs(off, rv, left, frb),
            _fetch_runs(off, TILE_DIM, right, frb),
            _fetch_runs(off, rv, right, frb),
            _fetch_runs(off_n, TILE_DIM, COL_HALF_LEFT, frb),
            _fetch_runs(off_n, rv_n, COL_HALF_LEFT, frb),
        ]
        writer = [
            _store_runs(off, TILE_DIM, COL_HALF_BOTH, frb),
            _store_runs(off, rv, COL_HALF_BOTH, frb),
            _store_runs(off_n, TILE_DIM, COL_HALF_LEFT, frb),
            _store_runs(off_n, rv_n, COL_HALF_LEFT, frb),
        ]
    reader_words = [w for runs in reader for w in _pack_runs(_merge_spans(runs, READ_MERGE_GAP))]
    writer_words = [w for runs in writer for w in _pack_runs(_align_spans(runs, WRITE_ALIGN, page_bytes))]
    return reader_words, writer_words


def _cb(index, num_pages, page_bytes, dtype, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_bytes,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _dm_config(processor, swap_nocs):
    """noc_placement knob: reader NCRISC / writer BRISC on their default NoCs, or on each other's NoC."""
    reader = processor == ttnn.DataMovementProcessor.RISCV_1
    if not swap_nocs:
        return ttnn.ReaderConfigDescriptor() if reader else ttnn.WriterConfigDescriptor()
    noc = ttnn.NOC.NOC_1 if reader else ttnn.NOC.NOC_0
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def _sharded_cbs(input_tensor, output_tensor):
    return [
        ttnn.cb_descriptor_from_sharded_tensor(CB_X_SHARD, input_tensor),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT_SHARD, output_tensor),
    ]


def _patch_address(descriptor, input_tensor, output_tensor, starts):
    for ri in range(READER_KERNEL_INDEX, len(descriptor.kernels), 2):
        reader_common = descriptor.kernels[ri].common_runtime_args
        reader_common[READER_X_ADDR_SLOT] = input_tensor.buffer_address()
        if isinstance(starts, ttnn.Tensor):
            reader_common[READER_STARTS_ADDR_SLOT] = starts.buffer_address()
        descriptor.kernels[ri + 1].common_runtime_args[WRITER_OUT_ADDR_SLOT] = output_tensor.buffer_address()
    if input_tensor.memory_config().is_sharded():
        # The shard CBs are the last two: rebind them to this call's buffers.
        cbs = descriptor.cbs
        for i, fresh in zip((len(cbs) - 2, len(cbs) - 1), _sharded_cbs(input_tensor, output_tensor)):
            cbs[i].set_buffer_from_cb(fresh)


def create_program_descriptor(input_tensor, output_tensor, plan, starts=None):
    """Returns (descriptor, patch_address)."""
    if plan["lean"]:
        return _create_lean_descriptor(input_tensor, output_tensor, plan)
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    page_bytes = plan["page_bytes"]
    block_pages = plan["block_pages"]
    cb_depth = plan["cb_depth"]
    all_cores = plan["all_cores"]
    regime = plan["regime"]
    tensor_in_ht_tiles = plan["tensor_in_ht_tiles"]
    tensor_in_wt_tiles = plan["tensor_in_wt_tiles"]
    tensor_out_ht_tiles = plan["tensor_out_ht_tiles"]
    tensor_out_wt_tiles = plan["tensor_out_wt_tiles"]
    rows_last_tile_row = plan["rows_last_tile_row"]
    cols_last_tile_col = plan["cols_last_tile_col"]

    sticks = int(plan["sticks"])  # stick_copy: ROW_MAJOR pages; compiled out of every TILE program
    row_runs = int(regime in ("row_runs", "col_realign"))
    w_shift = int(regime == "col_realign")
    # block_rows: block-format row shift. The reader fetches the (<= 2) whole input tiles and re-composes
    # the output's rows (face rows + their shared-exponent bytes) in place; the writer stores whole pages.
    block_rows = int(regime == "block_rows")

    # The last tile column's right face half (cols 16..31) holds no logical column: leave it unmoved.
    # col_realign chooses its face halves from the column offset instead.
    left_half_last_col = int(
        not plan["whole_page_last_col"] and not w_shift and not block_rows and cols_last_tile_col <= FACE_DIM
    )
    if input_tensor.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        left_half_last_col = 0  # shared exponents: block formats move whole tiles / whole face rows

    cbs = [_cb(CB_SLICE_PAGES, cb_depth * block_pages, page_bytes, input_tensor.dtype, all_cores)]
    if w_shift or block_rows:
        cbs.append(_cb(CB_RIGHT_COL_TILE, block_pages, page_bytes, input_tensor.dtype, all_cores))
    sharded = int(plan["sharded"])
    if sharded:
        cbs.extend(_sharded_cbs(input_tensor, output_tensor))  # last two (see _patch_address)

    stagger = plan["stagger_stride"] > 0
    affine = plan["segments"] is not None  # bank_affinity

    device_begin = plan["device_begin"]
    if device_begin is None:
        device_begin = {"slot": 0, "clamp_q": 0, "unit_pages": 0, "unit_bytes": 0}
        starts_args, starts_page_bytes, starts_bytes, starts_addr = ttnn.TensorAccessorArgs(), 0, 0, 0
    else:
        starts_args = ttnn.TensorAccessorArgs(starts)
        starts_page_bytes = starts.buffer_aligned_page_size()
        starts_bytes = starts.buffer_page_size()
        starts_addr = starts.buffer_address()

    reader_ct_args = [
        CB_SLICE_PAGES,
        CB_RIGHT_COL_TILE,
        page_bytes,
        block_pages,
        tensor_in_ht_tiles,
        tensor_in_wt_tiles,
        n4[1],
        tensor_out_ht_tiles,
        tensor_out_wt_tiles,
        m4[1],
        rows_last_tile_row,
        cols_last_tile_col,
        row_runs,
        w_shift,
        left_half_last_col,
        sticks,
        plan["x_page_bytes"],
        plan["stick_bytes"],
        sharded,
        plan["shard_wt"],
        int(plan["device_begin"] is not None),
        device_begin["slot"],
        device_begin["unit_pages"],
        device_begin["unit_bytes"],
        device_begin["clamp_q"],
        starts_page_bytes,
        starts_bytes,
        CB_X_SHARD,
        plan["read_trids"],
        cb_depth,
        int(stagger),
        block_rows,
        int(affine),
        plan["page_stride"],
        plan["coalesce"],
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct_args.extend(starts_args.get_compile_time_args())

    writer_ct_args = [
        CB_SLICE_PAGES,
        page_bytes,
        block_pages,
        tensor_out_ht_tiles,
        tensor_out_wt_tiles,
        rows_last_tile_row,
        row_runs,
        left_half_last_col,
        sticks,
        output_tensor.buffer_aligned_page_size(),
        plan["stick_bytes"],
        sharded,
        plan["shard_wt"],
        CB_OUT_SHARD,
        int(stagger),
        int(affine),
        plan["page_stride"],
        plan["coalesce"],
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    # Begins (normalized, rank 4): lead dims as whole indices, the last two split into tile + in-tile offset.
    reader_common_rt = [
        input_tensor.buffer_address(),  # READER_X_ADDR_SLOT
        b4[0],
        b4[1],
        plan["first_input_tile_row"],
        plan["row_offset_in_tile"],
        plan["first_input_tile_col"],
        plan["col_offset_in_tile"],
        plan["stick_byte_offset"],  # stick_copy: byte begin of the selection inside an input stick
        starts_addr,  # READER_STARTS_ADDR_SLOT
    ]
    writer_common_rt = [
        output_tensor.buffer_address(),  # WRITER_OUT_ADDR_SLOT
        plan["row_offset_in_tile"],
        plan["stick_byte_offset"],
    ]

    # Run lists follow the address slots (g6_slice::READER_RUNS_SLOT = 9, WRITER_RUNS_SLOT = 3).
    assert len(reader_common_rt) == 9 and len(writer_common_rt) == 3
    reader_runs, writer_runs = _run_lists(plan, page_bytes, row_runs, w_shift, left_half_last_col)
    reader_common_rt.extend(reader_runs)
    writer_common_rt.extend(writer_runs)

    grid = input_tensor.device().compute_with_storage_grid_size()
    groups = {False: [ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []], True: [ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), []]}
    # The walk's tile-column extent: the output width, or one shard's width (shard_gather, where shard k
    # covers output tile columns [k * shard_wt, (k + 1) * shard_wt) of every tile row).
    walk_wt = plan["shard_wt"]
    pages_per_image = tensor_out_ht_tiles * walk_wt

    def coord(page):
        """Output page -> walk coordinates (o0, o1, th, tw), decomposed here so the kernels never divide."""
        image = page // pages_per_image
        return image // m4[1], image % m4[1], (page // walk_wt) % tensor_out_ht_tiles, page % walk_wt

    for k, (core, core_start_page, core_pages, shard) in enumerate(plan["assignment"]):
        o0, o1, th, tw = coord(core_start_page)
        col_base = shard * walk_wt
        rot = (k * plan["stagger_stride"]) % block_pages  # bank_stagger: first page issued in each block
        g = groups[_swapped(core.x, core.y, k, grid.x, grid.y, len(plan["assignment"]))]
        reader_rt, writer_rt = g[0], g[1]
        g[2].append(core)
        reader_rt[core.x][core.y] = [core_pages, o0, o1, th, tw, col_base, shard, rot]
        writer_rt[core.x][core.y] = [core_start_page, core_pages, th, tw, col_base, rot]
        if affine:
            # bank_affinity: segment 1's length, then segment 2's start page (decomposed).
            seg1_pages, seg2_page = plan["segments"][k]
            s0, s1, sth, stw = coord(seg2_page)
            reader_rt[core.x][core.y].extend([seg1_pages, s0, s1, sth, stw])
            writer_rt[core.x][core.y].extend([seg1_pages, seg2_page, sth, stw])

    if G6X_DYN:
        merged = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
        for swap in (False, True):
            for core in groups[swap][2]:
                merged[0][core.x][core.y] = list(groups[swap][0][core.x][core.y]) + [1 if swap else 0]
                merged[1][core.x][core.y] = list(groups[swap][1][core.x][core.y]) + [0 if swap else 1]
        defines = list(plan["defines"]) + [("G6X_DYN", "1")]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / name),
                core_ranges=all_cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=list(common),
                defines=defines,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=proc, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
                ),
            )
            for name, ct, rt, common, proc, noc in (
                (
                    "g6_slice_reader.cpp",
                    reader_ct_args,
                    merged[0],
                    reader_common_rt,
                    ttnn.DataMovementProcessor.RISCV_1,
                    ttnn.NOC.NOC_0,
                ),
                (
                    "g6_slice_writer.cpp",
                    writer_ct_args,
                    merged[1],
                    writer_common_rt,
                    ttnn.DataMovementProcessor.RISCV_0,
                    ttnn.NOC.NOC_1,
                ),
            )
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), _patch_address
    kernels = []
    for swap in (False, True):
        reader_rt, writer_rt, cores = groups[swap]
        if not cores:
            continue
        ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_slice_reader.cpp"),
                core_ranges=ranges,
                compile_time_args=reader_ct_args,
                runtime_args=reader_rt,
                common_runtime_args=list(reader_common_rt),
                defines=plan["defines"],
                config=_dm_config(ttnn.DataMovementProcessor.RISCV_1, swap and G6X_POLICY != "samesplit"),
            )
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_slice_writer.cpp"),
                core_ranges=ranges,
                compile_time_args=writer_ct_args,
                runtime_args=writer_rt,
                common_runtime_args=list(writer_common_rt),
                defines=plan["defines"],
                config=_dm_config(ttnn.DataMovementProcessor.RISCV_0, swap and G6X_POLICY != "samesplit"),
            )
        )
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return descriptor, _patch_address


# ---------------------------------------------------------------------------------------------------------
# lean (Perf 1): one fused kernel per core (read -> barrier -> [stick realign] -> write -> barrier).
# ---------------------------------------------------------------------------------------------------------
LEAN_X_ADDR_SLOT = 0
LEAN_OUT_ADDR_SLOT = 1


def _lean_patch_address(descriptor, input_tensor, output_tensor, starts):
    for kd in descriptor.kernels:
        common = kd.common_runtime_args
        common[LEAN_X_ADDR_SLOT] = input_tensor.buffer_address()
        common[LEAN_OUT_ADDR_SLOT] = output_tensor.buffer_address()


def _create_lean_descriptor(input_tensor, output_tensor, plan):
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    page_bytes = plan["page_bytes"]
    all_cores = plan["all_cores"]
    in_ht, in_wt = plan["tensor_in_ht_tiles"], plan["tensor_in_wt_tiles"]
    out_ht, out_wt = plan["tensor_out_ht_tiles"], plan["tensor_out_wt_tiles"]
    l1_own = plan["l1_own"]
    split_noc = plan["lean"] == "split_noc"
    core_pages_max = max(pages for _, _, pages, _ in plan["assignment"])
    # Plain L1 scratch (never reserved / pushed); the L1-owner path reads straight into the output page.
    cbs = [] if l1_own else [_cb(CB_SLICE_PAGES, core_pages_max, page_bytes, input_tensor.dtype, all_cores)]
    ct = [
        CB_SLICE_PAGES,
        page_bytes,
        in_ht,
        in_wt,
        n4[1],
        out_ht,
        out_wt,
        m4[1],
        int(plan["sticks"]),
        plan["x_page_bytes"],
        output_tensor.buffer_aligned_page_size(),
        plan["stick_bytes"],
        int(l1_own),
        1 if split_noc else 0xFF,  # WRITE_NOC: writes on NoC1 in dynamic NoC mode, else the kernel's NoC
        0xFF,  # READ_NOC (write_noc_balance): the kernel's NoC
    ]
    ct_tail = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    ct_tail.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    common = [input_tensor.buffer_address(), output_tensor.buffer_address(), plan["stick_byte_offset"]]
    pages_per_image = out_ht * out_wt
    grid = input_tensor.device().compute_with_storage_grid_size()
    groups = {False: [ttnn.RuntimeArgs(), []], True: [ttnn.RuntimeArgs(), []]}
    for k, (core, start, pages, _) in enumerate(plan["assignment"]):
        g = groups[split_noc and _swapped(core.x, core.y, k, grid.x, grid.y, len(plan["assignment"]))]
        g[1].append(core)
        rt = g[0]
        if l1_own:
            # start = [(input page, output page), ...] of this owner core
            rt[core.x][core.y] = [pages] + [v for pair in start for v in pair]
            continue
        image = start // pages_per_image
        o0, o1 = image // m4[1], image % m4[1]
        th, tw = (start // out_wt) % out_ht, start % out_wt
        in_page = (
            (((b4[0] + o0) * n4[1] + b4[1] + o1) * in_ht + plan["first_input_tile_row"] + th) * in_wt
            + plan["first_input_tile_col"]
            + tw
        )
        rt[core.x][core.y] = [pages, start, in_page, o1, th, tw]
        if G6X_DYN and split_noc:
            sw = groups[True] is g
            rt[core.x][core.y] = [pages, start, in_page, o1, th, tw, 1 if sw else 0, 0 if sw else 1]
    if G6X_DYN and split_noc:
        merged = ttnn.RuntimeArgs()
        for swap in (False, True):
            for core in groups[swap][1]:
                merged[core.x][core.y] = list(groups[swap][0][core.x][core.y])
        groups = {False: [merged, groups[False][1] + groups[True][1]], True: [None, []]}
    kernels = []
    for swap in (False, True):
        rt, cores = groups[swap]
        if not cores:
            continue
        ct_g = list(ct)
        if swap and G6X_POLICY != "samesplit":
            ct_g[-2], ct_g[-1] = 0, 1  # writes NoC0, reads NoC1
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_slice_lean.cpp"),
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]),
                compile_time_args=ct_g + ct_tail,
                runtime_args=rt,
                common_runtime_args=list(common),
                defines=list(plan["defines"]) + ([("G6X_DYN", "1")] if G6X_DYN and split_noc else []),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_0,
                    noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC if split_noc else ttnn.NOC_MODE.DM_DEDICATED_NOC,
                ),
            )
        )
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return descriptor, _lean_patch_address
