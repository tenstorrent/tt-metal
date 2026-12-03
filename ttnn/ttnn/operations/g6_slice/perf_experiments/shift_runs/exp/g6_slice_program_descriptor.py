# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""ProgramDescriptor for g6_slice: one reader (NCRISC/NoC0) and one writer (BRISC/NoC1) per core.

Begins and buffer addresses are runtime args (common to every core); shapes, block size and
regime flags are compile-time args. The descriptor is built once per plan-cache key and a hit
rewrites only the two buffer-address slots (`patch_address`).
"""

from pathlib import Path

import ttnn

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


# --- shift_runs RT mode: host port of g6_slice_runs.hpp (TileGeometry fetch/store runs + coalesce_spans) ---
MAX_RUNS = 8
RUN_LIST_WORDS = 1 + 2 * MAX_RUNS
TILE_DIM = 32


def _append(runs, src_tile, src, dst, nbytes):
    if runs:
        t, s0, d0, b0 = runs[-1]
        if t == src_tile and s0 + b0 == src and d0 + b0 == dst:
            runs[-1] = (t, s0, d0, b0 + nbytes)
            return
    runs.append((src_tile, src, dst, nbytes))


def _offset(row, col_half, frb):
    return ((row // FACE_DIM) * 2 + col_half) * FACE_DIM * frb + (row % FACE_DIM) * frb


def _row_band(runs, src_tile, r0, r1, halves, frb):
    for half in range(2):
        a, b = max(r0, half * FACE_DIM), min(r1, (half + 1) * FACE_DIM)
        if a >= b:
            continue
        for ch in range(2):
            if halves & (1 << ch):
                at = _offset(a, ch, frb)
                _append(runs, src_tile, at, at, (b - a) * frb)


def fetch_runs(off, rv, halves, frb):
    runs = []
    upper = min(TILE_DIM - off, rv)
    _row_band(runs, 0, off, off + upper, halves, frb)
    _row_band(runs, 1, 0, rv - upper, halves, frb)
    return runs


def store_runs(off, rv, halves, frb):
    runs, i = [], 0
    while i < rv:
        s = (i + off) % TILE_DIM
        rows = min(rv - i, FACE_DIM - i % FACE_DIM, FACE_DIM - s % FACE_DIM)
        for ch in range(2):
            if halves & (1 << ch):
                _append(runs, 0, _offset(s, ch, frb), _offset(i, ch, frb), rows * frb)
        i += rows
    return runs


def coalesce_spans(runs, max_gap):
    runs = list(runs)
    if max_gap == 0:
        return runs
    merged = True
    while merged:
        merged = False
        for i in range(len(runs) - 1):
            for j in range(len(runs)):
                if i == j:
                    continue
                ta, sa, da, ba = runs[i]
                tb, sb, db, bb = runs[j]
                if ta != tb or sb < sa + ba or db - sb != da - sa or db < da:
                    continue
                lo, hi = da + ba, db
                if hi - lo > max_gap or any(
                    k not in (i, j) and runs[k][2] < hi and lo < runs[k][2] + runs[k][3] for k in range(len(runs))
                ):
                    continue
                runs[i] = (ta, sa, da, db + bb - da)
                del runs[j]
                merged = True
                break
            if merged:
                break
    return runs


def align_spans(runs, align, page_bytes):
    if align == 0:
        return list(runs)
    orig, out = list(runs), []
    for i, (t, s, d, b) in enumerate(orig):
        lo, hi = d // align * align, (d + b + align - 1) // align * align
        others = [r for k, r in enumerate(orig) if k != i]
        free = lambda a, z: not any(r[2] < z and a < r[2] + r[3] for r in others)
        gl, gh = d - lo, hi - (d + b)
        if gl and s >= gl and free(lo, d):
            s, d, b = s - gl, d - gl, b + gl
        if gh and s + b + gh <= page_bytes and hi <= page_bytes and free(hi - gh, hi):
            b += gh
        out.append((t, s, d, b))
    return out


def pack_runs(runs):
    assert len(runs) <= MAX_RUNS
    words = [len(runs)]
    for t, s, d, b in runs:
        words += [s | (d << 16), b | (t << 16)]
    return words + [0] * (RUN_LIST_WORDS - len(words))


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
    reader_common = descriptor.kernels[READER_KERNEL_INDEX].common_runtime_args
    reader_common[READER_X_ADDR_SLOT] = input_tensor.buffer_address()
    if isinstance(starts, ttnn.Tensor):
        reader_common[READER_STARTS_ADDR_SLOT] = starts.buffer_address()
    descriptor.kernels[WRITER_KERNEL_INDEX].common_runtime_args[WRITER_OUT_ADDR_SLOT] = output_tensor.buffer_address()
    if input_tensor.memory_config().is_sharded():
        # The shard CBs are the last two: rebind them to this call's buffers.
        cbs = descriptor.cbs
        for i, fresh in zip((len(cbs) - 2, len(cbs) - 1), _sharded_cbs(input_tensor, output_tensor)):
            cbs[i].set_buffer_from_cb(fresh)


def create_program_descriptor(input_tensor, output_tensor, plan, starts=None):
    """Returns (descriptor, patch_address)."""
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
    left_half_last_col = int(not w_shift and not block_rows and cols_last_tile_col <= FACE_DIM)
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

    mode, gap, gap_w, align_r, align_w = plan["shift_mode"]
    if mode == "rt":
        frb = page_bytes // (4 * FACE_DIM) if page_bytes % 1024 == 0 else 0
        off, c = plan["row_offset_in_tile"], plan["col_offset_in_tile"]
        rv_last = rows_last_tile_row
        if frb and not sticks and not block_rows:
            left = 2 if w_shift and c >= FACE_DIM else 3
            right = 1 if c <= FACE_DIM else 3
            off_n = off if row_runs else 0
            rv_n = rv_last if row_runs else TILE_DIM
            r_lists = [
                fetch_runs(off, TILE_DIM, left, frb),
                fetch_runs(off, rv_last, left, frb),
                fetch_runs(off, TILE_DIM, right, frb),
                fetch_runs(off, rv_last, right, frb),
                fetch_runs(off_n, TILE_DIM, 1, frb),
                fetch_runs(off_n, rv_n, 1, frb),
            ]
            w_lists = [
                store_runs(off, TILE_DIM, 3, frb),
                store_runs(off, rv_last, 3, frb),
                store_runs(off_n, TILE_DIM, 1, frb),
                store_runs(off_n, rv_n, 1, frb),
            ]
        else:
            r_lists, w_lists = [[]] * 6, [[]] * 4
        for lst in r_lists:
            reader_common_rt.extend(pack_runs(align_spans(coalesce_spans(lst, gap), align_r, page_bytes)))
        for lst in w_lists:
            writer_common_rt.extend(pack_runs(align_spans(coalesce_spans(lst, gap_w), align_w, page_bytes)))

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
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
        reader_rt[core.x][core.y] = [core_pages, o0, o1, th, tw, col_base, shard, rot]
        writer_rt[core.x][core.y] = [core_start_page, core_pages, th, tw, col_base, rot]
        if affine:
            # bank_affinity: segment 1's length, then segment 2's start page (decomposed).
            seg1_pages, seg2_page = plan["segments"][k]
            s0, s1, sth, stw = coord(seg2_page)
            reader_rt[core.x][core.y].extend([seg1_pages, s0, s1, sth, stw])
            writer_rt[core.x][core.y].extend([seg1_pages, seg2_page, sth, stw])

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_slice_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt,
        common_runtime_args=reader_common_rt,
        defines=plan["defines"],
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_1, plan["swap_nocs"]),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_slice_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt,
        common_runtime_args=writer_common_rt,
        defines=plan["defines"],
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_0, plan["swap_nocs"]),
    )

    kernels = [None, None]
    kernels[READER_KERNEL_INDEX] = reader
    kernels[WRITER_KERNEL_INDEX] = writer
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return descriptor, _patch_address
