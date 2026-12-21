# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""ds41_kv_compressor — ProgramDescriptor (one program per (ratio, rows); valid / eps / addresses are RT args).

Work unit: UNIT_TOKENS consecutive tokens (p rows) x all columns. Units are spread as contiguous ranges over
every core of the device's compute grid. See op_design.md (Blocking Model, Work Distribution, L1 ledger).
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- single sources of truth for the block / depth knobs (op_design.md "Axes", "Buffer-depth knobs") ---
UNIT_TOKENS = 8  # one 512-B half face of an fp32 tile per column segment
P_DEPTH = 2  # units of input buffered (reader runs one unit ahead)
OUT_DEPTH = 2  # units of output buffered (writer drains one unit behind)
NSPLIT = 2  # a unit is pushed in two parts: compute pools part 0 while part 1 is in flight (Perf 1)
# The writer (BRISC, NoC 1) gathers half of every unit's p col tiles for the reader (Perf 1,
# perf_experiments/gather_split_noc; ratio 1 measured best at a half share too: 8 cols 18.3 us vs 4: 18.5, 0: 19.2).
SEM_GATHER = 0  # local semaphore: the writer's finished gather parts
# Records split (perf_experiments/tail_overlap): the reader (NCRISC) consumes cb_record_words and assembles record
# rows [0, rows_per_unit // 2) after its gather, the writer the rest after its latent writes; compute pushes the latent
# from a first commit before the encode, so the latent writes overlap the encode. Half the rows each: measured best.
SEM_REC_READY = 1
SEM_REC_DONE = 2

# CB slots (semantic names; indices are arbitrary distinct slots)
CB_P_CHUNKS = 0
CB_ROPE_TABLES = 1
CB_WEIGHT_TILES = 2
CB_LATENT_OUT = 3
CB_RECORD_WORDS = 4
CB_WRITER_SCRATCH = 5

RECORD_BYTES = 320
SCRATCH_PAGE = 1024


def unit_geometry(ratio):
    """Per-unit tile counts for the ratio (op_design.md "Circular Buffers")."""
    if ratio == 2:
        return dict(tiles_in=8, x_tiles=2, r_tiles=1, w_tiles=1, rows_per_unit=UNIT_TOKENS // 2)
    return dict(tiles_in=4, x_tiles=4, r_tiles=2, w_tiles=2, rows_per_unit=UNIT_TOKENS)


def _cb(index, dtype, page_size, num_pages, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def split_units(num_units, num_cores_avail):
    """Contiguous unit ranges: (first, count) per used core; the first `num_units % cores` get one extra."""
    cores = min(num_units, num_cores_avail)
    base, extra = divmod(num_units, cores)
    ranges, first = [], 0
    for i in range(cores):
        count = base + (1 if i < extra else 0)
        ranges.append((first, count))
        first += count
    return ranges


def create_program_descriptor(
    p, norm_weight, cos, sin, latent, records, *, ratio, rows, valid, eps_bits, compute_config
):
    g = unit_geometry(ratio)
    num_units = rows // UNIT_TOKENS

    device = p.device()
    grid = device.compute_with_storage_grid_size()
    all_cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    ranges = split_units(num_units, len(all_cores))
    used = all_cores[: len(ranges)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in used])

    p_page = p.buffer_page_size()  # fp32 tile, 4096
    tab_page = cos.buffer_page_size()  # bf16 tile, 2048
    lat_page = latent.buffer_page_size()  # bf16 tile, 2048
    rec_word_page = ttnn.tile_size(ttnn.uint32)  # 4096
    scratch_pages = 1 + (g["rows_per_unit"] * RECORD_BYTES + SCRATCH_PAGE - 1) // SCRATCH_PAGE + 1

    cbs = [
        _cb(CB_P_CHUNKS, ttnn.float32, p_page, P_DEPTH * g["tiles_in"], core_set),
        _cb(CB_ROPE_TABLES, ttnn.bfloat16, tab_page, P_DEPTH * 2, core_set),
        _cb(CB_WEIGHT_TILES, ttnn.bfloat16, tab_page, g["w_tiles"], core_set),
        _cb(CB_LATENT_OUT, ttnn.bfloat16, lat_page, OUT_DEPTH * g["x_tiles"], core_set),
        _cb(CB_RECORD_WORDS, ttnn.uint32, rec_word_page, OUT_DEPTH * g["r_tiles"], core_set),
        _cb(CB_WRITER_SCRATCH, ttnn.uint8, SCRATCH_PAGE, scratch_pages, core_set),
    ]

    # ---------------- reader ----------------
    p_wt = p.padded_shape[-1] // 32
    brisc_cols = p_wt // 2
    if max(c for _, c in ranges) > P_DEPTH:
        raise RuntimeError("ds41_kv_compressor: the writer's gather share assumes <= P_DEPTH units per core")
    reader_ct = [
        ratio,
        CB_P_CHUNKS,
        CB_ROPE_TABLES,
        g["tiles_in"],
        p_wt,
        UNIT_TOKENS,
        NSPLIT,
        brisc_cols,
        SEM_GATHER,
    ]
    nc_rows = g["rows_per_unit"] // 2
    reader_ct += [
        CB_RECORD_WORDS,
        CB_WRITER_SCRATCH,
        g["r_tiles"],
        g["rows_per_unit"],
        RECORD_BYTES,
        nc_rows,
        SEM_REC_READY,
        SEM_REC_DONE,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(p).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(cos).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(sin).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(records).get_compile_time_args())
    reader_rt = ttnn.RuntimeArgs()

    # ---------------- writer ----------------
    writer_ct = [
        ratio,
        CB_WEIGHT_TILES,
        CB_LATENT_OUT,
        CB_RECORD_WORDS,
        CB_WRITER_SCRATCH,
        g["x_tiles"],
        g["r_tiles"],
        g["w_tiles"],
        g["rows_per_unit"],
        RECORD_BYTES,
        CB_P_CHUNKS,
        g["tiles_in"],
        p_wt,
        NSPLIT,
        brisc_cols,
        SEM_GATHER,
    ]
    writer_ct += [nc_rows, SEM_REC_READY, SEM_REC_DONE, OUT_DEPTH]
    writer_ct.extend(ttnn.TensorAccessorArgs(norm_weight).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(latent).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(records).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(p).get_compile_time_args())
    writer_rt = ttnn.RuntimeArgs()

    # ---------------- compute ----------------
    compute_ct = [
        ratio,
        CB_P_CHUNKS,
        CB_ROPE_TABLES,
        CB_WEIGHT_TILES,
        CB_LATENT_OUT,
        CB_RECORD_WORDS,
        g["tiles_in"],
        g["x_tiles"],
        g["r_tiles"],
        g["w_tiles"],
        NSPLIT,
    ]
    compute_rt = ttnn.RuntimeArgs()

    for core, (first, count) in zip(used, ranges):
        reader_rt[core.x][core.y] = [
            p.buffer_address(),
            cos.buffer_address(),
            sin.buffer_address(),
            first,
            count,
            records.buffer_address(),
            valid,
        ]
        writer_rt[core.x][core.y] = [
            norm_weight.buffer_address(),
            latent.buffer_address(),
            records.buffer_address(),
            first,
            count,
            valid,
            p.buffer_address(),
        ]
        compute_rt[core.x][core.y] = [count, eps_bits]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ds41_kv_compressor_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ds41_kv_compressor_writer.cpp"),
        core_ranges=core_set,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_config.math_fidelity,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=True,  # 8 fp32 DEST tiles: one unit lives in DEST at once (op_design.md "Mechanism caps")
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_P_CHUNKS] = ttnn.UnpackToDestMode.UnpackToDestFp32  # p reaches DEST as exact fp32 (not TF32 srcA)
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ds41_kv_compressor_compute.cpp"),
        core_ranges=core_set,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=cfg,
    )

    sems = [ttnn.SemaphoreDescriptor(id=SEM_GATHER, core_ranges=core_set, initial_value=0)]
    sems += [
        ttnn.SemaphoreDescriptor(id=SEM_REC_READY, core_ranges=core_set, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_REC_DONE, core_ranges=core_set, initial_value=0),
    ]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
