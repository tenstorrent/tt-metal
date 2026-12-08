# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_cat program descriptor — regimes ``tile_runs`` and ``assemble`` (op_design.md → Blocking Model).

Regime selection is a pure function of the validated tags (never of the grid, never a per-tile runtime branch):
``tile_runs`` iff ``dim_alignment == "tile_aligned"`` (every output tile is one input tile), else ``assemble``
along the cat dim (``h``: rows shifted within tiles, Refinement 1; ``w``: columns shifted within tiles, Refinement 2).
Every variant shares the output-page split, ``cb_output_tiles``, the writer and the reader file; the reader's CT
``regime`` selects the variant, and ``assemble`` adds ``cb_staging_tiles``.

tile_runs:

The output's tile index space ``(group, cat, inner)`` folds into one axis, ``out_page`` (the output's page order):
for each group g, input k's run of ``run_k`` consecutive input pages ``g·run_k + i`` becomes output pages
``g·run_out + prefix_k + i``. The folded axis is split into contiguous ranges over the grid (row-wise, balanced ±1
tile); each core streams its range in blocks of ``BLOCK_TILES`` output pages through ``cb_output_tiles``
(``CB_DEPTH_BLOCKS`` blocks deep): the reader (NCRISC, NoC0) reads each input tile straight into the output slot it
becomes, the writer (BRISC, NoC1) writes the slots to consecutive output pages. No compute kernel: bits move
unchanged.

assemble (h): output page ``(g·Ht + t)·Wt + j`` holds output rows ``[32t, 32t + 32)``; every input k whose rows
``[off_k, off_k + along_k)`` overlap them contributes (host table ``(addr_k, along_k, off_k)``); the reader walks the
same contiguous output-page range per core, reads base contributions (``off_k % 32 == 0``) into the slot and the
others into ``cb_staging_tiles``, copies their face rows into the slot and masks the rest (op_design.md → Host
geometry, Block schedule).

assemble (w): the same walk with a group = one tile row (``matrix·Ht + ht``) and ``inner = 1``: output page
``g·Wt + t`` holds output columns ``[32t, 32t + 32)``; staged contributions are copied as column segments per valid row
(NoC self-reads when 16 B-congruent, RISC element copies otherwise). A rank-1 cat is viewed as ``(1, W)``.

Program-cache contract: CT args and CB sizes depend only on the dtype (page size), the regime flags, the buffer kinds
and whether every core holds one block (the assemble_h split-reads flag); every size along dim, offset, address, run
length and the core split is a runtime argument. All runtime args are common (geometry, core split, per-input table):
each core derives its output-page range and walker state from its logical index, so a dispatch writes no per-core
record (an empty 64-core program traces at 4.66 us/call with 8 per-core args per kernel vs 2.52 us with none). So
consecutive decode steps (one more row along dim) reuse one program.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking-model knobs: one definition each; every dependent quantity derives from these. ----
BLOCK_TILES = 8  # output pages per CB handshake and per read barrier / write flush (catalog double_buffer: 4–8)
CB_DEPTH_BLOCKS = 2  # cb_output_tiles depth in blocks: block i+1 is read while block i is written
STAGING_SOURCES_PER_TILE = 2  # assemble: cb_staging_tiles holds this × BLOCK_TILES staged (non-base) source tiles;
# a two-input seam stages <= 2 per output tile, so its blocks never flush mid-block
# assemble_h, perf lamp "Assembly placement": the writer (BRISC) works on the slots the reader fills, on bytes disjoint
# from the reader's, while the reader issues its reads (an assembled tile's reader is issue-bound: catalog split_reader)
ASSEMBLE_ZEROS_ON_WRITER = (
    True  # the writer issues the whole-face-row padding zeros (False: the reader, with its reads)
)
ASSEMBLE_SPLIT_READS = True  # the writer reads each output tile's odd-numbered direct contributions (False: reader);
# applied only when every core holds at most one block (max core tiles <= BLOCK_TILES): the writer is idle until the
# push there, while on a streaming core it is writing the previous block (measured: paged_kv_64, 2 blocks per core,
# +3.6 % with it; kv_append_decode -2.5 %, phi2_kv_decode -6.4 %, 1-2 tiles per core)
# Perf 2 (perf_experiments/decode_critical_issue): with it the writer also stages and RISC-copies the odd-numbered
# non-congruent contributions of <= 2 rows (the odd decode step's new row), into the second block of cb_output_tiles,
# which a one-block core never reserves — so it needs CB_DEPTH_BLOCKS >= 2 (asserted below; no extra L1)
ASSEMBLE_W_SPLIT = True  # assemble_w (Perf 1): the writer assembles tile rows 16..31 of each tile while the reader
# assembles rows 0..15, and writes each tile as soon as it is done (the reader pushes tile by tile); applied only when
# every core holds at most one block, like ASSEMBLE_SPLIT_READS (measured, perf_experiments/assemble_w_risc_compose:
# gptj_rotary_stack 6007 -> 5021 ns, phi2_rotate_half 3430 -> 2927 ns with it)

# ---- CB indices (semantic names) ----
CB_OUTPUT_TILES = 0  # the output tiles of a block: filled by the reader's DRAM reads, drained by the writer
CB_STAGING_TILES = (
    1  # assemble only: staged source tiles whose rows / columns are copied into output slots (assemble_w:
)
# + one pre-zeroed scratch tile, the source of the padding zeros; with ASSEMBLE_W_SPLIT the writer stages faces 2 / 3)

# ---- reader variants (CT `regime`; must match aten_cat_reader.cpp) ----
REGIME_TILE_RUNS = 0
REGIME_ASSEMBLE_H = 1
REGIME_ASSEMBLE_W = 2

# grid sizing per reader variant (perf lamp "Grid synchronization"; a host constant per variant, never per shape, so a
# decode step keeps its program): num_cores = min(grid, ceil(total / MIN_TILES_PER_CORE[regime]))
MIN_TILES_PER_CORE = {REGIME_TILE_RUNS: 1, REGIME_ASSEMBLE_H: 1, REGIME_ASSEMBLE_W: 1}
# tile_runs, perf lamps "Overlap" + "Read pipelining across barriers" (host constants per variant; a variant without an
# entry uses the whole block — BLOCK_TILES at call time — and 1):
# - HANDSHAKE_TILES: output pages per reader -> writer push (capped at BLOCK_TILES); with fewer than a block, each
#   sub-block's reads carry their own transaction id and are pushed as soon as that id retires, so the writer starts on
#   the first pages of a block while the rest are still in flight;
# - READ_AHEAD: sub-blocks (transaction ids, 1..15) the reader keeps in flight, across sub-block and block boundaries.
# Parked empty — the one-barrier-per-block schedule, which compiles Refinement 3's loop: on the 1-3-tile prefill cats a
# core's reads land together and the wall is DRAM / NoC traffic, so the finer handshake measured flat to slower (same
# session, 10 samples each, (1, 8) vs (BLOCK_TILES, 1), both with AFFINE_SPLIT: rotary_q +1.4 %, rotary_k +1.1 %,
# kv_first_update -0.7 %, kv_append_chunk +1.5 %, unet_skip +8.5 %).
HANDSHAKE_TILES = {}
READ_AHEAD = {}
# tile_runs, perf lamp "Core placement", with a DRAM-interleaved output on a device with MAX_BANK_CLASSES DRAM columns
# (page p is in bank p mod banks; each column's banks form a class with the logical worker columns just east of it,
# device.get_optimal_dram_bank_to_logical_worker_assignment):
# - AFFINE_SPLIT: when every input page sits in its output page's bank (run lengths, or with one group the prefixes,
#   multiples of the bank count), split the output pages by class, so each core reads and writes only its own column's
#   banks and no NoC1 write wraps around the row to the far column; otherwise the contiguous row-wise split.
# - WRITE_NOCS_BY_BANK (parked): the writer writes each page on the NoC with the short route to its bank — NoC1 (west)
#   into its own column, NoC0 (east) into the other; both kernels then run in dynamic NoC mode. Measured slower on every
#   shape (rotary_q +15 %, kv_append_chunk +5 %): NoC0 writes share links with the read responses.
AFFINE_SPLIT = {REGIME_TILE_RUNS: True}
WRITE_NOCS_BY_BANK = {REGIME_TILE_RUNS: False}
MAX_BANK_CLASSES = 2  # DRAM columns the kernels' class records hold (aten_cat_common.hpp MAX_BANK_CLASSES)

TILE = 32
MAX_RUNTIME_ARGS = 341  # unique + common runtime args per core (tt_metal kernel_types.hpp)


def _tile_runs_geometry(shapes, d):
    """Host geometry of regime tile_runs (op_design.md → Work Distribution → Host geometry).

    shapes: the kept inputs' shapes (one rank), d: the canonical cat dim. Every size along dim of an h / w cat is a
    multiple of 32 (dim_alignment tile_aligned). Returns (group_count, runs, (H, W)): output page
    ``g·sum(runs) + prefix_k + i`` is input k's page ``g·runs[k] + i``; (H, W) are the output's last two sizes
    (a rank-1 output viewed as (1, W)).
    """
    shapes = [tuple(int(x) for x in s) for s in shapes]
    if len(shapes[0]) == 1:  # a rank-1 (W,) is viewed as (1, W): cat_dim w
        shapes = [(1,) + s for s in shapes]
        d = 1
    rank = len(shapes[0])
    out = list(shapes[0])
    out[d] = sum(s[d] for s in shapes)
    ht = math.ceil(out[-2] / TILE)  # each (..., H, W) image is tile-padded on its own
    wt = math.ceil(out[-1] / TILE)
    if d < rank - 2:  # outer: each input is a run of whole matrices per group
        group_count = math.prod(out[:d])
        inner = math.prod(out[d + 1 : rank - 2]) * ht * wt
        runs = [s[d] * inner for s in shapes]
    elif d == rank - 2:  # h: per matrix, input k's tile rows follow input k-1's
        group_count = math.prod(out[: rank - 2])
        runs = [(s[d] // TILE) * wt for s in shapes]
    else:  # w: per tile row, input k's tile columns follow input k-1's
        group_count = math.prod(out[: rank - 2]) * ht
        runs = [s[d] // TILE for s in shapes]
    return group_count, runs, (out[-2], out[-1])


def _split_out_pages(total_tiles, grid, min_tiles_per_core):
    """Contiguous out_page ranges over the grid, row-wise, balanced ±1 tile: core idx (row-wise order, idx = y·grid.x +
    x) holds base + (idx < extra) pages from idx·base + min(idx, extra). The kernels derive their range from (grid.x,
    base, extra) and their logical index (aten_cat_common.hpp core_assignment). Returns (base, extra, core_set)."""
    num_cores = min(grid.x * grid.y, math.ceil(total_tiles / min_tiles_per_core))
    base, extra = divmod(total_tiles, num_cores)
    return base, extra, ttnn.num_cores_to_corerangeset(num_cores, grid, True)


def _bank_classes(grid, device):
    """The DRAM bank classes (aten_cat_common.hpp COMMON_ARG_CLASS): each DRAM bank's optimal worker column
    (device.get_optimal_dram_bank_to_logical_worker_assignment, NoC0) is the logical column just east of the bank's DRAM
    column. Class h = the banks of the h-th such home column, and the logical columns from it to the next home column
    (class 0 from column 0). Returns (banks, [(x0, cols, bank mask, bank count)]) or None (fewer than 2 or more than
    MAX_BANK_CLASSES DRAM columns)."""
    homes_per_bank = [c.x for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    banks = len(homes_per_bank)
    homes = sorted(set(homes_per_bank))
    if not 2 <= len(homes) <= MAX_BANK_CLASSES or banks > 32 or homes[-1] >= grid.x:
        return None
    bounds = [0, *homes[1:], grid.x]
    classes = []
    for h, home in enumerate(homes):
        residues = [b for b in range(banks) if homes_per_bank[b] == home]
        classes.append((bounds[h], bounds[h + 1] - bounds[h], sum(1 << b for b in residues), len(residues)))
    return banks, classes


def _affine_split(total_tiles, grid, banks, classes, min_tiles_per_core):
    """The bank-affine split: class h's pages (p mod banks in its mask) over its cores (idx = y·cols + x - x0, balanced
    ±1 tile, the first ceil(pages / min_tiles_per_core) of them). Returns ([(base, extra)] per class, core_set)."""
    cycles, rest = divmod(total_tiles, banks)
    splits, ranges = [], []
    for x0, cols, mask, count in classes:
        pages = cycles * count + sum(1 for b in range(rest) if (mask >> b) & 1)
        used = min(cols * grid.y, math.ceil(pages / min_tiles_per_core))
        splits.append(divmod(pages, used) if used else (0, 0))
        full_rows, part = divmod(used, cols)
        if full_rows:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x0 + cols - 1, full_rows - 1)))
        if part:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x0, full_rows), ttnn.CoreCoord(x0 + part - 1, full_rows)))
    return splits, ttnn.CoreRangeSet(ranges)


def _assemble_geometry(shapes, d):
    """Host geometry of regime assemble along h or w (op_design.md → Host geometry, ``assemble, h`` / ``assemble, w``).

    shapes: the kept inputs' shapes (one rank), d: rank - 2 (h) or rank - 1 (w; a rank-1 (W,) is viewed as (1, W)).
    Returns (group_count, out_along_tiles, inner, along, offs, (H, W)): output page ``(g·out_along_tiles + t)·inner + j``
    covers positions ``[32t, 32t + 32)`` along dim; input k contributes its positions ``[0, along[k])`` at output
    positions ``[offs[k], offs[k] + along[k])``, its source page for source tile st along dim being
    ``(g·ceil(along[k] / 32) + st)·inner + j``. Along h a group is a matrix and inner = Wt; along w a group is a tile
    row (matrix·Ht + ht) and inner = 1.
    """
    shapes = [tuple(int(x) for x in s) for s in shapes]
    if len(shapes[0]) == 1:  # a rank-1 (W,) is viewed as (1, W): cat_dim w
        shapes = [(1,) + s for s in shapes]
        d = 1
    rank = len(shapes[0])
    assert rank >= 2 and d in (rank - 2, rank - 1), "assemble serves cat_dim h and w"
    along = [s[d] for s in shapes]
    offs = [sum(along[:k]) for k in range(len(along))]
    out = list(shapes[0])
    out[d] = sum(along)
    out_h, out_w = out[-2], out[-1]
    ht, wt = math.ceil(out_h / TILE), math.ceil(out_w / TILE)
    matrices = math.prod(out[: rank - 2])
    if d == rank - 2:  # h: group = matrix, tile rows along dim, Wt tile columns per tile row
        return matrices, ht, wt, along, offs, (out_h, out_w)
    return matrices * ht, wt, 1, along, offs, (out_h, out_w)  # w: group = tile row, tile columns along dim


def create_program_descriptor(kept, d, output, axes) -> ttnn.ProgramDescriptor:
    """kept: the inputs with elements (in order, repeats kept), d: canonical dim, output: the allocated output."""
    if axes["dim_alignment"] == "tile_aligned":
        regime = REGIME_TILE_RUNS
    else:  # outer is never non_aligned along dim (whole matrices)
        regime = {"h": REGIME_ASSEMBLE_H, "w": REGIME_ASSEMBLE_W}[axes["cat_dim"]]
    # assemble always masks (its valid counts are RT); tile_runs compiles the mask in only when there is padding
    mask_padding = 1 if regime != REGIME_TILE_RUNS or axes["alignment"] == "non_aligned" else 0

    tile_bytes = output.buffer_page_size()
    elem_bytes = output.element_size()
    shapes = [tuple(t.shape) for t in kept]
    if regime == REGIME_TILE_RUNS:
        group_count, runs, (out_h, out_w) = _tile_runs_geometry(shapes, d)
        total_tiles = group_count * sum(runs)
    else:
        group_count, out_along_tiles, inner, along, offs, (out_h, out_w) = _assemble_geometry(shapes, d)
        total_tiles = group_count * out_along_tiles * inner
    # mask geometry: the single per-tile rule valid_rows = min(32, H - 32·ht), valid_cols = min(32, W - 32·wt)
    ht_count, wt_count = math.ceil(out_h / TILE), math.ceil(out_w / TILE)
    valid_rows_last, valid_cols_last = out_h - TILE * (ht_count - 1), out_w - TILE * (wt_count - 1)
    assert total_tiles == output.buffer_num_pages(), (total_tiles, output.buffer_num_pages())

    grid = output.device().compute_with_storage_grid_size()
    base_tiles, extra_tiles, core_set = _split_out_pages(total_tiles, grid, MIN_TILES_PER_CORE[regime])
    # DRAM bank classes (perf lamp "Core placement"): a function of the device and the output's buffer type only. The
    # bank-affine split (a CT variant) is chosen when every input page sits in its output page's bank — run lengths
    # (or, with one group, the prefixes) multiples of the bank count — so the cores' reads stay in their column too;
    # otherwise (e.g. 2-tile runs) the split concentrates each class's reads on a subset of the far column's banks and
    # measured slower (rotary_q +13 %), so the contiguous split stays.
    bank_classes = None
    write_nocs = WRITE_NOCS_BY_BANK.get(regime, False)
    affine_knob = AFFINE_SPLIT.get(regime, False)
    if (write_nocs or affine_knob) and output.memory_config().buffer_type == ttnn.BufferType.DRAM:
        bank_classes = _bank_classes(grid, output.device())
    write_nocs = write_nocs and bank_classes is not None
    class_splits = None  # [(base, extra)] per class when the pages follow the bank-affine split
    if affine_knob and bank_classes is not None:
        banks = bank_classes[0]
        aligned = all(run % banks == 0 for run in runs) or (
            group_count == 1 and all(sum(runs[:k]) % banks == 0 for k in range(len(runs)))
        )  # every input page in its output page's bank: reads stay in the core's column too
        if aligned:
            class_splits, core_set = _affine_split(total_tiles, grid, *bank_classes, MIN_TILES_PER_CORE[regime])

    # ---- cb_output_tiles: CB_DEPTH_BLOCKS blocks of BLOCK_TILES output pages ----
    cb_output_tiles = ttnn.CBDescriptor(
        total_size=CB_DEPTH_BLOCKS * BLOCK_TILES * tile_bytes,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_OUTPUT_TILES, data_format=output.dtype, page_size=tile_bytes)
        ],
    )

    cbs = [cb_output_tiles]
    staging_tiles = STAGING_SOURCES_PER_TILE * BLOCK_TILES  # derived from the knobs, never restated
    if regime != REGIME_TILE_RUNS:
        # ---- cb_staging_tiles: the non-base source tiles of one block (flushed when full); assemble_w: + the scratch
        # zero tile (aten_cat_w_compose.hpp init_batch) ----
        scratch_tiles = 1 if regime == REGIME_ASSEMBLE_W else 0
        cbs.append(
            ttnn.CBDescriptor(
                total_size=(staging_tiles + scratch_tiles) * tile_bytes,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_STAGING_TILES, data_format=output.dtype, page_size=tile_bytes
                    )
                ],
            )
        )

    # ---- reader: input tiles -> cb_output_tiles slots (assemble: + staged rows) ----
    handshake_tiles = min(HANDSHAKE_TILES.get(regime, BLOCK_TILES), BLOCK_TILES)  # derived from the knobs
    read_ahead = READ_AHEAD.get(regime, 1)
    # The writer zeroes the whole-face-row padding: assemble_h (ASSEMBLE_ZEROS_ON_WRITER), and tile_runs with the mask
    # on (Perf 1 "Masked-tile reads": the reader reads masked tiles' valid rows only) — except under the parked trid
    # pipeline, which still reads masked tiles whole and masks after its own barrier (a whole-tile read would race the
    # writer's zeros).
    default_schedule = handshake_tiles == BLOCK_TILES and read_ahead == 1
    if regime == REGIME_TILE_RUNS:
        writer_zeros = 1 if mask_padding and default_schedule else 0
    else:
        writer_zeros = 1 if regime == REGIME_ASSEMBLE_H and ASSEMBLE_ZEROS_ON_WRITER else 0
    # The writer shares each tile's assembly when every core holds one block (it is idle until the push there; on a
    # streaming core it is writing the previous block): assemble_h reads the odd contributions, assemble_w assembles
    # tile rows 16..31 and writes tile by tile.
    one_block_per_core = base_tiles + (1 if extra_tiles else 0) <= BLOCK_TILES  # a function of the assignment only
    share_knob = {REGIME_ASSEMBLE_H: ASSEMBLE_SPLIT_READS, REGIME_ASSEMBLE_W: ASSEMBLE_W_SPLIT}.get(regime, False)
    writer_shares = 1 if share_knob and one_block_per_core else 0
    # Perf 2: an assemble_h writer stages its rows in cb_output_tiles' second block (aten_cat_writer.cpp)
    assert not (writer_shares and regime == REGIME_ASSEMBLE_H) or CB_DEPTH_BLOCKS >= 2, CB_DEPTH_BLOCKS
    reader_ct = [CB_OUTPUT_TILES, BLOCK_TILES, tile_bytes, elem_bytes, mask_padding, regime]
    reader_ct.extend([CB_STAGING_TILES, staging_tiles, writer_zeros, writer_shares])
    bank_split = 1 if class_splits is not None else 0
    reader_ct.extend([CB_DEPTH_BLOCKS, handshake_tiles, read_ahead, bank_split])
    reader_ct.extend(ttnn.TensorAccessorArgs(kept[0]).get_compile_time_args())  # one spec shared by all inputs
    # Common runtime args only (no per-core record: each core derives its range and walker state from its logical
    # index, so a dispatch writes no per-core arguments): fixed-offset geometry and core split first, then the
    # variable-length per-input table (layout: aten_cat_common.hpp).
    reader_common = [len(kept), ht_count, wt_count, valid_rows_last, valid_cols_last]
    reader_common.extend([grid.x, base_tiles, extra_tiles])
    if regime == REGIME_TILE_RUNS:
        reader_common.append(sum(runs))  # run_out
        banks, classes = bank_classes if bank_classes is not None else (1, [])
        reader_common.append(banks)
        for h in range(MAX_BANK_CLASSES):
            x0, cols, mask, count = classes[h] if h < len(classes) else (0, 0, 0, 0)
            base, extra = class_splits[h] if class_splits is not None and h < len(class_splits) else (0, 0)
            reader_common.extend([x0, cols, base, extra, mask, count])
        for t, run in zip(kept, runs):
            reader_common.extend([t.buffer_address(), run])
    else:
        reader_common.extend([out_along_tiles, inner, sum(along)])  # total along dim
        for t, n_rows, off in zip(kept, along, offs):
            reader_common.extend([t.buffer_address(), n_rows, off])
    assert len(reader_common) <= MAX_RUNTIME_ARGS, len(reader_common)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_cat_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=reader_ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=reader_common,
        config=(
            ttnn.DataMovementConfigDescriptor(
                ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0, ttnn.NOC_MODE.DM_DYNAMIC_NOC
            )
            if write_nocs
            else ttnn.ReaderConfigDescriptor()
        ),
    )

    # ---- writer: cb_output_tiles slots -> consecutive output pages ----
    # (+ its "Assembly placement" share: the padding zeros, assemble_h's odd contributions' reads, assemble_w's tile rows
    # 16..31, from the same geometry and per-input table as the reader's — its common args are [out_addr] + the
    # reader's)
    writer_ct = [CB_OUTPUT_TILES, BLOCK_TILES, tile_bytes, elem_bytes, writer_zeros, writer_shares, handshake_tiles]
    writer_ct.extend([bank_split, 1 if write_nocs else 0])  # bank_split, bank_nocs
    writer_ct.extend([regime, CB_STAGING_TILES, staging_tiles])
    writer_ct.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(kept[0]).get_compile_time_args())  # the inputs' shared spec
    writer_common = [output.buffer_address(), *reader_common]
    assert len(writer_common) <= MAX_RUNTIME_ARGS, len(writer_common)
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_cat_writer.cpp"),
        core_ranges=core_set,
        compile_time_args=writer_ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=writer_common,
        config=(
            ttnn.DataMovementConfigDescriptor(
                ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1, ttnn.NOC_MODE.DM_DYNAMIC_NOC
            )
            if write_nocs
            else ttnn.WriterConfigDescriptor()
        ),
    )

    # Perf ablation hook (aten_cat_common.hpp ATEN_CAT_ABLATE): only when the environment variable is set (perf runs;
    # the output is wrong by design). The define enters the kernels' compile hash, so no stale binary is reused.
    ablate = os.environ.get("ATEN_CAT_ABLATE")
    if ablate:
        reader.defines = [("ATEN_CAT_ABLATE", str(int(ablate)))]
        writer.defines = [("ATEN_CAT_ABLATE", str(int(ablate)))]

    # Perf calibration hook (Perf 2): ATEN_CAT_NO_ZONES compiles the permanent MaybeDeviceZoneScope stage zones out
    # (perf_instrumentation.hpp honours a pre-defined macro), so a profiled run reports zone-free device time — the
    # number to set against a stock op such as ttnn.clone, which carries no zones. Measured: the zones cost 10-15 % of
    # a 1-tile-per-core dispatch (kv_append_decode 2017 -> 1757 ns) and <= 3 % of the multi-tile ones. Never set by
    # default: the zones stay in every build, and A/B comparisons keep them in both arms.
    if os.environ.get("ATEN_CAT_NO_ZONES"):
        reader.defines = list(reader.defines) + [("MaybeDeviceZoneScope(name)", "")]
        writer.defines = list(writer.defines) + [("MaybeDeviceZoneScope(name)", "")]
    # No compute kernel (data-movement op: nothing may pass the unpacker / packer).
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)
