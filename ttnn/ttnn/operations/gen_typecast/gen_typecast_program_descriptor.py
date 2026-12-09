# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_typecast — ProgramDescriptor for regimes R1 `tile_stream` (TILE) and R2 `rm_pseudo_tile_stream`
(ROW_MAJOR) (op_design.md, Blocking Model). Selected by `input_tensor.layout`.

R2: the flat `row` axis (interleaved RM pages) is split into contiguous row ranges over the full grid.
Per block of `rows_per_block` rows the reader issues ONE NoC read per bank run (pages r, r+nb, r+2nb...
are adjacent in a bank at the aligned-page stride), compacts the rows densely into `cb_input_tiles`
(each 1024 values = one pseudo-tile), compute converts the pseudo-tiles with the same chain as R1
(unpack/pack apply the same intra-tile permutation, so an elementwise op preserves positions), and the
writer expands the dense rows into bank-run order and issues ONE NoC write per bank run.

Flat `tile` axis (batch x tile_row x tile_col folded, contiguous in page order) split into contiguous
ranges over the full compute grid (`split_work_to_cores(row_wise=True)`). Each core walks its range in
blocks of `block_tiles` tiles: one reader barrier, one CB handshake per kernel per block.

Knobs (single source each — every dependent quantity derives from them):
  BUFFER_DEPTH     — CB depth knob; effective depth = min(BUFFER_DEPTH, max blocks per core)
  BLOCK_TILES_CAP  — optional upper bound on block_tiles (None = coarsest block that fits L1)
  STAGING_DEPTH    — R2 only: staging slots per dataflow direction (2 = DMA / row-move overlap)
  RM_BLOCK_TILES   — R2 only: target pseudo-tiles per block (min'd with BLOCK_TILES_CAP)
  TILE_BLOCK_TILES — R1 only: target tiles per block (min'd with BLOCK_TILES_CAP)
  L1_OP_BUDGET_BYTES / L1_SLACK_BYTES — L1 grant (BB-05) and allocator headroom
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- knobs ----------------------------------------------------------------------------------------
BUFFER_DEPTH = 2
BLOCK_TILES_CAP = None  # None: block = whole per-core range clamped to the L1 grant
# R2 staging slots per direction: 2 overlaps the bank-run DMA of one block with the RISC-V compaction /
# expansion of the neighbouring block (reader and writer alike); 1 = serialized single staging zone.
STAGING_DEPTH = 2
# R2 block size in pseudo-tiles (None = coarsest block that fits L1). R2 is NoC/DRAM-bound (every RM row is
# a 64 B-aligned DRAM page); a small block shortens the unoverlapped pipeline fill (first read) and drain
# (last write). Sweep on F322/F317 (Blackhole, 110 cores): 1 -> 1568/384 us, 2 -> 1572/364 us,
# 3 -> 1604/379 us, 4 -> 1631/394 us, None (14) -> 1673/438 us. Bank runs stay >= rows/nb aligned pages.
RM_BLOCK_TILES = 2
# R1 block size in tiles (None = coarsest block that fits L1). The default whole-range block gave ONE block per
# core, so read -> convert -> write serialized on every core (effective depth 1). A small block pipelines the
# three stages. Sweep (Blackhole, 110 cores, depth 2; device-kernel us), cap None/16/8/6/4/3/2:
#   P39 [1,128,256,256] bf16->bf8b L1:  69.5/38.6/20.4/18.1/17.4/17.2/20.3(d4)
#   Q2185 [16,4096,12] bf16->fp32 DRAM: 36.6/37.5/35.2/35.7/34.6/35.0/34.9(d4)  (DRAM-write-bound)
# Depth 3 is within noise of depth 2 at block 3-4, so BUFFER_DEPTH stays 2 (keeps R2 unchanged).
TILE_BLOCK_TILES = 4
# R2 per-row partial transfers (Refinement 5): granule quantum in bytes (0 = off: one transfer per bank run of whole
# aligned slots). On, each row moves only roundup(row_bytes, quantum) bytes in one stateful single-packet NoC call,
# so DRAM never touches the slot padding. Used only where it is smaller than the aligned slot. Measured on F317
# (bf16 W=3 -> uint8, 1M rows): bank runs 366 us; 16 B per-row writes 873 us; 16 B per-row reads 3017 us -- the
# DRAM pays per transaction, not per byte, so both stay off (bit-exact either way; live knobs).
RM_READ_GRANULE = 0
RM_WRITE_GRANULE = 0
# R2 bank stagger (Refinement 5): core k issues its bank runs starting at run k * RM_RUN_STAGGER (0 = every core
# starts at its block's first row). Measured null (F317 360 -> 355 us, F322 1489 -> 1493 us: within noise), so 0.
RM_RUN_STAGGER = 0
# R6 `rm_page_stream` (Refinement 6): pages per block (single source; clamped to the L1 grant in plan_page_blocks).
RM_PAGE_BLOCK_PAGES = 4
# R6: pseudo-tiles per unit slot at most (a longer page is split into chunks of this many pseudo-tiles).
RM_PAGE_CHUNK_TILES = 8
# R6: CB budget per core when the input or output lives in L1 (see _create_page_program_descriptor).
RM_PAGE_L1_CB_BYTES = 48 * 1024
L1_OP_BUDGET_BYTES = 1347776
L1_SLACK_BYTES = 65536

# ---- CB indices (semantic names) ------------------------------------------------------------------
CB_INPUT_TILES = 0
CB_OUTPUT_TILES = 1
CB_INPUT_STAGING = 2  # R2 only: reader-private bank-run landing zone (aligned-page stride)
CB_OUTPUT_STAGING = 3  # R2 only: writer-private bank-run launch zone (aligned-page stride)
# R2 only (Perf 2): 64 B mailbox of the parallel movers (block args from the DM kernels to the TRISC helpers;
# kernels/gen_typecast_rm_rows.hpp, Parallel movers). Its GO / DONE counters are CB ids 8..13, which no CB uses.
CB_RM_MAILBOX = 4
RM_MAILBOX_BYTES = 64

TILE_HW = 32
PSEUDO_TILE_VALUES = TILE_HW * TILE_HW
# NoC transfers need src/dst with the same offset modulo the DRAM read alignment (64 B on Blackhole);
# the staging zones are re-aligned to this inside the kernels (one extra unit allocated).
STAGING_ALIGN = 64

# 32-bit sources must unpack straight to DEST (SRCA keeps 19 bits); 32-bit or integer destinations need
# 32-bit DEST.
_SRC_32BIT = (ttnn.float32, ttnn.int32, ttnn.uint32)
# Integer sources (any width) also unpack straight to DEST: SRCA would reinterpret them as floats.
_SRC_UNPACK_TO_DEST = _SRC_32BIT + (ttnn.uint16, ttnn.uint8, ttnn.int8)
_DST_32BIT_DEST = (ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint8, ttnn.uint16, ttnn.int8, ttnn.fp8_e4m3)
# Integer sources need 32-bit DEST too (typecast.h: Int8 arms static_assert it; the integer arms read 32-bit DEST).
_SRC_32BIT_DEST = _SRC_32BIT + (
    ttnn.uint16,
    ttnn.uint8,
    ttnn.int8,
    ttnn.fp8_e4m3,
)  # fp8: program.cpp requires 32-bit DEST
_NUM_CBS = 64
_UINT16_TO_16BIT_FLOAT = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)
# Block-float formats: 16 values of a tile face row share one exponent (no ROW_MAJOR representation).
BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)
# Bytes per value of the non-block formats (ROW_MAJOR pseudo-tiles, input-padding masks).
ELEMENT_BYTES = {
    ttnn.bfloat16: 2,
    ttnn.float32: 4,
    ttnn.int32: 4,
    ttnn.uint32: 4,
    ttnn.uint16: 2,
    ttnn.uint8: 1,
    ttnn.int8: 1,
    ttnn.fp8_e4m3: 1,
}


def cb_dtype(dtype):
    """CB data format of a tensor dtype. Wormhole / Blackhole: int8 sits in a UInt8 CB (typecast.h: the raw byte is
    zero-extended and the Int8 SFPU arms do the sign handling); the arm format goes to compute as G6_IN_DF / G6_OUT_DF.
    """
    return ttnn.uint8 if dtype == ttnn.int8 else dtype


def _compute_defines(in_dtype, out_dtype):
    defines = []
    if in_dtype == ttnn.int8:
        defines.append(("G6_IN_DF", "DataFormat::Int8"))
    if out_dtype == ttnn.int8:
        defines.append(("G6_OUT_DF", "DataFormat::Int8"))
    return defines


# Regime R0 `pure_copy` (Perf 1): arms whose source and destination bytes are identical, in both layouts.
BIT_IDENTICAL_ARMS = {(ttnn.uint32, ttnn.int32), (ttnn.int32, ttnn.uint32)}
# R0 L1 scratch per core (chunk mode: one buffer; page mode: two slots of half of it).
COPY_BUF_BYTES = 64 * 1024
# R0 chunk mode: bytes per core a page is split into when there are fewer pages than cores (knee measured on
# Q2220 / Q2189 / Q2226: more, smaller chunks lose to the per-core launch cost).
COPY_CHUNK_TARGET = 1024

# Runtime-arg slots patched on a program-cache hit (common runtime args, one per dataflow kernel).
_READER_KERNEL_IDX = 0
_WRITER_KERNEL_IDX = 1


def zones_enabled():
    """Stage zones (kernels/gen_typecast_zones.hpp) are compiled in only with G6_TYPECAST_ZONES=1."""
    return os.environ.get("G6_TYPECAST_ZONES", "0") not in ("", "0")


def _defines():
    return [("G6_TYPECAST_ZONES", "1")] if zones_enabled() else []


def _div_up(a, b):
    return (a + b - 1) // b


def _tensor_tiles(shape):
    """Tile count of a TILE tensor: prod(batch dims) * ceil(H/32) * ceil(W/32)."""
    w = shape[-1]
    h = shape[-2] if len(shape) >= 2 else 1
    batch = 1
    for d in shape[:-2]:
        batch *= d
    return batch * _div_up(h, TILE_HW) * _div_up(w, TILE_HW)


def _num_l1_banks(device):
    try:
        return device.num_banks(ttnn.BufferType.L1)
    except Exception:  # noqa: BLE001 — conservative fallback: one bank per worker core
        g = device.compute_with_storage_grid_size()
        return g.x * g.y


def plan_blocks(core_tiles_max, in_page_bytes, out_page_bytes, out_l1_bytes_per_bank):
    """Return (block_tiles, effective_depth): the coarsest block that fits the L1 grant."""
    cb_budget = L1_OP_BUDGET_BYTES - L1_SLACK_BYTES - out_l1_bytes_per_bank
    pair_bytes = in_page_bytes + out_page_bytes
    block_tiles = core_tiles_max
    for cap in (BLOCK_TILES_CAP, TILE_BLOCK_TILES):
        if cap is not None:
            block_tiles = min(block_tiles, cap)
    # Depth depends on the number of blocks, which depends on the block; iterate to a fixpoint.
    while True:
        depth = min(BUFFER_DEPTH, _div_up(core_tiles_max, block_tiles))
        cap = cb_budget // (depth * pair_bytes)
        assert cap >= 1, f"gen_typecast: L1 grant too small for one block ({cb_budget} B)"
        if block_tiles <= cap:
            return block_tiles, depth
        block_tiles = cap


def _compute_config(in_dtype, out_dtype):
    compute_config = ttnn.ComputeConfigDescriptor()
    compute_config.fp32_dest_acc_en = out_dtype in _DST_32BIT_DEST or in_dtype in _SRC_32BIT_DEST
    if in_dtype == ttnn.uint16 and out_dtype in _UINT16_TO_16BIT_FLOAT:
        # typecast.h uint16 -> fp16b arm loads the value as UINT16 from a 16-bit DEST (measured: 32-bit DEST is off by
        # 2^16 on half the values; 16-bit DEST matches ttnn.typecast bit for bit). The block floats pack from it too.
        compute_config.fp32_dest_acc_en = False
        return compute_config
    compute_config.bfp8_pack_precise = out_dtype == ttnn.bfloat8_b
    compute_config.math_approx_mode = False
    if in_dtype in _SRC_UNPACK_TO_DEST:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    return compute_config


def _tile_geometry(dtype, page_bytes):
    """(header bytes, face bytes) of one tile: bfloat8_b = 64 B of shared exponents then 4 x 256 B mantissa
    faces; every other format = 4 faces of page / 4 bytes, no header."""
    if dtype == ttnn.bfloat8_b:
        return 64, 256
    if dtype == ttnn.bfloat4_b:
        return 64, 128
    return 0, page_bytes // 4


def _interleaved_same(input_tensor, output_tensor):
    """Both tensors interleaved in the same buffer type: the production placement R0 / R1-split / R2 are built for."""
    mi, mo = input_tensor.memory_config(), output_tensor.memory_config()
    return (
        mi.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and mo.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and mi.buffer_type == mo.buffer_type
    )


def _shard_resident(input_tensor, output_tensor):
    """R7 applies: TILE, both tensors 2D-sharded in L1 with the same shard spec (the shard is the per-core block)."""
    mi, mo = input_tensor.memory_config(), output_tensor.memory_config()
    if input_tensor.layout != ttnn.TILE_LAYOUT or not mi.is_sharded() or not mo.is_sharded():
        return False
    if mi.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED or mi.memory_layout != mo.memory_layout:
        return False
    if mi.buffer_type != ttnn.BufferType.L1 or mo.buffer_type != ttnn.BufferType.L1:
        return False
    if mi.shard_spec is None or mo.shard_spec is None or mi.shard_spec != mo.shard_spec:
        return False
    # int8 needs a UInt8 CB format; a tensor-backed CB carries the tensor's own format -> accessor path.
    return ttnn.int8 not in (input_tensor.dtype, output_tensor.dtype)


def _rm_row_fits(input_tensor, output_tensor):
    """R2 stages whole rows (one row = at least one staging slot per direction plus its pseudo-tiles); a row longer
    than the L1 grant allows goes to R6, which splits a page into chunks."""
    values = tuple(input_tensor.shape)[-1] if len(input_tensor.shape) else 1
    tiles = _div_up(values, PSEUDO_TILE_VALUES)
    cost = STAGING_DEPTH * (input_tensor.buffer_aligned_page_size() + output_tensor.buffer_aligned_page_size())
    cost += tiles * PSEUDO_TILE_VALUES * (ELEMENT_BYTES[input_tensor.dtype] + ELEMENT_BYTES[output_tensor.dtype])
    return 4 * cost <= L1_OP_BUDGET_BYTES - L1_SLACK_BYTES


def bit_identical(in_dtype, out_dtype):
    return in_dtype == out_dtype or (in_dtype, out_dtype) in BIT_IDENTICAL_ARMS


def create_program_descriptor(input_tensor, output_tensor, sub_core_grids=None):
    """Regime selection (host-checkable): R0 pure_copy, R7 shard_resident, R2 / R6 ROW_MAJOR, R1 TILE."""
    production = sub_core_grids is None and _interleaved_same(input_tensor, output_tensor)
    if production and bit_identical(input_tensor.dtype, output_tensor.dtype):
        return _create_copy_program_descriptor(input_tensor, output_tensor)
    if sub_core_grids is None and _shard_resident(input_tensor, output_tensor):
        return _create_shard_program_descriptor(input_tensor, output_tensor)
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        if production and _rm_row_fits(input_tensor, output_tensor):
            return _create_rm_program_descriptor(input_tensor, output_tensor)
        return _create_page_program_descriptor(input_tensor, output_tensor, sub_core_grids)
    if not production:
        return _create_whole_tile_program_descriptor(input_tensor, output_tensor, sub_core_grids)
    return _create_tile_program_descriptor(input_tensor, output_tensor)


# R1 bank-adjacent placement (Perf 1): up to this many cores per DRAM bank, a bank's cores walk the columns of
# the bank's row (x = core index mod grid.x: spreads the launch skew); above it they sit side by side from the
# column the device assigns to the bank. Measured: 1-2 cores/bank spread 5-10% faster, 6-8/bank (F320 49,
# Q2203 64 tiles) side-by-side 6-8% faster, 4/bank equal.
PLACE_SPREAD_MAX_PER_BANK = 4
# Bank-adjacent placement scatters the cores of a small program over the grid: one single-core range per core, and a
# launch writes about 0.8 us per range (a 25-tile cast costs 19 us more than ttnn's to launch in a replayed trace).
# BANK_PLACEMENT False keeps the row-major order (one or two ranges).
BANK_PLACEMENT = (
    False  # measured: 65 of 65 production cases still faster than stock (device time equal), launch 19 us cheaper
)


def _tile_core_order(device, grid, first_tiles, buffer_type):
    """R1 core order -> list of CoreCoord (one per contiguous tile range) or None for the default row-major order.

    DRAM, fewer ranges than grid cores: the core of a range whose first tile t lives in DRAM bank t % num_banks
    sits on the worker row the device names NoC0-optimal for that bank (the reader's DRAM read is ~75 ns shorter
    from that row; writes on NoC1 showed no row dependence), nearest free core when taken.
    Carve-outs (measured / meaningless):
      - the split fills the whole grid: bank rows measured +3..10% slower (Q2188, Q2219, Q2187, Q2209: reads got
        faster, writes slower) -> default order;
      - L1 buffers: the DRAM bank table has no meaning (L1 banks are the cores) and (0,0) measured already fast.
    """
    n = len(first_tiles)
    if not BANK_PLACEMENT or buffer_type != ttnn.BufferType.DRAM or n >= grid.x * grid.y:
        return None
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    table = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    spread = n <= PLACE_SPREAD_MAX_PER_BANK * num_banks
    used, cores = set(), []
    for i, t in enumerate(first_tiles):
        bank_core = table[t % num_banks]
        x0, y0 = (i % grid.x if spread else bank_core.x), bank_core.y
        placed = False
        for y in sorted(range(grid.y), key=lambda y: (abs(y - y0), y)):
            for x in sorted(range(grid.x), key=lambda x: (abs(x - x0), x)):
                if (x, y) not in used:
                    used.add((x, y))
                    cores.append(ttnn.CoreCoord(x, y))
                    placed = True
                    break
            if placed:
                break
        assert placed
    return cores


# DRAM write endpoint split on the TILE writers (Perf 3, perf_experiments/lean_tile_dataflow): the split
# (kernels/gen_typecast_dram_endpoint.hpp) costs a per-core init loop plus an address rewrite per write, which sit on
# the serial chain of a small cast; it pays only when many writes queue at each DRAM bank. Default = no split; the
# carve-out keeps it where the program issues at least this many DRAM write transfers per bank. Measured boundary
# (A/B in one session pair, changelog Perf 3): without the split faster up to 12.25 writes/bank (Q2198 955 -> 884 ns,
# Q2210 8: 1163 -> 1078, F320 / F324 12.25: -20 ns), slower from 16 (Q2192 16: 1202 -> 1372, Q2188 30: +18%,
# Q2219 32: +13%, Q2215 64: +34%); flat from 128 (Q2185, Q2186, Q2218). The ROW_MAJOR writer always splits (Perf 2).
EP_SPLIT_MIN_WRITES_PER_BANK = 14


def _ep_split(device, output_tensor, writes):
    """1 when the TILE writer should alternate DRAM endpoints: DRAM output and >= EP_SPLIT_MIN_WRITES_PER_BANK write
    transfers per bank."""
    if output_tensor.memory_config().buffer_type != ttnn.BufferType.DRAM:
        return 0  # the rewrite only touches DRAM node addresses
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    return int(writes >= EP_SPLIT_MIN_WRITES_PER_BANK * num_banks)


def _tile_write_transfers(tensor_tiles, Wt, Ht, w_tail, h_tail):
    """NoC write transfers of the R1 writer (one per live segment, kernels/gen_typecast_tile_faces.hpp): a last-column
    tile with dead right faces and live bottom faces takes two."""
    if not 1 <= w_tail <= 16:
        return tensor_tiles
    last_col = tensor_tiles // Wt
    one_seg = tensor_tiles // (Wt * Ht) if 1 <= h_tail <= 16 else 0  # last column AND last row: one segment
    return tensor_tiles + last_col - one_seg


# Sub-tile split (Perf 1): arms whose compute runs an SFPU pass. With few tiles the math thread is the long pole, so
# each core takes NF faces of one tile (quarter first, then half) and the SFPU walks only those faces. Carve-out,
# measured: the packer-only arms (bf16 -> fp32, bf16 -> bfloat8_b) have no SFPU long pole and only pay launch skew
# (Q2221 half +3.7%, Q2194 quarter +6%, Q2227 / Q2195 half +5..7%) -> whole tiles.
SPLIT_ARMS = {
    (ttnn.int32, ttnn.bfloat16),
    (ttnn.bfloat16, ttnn.int32),
    (ttnn.uint16, ttnn.int32),
    (ttnn.float32, ttnn.bfloat16),
    (ttnn.bfloat16, ttnn.uint8),
}
SPLIT_FACES_ORDER = (1, 2)  # finest split whose unit count fits the grid (one unit per core)
# (height, width) of the 2-face tiny tile. 16x32 packs bfloat8_b wrong (row 15 of each face); 32x16 is exact.
HALF_TILE = (32, 16)


def _live_faces(t, Wt, Ht, w_tail, h_tail):
    """Faces of tile t (in page order) that hold logical data (same rule as kernels/gen_typecast_tile_faces.hpp)."""
    col, row = t % Wt, (t // Wt) % Ht
    dead_r = 1 <= w_tail <= 16 and col == Wt - 1
    dead_b = 1 <= h_tail <= 16 and row == Ht - 1
    return [f for f in range(4) if not ((f & 1) and dead_r) and not ((f & 2) and dead_b)]


def _split_units(nf, tensor_tiles, Wt, Ht, w_tail, h_tail):
    """Units (tile, first_face) of nf contiguous faces holding at least one live face."""
    units = []
    for t in range(tensor_tiles):
        live = _live_faces(t, Wt, Ht, w_tail, h_tail)
        for ff in range(0, 4, nf):
            if any(f in live for f in range(ff, ff + nf)):
                units.append((t, ff))
    return units


def _create_tile_program_descriptor(input_tensor, output_tensor):
    if (input_tensor.dtype, output_tensor.dtype) in SPLIT_ARMS:
        logical = tuple(input_tensor.shape)
        w = logical[-1]
        h = logical[-2] if len(logical) >= 2 else 1
        grid = input_tensor.device().compute_with_storage_grid_size()
        tiles = _tensor_tiles(logical)
        if tiles < grid.x * grid.y:  # a whole-tile split already fills the grid otherwise
            for nf in SPLIT_FACES_ORDER:
                units = _split_units(nf, tiles, _div_up(w, TILE_HW), _div_up(h, TILE_HW), w % TILE_HW, h % TILE_HW)
                if len(units) <= grid.x * grid.y:
                    return _create_split_program_descriptor(input_tensor, output_tensor, nf, units)
    return _create_whole_tile_program_descriptor(input_tensor, output_tensor)


def _create_split_program_descriptor(input_tensor, output_tensor, nf, units):
    """R1 sub-tile split (Perf 1): one unit = nf contiguous faces of one tile per core, tiny-tile CB pair."""
    device = input_tensor.device()
    logical = tuple(input_tensor.shape)
    out_dtype = output_tensor.dtype
    in_page = input_tensor.buffer_page_size()
    out_page = output_tensor.buffer_page_size()
    w = logical[-1]
    w_tail = w % TILE_HW
    Wt = _div_up(w, TILE_HW)
    in_hdr, in_face = _tile_geometry(input_tensor.dtype, in_page)
    out_hdr, out_face = _tile_geometry(out_dtype, out_page)
    assert in_hdr == 0
    grid = device.compute_with_storage_grid_size()
    ordered = _tile_core_order(device, grid, [t for t, _ in units], input_tensor.memory_config().buffer_type)
    if ordered is None:
        ordered = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(len(units))]
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in ordered])

    tile_desc = ttnn.TileDescriptor(*HALF_TILE) if nf == 2 else ttnn.TileDescriptor(16, 16)
    in_unit = nf * in_face
    exp_sec = _div_up(16 * nf, 16) * 16 if out_hdr else 0
    out_unit = exp_sec + nf * out_face

    def _cb(index, dtype, page):
        return ttnn.CBDescriptor(
            total_size=page,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=cb_dtype(dtype), page_size=page, tile=tile_desc)
            ],
        )

    mask = out_dtype in BLOCK_FLOATS and w % 16 != 0 and ELEMENT_BYTES.get(input_tensor.dtype) == 2
    col0 = w_tail % 16 if mask else 0
    face_a = 0 if (w_tail != 0 and w_tail < 16) else 1
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, (t, ff) in zip(ordered, units):
        bits = 0
        if mask and t % Wt == Wt - 1:
            for g in (face_a, face_a + 2):
                if ff <= g < ff + nf:
                    bits |= 1 << (g - ff)
        reader_rt[core.x][core.y] = [t, ff * in_face, bits]
        writer_rt[core.x][core.y] = [t, ff]
        compute_rt[core.x][core.y] = [1]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_split_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, in_page, in_unit, in_face, col0]
        + list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()),
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.ReaderConfigDescriptor(),
    )
    ep_split = _ep_split(device, output_tensor, len(units) * (2 if out_hdr else 1))
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_split_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_OUTPUT_TILES, out_page, out_hdr, out_face, nf, exp_sec, ep_split]
        + list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()),
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, 1, nf],
        runtime_args=compute_rt,
        defines=_defines() + _compute_defines(input_tensor.dtype, out_dtype),
        config=_compute_config(input_tensor.dtype, out_dtype),
    )
    program_descriptor = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],  # order matches _READER_KERNEL_IDX / _WRITER_KERNEL_IDX
        semaphores=[],
        cbs=[_cb(CB_INPUT_TILES, input_tensor.dtype, in_unit), _cb(CB_OUTPUT_TILES, out_dtype, out_unit)],
    )
    plan = {"regime": "tile_split", "faces_per_core": nf, "num_cores": len(units), "units": len(units)}
    return program_descriptor, plan


def split_over_cores(pool, units):
    """Contiguous unit ranges over an ordered core pool (split_work_to_cores semantics on an arbitrary core set):
    -> (ordered cores, counts, all_cores CoreRangeSet). The first `units % n` cores take one unit more."""
    n = max(1, min(len(pool), units))
    base, rem = divmod(units, n)
    counts = [base + (k < rem) for k in range(n)]
    cores = list(pool[:n])
    return cores, counts, ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def core_pool(device, sub_core_grids):
    """Ordered worker cores of the op: the full compute grid (row-major) or the caller's sub_core_grids."""
    if sub_core_grids is not None:
        return list(ttnn.corerange_to_cores(sub_core_grids, row_wise=True))
    grid = device.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(grid.x * grid.y)]


def _create_whole_tile_program_descriptor(input_tensor, output_tensor, sub_core_grids=None):
    device = input_tensor.device()
    logical_shape = tuple(input_tensor.shape)
    in_dtype, out_dtype = input_tensor.dtype, output_tensor.dtype

    in_page_bytes = input_tensor.buffer_page_size()
    out_page_bytes = output_tensor.buffer_page_size()
    # Logical tile count (the TensorAccessor maps logical tile ids to any placement: interleaved, sharded, ND-sharded).
    tensor_tiles = _tensor_tiles(logical_shape)
    if _interleaved_same(input_tensor, output_tensor):
        assert tensor_tiles == input_tensor.buffer_num_pages() == output_tensor.buffer_num_pages(), (
            tensor_tiles,
            input_tensor.buffer_num_pages(),
            output_tensor.buffer_num_pages(),
        )

    # ---- work distribution: contiguous tile ranges over the full grid (or sub_core_grids), row-wise ----
    grid = device.compute_with_storage_grid_size()
    if sub_core_grids is None:
        (num_cores, all_cores, core_group_1, core_group_2, tiles_g1, tiles_g2) = ttnn.split_work_to_cores(
            grid, tensor_tiles, row_wise=True
        )
        core_tiles_max = tiles_g1
        # Ordered cores, one per contiguous tile range (row-major by default; DRAM bank rows when the split leaves
        # cores free — Perf 1 bank-adjacent placement).
        n1 = core_group_1.num_cores() if tiles_g1 else 0
        n2 = core_group_2.num_cores() if tiles_g2 else 0
        first_tiles = [k * tiles_g1 for k in range(n1)] + [n1 * tiles_g1 + k * tiles_g2 for k in range(n2)]
        ordered = _tile_core_order(device, grid, first_tiles, input_tensor.memory_config().buffer_type)
        if ordered is None:
            ordered = list(ttnn.corerange_to_cores(core_group_1, row_wise=True)) if n1 else []
            ordered += list(ttnn.corerange_to_cores(core_group_2, row_wise=True)) if n2 else []
        else:
            all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in ordered])
        counts = [tiles_g1 if i < n1 else tiles_g2 for i in range(len(ordered))]
    else:
        ordered, counts, all_cores = split_over_cores(core_pool(device, sub_core_grids), tensor_tiles)
        num_cores = len(ordered)
        core_tiles_max = counts[0]

    # ---- block plan (L1 grant includes the op's own L1 output share) ----
    out_l1_bytes_per_bank = 0
    if output_tensor.memory_config().buffer_type == ttnn.BufferType.L1:
        out_l1_bytes_per_bank = _div_up(tensor_tiles, _num_l1_banks(device)) * out_page_bytes
    block_tiles, effective_depth = plan_blocks(core_tiles_max, in_page_bytes, out_page_bytes, out_l1_bytes_per_bank)
    cb_pages = effective_depth * block_tiles

    # ---- tile grid + tails: live-face transfers (Perf 1) and bf8b padding-column masking ----
    w = logical_shape[-1]
    h = logical_shape[-2] if len(logical_shape) >= 2 else 1
    w_tail = w % TILE_HW
    h_tail = h % TILE_HW
    tensor_tile_cols = _div_up(w, TILE_HW)
    tensor_tile_rows = _div_up(h, TILE_HW)
    # Mask element size in bytes (0 = off): block-float outputs from 2- / 4-byte inputs.
    mask_pad_columns = ELEMENT_BYTES.get(in_dtype, 0) if (out_dtype in BLOCK_FLOATS and w % 16 != 0) else 0
    in_hdr, in_face = _tile_geometry(input_tensor.dtype, in_page_bytes)
    out_hdr, out_face = _tile_geometry(out_dtype, out_page_bytes)

    # ---- CBs ----
    cb_input_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * in_page_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_INPUT_TILES, data_format=cb_dtype(in_dtype), page_size=in_page_bytes
            )
        ],
    )
    cb_output_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * out_page_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_OUTPUT_TILES, data_format=cb_dtype(out_dtype), page_size=out_page_bytes
            )
        ],
    )

    # ---- per-core RT args: [start_tile, core_tiles] ----
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    start_tile = 0
    for core, count in zip(ordered, counts):
        reader_rt[core.x][core.y] = [start_tile, count]
        writer_rt[core.x][core.y] = [start_tile, count]
        compute_rt[core.x][core.y] = [count]
        start_tile += count
    assert start_tile == tensor_tiles

    # ---- kernels ----
    # RM-only CT slots (6..11) are inert zeros on the TILE path.
    reader_ct = [CB_INPUT_TILES, block_tiles, in_page_bytes, mask_pad_columns, tensor_tile_cols, w_tail]
    reader_ct += [0, CB_INPUT_STAGING, 0, 0, 0, STAGING_ALIGN, 1, tensor_tile_rows, h_tail, in_hdr, in_face, 0]
    reader_ct += [CB_RM_MAILBOX]  # RM-only mailbox: inert here
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.ReaderConfigDescriptor(),
    )

    writer_ct = [CB_OUTPUT_TILES, block_tiles, out_page_bytes, 0, CB_OUTPUT_STAGING, 0, 0, 0, STAGING_ALIGN, 1]
    writer_ct += [tensor_tile_cols, w_tail, tensor_tile_rows, h_tail, out_hdr, out_face, 0]
    writer_ct += [CB_RM_MAILBOX]  # RM-only mailbox: inert here
    writer_ct += [
        _ep_split(
            device,
            output_tensor,
            _tile_write_transfers(tensor_tiles, tensor_tile_cols, tensor_tile_rows, w_tail, h_tail),
        )
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.WriterConfigDescriptor(),
    )

    compute_config = _compute_config(input_tensor.dtype, out_dtype)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, block_tiles, 4],  # 4 faces: whole tiles
        runtime_args=compute_rt,
        defines=_defines() + _compute_defines(in_dtype, out_dtype),
        config=compute_config,
    )

    program_descriptor = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],  # order matches _READER_KERNEL_IDX / _WRITER_KERNEL_IDX
        semaphores=[],
        cbs=[cb_input_tiles, cb_output_tiles],
    )
    plan = {
        "regime": "tile_stream",
        "num_cores": num_cores,
        "tensor_tiles": tensor_tiles,
        "core_tiles_max": core_tiles_max,
        "block_tiles": block_tiles,
        "effective_depth": effective_depth,
        "mask_pad_columns": bool(mask_pad_columns),
    }
    return program_descriptor, plan


def _row_granule(quantum, row_bytes, aligned):
    """Bytes moved per row by the R2 per-row path (0 = bank-run path)."""
    if quantum == 0:
        return 0
    g = _div_up(row_bytes, quantum) * quantum
    return g if g < aligned else 0


def plan_rm_blocks(
    core_rows_max, values_per_row, in_row_cost, out_row_cost, in_tile_bytes, out_tile_bytes, fixed_bytes
):
    """R2 block plan -> (rows_per_block, block_tiles, effective_depth).

    `block_tiles` (pseudo-tiles per block) stays the single block knob: `BLOCK_TILES_CAP` / `RM_BLOCK_TILES` cap it, and the
    rows of a block are the rows whose values fill at most `block_tiles` pseudo-tiles. Default: the coarsest
    block that fits the L1 grant. Per-row cost = STAGING_DEPTH x both staging slots (aligned pages); per-block cost =
    effective_depth x block_tiles x (in + out pseudo-tile bytes).
    """
    budget = L1_OP_BUDGET_BYTES - L1_SLACK_BYTES - fixed_bytes
    rows = core_rows_max
    caps = [c for c in (BLOCK_TILES_CAP, RM_BLOCK_TILES) if c is not None]
    if caps:
        rows = min(rows, max(1, (min(caps) * PSEUDO_TILE_VALUES) // values_per_row))
    while True:
        block_tiles = _div_up(rows * values_per_row, PSEUDO_TILE_VALUES)
        depth = min(BUFFER_DEPTH, _div_up(core_rows_max, rows))
        cost = rows * STAGING_DEPTH * (in_row_cost + out_row_cost) + depth * block_tiles * (
            in_tile_bytes + out_tile_bytes
        )
        if cost <= budget:
            return rows, block_tiles, depth
        assert rows > 1, f"gen_typecast: one row ({values_per_row} values) does not fit the L1 grant ({budget} B)"
        rows = max(1, min(rows - 1, (rows * budget) // cost))


def _create_rm_program_descriptor(input_tensor, output_tensor):
    """Regime R2 `rm_pseudo_tile_stream` (op_design.md, Regimes)."""
    device = input_tensor.device()
    logical_shape = tuple(input_tensor.shape)
    in_dtype, out_dtype = input_tensor.dtype, output_tensor.dtype

    values_per_row = logical_shape[-1]
    num_rows = input_tensor.buffer_num_pages()
    assert num_rows == output_tensor.buffer_num_pages(), (num_rows, output_tensor.buffer_num_pages())
    in_row_bytes = input_tensor.buffer_page_size()
    out_row_bytes = output_tensor.buffer_page_size()
    in_aligned = input_tensor.buffer_aligned_page_size()
    out_aligned = output_tensor.buffer_aligned_page_size()
    in_tile_bytes = (in_row_bytes // values_per_row) * PSEUDO_TILE_VALUES
    out_tile_bytes = (out_row_bytes // values_per_row) * PSEUDO_TILE_VALUES

    # ---- work distribution: contiguous row ranges over the full grid, row-wise ----
    grid = device.compute_with_storage_grid_size()
    (num_cores, all_cores, core_group_1, core_group_2, rows_g1, rows_g2) = ttnn.split_work_to_cores(
        grid, num_rows, row_wise=True
    )

    out_l1_bytes_per_bank = 0
    if output_tensor.memory_config().buffer_type == ttnn.BufferType.L1:
        out_l1_bytes_per_bank = _div_up(num_rows, _num_l1_banks(device)) * out_aligned
    staging_fixed = 2 * STAGING_ALIGN + RM_MAILBOX_BYTES  # one re-alignment unit per staging CB + movers' mailbox
    rows_per_block, block_tiles, effective_depth = plan_rm_blocks(
        rows_g1,
        values_per_row,
        in_aligned,
        out_aligned,
        in_tile_bytes,
        out_tile_bytes,
        out_l1_bytes_per_bank + staging_fixed,
    )
    cb_pages = effective_depth * block_tiles
    # Staging slots never exceed the blocks a core walks (one block per core => one slot).
    staging_depth = min(STAGING_DEPTH, _div_up(rows_g1, rows_per_block))
    staging_rows = staging_depth * rows_per_block

    def _cb(index, dtype, page_bytes, pages):
        return ttnn.CBDescriptor(
            total_size=pages * page_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=cb_dtype(dtype), page_size=page_bytes)
            ],
        )

    cbs = [
        _cb(CB_INPUT_TILES, in_dtype, in_tile_bytes, cb_pages),
        _cb(CB_OUTPUT_TILES, out_dtype, out_tile_bytes, cb_pages),
        # Staging zones: whole block of aligned pages + one alignment unit (re-aligned in-kernel).
        _cb(CB_INPUT_STAGING, in_dtype, in_aligned, staging_rows + _div_up(STAGING_ALIGN, in_aligned)),
        _cb(CB_OUTPUT_STAGING, out_dtype, out_aligned, staging_rows + _div_up(STAGING_ALIGN, out_aligned)),
        _cb(CB_RM_MAILBOX, ttnn.uint32, RM_MAILBOX_BYTES, 1),
    ]

    def _core_tiles(core_rows):
        full, rem = divmod(core_rows, rows_per_block)
        return full * block_tiles + _div_up(rem * values_per_row, PSEUDO_TILE_VALUES)

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    start_row = 0
    core_idx = 0
    for group, count in ((core_group_1, rows_g1), (core_group_2, rows_g2)):
        if count == 0 or group.num_cores() == 0:
            continue
        for core in ttnn.corerange_to_cores(group, row_wise=True):
            rot = core_idx * RM_RUN_STAGGER
            reader_rt[core.x][core.y] = [start_row, count, rot]
            writer_rt[core.x][core.y] = [start_row, count, rot]
            core_idx += 1
            compute_rt[core.x][core.y] = [_core_tiles(count)]
            start_row += count
    assert start_row == num_rows

    # mask_pad_columns / tensor_tile_cols / w_tail are TILE-only (0 here).
    reader_ct = [CB_INPUT_TILES, block_tiles, in_aligned, 0, 1, 0]  # TILE-only mask / tile cols / w_tail: inert
    reader_ct += [1, CB_INPUT_STAGING, rows_per_block, in_row_bytes, values_per_row, STAGING_ALIGN, staging_depth]
    reader_ct += [1, 0, 1, 0]  # TILE-only tile rows / h_tail / tile header / face bytes: inert here
    reader_ct += [_row_granule(RM_READ_GRANULE, in_row_bytes, in_aligned), CB_RM_MAILBOX]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_ct = [CB_OUTPUT_TILES, block_tiles, out_aligned, 1, CB_OUTPUT_STAGING, rows_per_block, out_row_bytes]
    writer_ct += [values_per_row, STAGING_ALIGN, staging_depth]
    writer_ct += [1, 0, 1, 0, 0, 0]  # TILE-only tile grid / tails / tile geometry: inert here
    writer_ct += [_row_granule(RM_WRITE_GRANULE, out_row_bytes, out_aligned), CB_RM_MAILBOX]
    writer_ct += [1]  # TILE-only endpoint-split switch: the RM writer always splits (Perf 2)
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, block_tiles, 4],  # 4 faces: whole tiles
        runtime_args=compute_rt,
        # Perf 2: the TRISCs help the row movers (kernels/gen_typecast_rm_rows.hpp, Parallel movers).
        defines=_defines()
        + [
            ("G6_RM_MOVERS", "1"),
            ("G6_RM_MAILBOX", str(CB_RM_MAILBOX)),
            ("G6_RM_IN_ROW", str(in_row_bytes)),
            ("G6_RM_IN_SLOT", str(in_aligned)),
            ("G6_RM_OUT_ROW", str(out_row_bytes)),
            ("G6_RM_OUT_SLOT", str(out_aligned)),
        ]
        + _compute_defines(in_dtype, out_dtype),
        config=_compute_config(in_dtype, out_dtype),
    )
    program_descriptor = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],  # order matches _READER_KERNEL_IDX / _WRITER_KERNEL_IDX
        semaphores=[],
        cbs=cbs,
    )
    plan = {
        "regime": "rm_pseudo_tile_stream",
        "num_cores": num_cores,
        "num_rows": num_rows,
        "core_rows_max": rows_g1,
        "rows_per_block": rows_per_block,
        "block_tiles": block_tiles,
        "effective_depth": effective_depth,
        "staging_depth": staging_depth,
    }
    return program_descriptor, plan


def _copy_units(num_pages, page_bytes, num_cores, grid_x, align):
    """R0 work split -> list of (page0, count, off, len), one per core.

    Page mode (pages >= cores): contiguous whole-page ranges. Chunk mode (fewer pages than cores): each page
    split into per_page = min(ceil(P / COPY_CHUNK_TARGET), cores // pages, grid.x) chunks of `align`-rounded
    bytes, one chunk per core."""
    if num_pages >= num_cores:
        base, rem = divmod(num_pages, num_cores)
        units, p = [], 0
        for m in range(num_cores):
            c = base + (m < rem)
            units.append((p, c, 0, page_bytes))
            p += c
        return units
    per_page = max(1, min(_div_up(page_bytes, COPY_CHUNK_TARGET), num_cores // num_pages, grid_x))
    chunk = _div_up(_div_up(page_bytes, per_page), align) * align
    return [(p, 1, off, min(chunk, page_bytes - off)) for p in range(num_pages) for off in range(0, page_bytes, chunk)]


def _bank_row_cores(device, units, dram):
    """Chunk-mode placement: the core of a chunk of page p sits on the NoC0-optimal worker row of p's DRAM bank
    (interleaved page p -> bank p % num_banks), nearest free row when that row is full. L1 buffers keep the
    row-major order from (0,0) (measured: (0,0) is already a fast core for L1)."""
    grid = device.compute_with_storage_grid_size()
    if not dram:
        return [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(len(units))]
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    best = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    used, cores = set(), []
    for page, *_ in units:
        y0 = best[page % num_banks].y
        for y in sorted(range(grid.y), key=lambda y: abs(y - y0)):
            free = [x for x in range(grid.x) if (x, y) not in used]
            if free:
                used.add((free[0], y))
                cores.append(ttnn.CoreCoord(free[0], y))
                break
    return cores


def _create_copy_program_descriptor(input_tensor, output_tensor):
    """Regime R0 `pure_copy` (Perf 1): bit-identical arms, any layout / rank / buffer. No compute kernel.

    Page mode (pages >= cores): reader (NCRISC/NoC0) + writer (BRISC/NoC1) per core on a 2-slot CB, whole pages.
    Chunk mode (pages < cores): one mover kernel (BRISC/NoC0) per core, one byte chunk of one page each,
    cores on the DRAM bank's NoC0-optimal row."""
    device = input_tensor.device()
    page_bytes = input_tensor.buffer_aligned_page_size()
    assert page_bytes == output_tensor.buffer_aligned_page_size()
    num_pages = input_tensor.buffer_num_pages()
    assert num_pages == output_tensor.buffer_num_pages()
    dram = input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM
    align = 64 if dram else 16
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    units = _copy_units(num_pages, page_bytes, num_cores, grid.x, align)
    chunk_mode = num_pages < num_cores
    if chunk_mode:
        cores = _bank_row_cores(device, units, dram)
    else:
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(len(units))]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    biggest = max(count * length for (_, count, _, length) in units)
    max_len = max(length for (*_, length) in units)
    slots = 1 if chunk_mode else 2
    slot = min(COPY_BUF_BYTES // slots, biggest)
    if max_len <= slot:
        slot = (slot // max_len) * max_len
    cb = ttnn.CBDescriptor(
        total_size=slots * slot,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_INPUT_TILES, data_format=cb_dtype(input_tensor.dtype), page_size=slot
            )
        ],
    )
    rt = ttnn.RuntimeArgs()
    for c, u in zip(cores, units):
        rt[c.x][c.y] = list(u)
    addrs = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    src_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    dst_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    ct = [page_bytes, CB_INPUT_TILES, slot]
    if chunk_mode:
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "gen_typecast_copy_mover.cpp"),
                core_ranges=core_set,
                compile_time_args=ct + src_ct + dst_ct,
                runtime_args=rt,
                common_runtime_args=addrs,
                defines=_defines(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
        ]
    else:
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "gen_typecast_copy_reader.cpp"),
                core_ranges=core_set,
                compile_time_args=ct + src_ct,
                runtime_args=rt,
                common_runtime_args=addrs,
                defines=_defines(),
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "gen_typecast_copy_writer.cpp"),
                core_ranges=core_set,
                compile_time_args=ct + dst_ct,
                runtime_args=rt,
                common_runtime_args=addrs,
                defines=_defines(),
                config=ttnn.WriterConfigDescriptor(),
            ),
        ]
    program_descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])
    plan = {
        "regime": "pure_copy",
        "num_cores": len(cores),
        "num_pages": num_pages,
        "chunk_mode": chunk_mode,
        "units": len(units),
        "slot_bytes": slot,
    }
    return program_descriptor, plan


def plan_page_blocks(core_pages_max, slot_tiles, in_tile_bytes, out_tile_bytes, budget):
    """R6 block plan -> (block_pages, effective_depth): pages per block capped by RM_PAGE_BLOCK_PAGES (single source),
    clamped to the CB budget."""
    block = max(1, min(core_pages_max, RM_PAGE_BLOCK_PAGES))
    while True:
        depth = min(BUFFER_DEPTH, _div_up(core_pages_max, block))
        if depth * block * slot_tiles * (in_tile_bytes + out_tile_bytes) <= budget or block == 1:
            return block, depth
        block = max(1, block // 2)


def _create_page_program_descriptor(input_tensor, output_tensor, sub_core_grids=None):
    """Regime R6 `rm_page_stream` (Refinement 6): ROW_MAJOR in any placement R2 does not take (sharded / ND-sharded,
    a placement change, sub_core_grids). One page (a row, or a shard-width piece of a row) per slot of
    ceil(values / 1024) pseudo-tiles; contiguous page ranges over the core pool; TensorAccessor on both sides."""
    device = input_tensor.device()
    in_dtype, out_dtype = input_tensor.dtype, output_tensor.dtype
    in_e, out_e = ELEMENT_BYTES[in_dtype], ELEMENT_BYTES[out_dtype]
    in_page = input_tensor.buffer_page_size()
    out_page = output_tensor.buffer_page_size()
    values = in_page // in_e
    if values * out_e != out_page:
        raise ValueError(
            f"gen_typecast: ROW_MAJOR output pages ({out_page} B) do not hold the input pages' {values} values"
        )
    # Logical pages: every row splits into ceil(W / values) pages (a sharded row's last page may hold fewer values; its
    # tail is shard padding in both tensors, converted and stored as don't-care).
    shape = tuple(input_tensor.shape)
    rows = 1
    for d in shape[:-1]:
        rows *= d
    num_pages = rows * _div_up(shape[-1] if shape else 1, values)
    # A unit is one page, or one chunk of RM_PAGE_CHUNK_TILES pseudo-tiles of a long page.
    in_tile = in_e * PSEUDO_TILE_VALUES
    out_tile = out_e * PSEUDO_TILE_VALUES
    # CB budget: the L1 grant, or RM_PAGE_L1_CB_BYTES when a tensor lives in L1 (an L1 page of a long row can fill most
    # of a bank, leaving little room under it for the CBs of the core that bank sits on).
    l1_tensor = ttnn.BufferType.L1 in (
        input_tensor.memory_config().buffer_type,
        output_tensor.memory_config().buffer_type,
    )
    budget = RM_PAGE_L1_CB_BYTES if l1_tensor else L1_OP_BUDGET_BYTES - L1_SLACK_BYTES
    page_tiles = _div_up(values, PSEUDO_TILE_VALUES)
    slot_tiles = max(1, min(page_tiles, RM_PAGE_CHUNK_TILES, budget // (2 * (in_tile + out_tile))))
    chunks_per_page = _div_up(page_tiles, slot_tiles)
    num_units = num_pages * chunks_per_page

    cores, counts, all_cores = split_over_cores(core_pool(device, sub_core_grids), num_units)
    block_pages, depth = plan_page_blocks(counts[0], slot_tiles, in_tile, out_tile, budget)
    cb_tiles = depth * block_pages * slot_tiles

    def _cb(index, dtype, tile_bytes):
        return ttnn.CBDescriptor(
            total_size=cb_tiles * tile_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=cb_dtype(dtype), page_size=tile_bytes)
            ],
        )

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    start = 0
    for core, count in zip(cores, counts):
        reader_rt[core.x][core.y] = [start, count]
        writer_rt[core.x][core.y] = [start, count]
        compute_rt[core.x][core.y] = [count * slot_tiles]
        start += count
    assert start == num_units
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_page_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, block_pages, in_page, input_tensor.buffer_aligned_page_size(), slot_tiles]
        + [in_tile, chunks_per_page]
        + list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()),
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_page_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_OUTPUT_TILES, block_pages, out_page, output_tensor.buffer_aligned_page_size(), slot_tiles]
        + [out_tile, chunks_per_page]
        + list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()),
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()],
        defines=_defines(),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_typecast_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, block_pages * slot_tiles, 4],
        runtime_args=compute_rt,
        defines=_defines() + _compute_defines(in_dtype, out_dtype),
        config=_compute_config(in_dtype, out_dtype),
    )
    program_descriptor = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],  # order matches _READER_KERNEL_IDX / _WRITER_KERNEL_IDX
        semaphores=[],
        cbs=[_cb(CB_INPUT_TILES, in_dtype, in_tile), _cb(CB_OUTPUT_TILES, out_dtype, out_tile)],
    )
    plan = {
        "regime": "rm_page_stream",
        "num_cores": len(cores),
        "num_pages": num_pages,
        "chunks_per_page": chunks_per_page,
        "slot_tiles": slot_tiles,
        "block_pages": block_pages,
        "effective_depth": depth,
    }
    return program_descriptor, plan


def _create_shard_program_descriptor(input_tensor, output_tensor):
    """Regime R7 `shard_resident` (Refinement 6): TILE, input and output 2D-sharded in L1 with one shard spec. Both CBs
    are backed by the resident shards (zero copy); the shard is the per-core block: compute converts it in one block
    from cb_input_tiles straight into the output shard. No NoC traffic."""
    in_dtype, out_dtype = input_tensor.dtype, output_tensor.dtype
    spec = input_tensor.memory_config().shard_spec
    shard_h, shard_w = spec.shape
    shard_tiles = _div_up(shard_h, TILE_HW) * _div_up(shard_w, TILE_HW)
    cores = list(ttnn.corerange_to_cores(spec.grid, row_wise=spec.orientation == ttnn.ShardOrientation.ROW_MAJOR))
    all_cores = spec.grid
    cb_in = ttnn.cb_descriptor_from_sharded_tensor(CB_INPUT_TILES, input_tensor)
    cb_out = ttnn.cb_descriptor_from_sharded_tensor(CB_OUTPUT_TILES, output_tensor)
    rt = ttnn.RuntimeArgs()
    for core in cores:
        rt[core.x][core.y] = [shard_tiles]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_typecast_shard_signal.cpp"),
            core_ranges=all_cores,
            compile_time_args=[CB_INPUT_TILES, 0],
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_typecast_shard_signal.cpp"),
            core_ranges=all_cores,
            compile_time_args=[CB_OUTPUT_TILES, 1],
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_typecast_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, shard_tiles, 4],
            runtime_args=rt,
            defines=_defines() + _compute_defines(in_dtype, out_dtype),
            config=_compute_config(in_dtype, out_dtype),
        ),
    ]
    program_descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb_in, cb_out])
    plan = {
        "regime": "shard_resident",
        "num_cores": len(cores),
        "shard_tiles": shard_tiles,
        "block_tiles": shard_tiles,
        # Tensor-backed CBs carry the buffers themselves: a cached descriptor would pin stale buffers.
        "cacheable": False,
    }
    return program_descriptor, plan


def patch_buffer_addresses(program_descriptor, input_tensor, output_tensor, plan):
    """Program-cache hit: only the buffer addresses change (BB-07)."""
    if plan["regime"] == "pure_copy":
        addrs = [input_tensor.buffer_address(), output_tensor.buffer_address()]
        for kernel in program_descriptor.kernels:
            kernel.common_runtime_args = addrs
        return
    program_descriptor.kernels[_READER_KERNEL_IDX].common_runtime_args = [input_tensor.buffer_address()]
    program_descriptor.kernels[_WRITER_KERNEL_IDX].common_runtime_args = [output_tensor.buffer_address()]
