# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_binary — program descriptor (one device program: reader + compute + writer).

Blocking Model (op_design.md, binding):
  * The three tensor axes (image, tile_row, tile_col) fold into ONE flat axis `flat_tile` in a's page order.
  * Work split: `ttnn.split_work_to_cores(full grid, tensor_flat_tiles, row_wise=True)` -> one contiguous
    flat range per core over the full compute grid (two groups that differ by one tile; EXTRA_TILE_CORES_LAST
    picks which cores carry the extra tile).
  * Block knob: `block_tiles = min(BLOCK_TILES_CAP, tiles_per_core_group_1)` — CT arg of all three kernels.
  * Handoff knob: `subblock_tiles = min(HANDOFF_TILES_CAP, block_tiles)` — the reader retires and pushes each
    sub-block under its own read trid, compute runs it, the writer drains it (CT arg of all three kernels).
  * Depth knob: every streaming CB holds `min(BUFFER_DEPTH, blocks per core) * block_tiles` pages.
  * b's page id comes from the reader's broadcast walker (lead groups, tile row, tile col). Regime `stream_none`
    drives it with identity steps, so `stream_bcast_index` is new RT values only.
  * Regime (shape-only `select_regime`) -> how the reader delivers b (B_SOURCE, reader CT arg):
      stream_none / stream_bcast_index -> "paged": one b page read per a tile into cb_b_tiles.
      stream_bcast_expanded (b broadcasts INSIDE a tile) -> compute's unpacker broadcasts b's RAW page
          (UnaryBcast<Col / Row / Scalar>, compute CT arg b_bcast) and the reader reads only the bytes that unpack
          consumes (reader CT arg b_bcast): ROW -> "paged" (a b page per a tile: row 0 of faces 0/1); COL / SCALAR ->
          "held": one b page per run of flat tiles sharing it (COL: an a tile row, faces 0 and 2; SCALAR: an image times
          the innermost broadcast lead dims, the first 64 B), held by compute across the run. Refinement 5 (COL) and
          Perf 1 (ROW, SCALAR, the trimmed reads) replaced Refinement 2's RISC-V expansion into a stage CB.
      scalar_arg (Python-number b) -> "none": no b CB and no b reads; compute fills D1 from a 32-bit RT word.
  * Row trim (ROW_TRIM_READS, Refinement 4): a single-tile-row a (a_H < 32) on the paged / no-b paths reads only
    rows [0, a_H) of each a / b tile; the reader zero-fills each CB slot's padding rows once (output padding rows
    are op(0, 0)). Reader CT arg `trim_rows` (0 = whole pages).
  * bf16 add / sub / mul (alpha == 1) run the op and its RNE narrowing as one fused SFPU element (BF16_FUSED_RNE).

Every knob is defined exactly once here; CB capacities, loop trip counts and grid sizing derive from it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_DIM = 32

# ---- Tunable knobs (single source of truth) ---------------------------------------------------------------
BLOCK_TILES_CAP = 8  # max flat tiles per load/combine/store block (multiple of COMPUTE_SYNC_QUANTUM)
BUFFER_DEPTH = 2  # max blocks in flight per streaming CB; pages = min(BUFFER_DEPTH, blocks per core) * block_tiles
# Handoff sub-block: max tiles per reader->compute push, compute block, and compute->writer pop INSIDE a block. A
# block's reads are all issued at once; each sub-block is retired under its own read trid and pushed as it lands,
# compute runs it, and the writer drains it as soon as it is packed, so read, compute and write overlap inside a
# core's single block. >= BLOCK_TILES_CAP: one barrier / push / pop per block (the pre-Refinement-3 schedule).
# Measured (bf16 mul (1,128,3072), Blackhole P150b): 8 -> 9.2 us, 2 -> 8.4 us, 1 -> 8.8 us.
HANDOFF_TILES_CAP = 2
# Which cores carry split_work_to_cores' one extra tile. False: the first cores in row-wise order (group 1, its
# default). True: the last ones. Measured on Blackhole P150b (bf16 (1,128,3072), NoC0 reads): read completion
# depends on a core's row, from ~2 us at grid row y=11 to ~7.4 us at y=2, so the default put the 4-tile cores
# on the slowest rows; placing them last cut the op from 8.4 to 7.4 us. Ranges stay contiguous in core order.
EXTRA_TILE_CORES_LAST = True
# Row trim: when a is a single tile row with a_H < 32 (decode shapes like (1,16,1,128)), every a / paged-b tile holds
# data only in rows [0, a_H); the reader reads just those rows and zero-fills each CB slot's padding rows once, so the
# output's padding rows are op(0, 0). Applies to the paged (stream_none / stream_bcast_index / ROW: a ROW b keeps its
# row-0 read) and no-b (scalar_arg) paths, not to held (COL / SCALAR) b. Measured (Blackhole P150b, bf16 mul
# (1,16,1,128)x(1,1,1,128), 64 cores, b's 4 pages each read by 16 cores): whole pages 2287 ns -> row reads ~2040 ns;
# ROW (8,16,1024)+(1024,) 4006 -> 3843 ns (Perf 1). False = whole pages.
ROW_TRIM_READS = True
# Intra-tile broadcast of b (stream_bcast_expanded) is always the compute unpacker's (UnaryBcast<Col / Row / Scalar>
# into D1, exact for every dtype on Blackhole: bf16 through srcB, fp32 / int32 by unpack-to-DEST plus an in-DEST
# hi16/lo16 broadcast), on b's raw page. COL and SCALAR hold one b page across each run of tiles sharing it (Refinement
# 5 / Perf 1); ROW reads one per a tile. The reader moves only the bytes the broadcast unpack consumes. Measured
# (Blackhole P150b, bf16, zones off) against Refinement 2's reader expansion: ROW (1,128,3072)+(3072,) 9359 -> 5545 ns,
# SCALAR (1,128,3072)*(1,) 9252 -> 5293 ns; the COL face trim (2,8,64,128)*(1,8,64,1) 2778 -> 2687 ns. No knob: the
# expansion path is gone.
# ROW column walk (Perf 2): a ROW-broadcast call walks a's tiles column-major per image — (image, tile_col, tile_row) —
# in all three kernels, so the ROW b page (constant down a tile column) is held across a run of tile_rows tiles
# (B_SOURCE_HELD, compute's run loop) and read once per tile column instead of once per a tile. Measured (Blackhole P150b,
# zones off, median of 3 alternating, on top of the both-NoCs split; paged -> walk): bf16 add (1,128,3072)+(3072,)
# 4775 -> 4144 ns (-13.2 %), (1,64,8192)+(8192,) -15.4 %, (1,1024,4096)+(4096,) 45106 -> 40744 (-9.7 %),
# (8,128,1024)*(8,1,1024) -5.1 %; fp32 / int32 (1,128,3072) -8.6 / -12.4 %. Not taken where it has no meaning (a single
# tile row: the column order IS the row order) and where it measured slower (`_row_col_walk`).
ROW_COL_WALK = True
# Carve-outs of the column walk (measured regressions; see `_row_col_walk`).
ROW_COL_WALK_MIN_TILES_PER_CORE = 2
ROW_COL_WALK_32BIT_MAX_TILES_PER_CORE = 8
MAX_B_LEAD_GROUPS = 4  # fixed width of the reader's broadcast-walker lead-group RT arg arrays

assert (
    HANDOFF_TILES_CAP >= BLOCK_TILES_CAP or BLOCK_TILES_CAP % HANDOFF_TILES_CAP == 0
), "HANDOFF_TILES_CAP must divide BLOCK_TILES_CAP (sub-blocks tile a full block)"
# Parked lever (False = byte-identical SFPU chain): bf16 mul with a non-broadcast tensor b (stream_none /
# stream_bcast_index) and alpha == 1 as an FPU binary (both operands through srcA / srcB, which hold bf16 exactly;
# fp32 DEST; same RNE narrowing). Measured with handoff 2: bf16 mul (1,128,3072) 8.64 -> 8.18 us,
# (1,16,1,128)x(1,1,1,128) 2.42 -> 2.08 us (COL 4.48 -> 4.02 us was measured on the since-deleted expansion path; the
# held / trimmed broadcast b paths are not wired to the FPU variant).
# Off because it is not torch-exact at the edges: the FPU flushes an fp32-overflowing product to 0 (3e38 * 3e38 ->
# 0, torch inf: test_bfloat16_inf_and_overflow). It is bit-exact on finite in-range products (incl. exact ties).
# FPU add / sub are not in FPU_OPS: the FPU adder drops low bits before the RNE (5/1024 elements 1 ULP low).
BF16_FPU_BINARY = False
FPU_OPS = ("mul",)
# bf16 add / sub / mul with alpha == 1 (tensor or Python-number b): the SFPU op and its RNE narrowing as ONE fused
# SFPU element (compute CT arg 9) instead of the op element followed by a separate Typecast pass. Bit-identical
# (same fp32 op, same integer RNE). False = the two-element chain. Since Perf 2 the fused element's microcode is
# SFPLOADMACRO-pipelined (kernels/aten_binary_sfpu.h). Float div is not this knob's: the compute kernel always runs its
# own DivFast element, which divides and (bf16) rounds in one pass (Perf 2).
BF16_FUSED_RNE = True
FUSED_RNE_OPS = ("add", "sub", "mul")

# eltwise_chain's DEST group per compute-chain variant at fp32 DEST, half sync:
# chain_max_block_v = DEST_AUTO_LIMIT (4) / lane width (DEST slots the chain touches).
#   "binary": CopyTile a->D0, CopyTile b->D1, op (+ bf16 Typecast)            -> 2 slots, q = 2
#   "alpha":  CopyTile a->D0, CopyTile b->D1, fill -> D2, fused alpha MAD     -> 3 slots, q = 1
#   "fpu":    BinaryFpu(a, b)->D0, bf16 Typecast                              -> 1 slot,  q = 4
# Compute waits/pops in groups of min(compute block, q), with compute block = the handoff sub-block, so every
# non-final block and every CB capacity must be a multiple of that group (op_design.md "Mechanism caps"). Passed
# to the compute kernel, which static_asserts q against the helper's chain_max_block_v for the exact chain it
# runs — a stale value fails to compile instead of hanging.
COMPUTE_SYNC_QUANTUM = {"binary": 2, "alpha": 1, "fpu": 4}
assert all(
    BLOCK_TILES_CAP % q == 0 for q in COMPUTE_SYNC_QUANTUM.values()
), "BLOCK_TILES_CAP must be a multiple of every chain variant's compute quantum"

# ---- CB slots (semantic names) ------------------------------------------------------------------------------
CB_A_TILES = 0  # a tiles: reader -> compute
CB_B_TILES = 1  # b tiles (one per a tile, or one per held run): reader -> compute
CB_OUT_TILES = 2  # result tiles: compute -> writer

NUM_CIRCULAR_BUFFERS = 64  # length of the per-CB unpack_to_dest_mode vector (host-side max)

# Writer -> reader "all writes acknowledged" flag of the both-NoCs split (Perf 2); used only by kernel-assert builds.
DONE_SEM_ID = 0
# Both-NoCs split (Perf 2; reader / writer headers): a quarter of each DM kernel's traffic on the other NoC, in dedicated
# mode. It is every program's path except one measured carve-out (`_noc_split`).
NOC_SPLIT = True
NOC_SPLIT_32BIT_PAGED_MAX_TILES_PER_CORE = 16

OP_CODES = {"add": 0, "sub": 1, "mul": 2, "div": 3}

# How the reader delivers b (reader CT arg; the kernel's B_SOURCE_* constants): "paged" one b page per a tile, "none"
# no b (scalar_arg), "held" one b page per run of tiles sharing it.
B_SOURCE_PAGED, B_SOURCE_NONE, B_SOURCE_HELD = 0, 1, 2
# Per (regime, expand_mode).
B_SOURCE = {
    ("stream_none", None): B_SOURCE_PAGED,
    ("stream_bcast_index", None): B_SOURCE_PAGED,
    ("stream_bcast_expanded", "ROW"): B_SOURCE_PAGED,
    ("stream_bcast_expanded", "COL"): B_SOURCE_HELD,
    ("stream_bcast_expanded", "SCALAR"): B_SOURCE_HELD,
    ("scalar_arg", None): B_SOURCE_NONE,
}
# b's intra-tile broadcast (expand_mode) as the compute kernel's b_bcast and the reader's b_bcast CT args
# (ckl::BroadcastDim values: None 0, Col 1, Row 2, Scalar 3).
BROADCAST_DIMS = {None: 0, "COL": 1, "ROW": 2, "SCALAR": 3}


# ---------------------------------------------------------------------------------------------------------------
# Geometry helpers (shared with validate())
# ---------------------------------------------------------------------------------------------------------------


def pad_b_shape(a_shape, b_shape):
    """b's shape padded with leading 1s to a's rank (torch's right-aligned broadcast)."""
    a_shape, b_shape = tuple(a_shape), tuple(b_shape)
    return (1,) * (len(a_shape) - len(b_shape)) + b_shape


def split_geometry(shape):
    """(lead dims, H, W) of a TILE tensor: H = shape[-2] (1 at rank 1), W = shape[-1]."""
    shape = tuple(shape)
    if len(shape) >= 2:
        return shape[:-2], shape[-2], shape[-1]
    return (), 1, shape[-1]


def merged_lead_groups(a_shape, b_shape):
    """Merge a's leading dims into groups of equal "b broadcasts here?" status.

    Returns a list of [a_extent, b_broadcast] from outermost to innermost. Extent-1 dims of a are dropped: they
    contribute no index (and b's extent there is 1 too).
    """
    a_leads, _, _ = split_geometry(a_shape)
    b_leads = pad_b_shape(a_shape, b_shape)[: len(a_leads)]
    groups = []
    for ad, bd in zip(a_leads, b_leads):
        if ad == 1:
            continue
        bcast = bd == 1
        if groups and groups[-1][1] == bcast:
            groups[-1][0] *= ad
        else:
            groups.append([ad, bcast])
    return groups


def select_regime(a_shape, b):
    """Shape-only regime selection (op_design.md "Selection function"); never grid-dependent."""
    return select_regime_for_shapes(a_shape, tuple(b.shape) if isinstance(b, ttnn.Tensor) else None)


def select_regime_for_shapes(a_shape, b_shape):
    """(regime, expand_mode) from a's shape and b's shape (None for a Python-number b)."""
    if b_shape is None:
        return "scalar_arg", None
    a_shape = tuple(a_shape)
    bs = pad_b_shape(a_shape, tuple(b_shape))
    if bs == a_shape:
        return "stream_none", None
    _, a_h, a_w = split_geometry(a_shape)
    _, b_h, b_w = split_geometry(bs)
    intra_row = b_h == 1 and a_h > 1
    intra_col = b_w == 1 and a_w > 1
    if not (intra_row or intra_col):
        return "stream_bcast_index", None
    expand_mode = "SCALAR" if (intra_row and intra_col) else ("ROW" if intra_row else "COL")
    return "stream_bcast_expanded", expand_mode


def _tile_counts(h, w):
    return -(-h // TILE_DIM), -(-w // TILE_DIM)


def _b_walker(a_shape, b_tensor, tile_rows, tile_cols):
    """Uniform b broadcast-walker parameters: (lead_ext[], lead_stride[], b_row_step, b_col_step, b_tile_cols).

    b_page(lead_idx, r, c) = sum_k lead_idx_k * lead_stride_k + (b_row_step * r) * b_tile_cols + b_col_step * c
    """
    bs = pad_b_shape(a_shape, tuple(b_tensor.shape))
    _, a_h, a_w = split_geometry(a_shape)
    b_leads, b_h, b_w = split_geometry(bs)
    b_tile_rows, b_tile_cols = _tile_counts(b_h, b_w)
    b_row_step = 1 if b_h == a_h else 0
    b_col_step = 1 if b_w == a_w else 0
    assert b_row_step or b_tile_rows == 1
    assert b_col_step or b_tile_cols == 1
    assert (
        math.prod(b_leads) * b_tile_rows * b_tile_cols == b_tensor.buffer_num_pages()
    ), f"aten_binary: b geometry {bs} disagrees with b's {b_tensor.buffer_num_pages()} pages"

    groups = merged_lead_groups(a_shape, tuple(b_tensor.shape))
    assert len(groups) <= MAX_B_LEAD_GROUPS  # validate() refuses more
    # Strides innermost-first: a broadcast group never advances b; a matching group advances by b's inner volume.
    strides = [0] * len(groups)
    running = b_tile_rows * b_tile_cols
    for k in range(len(groups) - 1, -1, -1):
        ext, bcast = groups[k]
        if not bcast:
            strides[k] = running
            running *= ext
    pad = MAX_B_LEAD_GROUPS - len(groups)
    lead_ext = [1] * pad + [g[0] for g in groups]
    lead_stride = [0] * pad + strides
    return lead_ext, lead_stride, b_row_step, b_col_step, b_tile_cols


def _core_walker_start(start_tile, tile_rows, tile_cols, lead_ext, lead_stride, b_row_step, b_col_step, b_tile_cols):
    """Decompose a core's first flat tile into walker counters and b's first page id (host-side, once)."""
    c = start_tile % tile_cols
    r = (start_tile // tile_cols) % tile_rows
    img = start_tile // (tile_cols * tile_rows)
    lead_idx = [0] * MAX_B_LEAD_GROUPS
    for k in range(MAX_B_LEAD_GROUPS - 1, -1, -1):
        lead_idx[k] = img % lead_ext[k]
        img //= lead_ext[k]
    b_page = sum(i * s for i, s in zip(lead_idx, lead_stride)) + (b_row_step * r) * b_tile_cols + b_col_step * c
    return c, r, lead_idx, b_page


def _float32_bits(value) -> int:
    """IEEE float32 bit pattern of a Python number (round to nearest even; out-of-range -> +-inf, as torch casts)."""
    with np.errstate(over="ignore"):
        return int(np.array(float(value), dtype=np.float32).view(np.uint32))


def _round_bits_to_bf16(bits: int) -> int:
    """float32 bits rounded to nearest-even bfloat16 (low 16 bits zeroed); inf / nan pass through unchanged."""
    if (bits & 0x7F800000) == 0x7F800000:
        return bits
    return (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16) & 0xFFFFFFFF


def alpha_eff_word(dtype, op, alpha):
    """alpha folded with sub's sign, as the compute kernel's 32-bit RT word: out = a + alpha_eff * b.

    torch converts alpha to the tensor's scalar type (`alpha.to<scalar_t>()`: double -> float -> bf16 RNE for a
    bfloat16 tensor) and computes a + alpha * b in fp32 opmath; torch's sub is add(a, b, -alpha), and negation is
    exact. float dtypes therefore carry fp32 bits of alpha_eff, rounded to bf16 for bfloat16 tensors (measured:
    an fp32 alpha = 0.1 mismatches torch on ~6% of bf16 elements, the bf16-rounded one on none). int32: alpha_eff
    mod 2^32 (two's complement).
    """
    alpha_eff = -alpha if op == "sub" else alpha
    if dtype == ttnn.int32:
        return int(alpha_eff) & 0xFFFFFFFF
    bits = _float32_bits(alpha_eff)
    return _round_bits_to_bf16(bits) if dtype == ttnn.bfloat16 else bits


def scalar_b_word(dtype, op, b, alpha):
    """A Python-number b as the compute kernel's 32-bit RT word (regime scalar_arg; filled into DEST slot D1).

    float dtypes: float32 bits of b. For a bfloat16 tensor torch keeps the scalar at fp32 opmath for mul/div but
    casts it to bf16 for add/sub (measured in Refinement 1: fp32 b mismatches torch's bf16 add on ~2-6 % of
    elements, bf16-rounded b on none), so add/sub round it to bf16 like alpha. alpha stays a separate word (the
    fused Addcmul chain), exactly as with a tensor b.
    int32: alpha is folded in, alpha * b mod 2^32 (torch computes alpha * b in int32 with wraparound), so the int32
    scalar chain is always the plain binary one; sub's sign stays with the op element.
    """
    if dtype == ttnn.int32:
        return (int(alpha) * int(b)) & 0xFFFFFFFF
    bits = _float32_bits(b)
    return _round_bits_to_bf16(bits) if (dtype == ttnn.bfloat16 and op in ("add", "sub")) else bits


# ---------------------------------------------------------------------------------------------------------------
# Program descriptor
# ---------------------------------------------------------------------------------------------------------------


def _held_run(start_tile, expand_mode, tile_rows, tile_cols, lead_ext, lead_stride):
    """Held b's (run_pos0, run_len) for a core starting at flat tile `start_tile`: run_len = consecutive flat tiles
    sharing one b page. COL: an a tile row. SCALAR: an image, times the innermost lead group when b broadcasts over it
    (merged groups alternate, so only the innermost one can extend the run; a one-element b: the whole tensor)."""
    if expand_mode == "COL":
        run_len = tile_cols
    else:
        run_len = tile_rows * tile_cols * (lead_ext[-1] if lead_stride[-1] == 0 else 1)
    return start_tile % run_len, run_len


def _row_col_walk(expand_mode, tile_rows, elem_bytes, tiles_per_core):
    """Does this call walk a column-major and hold its ROW b per tile column (ROW_COL_WALK)?"""
    if not ROW_COL_WALK or expand_mode != "ROW" or tile_rows == 1:
        return False  # not ROW, or a single tile row: the column order is the row order, there is nothing to hold
    if tiles_per_core < ROW_COL_WALK_MIN_TILES_PER_CORE:
        return False  # measured slower: one tile per core shares no b page (bf16 (4,64,256)*(4,1,256) +5.8 %)
    if elem_bytes == 4 and tiles_per_core > ROW_COL_WALK_32BIT_MAX_TILES_PER_CORE:
        # measured slower: 32-bit tiles at many tiles per core (fp32 (1,1024,1024) 9.3 / core +8.9 %, fp32 4096 t 37 /
        # core +4.6 %; flat / faster up to 7 / core: fp32 576 t +2.1 %, 768 t -3.1 %): a core's tile column pins its a
        # reads to one DRAM bank (page stride tile_cols), which costs more than the saved b reads.
        return False
    return True


def _noc_split(elem_bytes, b_source, tiles_per_core):
    """Does this program split its DM traffic over both NoCs (NOC_SPLIT)?"""
    if not NOC_SPLIT:
        return False
    if elem_bytes == 4 and b_source == B_SOURCE_PAGED and tiles_per_core > NOC_SPLIT_32BIT_PAGED_MAX_TILES_PER_CORE:
        # measured slower (median of 3, split vs not): deep 32-bit programs reading two full pages per tile are
        # DRAM-bound and the split only adds NoC1 contention: none fp32 (1,512,4096) 18.6 / core +3.5 %, ROW fp32
        # (1,1024,4096) +3.1 / +4.1 %, ROW int32 +5.3 / +4.6 %. Flat or faster at <= 9.6 / core (none fp32 1056 t
        # -0.9 %, ROW fp32 1024 t -5.3 %) and on held b at any depth (SCALAR / COL fp32 4096 t -3.2 / -3.5 %).
        return False
    return True


def _core_col_walk_start(start_tile, tile_rows, tile_cols, lead_ext, lead_stride, b_col_step):
    """Column walk: a core's first flat walk index -> (c0, r0, lead_idx0, b_page0, a_page0); r is the fastest index."""
    r0 = start_tile % tile_rows
    c0 = (start_tile // tile_rows) % tile_cols
    img = start_tile // (tile_rows * tile_cols)
    a_page0 = img * tile_rows * tile_cols + r0 * tile_cols + c0
    lead_idx0 = [0] * MAX_B_LEAD_GROUPS
    rem = img
    for k in range(MAX_B_LEAD_GROUPS - 1, -1, -1):
        lead_idx0[k] = rem % lead_ext[k]
        rem //= lead_ext[k]
    b_page0 = sum(i * s for i, s in zip(lead_idx0, lead_stride)) + b_col_step * c0
    return c0, r0, lead_idx0, b_page0, a_page0


def create_program_descriptor(a: ttnn.Tensor, b, out: ttnn.Tensor, *, op: str, alpha=1) -> ttnn.ProgramDescriptor:
    regime, expand_mode = select_regime(a.shape, b)
    b_source = B_SOURCE[(regime, expand_mode)]
    b_is_tensor = regime != "scalar_arg"
    b_held = b_source == B_SOURCE_HELD

    device = a.device()
    dtype = a.dtype
    a_shape = tuple(a.shape)

    # ---- Geometry (alignment-aware: per-image ceil) ----
    leads, h, w = split_geometry(a_shape)
    tile_rows, tile_cols = _tile_counts(h, w)
    image_count = math.prod(leads)
    tensor_flat_tiles = image_count * tile_rows * tile_cols
    assert (
        tensor_flat_tiles == a.buffer_num_pages()
    ), f"aten_binary: a geometry {a_shape} -> {tensor_flat_tiles} tiles, buffer has {a.buffer_num_pages()}"
    assert out.buffer_num_pages() == tensor_flat_tiles

    if b_is_tensor:
        lead_ext, lead_stride, b_row_step, b_col_step, b_tile_cols = _b_walker(a_shape, b, tile_rows, tile_cols)
    else:  # scalar_arg: no b pages; the walker runs with zero steps and is never read
        lead_ext, lead_stride = [1] * MAX_B_LEAD_GROUPS, [0] * MAX_B_LEAD_GROUPS
        b_row_step, b_col_step, b_tile_cols = 0, 0, 1
    # ---- Compute-chain variant (alpha == 1 keeps the plain binary chain; validate() refuses alpha with mul/div).
    # int32 scalar_arg folds alpha into the scalar word, so it never needs the alpha chain.
    has_alpha = alpha != 1 and not (dtype == ttnn.int32 and not b_is_tensor)
    # The parked FPU variant takes a whole, non-broadcast b tile per a tile (stream_none / stream_bcast_index).
    use_fpu = (
        BF16_FPU_BINARY
        and dtype == ttnn.bfloat16
        and b_is_tensor
        and expand_mode is None
        and not has_alpha
        and op in FPU_OPS
    )
    use_fused_rne = BF16_FUSED_RNE and dtype == ttnn.bfloat16 and not has_alpha and not use_fpu and op in FUSED_RNE_OPS
    # Row trim (reader CT arg): a's valid rows per tile, 0 = whole pages, on the paged / no-b paths. A non-broadcast
    # paged b tile shares a's row structure and is trimmed too; a ROW b keeps its own row-0 read.
    trim_rows = h if (ROW_TRIM_READS and tile_rows == 1 and h < TILE_DIM and not b_held) else 0
    sync_quantum = COMPUTE_SYNC_QUANTUM["alpha" if has_alpha else ("fpu" if use_fpu else "binary")]
    alpha_word = alpha_eff_word(dtype, op, alpha) if has_alpha else 0
    b_word = 0 if b_is_tensor else scalar_b_word(dtype, op, b, alpha)

    # ---- Work split: flat contiguous ranges over the full grid ----
    grid = device.compute_with_storage_grid_size()
    (
        _num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        tiles_per_core_group_1,
        tiles_per_core_group_2,
    ) = ttnn.split_work_to_cores(grid, tensor_flat_tiles, row_wise=True)

    # ---- ROW column walk (ROW_COL_WALK): ROW's b becomes held, one page per tile column. Only with tile_rows > 1, so
    # the row trim (tile_rows == 1) never meets it.
    col_walk = _row_col_walk(
        expand_mode, tile_rows, a.buffer_page_size() // (TILE_DIM * TILE_DIM), tiles_per_core_group_1
    )
    if col_walk:
        assert b_row_step == 0 and trim_rows == 0
        b_source, b_held = B_SOURCE_HELD, True
    noc_split = _noc_split(a.buffer_page_size() // (TILE_DIM * TILE_DIM), b_source, tiles_per_core_group_1)

    # ---- Block knob (derived once, CT arg of all three kernels) ----
    block_tiles = min(BLOCK_TILES_CAP, tiles_per_core_group_1)
    # ---- Handoff knob: the reader's push / compute's block / writer's pop sub-block inside a block (derived once,
    # CT arg of all three kernels).
    subblock_tiles = min(HANDOFF_TILES_CAP, block_tiles)
    # Mechanism cap: when a core runs more than one block, compute's group (its block, clamped to the chain's DEST
    # quantum) must tile both the block and the CB ring. Sub-cap blocks only occur as a core's single block
    # (group-2 cores have one tile fewer).
    compute_group = min(subblock_tiles, sync_quantum)
    assert tiles_per_core_group_1 <= block_tiles or block_tiles % compute_group == 0
    # ---- Depth knob: a second in-flight block only exists when a core runs more than one block. When every
    # core's assignment is a single block (all decode/prefill target shapes), the live set is one block, so a
    # depth-2 ring would be half-empty L1 (l1_ledger.md audit "capacity vs live set").
    max_blocks_per_core = -(-tiles_per_core_group_1 // block_tiles)
    cb_depth = min(BUFFER_DEPTH, max_blocks_per_core)
    cb_pages = cb_depth * block_tiles

    # ---- Circular buffers ----
    page_size = a.buffer_page_size()  # tile_size(dtype)
    assert out.buffer_page_size() == page_size and (not b_is_tensor or b.buffer_page_size() == page_size)
    elem_bytes = page_size // (TILE_DIM * TILE_DIM)  # 2 (bf16) or 4 (fp32 / int32): sizes the broadcast b reads

    def _cb(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * page_size,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
        )

    cbs = [_cb(CB_A_TILES, cb_pages), _cb(CB_OUT_TILES, cb_pages)]
    if b_is_tensor:  # scalar_arg has no b CB: the scalar is a DEST fill
        cbs.append(_cb(CB_B_TILES, cb_pages))

    # ---- Per-core runtime args ----
    a_addr, out_addr = a.buffer_address(), out.buffer_address()
    b_addr = b.buffer_address() if b_is_tensor else 0
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    # Cores in row-wise order (group 1 then group 2) and their tile counts; EXTRA_TILE_CORES_LAST hands the counts
    # out in reverse, so the cores with one extra tile are the last ones. Kernels are uniform over all_cores, and
    # block_tiles already derives from the larger count, so this only moves RT args.
    cores, counts = [], []
    for group, per_core in ((core_group_1, tiles_per_core_group_1), (core_group_2, tiles_per_core_group_2)):
        if per_core:
            group_cores = ttnn.corerange_to_cores(group, None, True)
            cores += group_cores
            counts += [per_core] * len(group_cores)
    if EXTRA_TILE_CORES_LAST:
        counts.reverse()
    start_tile = 0
    for core, per_core in zip(cores, counts):
        if col_walk:
            c0, r0, lead_idx0, b_page0, a_page0 = _core_col_walk_start(
                start_tile, tile_rows, tile_cols, lead_ext, lead_stride, b_col_step
            )
            run_pos0, run_len = r0, tile_rows  # a run is a tile column of one image
        else:
            c0, r0, lead_idx0, b_page0 = _core_walker_start(
                start_tile, tile_rows, tile_cols, lead_ext, lead_stride, b_row_step, b_col_step, b_tile_cols
            )
            a_page0 = start_tile
            run_pos0, run_len = (
                _held_run(start_tile, expand_mode, tile_rows, tile_cols, lead_ext, lead_stride) if b_held else (0, 0)
            )
        lead_args = []
        for k in range(MAX_B_LEAD_GROUPS):
            lead_args += [lead_ext[k], lead_stride[k], lead_idx0[k]]
        reader_rt[core.x][core.y] = [
            a_addr,
            b_addr,
            start_tile,
            per_core,
            tile_cols,
            tile_rows,
            b_col_step,
            b_row_step,
            b_tile_cols,
            c0,
            r0,
            b_page0,
            *lead_args,
            run_pos0,
            run_len,
            a_page0,  # column walk: the core's first a page
        ]
        # Fixed-length RT layouts (the program cache does not key on per-core RT arg counts).
        writer_rt[core.x][core.y] = [out_addr, start_tile, per_core, tile_cols, tile_rows, r0, c0, a_page0]
        compute_rt[core.x][core.y] = [per_core, alpha_word, b_word, run_pos0, run_len]
        start_tile += per_core
    assert start_tile == tensor_flat_tiles

    # ---- Kernels ----
    reader_ct = [
        CB_A_TILES,
        CB_B_TILES,
        block_tiles,
        MAX_B_LEAD_GROUPS,
        b_source,
        BROADCAST_DIMS[expand_mode],  # read only the bytes compute's broadcast unpack consumes
        elem_bytes,
        subblock_tiles,
        trim_rows,
        cb_pages,  # the a / b ring length: the row trim's zero-fill runs once per slot
        int(col_walk),  # ROW column walk (ROW_COL_WALK)
        int(noc_split),  # both-NoCs split (NOC_SPLIT)
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    # scalar_arg has no b tensor: a's accessor args hold the CT layout (the reader never builds a b address).
    reader_ct.extend(ttnn.TensorAccessorArgs(b if b_is_tensor else a).get_compile_time_args())
    # Both NoCs (Perf 2, kernels' headers): each DM kernel sends a quarter of its traffic on the other NoC in dedicated
    # mode, so each NoC carries one kernel's reads and the other's writes (DataMovement1XXConfig::dedicated_noc_sharing =
    # SHARED_DISJOINT_TRAFFIC). DEDICATED_NOC_SHARED arms the watcher's disjoint-command-buffer check; the done-flag
    # semaphore is only touched by builds with kernel asserts (the end-of-kernel counter re-sync).
    shared_noc_defines = [("DEDICATED_NOC_SHARED", "1"), ("ATEN_BINARY_DONE_SEM", str(DONE_SEM_ID))]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_binary_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        defines=shared_noc_defines,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),  # RISCV_1 / NoC0 (a quarter of its reads on NoC1)
    )

    writer_ct = [CB_OUT_TILES, block_tiles, subblock_tiles, int(col_walk), int(noc_split)]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_binary_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        defines=shared_noc_defines,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),  # RISCV_0 / NoC1 (a quarter of its writes on NoC0)
    )

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,  # all dtypes compute in fp32 / int32 DEST
        math_approx_mode=False,
    )
    if dtype in (ttnn.float32, ttnn.int32):
        # srcA/srcB hold 19 bits: 32-bit operands must go straight to DEST to stay exact. bfloat16 operands take the
        # default srcA route (bf16 is a subset of the 19-bit source format, so finite values widen exactly), and
        # the compute kernel narrows its fp32 result back with an explicit RNE Typecast.
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_A_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[CB_B_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_binary_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[
            CB_A_TILES,
            CB_B_TILES,
            CB_OUT_TILES,
            subblock_tiles,  # compute's block: it consumes each handoff sub-block as the reader pushes it
            OP_CODES[op],
            sync_quantum,
            int(has_alpha),
            int(not b_is_tensor),
            int(use_fpu),
            int(use_fused_rne),
            BROADCAST_DIMS[expand_mode],
            int(b_held),
            cb_pages,  # the a / out CB ring length: held b's chain calls never straddle its end
        ],
        runtime_args=compute_rt,
        config=compute_cfg,
    )

    done_sem = ttnn.SemaphoreDescriptor(id=DONE_SEM_ID, core_ranges=all_cores, initial_value=0)
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[done_sem], cbs=cbs)
