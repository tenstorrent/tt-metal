# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_reduce program descriptor: CBs, kernels, semaphore and per-core args for one fused program.

The plan (aten_reduce.py) fixes every structural value: G (CT), read_batch_tiles (CT), buffer depths (CB sizes) and
the core set. Per-core ranges, roles and addresses are RT, so a repeat call with the same spec hits the program cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import math
import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# CB slots (semantic names; the index is just the slot).
CB_INPUT_TILES = 0  # reader -> compute: x's tiles, streamed in quanta of read_batch_tiles
CB_REDUCE_SCALER = 1  # writer -> compute: the helper's scaler tile (waited, unread on the SFPU path)
CB_GATHERED_PARTIALS = 3  # contributors' writers -> root compute: one partial tile per member (G >= 2)
CB_OUTPUT_TILES = 4  # compute -> writer: one output tile per tile row (general dims: a group root's combined tile)
CB_UNIT_RESULTS = 5  # general dims: compute -> writer, one collapsed tile per unit (final, or a member's partial)
CB_ASSEMBLY_SCRATCH = 6  # general dims, assembled placements: the writer's staging output tile (writer-private)
# Last dim: the float32 tile the packer folds a slice onto, then reloaded for the collapse (compute-private).
CB_SLICE_ACCUMULATOR = 7
# R4 (index_carrying_select), general dims: the index stream beside the value / key stream (all Int32 pages).
CB_UNIT_INDICES = 8  # compute -> writer: one index tile per unit
CB_INDEX_SCRATCH = 9  # writer-private staging index OT (assembled placements)
CB_GATHERED_INDICES = 10  # members' writers -> root compute: one index partial per member
CB_OUTPUT_INDICES = 11  # root compute -> root writer: the combined index OT
# R8 row_packed_read, landing: reader-private landing buffers (one 1088-B DRAM read per stream tile, then local copies of
# row 0 into the packed cb_input_tiles page); never pushed.
CB_ROW_LANDING = 12
# Perf 2, last-dim W split: a member's COLLAPSED partial (compute -> writer), its 32 row sums in face 0 (the writer ships
# face 0 only, 1 KiB, into block (member - 1) % P of gather page (member - 1) / P, P = LAST_DIM_PARTIALS_PER_PAGE).
CB_COLLAPSED_PARTIAL = 13
LAST_DIM_PARTIALS_PER_PAGE = 4  # kernels: LAST_DIM_MEMBERS_PER_PAGE (compute), the writer's 1-KiB slot (face 0)

# General-stream face_sparse_read (Perf 1), reader CT arg fs_kind: where x's H tile digit lives in the stream. OFF: whole
# tiles. OT: H is kept, an output-tile axis (n_ot - fs_axis); the half-page read size is set once per OT. RED: H is
# reduced, reduction axis fs_axis; the read size is set when that digit moves.
FACE_SPARSE_OFF, FACE_SPARSE_OT, FACE_SPARSE_RED = 0, 1, 2

SEM_GATHER_ID = 0  # counts the contributors' partials that have landed on a root (G >= 2, GATHER_SIGNAL_COUNTER)
# Last dim, GATHER_SIGNAL_FLAGS (Refinement 3): one flag semaphore per contributor on the root, set by a 4-byte write that
# follows the contributor's flushed payload on the same NoC / VC (so it lands after the payload: no write-barrier round
# trip before the signal), and a contributor-local source word holding the flag value. The dispatcher zeroes every
# semaphore at each launch, so a flag never carries over from an earlier run.
SEM_FLAG_SOURCE_ID = 1
SEM_FLAG_BASE_ID = 2  # contributor k's flag: SEM_FLAG_BASE_ID + k - 1
NUM_SEMAPHORES = 16  # per core (tt_metal semaphore.hpp)
MAX_GATHER_FLAGS = NUM_SEMAPHORES - SEM_FLAG_BASE_ID  # more contributors than this fall back to the counter
GATHER_SIGNAL_COUNTER, GATHER_SIGNAL_FLAGS = 0, 1

NUM_CIRCULAR_BUFFERS = 64  # length of ComputeConfigDescriptor.unpack_to_dest_mode
TILE_DIM = 32

MAX_STREAM_AXES = 8  # reader StreamCursor arrays (kernels/aten_reduce_reader.cpp MAX_AXES)

# General dims: the within-tile collapse (compute, CT) and where a unit's result lands in its output tile (writer, CT).
COLLAPSE_NONE, COLLAPSE_ROW, COLLAPSE_COL, COLLAPSE_SCALAR = 0, 1, 2, 3
PLACE_DIRECT, PLACE_COL_TO_COL, PLACE_COL_TO_ROW, PLACE_ROW_TO_ROW, PLACE_POINT = 0, 1, 2, 3, 4

# The bits of each op's identity, the value x's masked tile padding is overwritten with (masked_partial_tiles):
# float32 0.0 for sum / mean.
IDENTITY_BITS = {"sum": 0x00000000, "mean": 0x00000000}

# R7: the elementwise fold (kernels/aten_reduce_fold.hpp): transform, combine, post (compute CT args).
FOLD_XF_NONE, FOLD_XF_NONZERO, FOLD_XF_ZERO = 0, 1, 2
FOLD_C_IADD, FOLD_C_OR, FOLD_C_FMUL, FOLD_C_IMUL = 0, 1, 2, 3
FOLD_P_NONE, FOLD_P_ISZERO, FOLD_P_NONZERO = 0, 1, 2
FLOAT32_ONE_BITS = 0x3F800000  # a bool result (held in bfloat16) is 1.0


def fold_config(op: str, dtype_class: str, out_dtype):
    """(transform, combine, post, one) of op's elementwise fold on an x of dtype class dtype_class, or None when op
    is not a fold (sum / mean of a float or int32 x and the selections take their own variants). The result is
    out_dtype: one is 1 for an int32 result (the bool prod; all / any of a uint8 x), 1.0f's bits for a bool one."""
    one = 1 if out_dtype == ttnn.int32 else FLOAT32_ONE_BITS
    if op == "sum" and dtype_class == "bool":
        return FOLD_XF_NONZERO, FOLD_C_IADD, FOLD_P_NONE, 0  # count the Trues into int32
    if op == "prod":
        if dtype_class == "bool":
            return FOLD_XF_ZERO, FOLD_C_OR, FOLD_P_ISZERO, one  # the product of 0 / 1 values: no zero
        if dtype_class == "int32":
            return FOLD_XF_NONE, FOLD_C_IMUL, FOLD_P_NONE, 0
        return FOLD_XF_NONE, FOLD_C_FMUL, FOLD_P_NONE, 0
    if op == "all":
        return FOLD_XF_ZERO, FOLD_C_OR, FOLD_P_ISZERO, one
    if op == "any":
        return FOLD_XF_NONZERO, FOLD_C_OR, FOLD_P_NONZERO, one
    return None


# R4: the index-carrying selections. (min ordering, indices output, values output) per op. They always run the general
# stream; the reader does not mask for them (compute masks by selection with the order-key identity).
SELECT_OPS = {
    "amax": (False, False, True),
    "amin": (True, False, True),
    "max": (False, True, True),
    "min": (True, True, True),
    "argmax": (False, True, False),
    "argmin": (True, True, False),
}


@dataclass
class StreamGeometry:
    """The op's work as a stream (kernels/aten_reduce_reader.cpp file head), identical on every core.

    Output tiles (OT, the output's tile pages in order) are a mixed radix over ot_axes (outer -> inner; the last two
    are the output's tile rows and tile cols), each axis (extent, x tile-id stride). An OT holds nr x nc units at
    x tile ids base + r * unit_row_stride + c * unit_col_stride (nr = min(32, out_h - 32 oht) when unit_row_stride,
    else 1; likewise nc). A unit is a reduction stream of unit_stream tiles, a mixed radix over red_axes (inner ->
    outer, (extent, stride)); its W axis (when W is reduced) is axis 0 and its H axis is axis h_axis.
    """

    ot_axes: List[Tuple[int, int]]
    red_axes: List[Tuple[int, int]]
    out_h: int  # the output's logical second-last dim (1 for a rank-1 output)
    out_w: int  # the output's logical last dim
    unit_row_stride: int
    unit_col_stride: int
    collapse: int  # COLLAPSE_*
    placement: int  # PLACE_*
    mask_w_cols: int  # W mod 32 when W is reduced (columns masked on the last W tile), else 0
    mask_h_rows: int  # H mod 32 when H is reduced (rows masked on the last H tile), else 0
    h_axis: int  # index of H in red_axes (when H is reduced)
    unit_stream: int  # S: tiles per unit
    reduced_count: int  # n: x elements reduced into one output element
    num_output_tiles: int
    # R4 index ops: each reduction axis's index stride per digit (W: 32 * s_w, H: 32 * s_h, outer: its dim's stride
    # inside the reduced dims, row-major), and the in-tile lane strides s_h / s_w (0 along a kept H / W).
    red_index_strides: List[int] = None
    lane_s_h: int = 0
    lane_s_w: int = 0
    # Perf 1 (general face_sparse_read): x's H mod 32 and where x's H tile digit lives in the stream: (FACE_SPARSE_RED,
    # h_axis) when H is reduced, (FACE_SPARSE_OT, 1 | 2) when kept (OT axis n_ot - 1 or n_ot - 2)
    x_h_mod: int = 0
    h_digit: Tuple[int, int] = (0, 0)

    def is_last_dim_keepdim(self) -> bool:
        """The last-dim keepdim geometry (only W reduced, kept as 1): OT = x's tile row, one unit of Wt tiles per OT at
        x pages [ot * Wt, ot * Wt + Wt). The reader's RowCursor walks it (R6: general-stream selections on it too)."""
        return (
            self.collapse == COLLAPSE_ROW
            and self.placement == PLACE_COL_TO_COL
            and len(self.red_axes) == 1
            and self.red_axes[0][1] == 1
            and self.out_tile_cols == 1
            and self.unit_row_stride == 0
            and self.unit_col_stride == 0
        )

    def select_args(self, row_packed: bool = False) -> List[int]:
        """Compute RT tail of the select variant: lane strides, then the reduction axes' (extent, index stride).
        row_packed (R8): a packed tile's row r is stream tile r of its block, so the row stride is the W axis' index
        stride per tile (32 x W's element stride) and the column stride W's element stride."""
        if row_packed:
            args = [self.red_index_strides[0], self.lane_s_w, len(self.red_axes)]
        else:
            args = [self.lane_s_h, self.lane_s_w, len(self.red_axes)]
        for (extent, _), istride in zip(self.red_axes, self.red_index_strides):
            args += [extent, istride]
        return args

    def reader_args(self) -> List[int]:
        assert len(self.ot_axes) <= MAX_STREAM_AXES and len(self.red_axes) <= MAX_STREAM_AXES
        args = [len(self.ot_axes)]
        for extent, stride in self.ot_axes:
            args += [extent, stride]
        args += [self.out_h, self.out_w, self.unit_row_stride, self.unit_col_stride, len(self.red_axes)]
        for extent, stride in self.red_axes:
            args += [extent, stride]
        return args

    def ot_valid_rows(self, ot: int) -> int:
        """The valid rows of output tile `ot` (min(32, OH - 32 * its tile row)); the rest is output padding."""
        oht = (ot // self.out_tile_cols) % self.out_tile_rows
        return min(TILE_DIM, self.out_h - TILE_DIM * oht)

    @property
    def out_tile_rows(self) -> int:
        return self.ot_axes[-2][0]

    @property
    def out_tile_cols(self) -> int:
        return self.ot_axes[-1][0]

    def units_before(self, ot: int) -> int:
        """The number of units in output tiles [0, ot) (closed form: an OT's unit count depends only on its
        tile-row / tile-col digits)."""
        oht_n, owt_n = self.out_tile_rows, self.out_tile_cols
        rows = self.unit_row_stride != 0
        cols = self.unit_col_stride != 0

        def rows_before(i):  # units rows in OT tile rows [0, i)
            return min(32 * i, self.out_h) if rows else i

        def cols_before(i):
            return min(32 * i, self.out_w) if cols else i

        periods, rem = divmod(ot, oht_n * owt_n)
        ih, iw = divmod(rem, owt_n)
        return (
            periods * rows_before(oht_n) * cols_before(owt_n)
            + rows_before(ih) * cols_before(owt_n)
            + (rows_before(ih + 1) - rows_before(ih)) * cols_before(iw)
        )


@dataclass
class CorePlan:
    """One core's range of the stream: from unit u0 of output tile ot_start, stream offset s0, stream_tiles tiles.

    Last-dim variant: an output tile is a tile row with one unit (its W tiles), so ot_start = the first tile row,
    s0 = the W split's w_start, n_units = the tile rows the core reduces.
    """

    logical: ttnn.CoreCoord
    ot_start: int
    u0: int
    s0: int
    stream_tiles: int  # L
    n_units: int  # unit results (collapsed tiles) the core produces
    member: int  # k = position in its group; 0 is the root (every core is its own root in a row split)
    root_logical: ttnn.CoreCoord
    group_size: int  # cores sharing this core's output tile (1 in a row split)
    read_rotation: int = 0  # last dim: the W tile (inside its slice) the reader starts each row at (bank_stagger)

    @property
    def is_root(self) -> bool:
        return self.member == 0


@dataclass
class ReducePlan:
    general: bool  # the general-dims variant (else the last-dim keepdim variant)
    geometry: StreamGeometry
    cores_per_row: int  # G (CT): the largest group; 1 is a row split
    core_range_set: ttnn.CoreRangeSet
    cores: List[CorePlan]
    read_batch_tiles: int  # pages per reader block (one transaction id, one push)
    input_buffer_depth: int  # reader blocks in flight; cb_input_tiles holds depth * read_batch_tiles pages
    output_buffer_depth: int  # cb_output_tiles (last dim) / cb_unit_results (general) pages
    inv_n_bits: int  # bits of float32(1 / n)
    h_tiles: int  # Ht: tile rows per image (ceil(H / 32))
    h_valid_rows: int  # last dim: H mod 32, the valid rows of an image's last tile row (0: nothing to zero)
    face_sparse: bool = False  # last dim: read faces 0 / 1 only of each image's last tile row (H mod 32 in [1, 16])
    # R8 (selections, general dims): row_packed_read (x's one valid row per tile, 32 stream tiles per CB tile) and
    # point_gather (single-element output tiles: one 16-B (key, index) chunk per member in one root tile)
    row_packed: bool = False
    point_gather: bool = False
    row_landing_slots: int = 0  # row_packed: landing sub-blocks in flight (0: two direct 64-B reads per tile)
    row_landing_rows: int = 0  # row_packed: stream tiles per landing sub-block
    # Perf 1, general dims: the general stream's face_sparse_read, reader CT (fs_kind, fs_axis) (StreamGeometry.h_digit)
    general_face_sparse: Tuple[int, int] = (0, 0)


def _cb(index, num_pages, page_size, dtype, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def _pad_mask_args(geo, s0):
    """Perf 1 (a sum's padding masked in compute): the compute PadCursor's counters over the core's stream position s
    (from s0, continuous across units: the unit stream is a multiple of both periods). W padded iff s mod w_mod ==
    w_mod - 1; H padded iff s mod h_mod >= h_thr (h_mod = prod(ext[0..h_axis]), h_thr = prod(ext[0..h_axis - 1]) *
    (ext[h_axis] - 1))."""
    w_mod = geo.red_axes[0][0] if geo.mask_w_cols else 1
    if geo.mask_h_rows:
        inner = math.prod(e for e, _ in geo.red_axes[: geo.h_axis])
        h_mod = inner * geo.red_axes[geo.h_axis][0]
        h_thr = inner * (geo.red_axes[geo.h_axis][0] - 1)
    else:
        h_mod, h_thr = 1, 1
    return [w_mod, s0 % w_mod, h_mod, h_thr, s0 % h_mod]


def create_program_descriptor(x: ttnn.Tensor, output, plan: ReducePlan, *, op: str, indices=None, dtype_class=None):
    """output: the values tensor (None for argmax / argmin); indices: the int32 indices tensor (index ops);
    dtype_class: x's dtype class (float32 / bfloat16 / int32 / bool; default from x's holder)."""
    device = x.device()
    select = op in SELECT_OPS
    if dtype_class is None:
        dtype_class = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}[x.dtype]
    # R7: an int32 x (int sum on the helper's Int32 path, int keys for a selection, an int fold) and the elementwise
    # fold (prod, all, any, the bool sum).
    int_x = x.dtype == ttnn.int32
    fold = None if select else fold_config(op, dtype_class, output.dtype)
    assert fold is None or plan.general, "the elementwise fold runs on the general stream"
    assert not int_x or plan.general, "an int32 x runs on the general stream"
    emit_values = output is not None
    with_indices = indices is not None
    assert not select or plan.general, "the index-carrying selections run on the general stream"
    primary = output if emit_values else indices  # the output the writer's out_page_bytes / out accessor describe
    all_cores = plan.core_range_set
    geo = plan.geometry
    g = plan.cores_per_row
    grouped = g > 1
    general = plan.general
    point_gather = plan.point_gather  # R8: one 16-B chunk per member in ONE gather tile per stream
    row_packed = plan.row_packed  # R8: row_packed_read (selections; the reader packs row 0 of 32 tiles per CB tile)
    assert not (point_gather or row_packed) or (select and general), "R8's levers are the general selections'"
    # a packed tile's lane offsets are compile-time in compute (add_lane_offsets_packed): 32 per row, 1 per column
    assert not row_packed or (geo.red_index_strides[0] == 32 and geo.lane_s_w == 1), "row_packed: W index stride 1"
    # Perf 1, a general sum / mean group (RAW-LLK STEP 8): every member ships rows [0, sum_rows) of its partial output
    # tile (the OT's valid rows rounded up to a 4-row group); with sum_rows <= 16 they are compacted, sum_per_page
    # members per gather page (R-row blocks, 16 / R per face pair, both face pairs), so the root unpacks ceil(G / P)
    # pages. Members signal with per-member flags (G <= MAX_GATHER_FLAGS), so the root folds each page as it lands.
    sum_combine = general and grouped and not select and fold is None
    sum_rows = 4 * ((min(TILE_DIM, geo.out_h) + 3) // 4) if sum_combine else 0
    sum_per_page = 2 * (16 // sum_rows) if 0 < sum_rows <= 16 else 1
    if general:
        # one partial output tile per member, the root's own included (point_gather: one tile for all members; a
        # compacted sum: P members per tile)
        gather_tiles = (1 if point_gather else -(-g // sum_per_page)) if grouped else 0
    else:
        # Perf 2: one collapsed 1-KiB partial per contributor, LAST_DIM_PARTIALS_PER_PAGE per gather page
        gather_tiles = -(-(g - 1) // LAST_DIM_PARTIALS_PER_PAGE) if grouped else 0
    assembled = general and geo.placement != PLACE_DIRECT
    # R5 (bf16_in_fp32_dest): a bfloat16 x unpacks into the float32 DEST losslessly (bf16 is a subset of tf32), every
    # fold and partial stays float32, and only the result CBs take the output's dtype (the packer rounds once).
    bf16_input = x.dtype == ttnn.bfloat16
    # A float sum / mean into a bf16 output is rounded once, to nearest even, in DEST (the packer alone rounds ties away
    # from zero). A selection's values are x's own: exact, nothing to round.
    # (R7) A fold's bf16 result is rounded only for prod: all / any / the bool prod are 0 / 1.0 already.
    round_bf16 = (not select) and output.dtype == ttnn.bfloat16 and (fold is None or op == "prod")
    # Value / key tiles compute hands the writer: always for sum / mean; for a selection when values are an output
    # or a group member ships its keys to the root (argmax too).
    pack_values = (not select) or emit_values or grouped
    # A group member's value partials are ORDER KEYS for a selection (kept bit-exact as Int32) and float32 sums for a
    # sum (never pre-rounded); a row split's unit results are final values in the output's dtype.
    # R7: an int32 sum's partials are int32; a fold's are its accumulator (float32 for a float prod, else int32).
    if select:
        accumulator_dtype = ttnn.int32
    elif fold is not None:
        accumulator_dtype = ttnn.float32 if fold[1] == FOLD_C_FMUL else ttnn.int32
    else:
        accumulator_dtype = ttnn.int32 if int_x else ttnn.float32
    if grouped:
        unit_dtype = accumulator_dtype
    else:
        unit_dtype = output.dtype if emit_values else ttnn.float32  # argmax row split: no value CB at all
    # Perf 1: a sum / mean / int32 sum masks x's padding along a reduced, non-aligned dim IN COMPUTE (in DEST, by
    # selection: aten_reduce_sum::mask_padding_body), as the selections and folds always have; the reader pushes every
    # block right after its barrier. Perf 2 retired the last op that the reader masked for (the parked last-dim SFPU
    # row-split fold), so the reader's mask_partial_block is compiled out on every plan (its mask CT args are 0).
    compute_masks = not select and fold is None
    # Perf 1, the value-only selection (amax / amin, ROW collapse) placed COL_TO_COL: compute zeroes every lane but
    # column 0 (its result already sits at its output place), so the writer stores the unit tile directly (no staging,
    # no word copies). Cannot apply to COL_TO_ROW (several units share one output tile) or to the R8 packed / point paths.
    value_direct = (
        select
        and not with_indices
        and general
        and geo.collapse == COLLAPSE_ROW
        and geo.placement == PLACE_COL_TO_COL
        and not row_packed
        and not point_gather
    )

    x_page_bytes = x.buffer_page_size()
    out_page_bytes = primary.buffer_page_size()  # the values output's page (argmax / argmin: the indices')
    unit_page_bytes = ttnn.tile_size(unit_dtype)  # general dims: cb_unit_results / cb_assembly_scratch pages
    idx_page_bytes = ttnn.tile_size(ttnn.int32)  # every index tile (CBs and the indices output)
    partial_page_bytes = ttnn.tile_size(ttnn.float32)
    scaler_page_bytes = ttnn.tile_size(ttnn.bfloat16)

    # ---- CBs: one descriptor each over all_cores (identical layout => identical gather-slot addresses) ----
    cbs = [
        _cb(CB_INPUT_TILES, plan.input_buffer_depth * plan.read_batch_tiles, x_page_bytes, x.dtype, all_cores),
        _cb(CB_REDUCE_SCALER, 1, scaler_page_bytes, ttnn.bfloat16, all_cores),
    ]
    landing_slots = plan.row_landing_slots if row_packed else 0
    if landing_slots:
        # one landing sub-block = row_landing_rows slots of row 0's span: face 0 and face 1's first row
        # (slot stride = the span rounded up to 64 B, the reader's land_stride: f32 1088, bf16 544 -> 576)
        land_sub_bytes = plan.row_landing_rows * (-(-(x_page_bytes // 4 + x_page_bytes // 64) // 64) * 64)
        cbs.append(_cb(CB_ROW_LANDING, landing_slots, land_sub_bytes, x.dtype, all_cores))
    semaphores = []
    if general:
        if pack_values:
            cbs.append(_cb(CB_UNIT_RESULTS, plan.output_buffer_depth, unit_page_bytes, unit_dtype, all_cores))
        if with_indices:
            cbs.append(_cb(CB_UNIT_INDICES, plan.output_buffer_depth, idx_page_bytes, ttnn.int32, all_cores))
        if assembled:
            if pack_values:
                cbs.append(_cb(CB_ASSEMBLY_SCRATCH, 1, unit_page_bytes, unit_dtype, all_cores))
            if with_indices:
                cbs.append(_cb(CB_INDEX_SCRATCH, 1, idx_page_bytes, ttnn.int32, all_cores))
        if grouped:
            if emit_values:
                cbs.append(_cb(CB_OUTPUT_TILES, 1, out_page_bytes, output.dtype, all_cores))
            if with_indices:
                cbs.append(_cb(CB_OUTPUT_INDICES, 1, idx_page_bytes, ttnn.int32, all_cores))
    else:
        cbs.append(_cb(CB_OUTPUT_TILES, plan.output_buffer_depth, out_page_bytes, output.dtype, all_cores))
        cbs.append(_cb(CB_SLICE_ACCUMULATOR, 1, partial_page_bytes, ttnn.float32, all_cores))
        if grouped:  # Perf 2: a member's collapsed partial (the root's CB too: one descriptor over all cores)
            cbs.append(_cb(CB_COLLAPSED_PARTIAL, 1, partial_page_bytes, ttnn.float32, all_cores))
    gather_signal = GATHER_SIGNAL_COUNTER
    if grouped:
        gather_dtype = accumulator_dtype  # a selection gathers keys (bit-exact); R7 int / fold accumulators
        cbs.append(_cb(CB_GATHERED_PARTIALS, gather_tiles, partial_page_bytes, gather_dtype, all_cores))
        if with_indices and not point_gather:  # Perf 2: a point chunk carries (key, index) in the one gather tile
            cbs.append(_cb(CB_GATHERED_INDICES, gather_tiles, partial_page_bytes, ttnn.int32, all_cores))
        semaphores.append(ttnn.SemaphoreDescriptor(id=SEM_GATHER_ID, core_ranges=all_cores, initial_value=0))
        if not general and g - 1 <= MAX_GATHER_FLAGS:
            gather_signal = GATHER_SIGNAL_FLAGS
            for sem_id in range(SEM_FLAG_SOURCE_ID, SEM_FLAG_BASE_ID + g - 1):
                semaphores.append(ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=all_cores, initial_value=0))
        if sum_combine and g <= MAX_GATHER_FLAGS:  # Perf 1: every member, the root included, sets its own flag
            gather_signal = GATHER_SIGNAL_FLAGS
            for sem_id in range(SEM_FLAG_SOURCE_ID, SEM_FLAG_BASE_ID + g):
                semaphores.append(ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=all_cores, initial_value=0))

    # ---- per-core runtime args ----
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    x_addr = x.buffer_address()
    out_addr = primary.buffer_address()
    idx_addr = indices.buffer_address() if with_indices else out_addr
    geometry_args = geo.reader_args()
    for cp in plan.cores:
        cx, cy = cp.logical.x, cp.logical.y
        root_virtual = device.worker_core_from_logical_core(cp.root_logical)
        is_root = 1 if cp.is_root else 0
        if general:
            gather_count = cp.group_size
            gather_pages = 1 if point_gather else gather_count
        else:
            gather_pages, gather_count = gather_tiles, g - 1
        reader_rt[cx][cy] = [
            x_addr,
            cp.ot_start,
            cp.u0,
            cp.s0,
            cp.stream_tiles,
            is_root,
            gather_pages,
            gather_count,
            cp.read_rotation,
        ] + geometry_args
        if general:
            writer_rt[cx][cy] = [
                out_addr,
                cp.ot_start,
                cp.u0,
                cp.n_units,
                is_root,
                cp.member,
                root_virtual.x,
                root_virtual.y,
                geo.out_tile_rows,
                geo.out_tile_cols,
                geo.out_h,
                geo.out_w,
                1 if geo.unit_row_stride else 0,
                1 if geo.unit_col_stride else 0,
                idx_addr,
            ]
            compute_rt[cx][cy] = [
                cp.s0,
                cp.stream_tiles,
                geo.unit_stream,
                is_root,
                cp.group_size,
                plan.inv_n_bits,
            ] + (
                geo.select_args(row_packed)
                if (select or fold is not None)
                else [geo.ot_valid_rows(cp.ot_start)] + _pad_mask_args(geo, cp.s0)  # RT 6, then 7..11
            )
        else:
            writer_rt[cx][cy] = [
                out_addr,
                cp.ot_start,  # first output tile (= tile row)
                cp.n_units if cp.is_root else 0,  # output tiles this core stores
                is_root,
                cp.member,
                root_virtual.x,
                root_virtual.y,
                plan.h_tiles,
                cp.ot_start % plan.h_tiles,  # the first output tile's tile row within its image
            ]
            core_w_tiles = cp.stream_tiles // cp.n_units
            # Perf 1: the walk position of the slice's padded W tile (W tile Wt - 1; core_w_tiles: the slice holds none)
            w_last = geo.unit_stream - 1 - cp.s0
            pad_pos = (w_last - cp.read_rotation) % core_w_tiles if w_last < core_w_tiles else core_w_tiles
            compute_rt[cx][cy] = [cp.n_units, core_w_tiles, is_root, plan.inv_n_bits, pad_pos]

    # ---- kernels ----
    reader_ct = [
        CB_INPUT_TILES,
        CB_GATHERED_PARTIALS,
        plan.read_batch_tiles,
        plan.input_buffer_depth,
        g,
        SEM_GATHER_ID,
        x_page_bytes,
        # a selection and a fold (R7), and (Perf 1) a sum, mask in compute (by selection, with their identity)
        0 if (select or fold is not None or compute_masks) else geo.mask_w_cols,
        0 if (select or fold is not None or compute_masks) else geo.mask_h_rows,
        geo.h_axis,
        IDENTITY_BITS.get(op, 0),
        1 if (not general or geo.is_last_dim_keepdim()) else 0,  # RowCursor: last-dim keepdim geometry
        gather_signal,
        SEM_FLAG_BASE_ID,
        CB_GATHERED_INDICES,
        1 if (with_indices and grouped and not point_gather) else 0,  # Perf 2: no index pages in a point gather
        1 if plan.face_sparse else 0,  # face_sparse_read (last dim)
        1 if row_packed else 0,  # R8: row_packed_read
        CB_ROW_LANDING,
        landing_slots,  # R8: row_packed landing sub-blocks in flight (0: direct reads)
        plan.row_landing_rows if landing_slots else 0,
        plan.general_face_sparse[0],  # Perf 1: general-stream face_sparse_read (FACE_SPARSE_*)
        plan.general_face_sparse[1],
        # Perf 1: compacted sum / mean gather pages (> 1); Perf 2: the last-dim W split's collapsed partials
        sum_per_page if general else LAST_DIM_PARTIALS_PER_PAGE,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_reduce_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )

    writer_ct = [
        CB_OUTPUT_TILES,
        CB_COLLAPSED_PARTIAL,  # Perf 2: a last-dim W-split member ships its collapsed row sums
        CB_GATHERED_PARTIALS,
        CB_REDUCE_SCALER,
        g,
        SEM_GATHER_ID,
        out_page_bytes,
        partial_page_bytes,
        plan.h_valid_rows,
        1 if general else 0,
        CB_UNIT_RESULTS,
        CB_ASSEMBLY_SCRATCH,
        geo.placement if general else PLACE_DIRECT,
        geo.out_h % TILE_DIM if general else 0,
        geo.out_w % TILE_DIM if general else 0,
        gather_signal,
        SEM_FLAG_SOURCE_ID,
        SEM_FLAG_BASE_ID,
        1 if emit_values else 0,
        1 if with_indices else 0,
        CB_UNIT_INDICES,
        CB_INDEX_SCRATCH,
        CB_GATHERED_INDICES,
        CB_OUTPUT_INDICES,
        unit_page_bytes,
        idx_page_bytes,
        1 if (fold is not None or (select and int_x)) else 0,  # R7: zero_root_padding (R8 point gather: compute does)
        1 if point_gather else 0,  # R8: point_gather
        sum_rows,  # Perf 1: rows [0, R) a sum / mean member ships (0: whole tiles)
        sum_per_page,  # Perf 1: members per gather page (compacted if > 1)
        1 if value_direct else 0,  # Perf 1: value-only selection's writer twin (COL_TO_COL direct store)
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(primary).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(indices if with_indices else primary).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_reduce_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    # float32 operands bypass SrcA/SrcB (19-bit, tf32) on every CB compute unpacks into DEST. The tag only acts on a
    # 32-bit page (jit_build get_unpack_dst_formats): a bfloat16 cb_input_tiles unpacks through SrcA, losslessly.
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
    for cb_index in (CB_INPUT_TILES, CB_GATHERED_PARTIALS, CB_SLICE_ACCUMULATOR, CB_GATHERED_INDICES):
        modes[cb_index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes
    compute_ct = [
        CB_INPUT_TILES,
        CB_REDUCE_SCALER,
        CB_GATHERED_PARTIALS,
        CB_OUTPUT_TILES,
        plan.read_batch_tiles,
        g,
        1 if general else 0,
        # R8 row_packed_read: a packed tile's lanes are all one output element's (rows = stream tiles): a point
        COLLAPSE_SCALAR if row_packed else (geo.collapse if general else COLLAPSE_ROW),
        CB_UNIT_RESULTS,
        CB_SLICE_ACCUMULATOR,
        CB_COLLAPSED_PARTIAL,  # Perf 2 (last dim, W split): a member's collapsed partial
        CB_UNIT_INDICES,
        CB_GATHERED_INDICES,
        CB_OUTPUT_INDICES,
        1 if with_indices else 0,
        1 if emit_values else 0,
        geo.mask_w_cols,  # the selection masks x's padding in compute
        0 if row_packed else geo.mask_h_rows,  # a packed tile's rows are each tile's row 0 (x's H is 1)
        geo.h_axis,
        1 if bf16_input else 0,  # general sum / mean: fold a bf16 stream on the SFPU (fold_units_block)
        1 if round_bf16 else 0,  # sum / mean / prod into a bf16 output: round each result to nearest even
        1 if int_x else 0,  # R7: an int32 x (Int32 sum fold, int keys, an int fold)
    ] + list(
        fold if fold is not None else (0, 0, 0, 0)
    )  # R7: fold transform, combine, post, one
    compute_ct += [1 if row_packed else 0, 1 if point_gather else 0]  # R8
    compute_ct += [sum_rows, sum_per_page]  # Perf 1: the general sum / mean group combine (CT 28, 29)
    compute_ct += [1 if value_direct else 0]  # Perf 1: value-only selection's writer twin (CT 30)
    if select:
        defines = [("REDUCE_OP_SELECT", "1")]
        if SELECT_OPS[op][0]:
            defines.append(("REDUCE_SELECT_MIN", "1"))
    elif fold is not None:
        defines = [("REDUCE_OP_FOLD", "1")]
    else:
        defines = [("REDUCE_OP_MEAN" if op == "mean" else "REDUCE_OP_SUM", "1")]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_reduce_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        defines=defines,
        runtime_args=compute_rt,
        config=compute_cfg,
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)
