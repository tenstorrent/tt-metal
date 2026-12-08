# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_batch_norm — ProgramDescriptors for regimes ``eval_outer_stream`` / ``eval_rowcol`` and ``train_outer_resident`` /
``train_outer_stream`` / ``train_rowcol`` (op_design.md). ``create_program_descriptor`` selects exactly one per call.

BatchNorm1d layouts (rank 2 (N, C): channel_dim ``last``; rank 3 (N, C, L): ``second_last``) run the outer
kernels' structure with the channel axis replaced by the 32-channel block (a tile column / a tile row): see
``derive_geometry``.

Every host knob is a module-level constant read at call time (the acceptance test monkeypatches them to pin each
channel-window / blocking path). Each knob is defined once here; every CB size, loop trip count and kernel argument
derives from it.
"""

from __future__ import annotations

import bisect
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking Model knobs (op_design.md "Blocking Model"; read at call time) -----------------------------------------
BLOCK_TILES_MAX = 16  # cap on block_tiles (x tiles per read barrier / write barrier / CB push)
MIN_BLOCKS_PER_CORE = 4  # block_tiles shrinks so a short run still has >= this many blocks (overlap lamp)
X_CB_DEPTH = 2  # cb_x_tiles depth in blocks
OUT_CB_DEPTH = 2  # cb_out_tiles depth in blocks
# Grid sized to the work: num_cores = ceil(total_tiles / MIN_TILES_PER_CORE), capped (lamp L2). Refinement 6, with the
# parameter multicast (the per-core prologue no longer grows with the core count): 16 -> 6 measured (1, 64, 112, 112)
# 16.4 -> 12.4 us (64 -> 110 cores), (2, 64, 56, 56) 9.8 -> 8.4, (1, 128, 56, 56) 9.7 -> 8.4, (1, 256, 28, 28)
# 9.9 -> 8.0, (1, 64, 112, 112) float32 28.8 -> 23.1 us; 4 and 8 within noise of 6 on the 1024-tile shapes and 6 best
# on the 256 / 512-tile ones (sweep_r6_knobs.py). Shapes of >= 110 * 16 tiles fill the grid either way.
MIN_TILES_PER_CORE = 6
MAX_CORES = None  # None = the whole compute grid
TABLE_TILES_MAX = 4  # staging pages per parameter in one channel window (window = TABLE_TILES_MAX * 512 bf16 channels)
READ_VALID_ROWS = True  # edge tiles read only their valid face rows (else whole tiles)
# Perf ablation (Perf 1; never set in production): stubs a stage's payload while keeping its CB / barrier sync, so a
# profiled run measures what that stage costs. "compute": every eltwise_chain emits only its CB lifecycle
# (CKL_ELTWISE_CHAIN_SKIP_COMPUTE); "x_reads": the readers issue no x NoC reads; "out_writes": the writers issue no out
# NoC writes. Peel cumulatively (stages overlap). The outputs are garbage under any entry.
ABLATE = frozenset()
# Regime eval_outer_param_mcast (eval, channels outer; lamp L5): when the whole parameter table fits this many staging
# tiles per parameter, every core's window is the whole table and one injector core (the grid's first) reads the rows
# once and multicasts them (ttnn.Mcast) instead of every core reading its window's rows from DRAM — at batch 1 with few
# channels every core reads the same one or two pages, so their small reads serialize on one DRAM bank (measured: the
# parameter barrier 5.7 us of a 16.4 us call at (1, 64, 112, 112) on 64 cores; 2.2 us without any parameter read).
# A full table of one staging tile per parameter costs the table chain no more than a one-page window. 0 = off.
PARAM_MCAST_TABLE_TILES_MAX = 1
# ... and only on short per-core runs, where the prologue is not hidden by the run: measured on / off (same session,
# twice each) at <= 19 tiles per core 16.8 -> 12.8 us (1, 64, 112, 112), 24.9 -> 22.8 us (2, 64, 128, 128); at 37
# within noise (-1.7 .. +0.7 %); at 74 slower (+5 .. +7 %: (16, 128, 56, 56), (8, 256, 56, 56)) and at 233
# (16, 64, 112, 112) +4 % — the staggered start the DRAM hot spot gives long runs shares the DRAM / NoC better than
# every core starting its x stream at once.
PARAM_MCAST_MAX_CORE_TILES = 48
# Writers (lamp L6, eval and training): pop each out block once its writes have left L1 (flush) and wait for the DRAM
# acks once at the end (True), or take a write barrier per block (False). Measured neutral on the b16 eval shapes
# (DRAM-write bound).
WRITE_FLUSH_PER_BLOCK = True
# BatchNorm1d layouts (eval_rowcol / train_rowcol): a 32-channel block's parameters are a vector tile each (one
# staging page, one table page and one replicated operand-tile pair per block), so a window holds at most this many
# blocks (eval). The training regime processes one block per pass.
ROWCOL_TABLE_TILES_MAX = 8
# eval_rowcol: grid sized to the work at this many x tiles per core (each tile also unpacks two operand tiles, and
# every block a core touches costs one table / replicate pass).
ROWCOL_MIN_TILES_PER_CORE = 1  # measured: (16, 2048) 14.4 us at 4 -> 6.2 us at 1 (64 cores); larger shapes fill 110
ROWCOL_TRAIN_TABLE_TILES = 1  # train_rowcol: one block per pass (structural: a block's statistics are one pass)
# Training: a channel of at most this many x tiles stays resident in L1 between the statistics and the normalize
# passes (train_outer_resident: x read once); a larger one is read twice (train_outer_stream).
TRAIN_RESIDENT_TILES_MAX = 128
# Training statistics: one pass shifted by a sample of the channel (False: runs as the tiles arrive, overlapped with the
# reads), or that pass followed by a pass centered on its mean over the resident tiles (True: R2's resident numerics,
# one more pass over the channel on the critical path). The stream regime always takes the single shifted pass.
TRAIN_CENTERED_PASS = False
# Training, one resident unit (channel / 32-channel block) per core: the cores form this many groups whose x reads start
# one after the other (group g's reads begin when its partner in group g - 1 has read its whole unit), so a group's
# reads overlap the previous group's normalize / writes instead of every core reading, then every core writing.
# 1 = every core starts at once.
TRAIN_READ_GROUPS = 1
# Training: when the work occupies fewer cores than the grid holds (whole units per core, units < grid cores), spread
# the cores evenly over the grid's row-major order (True) instead of packing them into its first rows (False): a
# packed block of cores shares the same NoC links to the DRAM banks, and its edge cores write at a fraction of the rate.
TRAIN_SPREAD_CORES = False
# Training reader: x blocks in flight (transaction-id pipelining, trid_double_issue); 1 = one block per barrier. Capped
# by the x ring's capacity in blocks.
TRAIN_READ_DEPTH = 1
# Regime train_split_combine (channels outer, op_design.md): when the channels are fewer than the cores the work could
# fill, the channel-major tile axis is split evenly over the cores at tile granularity (a core's unit = slices of one or
# more channels, resident in L1); each slice's shifted sums (S1/n, S2/n, a common shift per channel) go to the
# channel's root (the core holding its first tile), which adds them, derives the channel's scalars and returns
# (scale, shift) to every slice. False: whole channels per core (train_outer_resident / train_outer_stream).
TRAIN_SPLIT_COMBINE = True
TRAIN_SPLIT_MIN_TILES = 16  # x tiles per core at least, in train_split_combine (grid sized to the work)
# train_split_combine keeps a core's whole unit resident (x read once): a unit of at most this many bytes of x tiles
# (the out ring, parameter windows and statistics pages take < 300 KB beside it in every dtype pair).
TRAIN_SPLIT_RESIDENT_BYTES = 768 * 1024

# ---- CB slots (mirrored by kernels/channel_window.hpp, namespace bn) ------------------------------------------------
CB_X_TILES = 0
CB_OUT_TILES = 1
CB_PARAM_ROWS = 2
CB_CHANNEL_SCALE = 3
CB_CHANNEL_SHIFT = 4
CB_SAVE_ROWS = 5  # eval: running_mean / running_var rows of a save window (slot 5 was cb_pad_masks before R5)
CB_SAVE_MEAN_VALUES = 6
CB_SAVE_INVSTD_VALUES = 7
CB_SAVE_TILES = 8
CB_STAT_PARTIALS = 9
CB_MOMENTS_RAW = 10
CB_MOMENTS = 11
CB_CHANNEL_SCALARS = 12
CB_GATHER_VALUES = 13
CB_STAT_GATHER = 14
CB_STAT_ROWS = 15
CB_OPERAND_SCALE = 16
CB_OPERAND_SHIFT = 17
CB_SAMPLE_SHIFT = 18
# train_split_combine only:
CB_MOMENTS_INBOX = 19  # root's L1 region, written remotely: one 16-B {S1/n, S2/n} record per slice of its channels
CB_SCALARS_INBOX = 20  # slice core's L1 region, written by the roots: one 16-B {scale, shift} record per slice
CB_MOMENTS_SUM = 21  # writer -> compute: the channel's S1/n, S2/n summed over its slices (element 0 of 2 pages)
CB_PART_SCALARS = 22  # writer -> compute: (scale, shift) of slice j at elements 2j, 2j + 1 of one page
CB_SAMPLES = 23  # reader -> compute: the shift sample of slice j's channel (element 0 of page j)
# eval_rowcol parameter multicast only (Perf 1): the injector's landing slots (row 0 of every block page, slot layout)
CB_PARAM_LANDING = 24

# x layouts (mirrored: bn::LAYOUT_*)
LAYOUT_OUTER = 0
LAYOUT_LAST = 1
LAYOUT_SECOND_LAST = 2

TILE = 32
FACE = 16
SAVE_SCRATCH_PAGES = 2  # one save_mean + one save_invstd tile (mirrored: bn::SAVE_SCRATCH_PAGES)
UNPACK_MODE_ENTRIES = 64  # unpack_to_dest_mode holds one entry per CB slot (>= NUM_CIRCULAR_BUFFERS)
STAT_PARTIAL_PAGES = 2  # S1/S2, S1/n / S2/n, mean / var, scale / shift (mirrored: bn::STAT_PARTIAL_PAGES)
GROUP_CHANNELS = 32  # channels per save page / running-stat page (mirrored: bn::GROUP_CHANNELS)
RECORD_BYTES = 16  # one channel's fp32 {mean, invstd, rm_new, rv_new} (mirrored: bn::RECORD_BYTES)
GROUP_RECORD_BYTES = GROUP_CHANNELS * RECORD_BYTES  # one cb_stat_gather page (mirrored: bn::GROUP_RECORD_BYTES)
STAT_ROWS_BYTES = 256  # writer scratch: the outgoing record + one rm and one rv 16-channel chunk (64 B slots)
SEM_STAT_ARRIVALS = 0  # records received by a group writer
SEM_READS_DONE = 1  # training staggered start: the predecessor group's partner has read its unit
SEM_MOMENTS = 2  # train_split_combine: slice records received by a root
SEM_SCALARS = 3  # train_split_combine: (scale, shift) records received by a slice core
SPLIT_RECORD_BYTES = 16  # one inbox record (two fp32 values, padded to the 16-B NoC write granule)

# CBs read by compute through CopyTile only (never by an FPU op): a float32 one is unpacked straight to the fp32 DEST
# (UnpackToDestFp32) instead of through srcA's 19-bit format. cb_channel_* are read by value.
COPY_TILE_ONLY_CBS = (CB_X_TILES, CB_PARAM_ROWS, CB_SAVE_ROWS)
SAVE_ROWS_PARAMS = 2  # cb_save_rows holds the running_mean and running_var staging areas (mirrored: bn::SAVE_ROWS_PARAMS)
# BatchNorm1d layouts: the fp32 per-block vectors and operand tiles are read by CopyTile only.
ROWCOL_COPY_TILE_ONLY_CBS = (CB_CHANNEL_SCALE, CB_CHANNEL_SHIFT, CB_OPERAND_SCALE, CB_OPERAND_SHIFT)
# Training: the fp32 statistics intermediates are re-read by copy_tile / CopyTile only (never by an FPU op).
TRAIN_COPY_TILE_ONLY_CBS = (CB_X_TILES, CB_STAT_PARTIALS, CB_MOMENTS_RAW, CB_MOMENTS)
TRAIN_ROWCOL_COPY_TILE_ONLY_CBS = (CB_CHANNEL_SCALARS, CB_OPERAND_SCALE, CB_OPERAND_SHIFT)


def _float_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


@dataclass(frozen=True)
class Geometry:
    """Host derivations, single source each (op_design.md "Derived host quantities").

    The kernels walk x as images x units x planes: x's page of (image n, unit c, tile l) is
    (n * C + c) * plane_tiles + l, where for
    - outer (rank >= 4): units = channels, plane = one (H, W) image of the channel (D * Ht * Wt tiles);
    - last ((N, C), rank 2): units = 32-channel blocks = tile columns (Ct), plane = the block's whole tile column (Nt
      tiles, one image) — walked column-major, so the plane's page of tile row l is l * Ct + c (bn::x_page);
    - second_last ((N, C, L), rank 3): units = 32-channel blocks = tile rows (Ct), plane = one tile row of Lt tiles,
      images = N.
    ht_tiles / wt_tiles are the plane's tile grid as the kernels' cursor walks it (last: 1 x Nt, second_last:
    1 x Lt); h_valid_last / w_valid_last are the valid rows / columns of x's last tile row / column."""

    N: int  # images
    C: int  # units (channels for outer, 32-channel blocks for last / second_last)
    plane_tiles: int
    total_tiles: int
    ht_tiles: int
    wt_tiles: int
    h_valid_last: int
    w_valid_last: int
    param_tiles: int
    layout: int = LAYOUT_OUTER
    channels: int = 0  # x.shape[1]

    @property
    def has_row_pad(self) -> bool:
        return self.h_valid_last < TILE

    @property
    def has_col_pad(self) -> bool:
        return self.w_valid_last < TILE

    @property
    def non_aligned(self) -> bool:
        return self.has_row_pad or self.has_col_pad

    @property
    def rowcol(self) -> bool:
        return self.layout != LAYOUT_OUTER


def derive_geometry(x_shape) -> Geometry:
    shape = tuple(int(d) for d in x_shape)
    channels = shape[1]
    param_tiles = -(-channels // TILE)
    if len(shape) == 2:  # (N, C): channel = tile column; plane = a block's tile column (walked column-major)
        n_tiles = -(-shape[0] // TILE)
        return Geometry(
            N=1,
            C=param_tiles,
            plane_tiles=n_tiles,
            total_tiles=n_tiles * param_tiles,
            ht_tiles=1,
            wt_tiles=n_tiles,
            h_valid_last=shape[0] - TILE * (n_tiles - 1),
            w_valid_last=channels - TILE * (param_tiles - 1),
            param_tiles=param_tiles,
            layout=LAYOUT_LAST,
            channels=channels,
        )
    if len(shape) == 3:  # (N, C, L): channel = tile row
        l_tiles = -(-shape[2] // TILE)
        return Geometry(
            N=shape[0],
            C=param_tiles,
            plane_tiles=l_tiles,
            total_tiles=shape[0] * param_tiles * l_tiles,
            ht_tiles=1,
            wt_tiles=l_tiles,
            h_valid_last=channels - TILE * (param_tiles - 1),
            w_valid_last=shape[2] - TILE * (l_tiles - 1),
            param_tiles=param_tiles,
            layout=LAYOUT_SECOND_LAST,
            channels=channels,
        )
    N, C, H, W = shape[0], shape[1], shape[-2], shape[-1]
    D = math.prod(shape[2:-2])
    ht_tiles, wt_tiles = -(-H // TILE), -(-W // TILE)
    plane_tiles = D * ht_tiles * wt_tiles
    return Geometry(
        N=N,
        C=C,
        plane_tiles=plane_tiles,
        total_tiles=N * C * plane_tiles,
        ht_tiles=ht_tiles,
        wt_tiles=wt_tiles,
        h_valid_last=H - TILE * (ht_tiles - 1),
        w_valid_last=W - TILE * (wt_tiles - 1),
        param_tiles=param_tiles,
        layout=LAYOUT_OUTER,
        channels=C,
    )


def _even_split(units: int, parts: int):
    """split_work_to_cores(row_wise=True) semantics: the first (units % parts) parts get one more unit."""
    q, r = divmod(units, parts)
    return [q + (1 if k < r else 0) for k in range(parts)]


@dataclass(frozen=True)
class ParamSlots:
    """Compile-time parameter presence (absent weight = 1, absent bias = 0): only given parameters get a staging slot
    in cb_param_rows; an absent one binds a placeholder accessor (x's), address 0, and is never read."""

    tensors: tuple  # (weight, bias, running_mean, running_var), None where absent
    slots: tuple  # staging slot of each, 0 where absent (unused)

    @property
    def present(self):
        return tuple(t is not None for t in self.tensors)

    @property
    def num_params(self) -> int:
        return sum(self.present)

    def accessor_tensors(self, placeholder):
        return [t if t is not None else placeholder for t in self.tensors]

    def addresses(self):
        return [t.buffer_address() if t is not None else 0 for t in self.tensors]


def assign_param_slots(weight, bias, running_mean, running_var) -> ParamSlots:
    tensors = (weight, bias, running_mean, running_var)
    slots, next_slot = [], 0
    for t in tensors:
        slots.append(next_slot if t is not None else 0)
        next_slot += t is not None
    return ParamSlots(tensors=tensors, slots=tuple(slots))


@dataclass(frozen=True)
class ParamStaging:
    """Slot layout of the staged parameter rows (op_design.md "Mechanism caps"), one shared parameter dtype."""

    dtype: object
    elem_bytes: int
    page_bytes: int
    slot_bytes: int
    slot_elems: int
    slots_per_stage_tile: int
    table_tiles: int
    window_channels_max: int
    window_param_tiles_max: int


def param_staging(pslots: ParamSlots, table_tiles: int | None = None) -> ParamStaging:
    """No parameter at all (train_no_stats, affine none: InstanceNorm) stages nothing; bf16 sizes are placeholders.
    table_tiles: staging pages per parameter in one window (default TABLE_TILES_MAX)."""
    param_dtype = next((t.dtype for t in pslots.tensors if t is not None), ttnn.bfloat16)  # one dtype (validate())
    elem_bytes = 4 if param_dtype == ttnn.float32 else 2
    page_bytes = ttnn.tile_size(param_dtype)
    slot_bytes = max(ttnn.get_dram_alignment(), FACE * elem_bytes)
    slots_per_stage_tile = page_bytes // slot_bytes
    table_tiles = TABLE_TILES_MAX if table_tiles is None else int(table_tiles)
    window_channels_max = table_tiles * slots_per_stage_tile * FACE
    return ParamStaging(
        dtype=param_dtype,
        elem_bytes=elem_bytes,
        page_bytes=page_bytes,
        slot_bytes=slot_bytes,
        slot_elems=slot_bytes // elem_bytes,
        slots_per_stage_tile=slots_per_stage_tile,
        table_tiles=table_tiles,
        window_channels_max=window_channels_max,
        window_param_tiles_max=window_channels_max // TILE,
    )


def _grid_cores(device):
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    if MAX_CORES is not None:
        grid_cores = min(grid_cores, int(MAX_CORES))
    return grid, grid_cores


def _ablate_defines(kind):
    """The kernel defines of the ABLATE entries that apply to kernel `kind` ("reader" / "writer" / "compute")."""
    table = {"compute": ("compute", "CKL_ELTWISE_CHAIN_SKIP_COMPUTE"), "x_reads": ("reader", "BN_ABLATE_X_READS"),
             "out_writes": ("writer", "BN_ABLATE_OUT_WRITES")}
    unknown = set(ABLATE) - set(table)
    assert not unknown, f"ABLATE: unknown entries {sorted(unknown)}"
    return [(name, "1") for entry, (k, name) in table.items() if entry in ABLATE and k == kind]


def _cb(index, pages, page_bytes, dtype, core_ranges):
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _compute_config(cb_dtypes):
    """HiFi2 + fp32 DEST (the prompt fixes the signature: the op chooses its math). Every float32 CB in `cb_dtypes`
    is read by CopyTile / copy_tile only -> UnpackToDestFp32 (lossless; srcA would keep 19 bits)."""
    unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * UNPACK_MODE_ENTRIES
    for index, dtype in cb_dtypes.items():
        if dtype == ttnn.float32:
            unpack_to_dest_mode[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = unpack_to_dest_mode
    return config


def create_program_descriptor(
    x, weight, bias, running_mean, running_var, out, save_mean, save_invstd, eps, training=False, momentum=0.1
):
    """Exactly one program per call: eval_outer_stream, or train_outer_resident / train_outer_stream."""
    if training:
        return _create_train_program_descriptor(
            x, weight, bias, running_mean, running_var, out, save_mean, save_invstd, eps, momentum
        )
    return _create_eval_program_descriptor(x, weight, bias, running_mean, running_var, out, save_mean, save_invstd, eps)


def _create_eval_program_descriptor(x, weight, bias, running_mean, running_var, out, save_mean, save_invstd, eps):
    device = x.device()
    geo = derive_geometry(x.shape)
    assert geo.total_tiles == x.buffer_num_pages(), (geo.total_tiles, x.buffer_num_pages())
    assert geo.param_tiles == save_mean.buffer_num_pages(), (geo.param_tiles, save_mean.buffer_num_pages())

    # ---- work distribution: contiguous tile-granular runs over row-major cores ----
    grid, grid_cores = _grid_cores(device)
    min_tiles_per_core = ROWCOL_MIN_TILES_PER_CORE if geo.rowcol else MIN_TILES_PER_CORE
    num_cores = max(1, min(grid_cores, -(-geo.total_tiles // min_tiles_per_core)))
    core_tiles_list = _even_split(geo.total_tiles, num_cores)
    cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(num_cores)]
    core_ranges = ttnn.num_cores_to_corerangeset(num_cores, grid, True)

    # ---- parameters: one shared dtype, staged in slot layout (op_design.md "Mechanism caps"); BatchNorm1d
    # layouts stage one page per 32-channel block in a window (the save windows keep the slot layout) ----
    pslots = assign_param_slots(weight, bias, running_mean, running_var)
    has_weight, has_bias, _, _ = pslots.present
    staging = param_staging(pslots, ROWCOL_TABLE_TILES_MAX if geo.rowcol else TABLE_TILES_MAX)
    # eval_outer_param_mcast: the window is the whole table, sized to it (its staging areas are contiguous, so the
    # injector multicasts them in one transfer).
    full_table_tiles = -(-2 * geo.param_tiles // staging.slots_per_stage_tile)
    param_mcast = (
        not geo.rowcol
        and num_cores > 1
        and full_table_tiles <= PARAM_MCAST_TABLE_TILES_MAX
        and max(core_tiles_list) <= PARAM_MCAST_MAX_CORE_TILES
    )
    if param_mcast:
        staging = param_staging(pslots, full_table_tiles)
    # eval_rowcol parameter multicast (Perf 1, perf_experiments/rowcol_param_mcast): every core of a BatchNorm1d eval
    # call stages its window's block vectors from the same few parameter pages — a DRAM hot spot ((8, 64, 1000) float32:
    # the staging barrier was 8.7 us of a 21.3 us call on 110 cores). The grid's first core reads row 0 of every block
    # page once into cb_param_landing and multicasts it; each core copies its own window from there (window rule and
    # compute unchanged: the compute kernel keeps param_mcast = 0). 21.3 -> 15.4 us there, 1.2-1.5x on (N, C) / (N, C, L)
    # calls of <= 8 blocks. Carve-outs: one core has no receiver (inexpressible); Ct > ROWCOL_TABLE_TILES_MAX blocks
    # measured slower (the injector's 2 P Ct row reads serialize: Ct 10 +5.4 %, Ct 32 +7.5 %, Ct 64 2.8x).
    rowcol_mcast = geo.rowcol and num_cores > 1 and geo.C <= ROWCOL_TABLE_TILES_MAX
    param_dtype = staging.dtype
    param_elem_bytes = staging.elem_bytes
    param_page_bytes = staging.page_bytes
    slot_bytes = staging.slot_bytes
    slot_elems = staging.slot_elems
    slots_per_stage_tile = staging.slots_per_stage_tile
    table_tiles = staging.table_tiles
    window_channels_max = staging.window_channels_max
    window_param_tiles_max = staging.window_param_tiles_max
    num_params = pslots.num_params
    weight_slot, bias_slot, rmean_slot, rvar_slot = pslots.slots

    x_page_bytes = x.buffer_page_size()
    x_elem_bytes = x.element_size()
    out_page_bytes = out.buffer_page_size()
    fp32_page_bytes = ttnn.tile_size(ttnn.float32)
    save_page_bytes = save_mean.buffer_page_size()

    max_core_tiles = core_tiles_list[0]
    block_tiles = max(1, min(BLOCK_TILES_MAX, -(-max_core_tiles // MIN_BLOCKS_PER_CORE)))

    # Save pages split over min(num_cores, param_tiles) cores of the same order: the LAST ones (Perf 1: in
    # eval_outer_param_mcast the grid's first core is the multicast injector, and owning the save pages too made it the
    # last core to finish on small calls — (3, 24, 17, 50) 5.4 -> 4.85 us, (2, 48, 30, 40) -10.7 %). Carve-out,
    # measured: with per-core windows the first cores keep them ((1, 2048, 7, 7) +7.7 % with the save pages last).
    save_cores = min(num_cores, geo.param_tiles)
    save_counts = _even_split(geo.param_tiles, save_cores)
    if param_mcast or rowcol_mcast:
        save_counts = [0] * (num_cores - save_cores) + save_counts
    else:
        save_counts = save_counts + [0] * (num_cores - save_cores)

    # ---- circular buffers ----
    def cb(index, pages, page_bytes, dtype):
        return _cb(index, pages, page_bytes, dtype, core_ranges)

    cbs = [
        cb(CB_X_TILES, X_CB_DEPTH * block_tiles, x_page_bytes, x.dtype),
        cb(CB_OUT_TILES, OUT_CB_DEPTH * block_tiles, out_page_bytes, out.dtype),
        cb(CB_PARAM_ROWS, num_params * table_tiles, param_page_bytes, param_dtype),
        cb(CB_SAVE_MEAN_VALUES, table_tiles, fp32_page_bytes, ttnn.float32),
        cb(CB_SAVE_INVSTD_VALUES, table_tiles, fp32_page_bytes, ttnn.float32),
        cb(CB_SAVE_TILES, SAVE_SCRATCH_PAGES, save_page_bytes, ttnn.float32),
    ]
    # No cb_pad_masks: eval selects the padding positionally inside the fused affine SFPU pass (Refinement 3).
    if not geo.rowcol:
        # channels outer: the fp32 scale / shift table read by value (eval_rowcol derives its operand tiles straight
        # from the staged vectors: bnv::EvalDerive, Perf 1)
        cbs += [
            cb(CB_CHANNEL_SCALE, table_tiles, fp32_page_bytes, ttnn.float32),
            cb(CB_CHANNEL_SHIFT, table_tiles, fp32_page_bytes, ttnn.float32),
        ]
    if geo.rowcol:
        # eval_rowcol: each window block's scale / shift vector replicated over a tile (resident operand tiles).
        cbs += [
            cb(CB_OPERAND_SCALE, table_tiles, fp32_page_bytes, ttnn.float32),
            cb(CB_OPERAND_SHIFT, table_tiles, fp32_page_bytes, ttnn.float32),
        ]
    # Save windows stage running_mean / running_var in their own CB, so cb_param_rows is untouched until the first
    # window opens on every core (the parameter multicast lands there without a handshake). Appended last: the other
    # CBs keep the L1 addresses they had before it existed.
    cbs.append(cb(CB_SAVE_ROWS, SAVE_ROWS_PARAMS * table_tiles, param_page_bytes, param_dtype))
    if rowcol_mcast:  # 2 slots (row 0 of face 0 / face 1) per block page and parameter
        cbs.append(cb(CB_PARAM_LANDING, num_params * geo.C, 2 * slot_bytes, param_dtype))
    # The x window's unit cap: channels (slot layout) for outer, 32-channel blocks for last / second_last.
    window_units_max = table_tiles if geo.rowcol else window_channels_max

    # ---- compile-time args (orders mirror the kernels) ----
    reader_ct = [
        block_tiles,
        geo.plane_tiles,
        geo.C,
        geo.ht_tiles,
        geo.wt_tiles,
        geo.h_valid_last,
        geo.w_valid_last,
        int(geo.has_row_pad),
        int(geo.has_col_pad),
        table_tiles,
        slot_bytes,
        window_units_max,
        window_param_tiles_max,
        num_params,
        weight_slot,
        bias_slot,
        rmean_slot,
        rvar_slot,
        int(bool(READ_VALID_ROWS)),
        x_elem_bytes,
        x_page_bytes,
        param_elem_bytes,
        param_page_bytes,
        int(has_weight),
        int(has_bias),
        geo.layout,
        int(param_mcast or rowcol_mcast),  # the reader's multicast (channels outer or eval_rowcol)
    ]
    for t in (x, *pslots.accessor_tensors(placeholder=x)):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    compute_ct = [
        block_tiles,
        geo.plane_tiles,
        geo.C,
        geo.ht_tiles,
        geo.wt_tiles,
        int(geo.has_row_pad),
        int(geo.has_col_pad),
        table_tiles,
        slot_elems,
        window_units_max,
        window_param_tiles_max,
        num_params,
        weight_slot,
        bias_slot,
        rmean_slot,
        rvar_slot,
        slots_per_stage_tile,
        int(has_weight),
        int(has_bias),
        geo.h_valid_last,
        geo.w_valid_last,
        geo.layout,
        int(param_mcast),
    ]

    writer_ct = [
        block_tiles,
        table_tiles,
        slot_elems,
        window_param_tiles_max,
        geo.channels,
        geo.param_tiles,
        out_page_bytes,
        save_page_bytes,
        int(bool(WRITE_FLUSH_PER_BLOCK)),
        geo.layout,
        geo.plane_tiles,
        geo.C,
    ]
    for t in (out, save_mean, save_invstd):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    # ---- runtime args ----
    eps_bits = _float_bits(eps)
    param_addrs = pslots.addresses()
    reader_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    tile_start = 0
    save_lo = 0
    for core, core_tiles, save_count in zip(cores, core_tiles_list, save_counts):
        reader_rt[core.x][core.y] = [x.buffer_address(), *param_addrs, tile_start, core_tiles, save_lo, save_count]
        compute_rt[core.x][core.y] = [tile_start, core_tiles, save_count, eps_bits]
        writer_rt[core.x][core.y] = [
            out.buffer_address(),
            save_mean.buffer_address(),
            save_invstd.buffer_address(),
            tile_start,
            core_tiles,
            save_lo,
            save_count,
        ]
        tile_start += core_tiles
        save_lo += save_count

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_batch_norm_reader.cpp"),
        core_ranges=core_ranges,
        defines=_ablate_defines("reader"),
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_batch_norm_writer.cpp"),
        core_ranges=core_ranges,
        defines=_ablate_defines("writer"),
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    # fp32 CBs read through CopyTile only -> UnpackToDestFp32 (lossless; srcA would keep 19 bits of an fp32 x / param).
    # eval_rowcol also copies the fp32 tables (replication) and the operand tiles (affine) into DEST.
    cb_dtypes = {CB_X_TILES: x.dtype, CB_PARAM_ROWS: param_dtype, CB_SAVE_ROWS: param_dtype}
    if geo.rowcol:
        cb_dtypes.update({index: ttnn.float32 for index in ROWCOL_COPY_TILE_ONLY_CBS})
    compute_config = _compute_config(cb_dtypes)

    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_batch_norm_compute.cpp"),
        core_ranges=core_ranges,
        defines=_ablate_defines("compute"),
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=compute_config,
    )
    descriptor = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=cbs)
    if param_mcast or rowcol_mcast:
        # The grid's first core injects; every other core of the run receives (one group, no handshake: a receiver's
        # cb_param_rows is untouched until its window opens; the data-ready flag orders the rows before their use).
        param_mc = ttnn.Mcast(
            device,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False),
            core_ranges,
            num_cores,
            ttnn.McastExplicitFixedSenderConfig([cores[0]]),
        )
        param_mc.attach(descriptor, "param_mcast", [reader], 0)
    else:
        ttnn.attach_absent_mcast(reader, "param_mcast")
    descriptor.kernels = [reader, writer, compute]
    return descriptor


# ---------------------------------------------------------------------------------------------------------------------
# Training, channels outer: regimes train_outer_resident / train_outer_stream (op_design.md).
# ---------------------------------------------------------------------------------------------------------------------


def _largest_divisor_at_most(n: int, cap: int) -> int:
    for d in range(max(1, min(n, cap)), 0, -1):
        if n % d == 0:
            return d
    return 1


@dataclass(frozen=True)
class TrainSplit:
    """Channel-major split: core k owns channels [c_lo[k], c_lo[k] + c_count[k]) (split_work_to_cores semantics).
    The writer of 32-channel group g (save page g, running-stat page g) is the owner of channel 32 g; a core's
    owned groups are the g with 32 g in its range, and its gather page j holds group owned_first[k] + j."""

    C: int
    c_lo: tuple
    c_count: tuple

    @property
    def num_cores(self) -> int:
        return len(self.c_lo)

    def owner(self, c: int) -> int:
        k = bisect.bisect_right(self.c_lo, c) - 1
        assert self.c_lo[k] <= c < self.c_lo[k] + self.c_count[k]
        return k

    def owned_first(self, k: int) -> int:
        return -(-self.c_lo[k] // GROUP_CHANNELS)

    def owned_count(self, k: int) -> int:
        last = (self.c_lo[k] + self.c_count[k] - 1) // GROUP_CHANNELS
        return max(0, last - self.owned_first(k) + 1)

    def expected_records(self, k: int) -> int:
        first = self.owned_first(k)
        return sum(min(GROUP_CHANNELS, self.C - GROUP_CHANNELS * g) for g in range(first, first + self.owned_count(k)))

    def touched_groups(self, k: int) -> range:
        if self.c_count[k] == 0:
            return range(self.c_lo[k] // GROUP_CHANNELS, self.c_lo[k] // GROUP_CHANNELS)
        return range(self.c_lo[k] // GROUP_CHANNELS, (self.c_lo[k] + self.c_count[k] - 1) // GROUP_CHANNELS + 1)

    def group_page(self, g: int) -> int:
        """Gather page of group g on its writer core."""
        return g - self.owned_first(self.owner(GROUP_CHANNELS * g))


def train_split(C: int, num_cores: int) -> TrainSplit:
    counts = _even_split(C, num_cores)
    c_lo = [0]
    for n in counts[:-1]:
        c_lo.append(c_lo[-1] + n)
    return TrainSplit(C=C, c_lo=tuple(c_lo), c_count=tuple(counts))


@dataclass(frozen=True)
class UnitSplit:
    """train_split_combine work split: the channel-major tile axis t = c * channel_tiles + i (i = n * plane_tiles + l)
    cut into num_cores contiguous units (split_work_to_cores semantics). Core k's slices (parts) are the channels its
    unit overlaps, (c, i_lo, i_count) in order; the root of channel c is the core holding its first tile, so the
    channels a core roots are the contiguous range [roots.c_lo[k], + roots.c_count[k]) and `roots` (a TrainSplit) drives
    the 32-channel group gather exactly as the whole-channel split does."""

    channel_tiles: int
    parts: tuple  # per core: tuple of (c, i_lo, i_count)
    roots: TrainSplit

    @property
    def num_cores(self) -> int:
        return len(self.parts)

    def channel_slices(self, c: int):
        """(core, part index on that core) of every slice of channel c, in tile order."""
        out = []
        for k in range(self.roots.owner(c), self.num_cores):
            js = [j for j, part in enumerate(self.parts[k]) if part[0] == c]
            if not js:
                break
            out.append((k, js[0]))
        return out

    def root_slot(self, c: int, q: int) -> int:
        """Moments inbox slot of slice q of channel c on its root (slices of the root's channels, in order)."""
        k = self.roots.owner(c)
        return sum(len(self.channel_slices(cc)) for cc in range(self.roots.c_lo[k], c)) + q

    def root_slots(self, k: int) -> int:
        lo, count = self.roots.c_lo[k], self.roots.c_count[k]
        return sum(len(self.channel_slices(c)) for c in range(lo, lo + count))


def unit_split(C: int, channel_tiles: int, num_cores: int) -> UnitSplit:
    sizes = _even_split(C * channel_tiles, num_cores)
    parts, c_lo, c_count, u_lo = [], [], [], 0
    for size in sizes:
        u_hi = u_lo + size
        core_parts = []
        for c in range(u_lo // channel_tiles, (u_hi - 1) // channel_tiles + 1):
            lo, hi = max(u_lo, c * channel_tiles), min(u_hi, (c + 1) * channel_tiles)
            core_parts.append((c, lo - c * channel_tiles, hi - lo))
        parts.append(tuple(core_parts))
        first_root = -(-u_lo // channel_tiles)  # channels whose first tile lies in [u_lo, u_hi)
        c_lo.append(first_root)
        c_count.append(-(-u_hi // channel_tiles) - first_root)
        u_lo = u_hi
    return UnitSplit(channel_tiles=channel_tiles, parts=tuple(parts), roots=TrainSplit(C, tuple(c_lo), tuple(c_count)))


def train_block(channel_tiles: int) -> int:
    """block_tiles of the channel passes: the largest divisor of channel_tiles up to the block target (BLOCK_TILES_MAX,
    or fewer so a channel has MIN_BLOCKS_PER_CORE blocks: read / compute overlap). Every block is full, so no pass
    pushes a ragged quantum mid-run; the compute walks a block as one chain with a class per tile."""
    target = max(1, min(BLOCK_TILES_MAX, -(-channel_tiles // MIN_BLOCKS_PER_CORE)))
    return _largest_divisor_at_most(channel_tiles, target)


def _create_train_program_descriptor(
    x, weight, bias, running_mean, running_var, out, save_mean, save_invstd, eps, momentum
):
    device = x.device()
    geo = derive_geometry(x.shape)
    assert geo.total_tiles == x.buffer_num_pages(), (geo.total_tiles, x.buffer_num_pages())
    assert geo.param_tiles == save_mean.buffer_num_pages(), (geo.param_tiles, save_mean.buffer_num_pages())

    pslots = assign_param_slots(weight, bias, running_mean, running_var)
    has_weight, has_bias, has_stats, _ = pslots.present  # running_mean / running_var: both or neither (validate())
    # train_rowcol processes one 32-channel block per pass: one staging page per parameter.
    staging = param_staging(pslots, ROWCOL_TRAIN_TABLE_TILES if geo.rowcol else TABLE_TILES_MAX)
    num_params = pslots.num_params
    weight_slot, bias_slot, rmean_slot, rvar_slot = pslots.slots

    # ---- the channel (channels outer) or 32-channel block (BatchNorm1d layouts): N runs of plane_tiles tiles;
    # n logical elements per channel ----
    channel_tiles = geo.N * geo.plane_tiles
    n_count = math.prod(int(d) for d in x.shape) // geo.channels
    grid, grid_cores = _grid_cores(device)

    # ---- regime: train_split_combine when the channels are fewer than the cores the work fills and a core's unit
    # stays resident (op_design.md select_regime); else whole channels per core, resident or streamed ----
    total_tiles = geo.C * channel_tiles
    split_cores = max(1, min(grid_cores, total_tiles // TRAIN_SPLIT_MIN_TILES))
    unit_tiles_max = -(-total_tiles // split_cores)
    split_mode = (
        TRAIN_SPLIT_COMBINE
        and not geo.rowcol
        and geo.C < split_cores
        and unit_tiles_max * x.buffer_page_size() <= TRAIN_SPLIT_RESIDENT_BYTES
        and geo.C <= staging.window_channels_max
    )
    resident = split_mode or channel_tiles <= TRAIN_RESIDENT_TILES_MAX
    stats_passes = 2 if (resident and TRAIN_CENTERED_PASS and not split_mode) else 1
    # ---- work distribution: units of the channel-major tile axis (split) or whole channels per core ----
    if split_mode:
        num_cores = split_cores
        usplit = unit_split(geo.C, channel_tiles, num_cores)
        split = usplit.roots  # the channels each core roots: the group gather's ownership
    else:
        num_cores = max(1, min(grid_cores, geo.C))
        split = train_split(geo.C, num_cores)

    # ---- block_tiles ----
    # split: a unit's slices are pushed in ragged blocks of at most block_tiles (their own MIN_BLOCKS_PER_CORE rule).
    # Whole channels (Perf 1, train_read_pipeline): a block is the largest divisor of channel_tiles up to
    # BLOCK_TILES_MAX — a small channel is read as ONE block, so the next channel's reads are in flight while this one
    # computes (four 1-tile blocks were four serial DRAM round trips: (1, 256, 64, 64) 18.2 -> 16.6 us). Carve-out,
    # measured: a core owning a single channel keeps train_block's >= MIN_BLOCKS_PER_CORE blocks per channel, the only
    # read / compute overlap it has ((8, 32, 28, 28) float32 +22 %, (2, 32, 4, 14, 14) +14 % with whole-channel blocks).
    if split_mode:
        block_tiles = max(1, min(BLOCK_TILES_MAX, -(-unit_tiles_max // MIN_BLOCKS_PER_CORE)))
    elif min(split.c_count) < 2:
        block_tiles = train_block(channel_tiles)
    else:
        block_tiles = _largest_divisor_at_most(channel_tiles, BLOCK_TILES_MAX)
    if TRAIN_SPREAD_CORES and num_cores < grid_cores:
        slots = [k * grid_cores // num_cores for k in range(num_cores)]
        cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in slots]
        core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    else:
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(num_cores)]
        core_ranges = ttnn.num_cores_to_corerangeset(num_cores, grid, True)
    noc_cores = [device.worker_core_from_logical_core(core) for core in cores]
    # BatchNorm1d layouts: a core owns whole 32-channel blocks = whole save pages, no gather (one local record page).
    max_owned_groups = 1 if geo.rowcol else max(1, max(split.owned_count(k) for k in range(num_cores)))
    num_gather_values = 4 if has_stats else 2  # mean, invstd[, running_mean_new, running_var_new]

    x_page_bytes = x.buffer_page_size()
    out_page_bytes = out.buffer_page_size()
    fp32_page_bytes = ttnn.tile_size(ttnn.float32)
    save_page_bytes = save_mean.buffer_page_size()
    if split_mode:
        # The whole unit, pushed once: ragged slice blocks never reach the ring's end mid-block.
        x_pages = unit_tiles_max
    elif resident:
        # Whole channels, as many as fit the budget (and the core has): the next channel is read during this one.
        x_pages = channel_tiles * max(1, min(split.c_count[0], TRAIN_RESIDENT_TILES_MAX // channel_tiles))
    else:
        x_pages = X_CB_DEPTH * block_tiles
    out_pages = OUT_CB_DEPTH * block_tiles
    max_parts = max(len(parts) for parts in usplit.parts) if split_mode else 1

    def cb(index, pages, page_bytes, dtype):
        return _cb(index, pages, page_bytes, dtype, core_ranges)

    cbs = [
        cb(CB_X_TILES, x_pages, x_page_bytes, x.dtype),
        cb(CB_OUT_TILES, out_pages, out_page_bytes, out.dtype),
        cb(CB_SAVE_TILES, SAVE_SCRATCH_PAGES, save_page_bytes, ttnn.float32),
        cb(CB_GATHER_VALUES, num_gather_values, fp32_page_bytes, ttnn.float32),
        cb(CB_STAT_GATHER, max_owned_groups, GROUP_RECORD_BYTES, ttnn.float32),
        cb(CB_STAT_ROWS, 1, STAT_ROWS_BYTES, ttnn.float32),
    ]
    if num_params > 0:
        # channels outer: two windows (the reader stages the next window's rows while compute derives from the current
        # one; a window's rows are pushed after its first channel's first pass). BatchNorm1d layouts: one.
        windows = 1 if geo.rowcol else 2
        cbs.append(cb(CB_PARAM_ROWS, windows * num_params * staging.table_tiles, staging.page_bytes, staging.dtype))
    if not geo.rowcol:
        # channels outer: S1 / n, S2 / n -> (centered pass) mean / var -> the derive tile (BatchNorm1d's derive is one
        # fused chain straight to the operand tiles and the record page: bn_vec_fused.hpp, Perf 1)
        cbs += [
            cb(CB_MOMENTS_RAW, STAT_PARTIAL_PAGES, fp32_page_bytes, ttnn.float32),
            cb(CB_MOMENTS, STAT_PARTIAL_PAGES, fp32_page_bytes, ttnn.float32),
            cb(CB_CHANNEL_SCALARS, STAT_PARTIAL_PAGES, fp32_page_bytes, ttnn.float32),
        ]
    if geo.rowcol:
        # a block's sample and its scale / shift are vectors replicated over a tile each (every layout selects the
        # padding positionally: no mask pages).
        cbs += [
            # per-lane S1 / S2 partials (channels outer sums in DEST: Perf 1)
            cb(CB_STAT_PARTIALS, STAT_PARTIAL_PAGES, fp32_page_bytes, ttnn.float32),
            # x's own values: exact in x's dtype, so the stats chain's two CopyTiles share one unpack format
            cb(CB_SAMPLE_SHIFT, 1, x_page_bytes, x.dtype),
            cb(CB_OPERAND_SCALE, 1, fp32_page_bytes, ttnn.float32),
            cb(CB_OPERAND_SHIFT, 1, fp32_page_bytes, ttnn.float32),
        ]
    if split_mode:
        inbox_bytes = lambda records: -(-max(1, records) * SPLIT_RECORD_BYTES // 64) * 64
        cbs += [
            cb(CB_MOMENTS_INBOX, 1, inbox_bytes(max(usplit.root_slots(k) for k in range(num_cores))), ttnn.float32),
            cb(CB_SCALARS_INBOX, 1, inbox_bytes(max_parts), ttnn.float32),
            cb(CB_MOMENTS_SUM, STAT_PARTIAL_PAGES, fp32_page_bytes, ttnn.float32),
            cb(CB_PART_SCALARS, 1, fp32_page_bytes, ttnn.float32),
            cb(CB_SAMPLES, max_parts, x_page_bytes, x.dtype),
        ]

    # ---- compile-time args (orders mirror the kernels) ----
    reader_ct = [
        block_tiles,
        geo.plane_tiles,
        geo.C,
        geo.ht_tiles,
        geo.wt_tiles,
        geo.h_valid_last,
        geo.w_valid_last,
        int(geo.has_row_pad),
        int(geo.has_col_pad),
        staging.table_tiles,
        staging.slot_bytes,
        staging.table_tiles if geo.rowcol else staging.window_channels_max,  # window cap: blocks / channels
        num_params,
        weight_slot,
        bias_slot,
        rmean_slot,
        rvar_slot,
        int(bool(READ_VALID_ROWS)),
        x.element_size(),
        x_page_bytes,
        staging.elem_bytes,
        staging.page_bytes,
        int(has_weight),
        int(has_bias),
        int(has_stats),
        channel_tiles,
        int(resident),
        geo.layout,
        SEM_READS_DONE,
        x_pages,  # the x ring in tiles
        max(1, min(int(TRAIN_READ_DEPTH), x_pages // block_tiles, 4)),
        int(split_mode),
    ]
    for t in (x, *pslots.accessor_tensors(placeholder=x)):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    if geo.rowcol:
        compute_source = "aten_batch_norm_train_rowcol_compute.cpp"
        compute_ct = [
            block_tiles,
            geo.plane_tiles,
            geo.C,
            int(geo.has_row_pad),
            int(geo.has_col_pad),
            geo.h_valid_last,
            geo.w_valid_last,
            staging.table_tiles,
            staging.table_tiles,  # window of blocks = the staging pages per parameter
            num_params,
            weight_slot,
            bias_slot,
            rmean_slot,
            rvar_slot,
            int(has_weight),
            int(has_bias),
            int(has_stats),
            channel_tiles,
            int(resident),
            geo.layout,
            num_gather_values,
        ]
    else:
        compute_source = "aten_batch_norm_train_compute.cpp"
        compute_ct = [
            block_tiles,
            geo.plane_tiles,
            geo.ht_tiles,
            geo.wt_tiles,
            int(geo.has_row_pad),
            int(geo.has_col_pad),
            staging.table_tiles,
            staging.slot_elems,
            staging.window_channels_max,
            num_params,
            weight_slot,
            bias_slot,
            rmean_slot,
            rvar_slot,
            int(has_weight),
            int(has_bias),
            int(has_stats),
            channel_tiles,
            int(resident),
            geo.C,
            int(x.dtype == ttnn.float32),
            int(staging.dtype == ttnn.float32),
            num_gather_values,
            geo.h_valid_last,
            geo.w_valid_last,
            stats_passes,
            int(split_mode),
            max_parts,
        ]

    writer_ct = [
        block_tiles,
        geo.plane_tiles,
        geo.C,
        channel_tiles,
        out_page_bytes,
        save_page_bytes,
        int(has_stats),
        staging.elem_bytes,
        staging.page_bytes,
        num_gather_values,
        fp32_page_bytes,
        SEM_STAT_ARRIVALS,
        geo.layout,
        geo.channels,
        int(bool(WRITE_FLUSH_PER_BLOCK)),
        int(split_mode),
        out_pages,  # the out ring in tiles
        SEM_MOMENTS,
        SEM_SCALARS,
    ]
    _, _, rm_acc, rv_acc = pslots.accessor_tensors(placeholder=x)
    for t in (out, save_mean, save_invstd, rm_acc, rv_acc):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    # ---- runtime args ----
    eps_bits = _float_bits(eps)
    momentum_bits = _float_bits(momentum)
    unbias_bits = _float_bits(n_count / (n_count - 1))  # n >= 2 (validate())
    param_addrs = pslots.addresses()
    reader_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    # Staggered read start: only when every core owns one resident unit (a core with several units already overlaps
    # one unit's reads with the previous unit's writes).
    read_groups = (
        max(1, int(TRAIN_READ_GROUPS)) if (resident and not split_mode and max(split.c_count) == 1) else 1
    )
    group_cores = -(-num_cores // read_groups)
    for k, core in enumerate(cores):
        c_lo, c_count = split.c_lo[k], split.c_count[k]  # split: the channels this core roots
        successor = k + group_cores if read_groups > 1 and k + group_cores < num_cores else None
        successor_core = noc_cores[successor] if successor is not None else noc_cores[k]
        part_args = []
        if split_mode:
            part_args = [len(usplit.parts[k])] + [v for part in usplit.parts[k] for v in part]
        reader_rt[core.x][core.y] = [
            x.buffer_address(),
            *param_addrs,
            c_lo,
            c_count,
            int(read_groups > 1 and k >= group_cores),
            int(successor is not None),
            successor_core.x,
            successor_core.y,
            *part_args,
        ]
        compute_rt[core.x][core.y] = [c_lo, c_count, eps_bits, n_count, momentum_bits, unbias_bits, *part_args]
        touched = split.touched_groups(k)
        group_args = []
        if not geo.rowcol:  # BatchNorm1d layouts write their own save pages: no gather
            for g in touched:
                writer_core = noc_cores[split.owner(GROUP_CHANNELS * g)]
                group_args.extend([writer_core.x, writer_core.y, split.group_page(g)])
        split_args = []
        if split_mode:
            # this core's slices: (c, i_lo, i_count) and where their records go (root core, inbox slot)
            split_args.append(len(usplit.parts[k]))
            for c, i_lo, i_count in usplit.parts[k]:
                q = [kk for kk, _ in usplit.channel_slices(c)].index(k)
                root = noc_cores[split.owner(c)]
                split_args.extend([c, i_lo, i_count, root.x, root.y, usplit.root_slot(c, q)])
            # as a root: records expected, then per rooted channel its slices' (core, scalars inbox slot)
            split_args.append(usplit.root_slots(k))
            for c in range(c_lo, c_lo + c_count):
                slices = usplit.channel_slices(c)
                split_args.append(len(slices))
                for kk, j in slices:
                    split_args.extend([noc_cores[kk].x, noc_cores[kk].y, j])
        writer_rt[core.x][core.y] = [
            out.buffer_address(),
            save_mean.buffer_address(),
            save_invstd.buffer_address(),
            param_addrs[2],
            param_addrs[3],
            c_lo,
            c_count,
            0 if geo.rowcol else split.owned_first(k),
            0 if geo.rowcol else split.owned_count(k),
            0 if geo.rowcol else split.expected_records(k),
            touched.start,
            *group_args,
            *split_args,
        ]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_batch_norm_train_reader.cpp"),
        core_ranges=core_ranges,
        defines=_ablate_defines("reader"),
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_batch_norm_train_writer.cpp"),
        core_ranges=core_ranges,
        defines=_ablate_defines("writer"),
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    copy_tile_dtypes = {CB_X_TILES: x.dtype, **{index: ttnn.float32 for index in TRAIN_COPY_TILE_ONLY_CBS[1:]}}
    if split_mode:
        copy_tile_dtypes[CB_MOMENTS_SUM] = ttnn.float32  # the slices' summed moments, re-read by CopyTile
    if geo.rowcol:
        # the per-block vectors, operand tiles and staged parameter vectors are read by CopyTile too
        copy_tile_dtypes.update({index: ttnn.float32 for index in TRAIN_ROWCOL_COPY_TILE_ONLY_CBS})
        copy_tile_dtypes[CB_SAMPLE_SHIFT] = x.dtype
        if num_params > 0:
            copy_tile_dtypes[CB_PARAM_ROWS] = staging.dtype
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / compute_source),
        core_ranges=core_ranges,
        defines=_ablate_defines("compute"),
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=_compute_config(copy_tile_dtypes),
    )
    semaphores = [
        ttnn.SemaphoreDescriptor(id=SEM_STAT_ARRIVALS, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_READS_DONE, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_MOMENTS, core_ranges=core_ranges, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_SCALARS, core_ranges=core_ranges, initial_value=0),
    ]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)
