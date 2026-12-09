# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_clone program descriptor: regimes `bank_affine_runs`, `flat_page_range` and
`logical_rows_partial_tile`.

Reader (NCRISC, NoC0) -> cb_page_staging -> writer (BRISC, NoC1); no compute kernel, so the
bytes never pass through an unpacker, DEST or a packer. Each core walks a run of page ids
`start_page + i * page_stride` in blocks of `block_pages` pages; the regimes share the CB and the
block loop and differ in the split and the per-block transfer.
- `bank_affine_runs` (page_stride = number of DRAM banks): each core takes a run of one bank's
  pages, which sit back to back in that bank, and moves a block as one transfer each way. A bank's
  cores sit on its endpoint's row east of its DRAM column, and both kernels address that one
  endpoint, so no two banks' routes share a link.
- `flat_page_range` (page_stride = 1): contiguous page ranges over the grid, one transfer per page.
- `logical_rows_partial_tile` (TILE with a partial last tile row or column): the flat split, but a
  partial page moves only the face rows that hold logical elements, selected by a CT flag.

Every block knob is defined once here and every dependent quantity is derived from it:
`block_pages` and `cb_depth_blocks` set the CB capacity, the push/pop quantum (CT arg) and the
per-core block count the kernels derive from `num_pages_this_core`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

REGIME_BANK_AFFINE = "bank_affine_runs"
REGIME_FLAT = "flat_page_range"
REGIME_LOGICAL_ROWS = "logical_rows_partial_tile"
# Input and output carry the same shard spec: each core clones the shard resident in its own L1
# (kernels/gen_clone_shard.cpp), converting it through the compute kernel when the dtype changes.
REGIME_LOCAL_SHARD = "local_shard"

TILE_HW = 32
FACE_HW = 16

# Page kinds of the logical-rows walk, in the order of the kernels' CT array:
# kind = (tile row is the image's last) | (tile column is the image's last) << 1.
NUM_PAGE_KINDS = 4

# Buffer-depth knob of cb_page_staging: slots of `block_pages` pages when a core has more than
# one block, so the reader fills block k+1 while the writer drains block k.
CB_DEPTH_KNOB = 2

# Block-size knob: how many blocks a core's assignment is cut into before the L1 cap applies.
# 1 keeps the whole assignment in flight behind one barrier; on p1, 2-7 blocks with depth 2 measured
# within noise of 1 (63.5-64.4 us) and 28 blocks (one page each) 10% slower (70.3 us).
BLOCKS_PER_CORE_KNOB = 1

# Block-size knob of a dtype conversion (plan["convert"]): the reader, the compute kernel and the
# writer pipeline through two CBs, so a core's assignment is cut into this many blocks for the three
# stages to overlap. Blackhole p150b, [1,3,320,384] (360 tiles), median ns of launches 2-6 at 1 / 2 / 4
# blocks / one page per block, stock ttnn.clone last: f32->bf16 5889 / 5288 / 5406 / 8784, stock 6807;
# bf16->f32 5861 / 4758 / 4884 / 8372, stock 7013; f32->bf16 [8,12,128,128] (1536 tiles) 23943 / 21149 /
# 21381 / 35118, stock 23041.
CONVERT_BLOCKS_PER_CORE_KNOB = 2
# Blocks per core when either tensor is in L1 (the staging CB is then a fraction of the range and the reader and writer overlap).
# One block per core makes a core read its whole range, wait, then write it: right where DRAM bandwidth binds (the DRAM
# regimes keep BLOCKS_PER_CORE_KNOB), 2.7x behind ttnn.clone on an L1 bf16 [1,128,256,256] and a clash with L1 tensors
# through its ~150 KB of staging. Measured on bh-qb-15 (us, ttnn.clone / 1 block / 8 blocks): L1->L1 bf16 27.6 / 74.4 / 25.3,
# DRAM->L1 bf16 44.5 / 47.0 / 43.3, L1->DRAM bf16 63.2 / 102.0 / 57.0, L1->L1 fp32 14.7 / 30.5 / 13.9; 16 blocks is the
# same within 2 %, DRAM -> DRAM is best at 1 block (headline fp32 [16,12,128,128]: 50.7 against 53.9 at 8).
L1_BLOCKS_PER_CORE_KNOB = 8

# Transfer-shape knob of logical_rows_partial_tile: two logical pieces of a page whose gap is at
# most this many bytes move as one span through the gap, trading padding bytes for one fewer
# NoC request per page. 0 merges only touching pieces. Small partial pieces are request-bound
# (Blackhole p150b, 1940 pages on 110 cores): a 448 B gap (one-row bf16 tiles) merged runs
# 7.06 us vs 9.35 us split, while merging a 512 B gap (17x16 bf16 tiles) costs +3%, 960 B
# (one-row f32 tiles) +10% and 1024 B (17x16 f32 tiles) +53%.
PIECE_MERGE_GAP_BYTES = 448

# Cores per bank of bank_affine_runs: each bank's run is split over at most this many cores of its row
# (as many as its pages allow), nearest the middle DRAM column first (bank_row_order), each moving its
# contiguous part of the run as one transfer each way. 0 plans no bank-affine split, so flat_page_range
# runs (the lever of the flat-path tests). A one-page logical_rows plan runs on bank 0's first core with
# its kernels on the same endpoint (page_endpoint_noc).
# Blackhole p150b, case bench ns, whole row (5-6 cores per bank, 44 cores) -> 2 per bank: p1 51047 ->
# 50473, Q6 25569 -> 24965, F4 21546 -> 20806, Q15 16770 -> 16048, F12 11127 -> 10557, F16 9387 -> 9067,
# F14 9192 -> 8549, F15 9129 -> 8519, F6 7096 -> 6461, Q13 3850 -> 3396, F11 3077 -> 2770, F5 3027 ->
# 2429, F9 2872 -> 2436, Q3 1512 -> 1369. One per bank: p1 52424, F12 10680, Q3 1487, F5 2487, F10 827
# (859 at 2). Plans too small for the whole row ran flat_page_range from core (0,0): one page 724-738 ->
# 570-578, (1,1) TILE 686 -> 524, F10 1280 -> 947, Q7 1541 -> 1136, Q14 1011 -> 759; their longest
# single-core span, free of per-tile clock offsets, drops too (F10 1243 -> 1017 cycles, Q7 1588 -> 1268).
# A one-page chain pays for sharing the bank endpoint's row: its round trips skip the torus y-lap.
BANK_AFFINE_CORES_PER_BANK = 2

# Which cores serve which bank in bank_affine_runs:
#   "dram_rows":  only the cores in the bank's anchor row, between its DRAM column and the next one
#                 (44 candidate cores on an 11x10 Blackhole grid, BANK_AFFINE_CORES_PER_BANK of them run per
#                 bank). Read data flows east along that row from the
#                 bank and write data west back along it, so no two banks share a link;
#   "dram_side":  every grid core, a bank's cores being the columns east of its DRAM column in the row
#                 band nearest its anchor (cores north of the anchor row reach it around the torus);
#   "interleave": every grid core, core k (row-major) serving bank k mod num_banks.
# Blackhole p150b, p1 (16,12,128,128) f32, each kernel addressing its own NoC's endpoints:
# flat_page_range 64.3 us, dram_rows 58.2, interleave 69.2, dram_side 72.6. dram_rows with both
# kernels on BANK_AFFINE_ENDPOINT_NOC's endpoints: 51.4 us.
BANK_AFFINE_PLACEMENT = "dram_rows"

# Which NoC's DRAM endpoint table bank_affine_runs addresses, for both kernels; the anchors the
# placement is built from are that NoC's preferred worker cores. A Blackhole DRAM bank has several
# NoC endpoints on its column, and the NoC0 and NoC1 defaults sit on different rows. Addressing one
# endpoint from both kernels keeps a bank's reads (NoC0) and writes (NoC1) on the row of its cores.
BANK_AFFINE_ENDPOINT_NOC = 0

# CT value of bank_endpoint_noc on a consecutive-page walk that addresses each kernel's own NoC's endpoints
# (NUM_NOCS on Blackhole); 0 or 1 there makes both kernels address that NoC's table.
OWN_NOC_ENDPOINTS = 2

# Consecutive-page walks (flat_page_range, logical_rows_partial_tile): rotate core k's walk so its first
# page sits in bank k mod num_banks and wrap once at the end of its range, so the grid's first requests
# spread over the banks instead of starting on the few banks the range starts share. Off is the
# unrotated walk. bank_affine_runs walks one bank and is never rotated. Blackhole p150b, off -> on:
# Q8 7258 -> 7248 ns, F13 1620 -> 1646 ns (noise); flat-forced p1 63528 -> 62719, p3 25843 -> 25076.
FLAT_BANK_STAGGER = False

# NoC route knobs of bank_affine_runs. A bank's cores share one row and one DRAM endpoint, so the link
# next to the endpoint carries every one of their reads (NoC0, eastward) and writes (NoC1, westward).
#
# BANK_AFFINE_PER_CORE_VC: the directions ("read", "write") whose requests go on virtual channel
# BANK_AFFINE_VC_CYCLE[rank of the core in its row mod its length], so the row's cores are arbitrated
# round-robin instead of first-come first-served. A direction left out uses DEFAULT_UNICAST_VC, the
# dataflow API's default (NOC_UNICAST_WRITE_VC).
#
# BANK_AFFINE_NOC_SPLIT: how much of each block moves on the kernel's other NoC, which reaches the
# endpoint the long way round the torus:
#   "none":      reads on NoC0, writes on NoC1;
#   "alternate": every other core of a row swaps NoCs for its whole run;
#   "half":      every core moves the second half of each block on the other NoC.
# Any split builds both kernels in DM_DYNAMIC_NOC mode.
# Blackhole p150b, p1 (16,12,128,128) f32 at 51.26 us with both off: per-core read VC 51.11, per-core
# write VC over (1, 2, 3) 51.21 but over all four unicast VCs 105.6 (writes 3.5x slower); split
# "alternate" 57.0, "half" 62.3. DRAM, not route overlap, is the bound.
BANK_AFFINE_PER_CORE_VC = ()
BANK_AFFINE_VC_CYCLE = (1, 2, 3)
BANK_AFFINE_NOC_SPLIT = "none"
DEFAULT_UNICAST_VC = 1

# The zone build (BB-21): with this environment variable set to anything but "" or "0", the kernels
# compile their stage zones (kernels/gen_clone_zones.hpp). Unset, no user zone is built in, profiled or
# not, so a profiled plain run times the op's own kernels.
ZONE_BUILD_ENV = "G6_CLONE_ZONES"
ZONE_BUILD_DEFINE = "G6_CLONE_ZONES"

# L1 the model environment leaves to the op on every core (BB-05).
L1_BUDGET_BYTES = 1347776

CB_PAGE_STAGING = 0
# dtype conversion: the reader fills CB_PAGE_STAGING in the input format, the compute kernel packs
# each tile into CB_CONVERT_OUT in the output format, the writer drains CB_CONVERT_OUT.
CB_CONVERT_OUT = 1

# Modes of kernels/gen_clone_shard.cpp.
SHARD_COPY = 0
SHARD_PUSH = 1

# Order of the kernels in the descriptor; patch_addresses indexes by it.
READER_KERNEL_IDX = 0
WRITER_KERNEL_IDX = 1


def zone_build() -> bool:
    """Whether the caller asked for the zone build (ZONE_BUILD_ENV)."""
    return os.environ.get(ZONE_BUILD_ENV, "") not in ("", "0")


def tile_geometry(input_tensor: ttnn.Tensor):
    """(h_tiles, w_tiles, rows_last, cols_last, elem_bytes) of a TILE tensor whose padding is plain
    tile padding of the last two dims, else None.

    rows_last / cols_last are the logical rows / columns of the last tile row / column of each
    image (1..32). Anything else (ROW_MAJOR, a non-32x32 or transposed tile, extra padding beyond
    the next tile edge, padded leading dims) returns None and runs `flat_page_range`, which copies
    whole pages and is correct for every layout.
    """
    if input_tensor.layout != ttnn.TILE_LAYOUT:
        return None
    tile = input_tensor.tile
    if (
        list(tile.tile_shape) != [TILE_HW, TILE_HW]
        or list(tile.face_shape) != [FACE_HW, FACE_HW]
        or tile.transpose_within_face
        or tile.transpose_of_faces
    ):
        return None
    logical = [int(d) for d in input_tensor.shape]
    padded = [int(d) for d in input_tensor.padded_shape]
    height = logical[-2] if len(logical) >= 2 else 1
    width = logical[-1]
    if len(padded) < 2 or height == 0 or width == 0:
        return None
    padded_h, padded_w = padded[-2], padded[-1]
    if padded_h != -(-height // TILE_HW) * TILE_HW or padded_w != -(-width // TILE_HW) * TILE_HW:
        return None
    if math.prod(padded[:-2]) != math.prod(logical[:-2]):
        return None
    h_tiles, w_tiles = padded_h // TILE_HW, padded_w // TILE_HW
    if math.prod(padded[:-2]) * h_tiles * w_tiles != input_tensor.buffer_num_pages():
        return None
    aligned_page_bytes = input_tensor.buffer_aligned_page_size()
    elem_bytes, remainder = divmod(aligned_page_bytes, TILE_HW * TILE_HW)
    if remainder or elem_bytes == 0:
        return None
    return (
        h_tiles,
        w_tiles,
        height - (h_tiles - 1) * TILE_HW,
        width - (w_tiles - 1) * TILE_HW,
        elem_bytes,
    )


def logical_pieces(rows: int, cols: int, elem_bytes: int, granule: int, merge_gap: int = 0) -> list:
    """Byte ranges (offset, length) of a 32x32 tile page that hold its first `rows` rows and
    first `cols` columns: whole face rows, merged where at most `merge_gap` bytes apart, each
    length rounded up to `granule` (the DRAM alignment) so every NoC transfer is aligned at both
    ends. Rounding adds at most one face row of padding and never crosses into the next face."""
    face_row_bytes = FACE_HW * elem_bytes
    face_bytes = FACE_HW * face_row_bytes
    top = min(rows, FACE_HW)
    bottom = rows - top
    right = cols > FACE_HW
    faces = [(0, top)]
    if right:
        faces.append((1, top))
    if bottom:
        faces.append((2, bottom))
        if right:
            faces.append((3, bottom))
    pieces = []
    for face, face_rows in faces:
        offset = face * face_bytes
        length = -(-face_rows * face_row_bytes // granule) * granule
        if pieces and offset - (pieces[-1][0] + pieces[-1][1]) <= merge_gap:
            pieces[-1] = (pieces[-1][0], offset + length - pieces[-1][0])
        else:
            pieces.append((offset, length))
    return pieces


def partial_tile_walk(geometry, aligned_page_bytes: int):
    """The logical-rows walk of `geometry`, or None when no page kind moves fewer bytes than the
    whole page (then the regime would only add transactions)."""
    if geometry is None:
        return None
    h_tiles, w_tiles, rows_last, cols_last, elem_bytes = geometry
    granule = ttnn.get_dram_alignment()
    kind_extents = [(TILE_HW, TILE_HW), (rows_last, TILE_HW), (TILE_HW, cols_last), (rows_last, cols_last)]
    kinds = [logical_pieces(rows, cols, elem_bytes, granule, PIECE_MERGE_GAP_BYTES) for rows, cols in kind_extents]
    for pieces in kinds:
        # Each piece must stay inside the page; the kernels issue at most two per page.
        if len(pieces) > 2 or any(offset + length > aligned_page_bytes for offset, length in pieces):
            raise RuntimeError(f"gen_clone: logical pieces {pieces} do not fit a {aligned_page_bytes} B page")
    if all(sum(length for _, length in pieces) >= aligned_page_bytes for pieces in kinds):
        return None
    return {
        "h_tiles": h_tiles,
        "w_tiles": w_tiles,
        "rows_last": rows_last,
        "cols_last": cols_last,
        "kinds": kinds,
    }


def _walk_ct_args(walk) -> list:
    """CT args of gen_clone_page_pieces.hpp's PartialTileWalk: w_tiles, h_tiles, then 4 values per
    kind. The flat regime passes a fixed placeholder so every flat descriptor compiles one binary."""
    if walk is None:
        return [1, 1] + [0] * (4 * NUM_PAGE_KINDS)
    args = [walk["w_tiles"], walk["h_tiles"]]
    for pieces in walk["kinds"]:
        padded = list(pieces) + [(0, 0)] * (2 - len(pieces))
        for offset, length in padded:
            args.extend([offset, length])
    return args


def bank_core_groups(device, grid, num_banks: int, placement: str) -> list:
    """Logical (x, y) cores serving each bank, indexed by bank id. "dram_rows" leaves the cores off the
    banks' anchor rows idle; the other placements give every grid core one bank."""
    cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    if placement == "interleave":
        return [cores[bank::num_banks] for bank in range(num_banks)]
    if placement not in ("dram_side", "dram_rows"):
        raise ValueError(f"gen_clone: unknown bank placement {placement!r}")
    # The anchor of a bank is the worker just east of its DRAM endpoint. A grid column belongs to the
    # nearest anchor column at or west of it (wrapping, as NoC0 does), so read data enters it from
    # that DRAM column eastward and write data on NoC1 leaves it westward to the same column.
    endpoint_noc = ttnn.NOC.NOC_0 if BANK_AFFINE_ENDPOINT_NOC == 0 else ttnn.NOC.NOC_1
    anchors = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(device, endpoint_noc)
    if len(anchors) != num_banks:
        raise RuntimeError(f"gen_clone: {len(anchors)} DRAM anchors for {num_banks} banks")
    side_xs = sorted({anchor.x for anchor in anchors})

    def side_of(x):
        west = [side_x for side_x in side_xs if side_x <= x]
        return west[-1] if west else side_xs[-1]

    groups = [[] for _ in range(num_banks)]
    if placement == "dram_rows":
        # Only the cores in each bank's anchor row, from the anchor to the next DRAM column: read data
        # flows east along that row and write data west back along it, so no two banks share a link.
        for bank, anchor in enumerate(anchors):
            groups[bank] = [core for core in cores if core[1] == anchor.y and side_of(core[0]) == anchor.x]
        return groups
    for side_x in side_xs:
        # Row-major side cores cut into contiguous row bands, top to bottom in the order of the
        # banks' endpoint rows, so each bank's cores sit nearest its own endpoint.
        banks = sorted(
            (bank for bank in range(num_banks) if anchors[bank].x == side_x), key=lambda b: (anchors[b].y, b)
        )
        side_cores = [core for core in cores if side_of(core[0]) == side_x]
        start = 0
        for idx, bank in enumerate(banks):
            count = len(side_cores) // len(banks) + (1 if idx < len(side_cores) % len(banks) else 0)
            groups[bank] = side_cores[start : start + count]
            start += count
    return groups


def bank_row_order(device, grid, group) -> list:
    """A bank's row cores, the ones nearest the middle DRAM column (the anchor column inside the grid)
    first. Blackhole p150b: per-tile wall clocks lead there by up to 444 cycles (a semaphore ping-pong
    probe, perf_experiments/stagger_placement), and the westmost columns also start 66-167 cycles late in
    real time; DEVICE KERNEL DURATION reads both, a core's own span neither."""
    endpoint_noc = ttnn.NOC.NOC_0 if BANK_AFFINE_ENDPOINT_NOC == 0 else ttnn.NOC.NOC_1
    anchors = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(device, endpoint_noc)
    interior = [anchor.x for anchor in anchors if 0 < anchor.x < grid.x]
    middle = min(interior) - 0.5 if interior else (grid.x - 1) / 2
    return sorted(group, key=lambda core: (abs(core[0] - middle), core[1], core[0]))


def _row_run_ranges(cores) -> ttnn.CoreRangeSet:
    """The fewest rectangles covering `cores` built from row runs: a run of consecutive x in one row,
    stacked with the same run of the rows directly below it."""
    runs = []
    for y in sorted({y for _, y in cores}):
        xs = sorted(x for x, cy in cores if cy == y)
        start = xs[0]
        for prev, x in zip(xs, xs[1:] + [None]):
            if x != prev + 1:
                runs.append((start, prev, y))
                start = x
    rects = []
    for x0, x1, y in runs:
        above = next((r for r in rects if r[0] == x0 and r[1] == x1 and r[3] == y - 1), None)
        if above is not None:
            above[3] = y
        else:
            rects.append([x0, x1, y, y])
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, x1, y0, y1 in rects]
    )


def _bank_affine_roles(device, grid, tensor_pages: int, num_banks: int):
    """Per-core (core, role, start_page, num_pages) of bank_affine_runs, or None when it cannot run.
    Bank b holds page ids b, b + num_banks, ...; its first min(pages, BANK_AFFINE_CORES_PER_BANK) row
    cores (bank_row_order) each take a contiguous run of them."""
    if not BANK_AFFINE_CORES_PER_BANK:
        return None
    groups = bank_core_groups(device, grid, num_banks, BANK_AFFINE_PLACEMENT)
    bank_pages = [len(range(bank, tensor_pages, num_banks)) for bank in range(num_banks)]
    if any(pages and not group for group, pages in zip(groups, bank_pages)):
        return None
    roles = []
    for bank, (group, pages) in enumerate(zip(groups, bank_pages)):
        cores = bank_row_order(device, grid, group)[: min(pages, BANK_AFFINE_CORES_PER_BANK)]
        run_start = 0
        for idx, (x, y) in enumerate(cores):
            num_pages = pages // len(cores) + (1 if idx < pages % len(cores) else 0)
            roles.append((ttnn.CoreCoord(x, y), "reader+writer", bank + num_banks * run_start, num_pages))
            run_start += num_pages
    return roles


def bank_route_args(roles, block_pages: int, vc_directions, noc_split: str) -> list:
    """Per-role (read_vc, write_vc, other_noc_pages) of bank_affine_runs: a core's VC follows its rank
    among the cores of its row, and other_noc_pages is how many pages of each block the kernel moves on
    its other NoC."""
    if noc_split not in ("none", "alternate", "half"):
        raise ValueError(f"gen_clone: unknown NoC split {noc_split!r}")
    row_xs = {}
    for core, _, _, _ in roles:
        row_xs.setdefault(core.y, []).append(core.x)
    args = []
    for core, _, _, _ in roles:
        rank = sorted(row_xs[core.y]).index(core.x)
        vc = BANK_AFFINE_VC_CYCLE[rank % len(BANK_AFFINE_VC_CYCLE)]
        if noc_split == "alternate":
            other_noc_pages = block_pages if rank % 2 else 0
        elif noc_split == "half":
            other_noc_pages = block_pages // 2
        else:
            other_noc_pages = 0
        args.append(
            (
                vc if "read" in vc_directions else DEFAULT_UNICAST_VC,
                vc if "write" in vc_directions else DEFAULT_UNICAST_VC,
                other_noc_pages,
            )
        )
    return args


def _split_over_cores(cores, tensor_pages: int) -> list:
    """split_work_to_cores(row_wise=True) over an explicit core list (sub_core_grids): the first
    tensor_pages % n cores take one page more, start_page is the running count in list order."""
    num_cores = min(len(cores), tensor_pages)
    base, extra = divmod(tensor_pages, num_cores)
    roles = []
    start_page = 0
    for idx, core in enumerate(cores[:num_cores]):
        num_pages = base + (1 if idx < extra else 0)
        roles.append((core, "reader+writer", start_page, num_pages))
        start_page += num_pages
    return roles


def compute_plan(
    device,
    tensor_pages: int,
    aligned_page_bytes: int,
    geometry=None,
    num_banks: int = 1,
    *,
    out_page_bytes: int | None = None,
    convert: bool = False,
    cores: ttnn.CoreRangeSet | None = None,
    bank_affine: bool = True,
    l1_staged: bool = False,
) -> dict:
    """Work split, block knobs and regime for one (grid, page count, page size, tile geometry, DRAM
    bank count) of the page-copy regimes.

    out_page_bytes: the output's aligned page (default: the input's); the two differ when one side is
    L1 and the other DRAM (alignment) or when `convert` changes the dtype. `convert` stages each page
    twice (input CB, output CB) and walks whole pages. `cores` (sub_core_grids) restricts the flat split
    to those cores. `bank_affine` is False unless both tensors are DRAM interleaved: the bank regimes
    address DRAM bank endpoints."""
    grid = device.compute_with_storage_grid_size()
    out_page_bytes = aligned_page_bytes if out_page_bytes is None else out_page_bytes
    # A converted tile's logical face rows sit at other offsets in the output format: whole pages.
    walk = None if convert else partial_tile_walk(geometry, aligned_page_bytes)
    bank_affine = bank_affine and cores is None and (convert or out_page_bytes == aligned_page_bytes)

    # One CB slot per page: the larger aligned page of the two sides when one CB stages both; an input
    # slot plus an output slot when the compute kernel converts between two CBs.
    if convert:
        reader_slot_bytes, writer_slot_bytes = aligned_page_bytes, out_page_bytes
        staged_page_bytes = aligned_page_bytes + out_page_bytes
    else:
        reader_slot_bytes = writer_slot_bytes = staged_page_bytes = max(aligned_page_bytes, out_page_bytes)
    block_pages_l1_cap = L1_BUDGET_BYTES // (CB_DEPTH_KNOB * staged_page_bytes)
    if block_pages_l1_cap < 1:
        raise RuntimeError(
            f"gen_clone: a page of {staged_page_bytes} B does not fit {CB_DEPTH_KNOB} staging slots "
            f"in the {L1_BUDGET_BYTES} B per-core L1 budget"
        )

    # logical_rows walks consecutive page ids, so it keeps the flat split.
    roles = (
        _bank_affine_roles(device, grid, tensor_pages, num_banks)
        if walk is None and num_banks > 1 and bank_affine
        else None
    )
    if roles is not None:
        regime = REGIME_BANK_AFFINE
        page_stride = num_banks
        bank_endpoint_noc = BANK_AFFINE_ENDPOINT_NOC
        all_cores = _row_run_ranges([(core.x, core.y) for core, _, _, _ in roles])
        core_pages_g1 = core_pages_g2 = None
    elif walk is not None and tensor_pages == 1 and num_banks > 1 and BANK_AFFINE_CORES_PER_BANK and bank_affine:
        # One logical-rows page: the first core of its bank (bank 0), both kernels on the bank's row
        # endpoint.
        regime = REGIME_LOGICAL_ROWS
        page_stride = 1
        bank_endpoint_noc = BANK_AFFINE_ENDPOINT_NOC
        group = bank_core_groups(device, grid, num_banks, BANK_AFFINE_PLACEMENT)[0]
        x, y = bank_row_order(device, grid, group)[0]
        roles = [(ttnn.CoreCoord(x, y), "reader+writer", 0, 1)]
        all_cores = _row_run_ranges([(x, y)])
        core_pages_g1 = core_pages_g2 = None
    else:
        regime = REGIME_LOGICAL_ROWS if walk is not None else REGIME_FLAT
        page_stride = 1
        # NUM_NOCS: each kernel addresses its own NoC's endpoints; fixed so every flat descriptor
        # compiles one binary.
        bank_endpoint_noc = OWN_NOC_ENDPOINTS
        if cores is not None:
            roles = _split_over_cores(ttnn.corerange_to_cores(cores, row_wise=True), tensor_pages)
            all_cores = _row_run_ranges([(core.x, core.y) for core, _, _, _ in roles])
            core_pages_g1, core_pages_g2 = roles[0][3], roles[-1][3]
        else:
            _, all_cores, core_group_1, _, core_pages_g1, core_pages_g2 = ttnn.split_work_to_cores(
                grid, tensor_pages, row_wise=True
            )
            # split_work_to_cores(row_wise=True) hands group 1 the first cores in row-major order and
            # group 2 the rest; start_page is the running page count in that same order.
            num_cores_g1 = core_group_1.num_cores()
            roles = []
            start_page = 0
            for idx, core in enumerate(ttnn.grid_to_cores(all_cores.num_cores(), grid.x, grid.y, True)):
                num_pages = core_pages_g1 if idx < num_cores_g1 else core_pages_g2
                roles.append((core, "reader+writer", start_page, num_pages))
                start_page += num_pages

    covered = sorted(start + page_stride * i for _, _, start, count in roles for i in range(count))
    if covered != list(range(tensor_pages)):
        raise RuntimeError(f"gen_clone: {regime} split does not cover pages 0..{tensor_pages - 1} exactly once")
    core_pages_max = max(count for _, _, _, count in roles)

    blocks_per_core = (
        CONVERT_BLOCKS_PER_CORE_KNOB if convert else (L1_BLOCKS_PER_CORE_KNOB if l1_staged else BLOCKS_PER_CORE_KNOB)
    )
    block_pages = min(-(-core_pages_max // blocks_per_core), block_pages_l1_cap)
    num_blocks_max = -(-core_pages_max // block_pages)
    cb_depth_blocks = min(CB_DEPTH_KNOB, num_blocks_max)

    if regime == REGIME_BANK_AFFINE:
        bank_vc_directions = tuple(BANK_AFFINE_PER_CORE_VC)
        bank_noc_split = BANK_AFFINE_NOC_SPLIT
        route_args = bank_route_args(roles, block_pages, bank_vc_directions, bank_noc_split)
    else:
        bank_vc_directions = ()
        bank_noc_split = "none"
        route_args = [(DEFAULT_UNICAST_VC, DEFAULT_UNICAST_VC, 0)] * len(roles)

    return {
        "regime": regime,
        "partial_tile_walk": walk,
        "page_stride": page_stride,
        "bank_endpoint_noc": bank_endpoint_noc,
        "bank_stagger": FLAT_BANK_STAGGER and page_stride == 1,
        "bank_vc_directions": bank_vc_directions,
        "bank_noc_split": bank_noc_split,
        "route_args": route_args,
        "num_banks": num_banks,
        "grid": (grid.x, grid.y),
        "num_cores": len(roles),
        "core_ranges": all_cores,
        "core_pages_g1": core_pages_g1,
        "core_pages_g2": core_pages_g2,
        "core_pages_max": core_pages_max,
        "core_pages_min": min(count for _, _, _, count in roles),
        "block_pages": block_pages,
        "cb_depth_blocks": cb_depth_blocks,
        "num_blocks_max": num_blocks_max,
        "roles": roles,
        "tensor_pages": tensor_pages,
        "aligned_page_bytes": aligned_page_bytes,
        "out_page_bytes": out_page_bytes,
        "reader_slot_bytes": reader_slot_bytes,
        "writer_slot_bytes": writer_slot_bytes,
        "convert": convert,
        "zone_build": zone_build(),
    }


def stagger_rotate(core_idx: int, start_page: int, num_pages: int, num_banks: int) -> int:
    """Pages core `core_idx` skips before its rotated walk starts: its first page then lies in bank
    core_idx mod num_banks (page p is in bank p mod num_banks), or as near as a short range allows."""
    return (core_idx - start_page) % num_banks % num_pages


# Output dtypes whose packer reads a float DEST value; the integer dtypes take DEST's bits as they are.
FLOAT_DTYPES = (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)


def convert_compute_config(input_dtype, fp32_dest_acc_en: bool, output_dtype=None) -> ttnn.ComputeConfigDescriptor:
    """Compute config of the dtype-conversion kernel. A float32 input converted to a float dtype unpacks
    straight to a float32 DEST (UnpackToDestFp32), so the only rounding is the packer's into the output
    format. Into an integer dtype it goes through the unpacker's source register as ttnn.clone does
    (measured bit for bit: float32 -> int32 under a float32 DEST keeps the source register's 19 bits)."""
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32_dest_acc_en)
    if fp32_dest_acc_en and input_dtype == ttnn.float32 and (output_dtype is None or output_dtype in FLOAT_DTYPES):
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_PAGE_STAGING] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
    return config


# Length of ComputeConfigDescriptor.unpack_to_dest_mode: one entry per circular buffer id.
NUM_CIRCULAR_BUFFERS = 64


def _convert_kernel(core_ranges, rt_args, fp32_dest_acc_en: bool, input_dtype, output_dtype) -> ttnn.KernelDescriptor:
    return ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_clone_convert.cpp"),
        core_ranges=core_ranges,
        compile_time_args=[CB_PAGE_STAGING, CB_CONVERT_OUT],
        runtime_args=rt_args,
        config=convert_compute_config(input_dtype, fp32_dest_acc_en, output_dtype),
    )


def create_program_descriptor(
    input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor, plan: dict, fp32_dest_acc_en: bool = False
) -> ttnn.ProgramDescriptor:
    """Descriptor for a page-copy `plan`. Buffer addresses sit in common RT args, slot 0 of each kernel,
    so a cached descriptor is reused by patching two values (see patch_addresses).

    Same dtype: reader -> cb_page_staging -> writer, one slot per page of max(input, output) aligned
    page. plan["convert"]: reader -> cb_page_staging (input format) -> compute -> CB_CONVERT_OUT (output
    format) -> writer, both CBs of the same block geometry."""
    all_cores = plan["core_ranges"]
    block_pages = plan["block_pages"]
    convert = plan["convert"]
    reader_slot_bytes = plan["reader_slot_bytes"]
    writer_slot_bytes = plan["writer_slot_bytes"]

    cbs = [
        ttnn.CBDescriptor(
            total_size=plan["cb_depth_blocks"] * block_pages * reader_slot_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=CB_PAGE_STAGING,
                    data_format=input_tensor.dtype,
                    page_size=reader_slot_bytes,
                )
            ],
        )
    ]
    if convert:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan["cb_depth_blocks"] * block_pages * writer_slot_bytes,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_CONVERT_OUT,
                        data_format=output_tensor.dtype,
                        page_size=writer_slot_bytes,
                    )
                ],
            )
        )

    input_accessor_args = ttnn.TensorAccessorArgs(input_tensor)
    output_accessor_args = ttnn.TensorAccessorArgs(output_tensor)
    # Common RT slot 0 holds the buffer address; interleaved and sharded accessors carry no common RT
    # args (all compile time).
    if len(input_accessor_args.get_common_runtime_args()) or len(output_accessor_args.get_common_runtime_args()):
        raise RuntimeError("gen_clone: TensorAccessorArgs unexpectedly carry common runtime args")

    walk = plan["partial_tile_walk"]
    shared_ct_args = [
        block_pages,
        int(walk is not None),
        plan["page_stride"],
        plan["bank_endpoint_noc"],
        int(plan["bank_stagger"]),
        int(plan["bank_noc_split"] != "none"),
    ]
    # CT arg 0 is the kernel's CB, 7 per_core_vc (per direction), 8 the CB slot stride; the walk table
    # follows.
    reader_ct_args = (
        [CB_PAGE_STAGING]
        + shared_ct_args
        + [int("read" in plan["bank_vc_directions"]), reader_slot_bytes]
        + _walk_ct_args(walk)
        + list(input_accessor_args.get_compile_time_args())
    )
    writer_ct_args = (
        [CB_CONVERT_OUT if convert else CB_PAGE_STAGING]
        + shared_ct_args
        + [int("write" in plan["bank_vc_directions"]), writer_slot_bytes]
        + _walk_ct_args(walk)
        + list(output_accessor_args.get_compile_time_args())
    )

    defines = [(ZONE_BUILD_DEFINE, "1")] if plan["zone_build"] else []

    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    compute_rt_args = ttnn.RuntimeArgs()
    for idx, ((core, _, start_page, num_pages), (read_vc, write_vc, other_noc_pages)) in enumerate(
        zip(plan["roles"], plan["route_args"])
    ):
        rotate = stagger_rotate(idx, start_page, num_pages, plan["num_banks"]) if plan["bank_stagger"] else 0
        reader_rt_args[core.x][core.y] = [start_page, num_pages, rotate, read_vc, other_noc_pages]
        writer_rt_args[core.x][core.y] = [start_page, num_pages, rotate, write_vc, other_noc_pages]
        # The reader pushes (and the writer pops) whole blocks of block_pages, the last one included.
        compute_rt_args[core.x][core.y] = [-(-num_pages // block_pages) * block_pages]

    if plan["bank_noc_split"] == "none":
        reader_config = ttnn.ReaderConfigDescriptor()
        writer_config = ttnn.WriterConfigDescriptor()
    else:
        # Same RISC and default NoC as the reader/writer configs; dynamic mode lets each also issue on
        # the other NoC.
        reader_config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
        )
        writer_config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
        )

    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_clone_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        defines=defines,
        runtime_args=reader_rt_args,
        common_runtime_args=[input_tensor.buffer_address()],
        config=reader_config,
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_clone_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        defines=defines,
        runtime_args=writer_rt_args,
        common_runtime_args=[output_tensor.buffer_address()],
        config=writer_config,
    )
    kernels = [reader_kernel, writer_kernel]
    if convert:
        kernels.append(
            _convert_kernel(all_cores, compute_rt_args, fp32_dest_acc_en, input_tensor.dtype, output_tensor.dtype)
        )

    # List order is READER_KERNEL_IDX, WRITER_KERNEL_IDX[, compute].
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def local_shard_bytes(tensor: ttnn.Tensor) -> int:
    """Bytes of one core's shard of a sharded tensor (its bank: whole shard, padding included)."""
    return ttnn.cb_descriptor_from_sharded_tensor(CB_PAGE_STAGING, tensor).total_size


def _local_shard_cbs(input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor) -> list:
    return [
        ttnn.cb_descriptor_from_sharded_tensor(CB_PAGE_STAGING, input_tensor),
        ttnn.cb_descriptor_from_sharded_tensor(CB_CONVERT_OUT, output_tensor),
    ]


def create_local_shard_descriptor(
    input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor, convert: bool, fp32_dest_acc_en: bool = False
) -> ttnn.ProgramDescriptor:
    """Regime local_shard: input and output share a shard spec (same grid, shard shape, orientation),
    so each shard-grid core clones its own resident shard in place.

    Same dtype: gen_clone_shard.cpp (SHARD_COPY) on both data movement RISCs, each moving half of the
    shard bytes over its own NoC, addresses in common RT args (patch_addresses). Conversion: CBs backed
    on both shards (zero copy); SHARD_PUSH publishes the input shard's tiles, the compute kernel packs
    them into the output shard."""
    core_ranges = input_tensor.memory_config().shard_spec.grid
    in_shard_bytes = local_shard_bytes(input_tensor)
    if not convert:
        page_bytes = input_tensor.buffer_aligned_page_size()
        shard_pages = in_shard_bytes // page_bytes
        # The reader half ends on a page boundary; the writer takes the rest.
        first_bytes = (shard_pages - shard_pages // 2) * page_bytes
        halves = [(0, first_bytes), (first_bytes, in_shard_bytes - first_bytes)]
        kernels = []
        for (offset, length), config in zip(halves, (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "gen_clone_shard.cpp"),
                    core_ranges=core_ranges,
                    # Three CT args in every mode: the discarded branch still names CT args 1 and 2.
                    compile_time_args=[SHARD_COPY, CB_PAGE_STAGING, 0],
                    common_runtime_args=[
                        input_tensor.buffer_address(),
                        output_tensor.buffer_address(),
                        offset,
                        length,
                    ],
                    config=config,
                )
            )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])

    shard_tiles = in_shard_bytes // input_tensor.buffer_aligned_page_size()
    if local_shard_bytes(output_tensor) != shard_tiles * output_tensor.buffer_aligned_page_size():
        raise RuntimeError("gen_clone: input and output shards hold different tile counts")
    push_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_clone_shard.cpp"),
        core_ranges=core_ranges,
        compile_time_args=[SHARD_PUSH, CB_PAGE_STAGING, shard_tiles],
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute_rt_args = ttnn.RuntimeArgs()
    for core in ttnn.corerange_to_cores(core_ranges):
        compute_rt_args[core.x][core.y] = [shard_tiles]
    compute_kernel = _convert_kernel(
        core_ranges, compute_rt_args, fp32_dest_acc_en, input_tensor.dtype, output_tensor.dtype
    )
    return ttnn.ProgramDescriptor(
        kernels=[push_kernel, compute_kernel], semaphores=[], cbs=_local_shard_cbs(input_tensor, output_tensor)
    )


def patch_local_shard(
    descriptor: ttnn.ProgramDescriptor, input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor, convert: bool
) -> None:
    """Point a cached local_shard descriptor at this call's shards, in place."""
    if convert:
        descriptor.cbs = _local_shard_cbs(input_tensor, output_tensor)
        return
    for kernel in descriptor.kernels:
        kernel.common_runtime_args[0] = input_tensor.buffer_address()
        kernel.common_runtime_args[1] = output_tensor.buffer_address()


def patch_addresses(descriptor: ttnn.ProgramDescriptor, input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor) -> None:
    """Write this call's buffer addresses into a cached descriptor, in place."""
    kernels = descriptor.kernels
    kernels[READER_KERNEL_IDX].common_runtime_args[0] = input_tensor.buffer_address()
    kernels[WRITER_KERNEL_IDX].common_runtime_args[0] = output_tensor.buffer_address()
