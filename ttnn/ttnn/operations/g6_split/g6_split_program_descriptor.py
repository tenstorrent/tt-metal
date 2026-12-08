# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_split — ProgramDescriptor.

One program, two data-movement kernels, one CB (no compute kernel — op_design.md):

    reader (NCRISC/NoC0): x pages [p_begin, p_begin+n) -> cb_page_stage, block_tiles per push
    writer (BRISC/NoC1):  cb_page_stage -> out_k page q, decoded by a carry cursor

Work split: contiguous flat-page ranges over the full compute grid
(``ttnn.split_work_to_cores(grid, P, row_wise=True)``).

Blocking knobs (single source of truth, see ``_plan``):
    BLOCK_TILES      pages per CB push / read barrier / write flush (clamped to the
                     largest per-core assignment)
    CB_DEPTH_BLOCKS  blocks in flight in cb_page_stage (2 = double buffer)

Buffer addresses live only in common runtime args (reader: [x_addr], writer:
[piece_addr_0 .. piece_addr_{K-1}]) so a cached descriptor is refreshed by patching
K+1 words.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- Blocking knobs (host constants; the effective values are computed once in _plan) ---
BLOCK_TILES = 16
CB_DEPTH_BLOCKS = 2
BANK_AFFINE = False  # True: walk x pages bank class by bank class (stride = #DRAM banks), coalescing in-bank runs
READ_TRIDS = 0  # 0 = one drain-all read barrier per block; >= 2 = trid sliding window of that depth
WRITE_TRIDS = 0  # 0 = one writes-flushed per block; >= 2 = write-trid sliding window of that depth
MIN_PAGES_PER_CORE = 1  # fewest pages a core is given (small tensors use fewer cores); 1 = full grid

# --- Mechanism caps ---
MAX_PIECES = 256  # piece base addresses travel as writer common RT args
L1_BUDGET_BYTES = 1347776
PERMUTE_CB_BUDGET_BYTES = 256 * 1024  # cap on the permute CB ring (wide ROW_MAJOR pages)
PERMUTE_MAX_PAGE_BYTES = 64 * 1024  # wider ROW_MAJOR pages go through the gather regime

CB_PAGE_STAGE = 0  # x tile pages staged between the reader and the writer


def kernel_defines():
    """Per-stage device zones (kernels/g6_split_zones.hpp): on only with G6_SPLIT_ZONES=1."""
    return [("G6_SPLIT_ZONES", "1")] if os.environ.get("G6_SPLIT_ZONES") == "1" else []


def geometry(shape, split_size, d):
    """Tile-page geometry of a rank-4 TILE split with an int split_size (Phase 0 helper, kept for
    plan() / benches). Returns dict with A, P, outer, A_d, inner, T, K, lt_last."""
    n0, n1, n2, n3 = (int(v) for v in shape)
    A = (n0, n1, math.ceil(n2 / 32), math.ceil(n3 / 32))
    P = A[0] * A[1] * A[2] * A[3]
    A_d = A[d]
    inner = 1
    for v in A[d + 1 :]:
        inner *= v
    outer = P // (A_d * inner)
    T = split_size if d < 2 else split_size // 32
    N_d = int(shape[d])
    K = max(math.ceil(N_d / split_size), 1)
    lt_last = A_d - (K - 1) * T
    return {"A": A, "P": P, "outer": outer, "A_d": A_d, "inner": inner, "T": T, "K": K, "lt_last": lt_last}


def effective_cb_depth_blocks():
    """CB ring depth in blocks: room for the reader's trid window plus the writer's."""
    if not (READ_TRIDS or WRITE_TRIDS):
        return CB_DEPTH_BLOCKS
    return max(CB_DEPTH_BLOCKS, max(READ_TRIDS, 1) + max(WRITE_TRIDS, 1))


def walk_start_page(t, P, stride):
    """Input page at position t of the walk that visits bank class 0, 1, ... (stride S).

    Class b holds pages b, b+S, b+2S, ... < P, i.e. ceil((P - b) / S) pages. S = 1 is the
    plain contiguous order (page t).
    """
    b = 0
    while True:
        n_b = (P - b + stride - 1) // stride
        if t < n_b:
            return b + t * stride
        t -= n_b
        b += 1


def plan_work(P, grid, num_dram_banks=1):
    """Work distribution + effective block knobs. Single source of truth for every knob."""
    max_cores = max(1, min(grid.x * grid.y, P // max(1, MIN_PAGES_PER_CORE)))
    if max_cores < grid.x * grid.y:
        sub = ttnn.num_cores_to_corerangeset(max_cores, grid, True)
        (num_cores, all_cores, group_1, group_2, pages_g1, pages_g2) = ttnn.split_work_to_cores(sub, P, row_wise=True)
    else:
        (num_cores, all_cores, group_1, group_2, pages_g1, pages_g2) = ttnn.split_work_to_cores(grid, P, row_wise=True)
    max_pages_per_core = max(pages_g1, pages_g2)
    block_tiles = max(1, min(BLOCK_TILES, max_pages_per_core))
    read_trids = READ_TRIDS
    cb_depth_blocks = effective_cb_depth_blocks()
    return {
        "num_cores": num_cores,
        "all_cores": all_cores,
        "group_1": group_1,
        "group_2": group_2,
        "pages_g1": pages_g1,
        "pages_g2": pages_g2,
        "max_pages_per_core": max_pages_per_core,
        "block_tiles": block_tiles,
        "cb_depth_blocks": cb_depth_blocks,
        "read_trids": read_trids,
        "write_trids": WRITE_TRIDS,
        "bank_stride": num_dram_banks if BANK_AFFINE else 1,
    }


def l1_footprint_bytes(block_tiles, cb_depth_blocks, page_size):
    return cb_depth_blocks * block_tiles * page_size


# ---------------------------------------------------------------------------
# Piece table + accessor groups (layout mirrors kernels/g6_split_pieces.hpp)
# ---------------------------------------------------------------------------

PIECE_ACC_GROUPS = 4  # kernels/g6_split_pieces.hpp
MAX_COMMON_RT_ARGS = 330  # < max_runtime_args (341), leaves room for per-core args


def accessor_groups(pieces):
    """Group pieces whose TensorAccessorArgs differ only in the aligned page size (CT word 1).

    Returns (group_of_piece, flat CT args of PIECE_ACC_GROUPS arg sets, num_groups)."""
    keys, sets, gid = [], [], []
    for p in pieces:
        ct = list(ttnn.TensorAccessorArgs(p).get_compile_time_args())
        key = tuple(ct[:1] + ct[2:])
        if key not in keys:
            keys.append(key)
            sets.append(ct)
        gid.append(keys.index(key))
    if len(sets) > PIECE_ACC_GROUPS:
        raise RuntimeError(
            f"g6_split: {len(sets)} distinct output tensor specs; at most {PIECE_ACC_GROUPS} are supported per call"
        )
    flat = []
    for i in range(PIECE_ACC_GROUPS):
        flat += sets[min(i, len(sets) - 1)]
    return gid, flat, len(sets)


def piece_table(lens, groups, apszs, extra_head=0):
    """CT block (8 words) + static tail of the common RT args (after the K addresses).

    extra_head = number of common RT args before the addresses (the gather kernel puts x first)."""
    K = len(lens)
    compact = all(lens[k] == lens[0] and groups[k] == groups[0] and apszs[k] == apszs[0] for k in range(K - 1))
    if compact:
        if extra_head + K > MAX_COMMON_RT_ARGS:
            raise RuntimeError(f"g6_split: {K} pieces exceed the runtime-argument budget ({MAX_COMMON_RT_ARGS})")
        ct = [K, 0, lens[0], lens[-1], groups[0], groups[-1], apszs[0], apszs[-1]]
        return ct, []
    if extra_head + 3 * K > MAX_COMMON_RT_ARGS:
        raise RuntimeError(
            f"g6_split: {K} pieces of unequal size exceed the runtime-argument budget ({MAX_COMMON_RT_ARGS})"
        )
    for L in lens:
        assert L < (1 << 28), "piece length overflows the table encoding"
    tail = [L | (g << 28) for L, g in zip(lens, groups)] + list(apszs)
    return [K, 1, 0, 0, 0, 0, 0, 0], tail


class CachedProgram:
    """Shape-only parts of the program; buffer addresses are patched on every call.

    kernels: list of (KernelDescriptor, head_fn, tail) — common RT args are rebuilt as
    head_fn(input_tensor) + [piece addresses] + tail (or just head_fn for kernels without
    a piece table, tail=None)."""

    def __init__(self, kernels, cbs, K):
        self.kernels = kernels
        self.cbs = cbs
        self.K = K

    def descriptor(self, input_tensor, pieces):
        assert len(pieces) == self.K
        addrs = [p.buffer_address() for p in pieces]
        x_addr = input_tensor.buffer_address()
        for kd, role, tail in self.kernels:
            if role == "reader":
                kd.common_runtime_args = [x_addr]
            elif role == "writer":
                kd.common_runtime_args = addrs + tail
            else:  # gather
                kd.common_runtime_args = [x_addr] + addrs + tail
        return ttnn.ProgramDescriptor(
            kernels=[kd for kd, _, _ in self.kernels],
            semaphores=[],
            cbs=self.cbs,
        )


# ---------------------------------------------------------------------------
# Regime A — page permutation (every output page is one whole input page)
# ---------------------------------------------------------------------------


def page_grid(tensor):
    """Page grid of a tensor in TensorAccessor page-id order (row-major).

    TILE: padded dims[:-2] + [Ht, Wt] (rank-1 promoted to [1, W]); ROW_MAJOR: dims[:-1] + [pages per row]."""
    shape = [int(v) for v in tensor.padded_shape]
    if tensor.layout == ttnn.TILE_LAYOUT:
        if len(shape) == 1:
            shape = [1] + shape
        return shape[:-2] + [math.ceil(shape[-2] / 32), math.ceil(shape[-1] / 32)]
    return shape[:-1] + [math.ceil(shape[-1] / rm_page_width(tensor))]


def rm_page_width(tensor):
    """Elements per page of a ROW_MAJOR tensor (whole row unless width/block sharded)."""
    W = int(tensor.padded_shape[-1])
    mc = tensor.memory_config()
    if mc.is_sharded() and mc.memory_layout in (
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ):
        if mc.shard_spec is not None:
            return min(int(mc.shard_spec.shape[1]), W) if W else int(mc.shard_spec.shape[1])
        return max(1, tensor.buffer_page_size() // max(1, tensor.element_size()))
    return max(W, 1)


def build_program_permute(input_tensor, pieces, page_lens, dg) -> CachedProgram:
    """page_lens[k] = pages of piece k along page-grid dim dg."""
    device = input_tensor.device()
    pg = page_grid(input_tensor)
    P = math.prod(pg)
    A_d = pg[dg]
    inner = math.prod(pg[dg + 1 :])
    assert sum(page_lens) == A_d, f"piece page lengths {page_lens} do not cover {A_d}"
    grid = device.compute_with_storage_grid_size()
    is_tile = input_tensor.layout == ttnn.TILE_LAYOUT
    bank_affine = BANK_AFFINE and is_tile
    work = plan_work(P, grid, ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks if bank_affine else 1)
    bank_stride = work["bank_stride"] if bank_affine else 1

    in_apsz = input_tensor.buffer_aligned_page_size()
    page_bytes = input_tensor.buffer_page_size()
    cb_depth_blocks = work["cb_depth_blocks"]
    # Wide ROW_MAJOR pages: shrink the block so the CB ring stays inside the permute budget.
    block_tiles = max(1, min(work["block_tiles"], PERMUTE_CB_BUDGET_BYTES // (cb_depth_blocks * in_apsz)))
    all_cores = work["all_cores"]

    cb_page_stage = ttnn.CBDescriptor(
        total_size=cb_depth_blocks * block_tiles * in_apsz,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_PAGE_STAGE,
                data_format=input_tensor.dtype,
                page_size=in_apsz,
            )
        ],
    )

    num_cores = work["num_cores"]
    n_g1 = work["group_1"].num_cores()
    cores = ttnn.grid_to_cores(num_cores, grid.x, grid.y, True)
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    order = sorted(range(num_cores), key=lambda c: (c % bank_stride, c // bank_stride))
    t_begin = 0
    for j, idx in enumerate(order):
        core = cores[idx]
        n = work["pages_g1"] if j < n_g1 else work["pages_g2"]
        p_begin = walk_start_page(t_begin, P, bank_stride)
        reader_rt[core.x][core.y] = [p_begin, n]
        writer_rt[core.x][core.y] = [p_begin, n]
        t_begin += n
    assert t_begin == P, f"work split covers {t_begin} of {P} pages"

    reader_ct = [CB_PAGE_STAGE, block_tiles, work["read_trids"], cb_depth_blocks, bank_stride, P]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    gid, acc_ct, num_groups = accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    for p in pieces:
        assert p.buffer_page_size() == page_bytes, "permute pieces must share x's page size"
    table_ct, table_tail = piece_table(list(page_lens), gid, apszs)
    writer_ct = [
        CB_PAGE_STAGE,
        block_tiles,
        A_d,
        inner,
        page_bytes,
        bank_stride,
        P,
        work["write_trids"],
        cb_depth_blocks,
        num_groups,
        in_apsz,
    ]
    writer_ct += table_ct
    writer_ct += acc_ct

    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_split_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        defines=kernel_defines(),
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_split_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        defines=kernel_defines(),
        runtime_args=writer_rt,
        common_runtime_args=[0] * (len(pieces) + len(table_tail)),
        config=ttnn.WriterConfigDescriptor(),
    )
    return CachedProgram(
        [(reader_kernel, "reader", None), (writer_kernel, "writer", table_tail)], [cb_page_stage], len(pieces)
    )


# ---------------------------------------------------------------------------
# Regime A, x in L1 — source-owner copy (Perf 1)
# ---------------------------------------------------------------------------

OWNER_MAX_RT_WORDS = 300  # per-core + common runtime words must stay below max_runtime_args (341)


def l1_page_owners(tensor):
    """{page index: ((core x, core y), offset of the page from the buffer base)} for an L1 tensor.

    Taken from the allocator's own page table (every L1 layout: interleaved, height / width /
    block / ND sharded). Offsets from the base are a property of the spec, so the result stays
    valid for every later buffer of a cached program."""
    addr = tensor.buffer_address()
    out = {}
    for pg in ttnn._ttnn.reports.get_buffer_pages(tensor.device()):
        if pg.address == addr:
            out[int(pg.page_index)] = ((int(pg.core_x), int(pg.core_y)), int(pg.page_address) - addr)
    return out


def _owner_runs(pages, apsz):
    """Sorted [(p, off)] of one RISC -> [(p0, pstride, n, off0)] (local L1 stride = apsz)."""
    runs = []
    for p, off in pages:
        if runs:
            p0, st, n, o0 = runs[-1]
            if n == 1 and p > p0 and off == o0 + apsz:
                runs[-1] = (p0, p - p0, 2, o0)
                continue
            if n > 1 and p == p0 + n * st and off == o0 + n * apsz:
                runs[-1] = (p0, st, n + 1, o0)
                continue
        runs.append((p, 1, 1, off))
    return runs


def build_program_owner(input_tensor, pieces, page_lens, dg):
    """Source-owner copy for an L1 x (kernels/g6_split_owner.cpp), or None where it cannot run.

    Each x page is NoC-written to its piece page by the core whose L1 holds it; the core's
    pages are split between BRISC (NoC1, larger half; one-page cores) and NCRISC (NoC0).
    None (caller falls back to the reader/writer path): x not in L1 (no owner core), or a
    core's run table does not fit the runtime-argument budget."""
    if input_tensor.memory_config().buffer_type != ttnn.BufferType.L1:
        return None
    pg = page_grid(input_tensor)
    P = math.prod(pg)
    A_d = pg[dg]
    inner = math.prod(pg[dg + 1 :])
    assert sum(page_lens) == A_d, f"piece page lengths {page_lens} do not cover {A_d}"
    apsz = input_tensor.buffer_aligned_page_size()
    page_bytes = input_tensor.buffer_page_size()
    for p in pieces:
        assert p.buffer_page_size() == page_bytes, "permute pieces must share x's page size"

    owners = l1_page_owners(input_tensor)
    assert len(owners) == P, f"L1 page table has {len(owners)} of {P} x pages"
    per_core = {}
    for p in range(P):
        core, off = owners[p]
        per_core.setdefault(core, []).append((p, off))

    gid, acc_ct, num_groups = accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    table_ct, table_tail = piece_table(list(page_lens), gid, apszs, extra_head=1)
    common_words = 1 + len(pieces) + len(table_tail)

    assign = {"brisc": {}, "ncrisc": {}}
    for core, pages in per_core.items():
        h = (len(pages) + 1) // 2
        assign["brisc"][core] = _owner_runs(pages[:h], apsz)
        if pages[h:]:
            assign["ncrisc"][core] = _owner_runs(pages[h:], apsz)
    for cores in assign.values():
        for runs in cores.values():
            if 1 + 4 * len(runs) + common_words > OWNER_MAX_RT_WORDS:
                return None

    ct = [A_d, inner, page_bytes, num_groups, apsz, 0] + table_ct + acc_ct
    kernels = []
    for risc, config in (("brisc", ttnn.WriterConfigDescriptor()), ("ncrisc", ttnn.ReaderConfigDescriptor())):
        cores = assign[risc]
        if not cores:
            continue
        rt = ttnn.RuntimeArgs()
        for (cx, cy), runs in cores.items():
            rt[cx][cy] = [len(runs)] + [w for run in runs for w in run]
        kd = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_split_owner.cpp"),
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores]),
            compile_time_args=ct,
            defines=kernel_defines(),
            runtime_args=rt,
            common_runtime_args=[0] * common_words,
            config=config,
        )
        kernels.append((kd, "gather", table_tail))  # common RT layout: [x_addr] + addrs + tail
    return CachedProgram(kernels, [], len(pieces))


# ---------------------------------------------------------------------------
# Regime B — gather (output pages assembled from parts of input pages)
# ---------------------------------------------------------------------------

GATHER_STAGE_BYTES_RM = 8192  # one RM stage buffer (a chunk of an output row); two per instance
GATHER_SCRATCH_BYTES_RM = 8192 + 32 * 64  # misaligned-read staging (copied into the stage by the RISC)
GATHER_META_BYTES_RM = 2048  # per descriptor table (kernel: meta_bytes); two tables per instance
CB_GATHER = (0, 1)  # one scratch CB per instance (NCRISC, BRISC)

_BFP_FMT = {}


def _in_fmt(dtype):
    if dtype == ttnn.bfloat8_b:
        return 1
    if dtype == ttnn.bfloat4_b:
        return 2
    return 0


def build_program_gather(input_tensor, pieces, lens, d) -> CachedProgram:
    """lens[k] = elements of piece k along logical dim d (d normalised, rank >= 1)."""
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    shape = [int(v) for v in input_tensor.shape]
    rank = len(shape)
    is_tile = input_tensor.layout == ttnn.TILE_LAYOUT
    split_is_last = 1 if d == rank - 1 else 0
    in_fmt = _in_fmt(input_tensor.dtype) if is_tile else 0
    es = 2 if in_fmt else input_tensor.element_size()

    gid, acc_ct, num_groups = accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    table_ct, table_tail = piece_table(list(lens), gid, apszs, extra_head=1)

    if is_tile:
        pg = page_grid(input_tensor)
        Ht_in, Wt_in = pg[-2], pg[-1]
        outer = math.prod(pg[:-2])
        split_is_h = 0 if split_is_last else 1
        assert split_is_last or d == rank - 2, "TILE gather handles cuts along H or W only"
        in_tile = input_tensor.buffer_aligned_page_size()
        out_tile = max(apszs)
        scratch_bytes = 2 * in_tile
        stage_bytes = max(out_tile, in_tile)
        geo = [outer, Ht_in, Wt_in, in_tile, split_is_h, 0, 0, 0, 0, 0, 0]
        total = 0
        for L in lens:
            lt = math.ceil(L / 32)
            total += outer * (Ht_in * lt if split_is_last else lt * Wt_in)
    else:
        W_in = int(input_tensor.padded_shape[-1])
        pw_in = rm_page_width(input_tensor)
        ppr_in = math.ceil(W_in / pw_in) if W_in else 1
        if split_is_last:
            outer = math.prod(shape[:-1])
            N_d, inner_rows = 1, 1
        else:
            outer = math.prod(shape[:d])
            N_d = shape[d]
            inner_rows = math.prod(shape[d + 1 : -1])
        pw_groups = [0] * PIECE_ACC_GROUPS
        first_of_group = {}
        for k, g in enumerate(gid):
            first_of_group.setdefault(g, pieces[k])
        for g, p in first_of_group.items():
            mc = p.memory_config()
            if mc.is_sharded() and mc.memory_layout in (
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ):
                pw_groups[g] = rm_page_width(p)
        scratch_bytes = GATHER_SCRATCH_BYTES_RM
        stage_bytes = GATHER_STAGE_BYTES_RM
        geo = [outer, N_d, inner_rows, W_in, pw_in, ppr_in, input_tensor.buffer_aligned_page_size()] + pw_groups
        total = 0
        for k, L in enumerate(lens):
            width = L if split_is_last else W_in
            rows = outer if split_is_last else outer * L * inner_rows
            pw = pw_groups[gid[k]]
            pw = width if (pw == 0 or pw > width) else pw
            total += rows * max(1, math.ceil(width / pw))

    (num_cores, all_cores, group_1, group_2, n_g1, n_g2) = ttnn.split_work_to_cores(grid, total, row_wise=True)
    cores = ttnn.grid_to_cores(num_cores, grid.x, grid.y, True)
    n_cores_g1 = group_1.num_cores()
    rt = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
    g = 0
    for j, core in enumerate(cores):
        n = n_g1 if j < n_cores_g1 else n_g2
        half = (n + 1) // 2
        rt[0][core.x][core.y] = [g, half]
        rt[1][core.x][core.y] = [g + half, n - half]
        g += n
    assert g == total, f"gather split covers {g} of {total} pages"

    cb_bytes = (
        64 + scratch_bytes + 2 * stage_bytes + (0 if is_tile else 2 * GATHER_META_BYTES_RM)
    )  # 64: base alignment slack
    cbs = [
        ttnn.CBDescriptor(
            total_size=cb_bytes,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.uint8, page_size=cb_bytes)],
        )
        for cb in CB_GATHER
    ]
    kernels = []
    for inst, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        ct = [CB_GATHER[inst], 0 if is_tile else 1, in_fmt, es, scratch_bytes, stage_bytes, num_groups, split_is_last]
        ct += geo
        assert len(ct) == 19, len(ct)
        ct += table_ct
        ct += list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
        ct += acc_ct
        kd = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_split_gather.cpp"),
            core_ranges=all_cores,
            compile_time_args=ct,
            defines=kernel_defines(),
            runtime_args=rt[inst],
            common_runtime_args=[0] * (1 + len(pieces) + len(table_tail)),
            config=config,
        )
        kernels.append((kd, "gather", table_tail))
    return CachedProgram(kernels, cbs, len(pieces))
