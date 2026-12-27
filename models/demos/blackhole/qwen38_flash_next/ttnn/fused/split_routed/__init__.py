# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``split_routed``: the fused MoE half for one decode row as ONE program per chip: router, top-10, shared expert,
routed experts and the gated combine, from the gathered hidden row to this chip's partial of the MoE output.

Every chip holds a quarter of every expert in the bank-blocked split BF4 layout (``bf4.split_local_shape``) and the whole
router (bank-blocked BF8, replicated), so each chip routes for itself.
- Router (kernels/router_*.h): 64 helpers (x 0-7, y 0-7) each multiply a K quarter of the hidden row
  by one 32-expert column of the router (BF8) at HiFi4; 8 scan cores (x 0-7, y 9) sum the quarters and keep their top-10 of
  64; the leader (0, 9) merges, takes the softmax over the 10 logits and multicasts the router record (ids, fp32
  weights) into L1 on the expert rectangle.
- Routed experts: on the 10 x 8 rectangle, gate/up core g < 50 (slot g // 5, column g % 5) reads its slot's gate and up
  column as eight bank runs and computes h = silu(x Wg) * (x Wu) * w_slot for one 32-column tile; down core m (all 80)
  reads the ten slots' 5-tile runs of output column m, pulls the h rows once the aggregator (10, 0) has counted them,
  and writes column m of the chip's partial.
- Shared expert (row 8, BF8, weights prefetched from program start): its sigmoid-gated rows join the down cores'
  accumulation, so the output is the routed partial plus the gated shared partial.
The four chips' partials are summed by the half's reduce-scatter. Tier 2 (K-split accumulation).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn

from .. import program as fp
from ...bf4 import SPLIT_RUN_TILES, bank_block_down, split_runs_per_bank

NAME = "split_routed"
HIDDEN = 2560
RECT = (10, 8)  # expert rectangle (x, y)
AGG = (10, 0)
GU_CORES = 50
SHARED = (6, 8)  # shared expert cores (0..5, 8): five column pairs and the scalar gate
SCAN = (8, 9)  # router scan cores (0..7, 9); the leader is (0, 9)
ROUTER_COLUMNS = 16  # 512 experts / 32
CB_X, CB_W, CB_GU, CB_SC, CB_H, CB_HALL, CB_WD, CB_WS, CB_WDS, CB_SCRATCH, CB_REC, CB_ACC, CB_CTL = range(13)
ROWS_MAX = 8  # decode rows per program (MTP verify k + 1 <= 5, batches <= 8)
ROUNDS_MAX = ROWS_MAX  # union rounds of 10 slots: at most 10 * ROWS_MAX distinct experts
CB_OUT = 16
CB_RW, CB_RP, CB_PART, CB_LOG, CB_CAND, CB_TOP, CB_SHIFT, CB_EXPS, CB_RECIP, CB_WTS, CB_SCALER = range(17, 28)
SHORT_ROWS = 4  # rows of the tiles in the staged form (row_ccl's packed rows)
ROUTER_RUN_BYTES = SPLIT_RUN_TILES * 1088  # a router helper's run of BF8 tiles
CB_STAMP = 29  # 64 B: the reader's and the writer's stage stamps (kernels/stamps.h)
CB_SCAN = 30  # split scan: the writer's column-1 lists (kernels/router_phase.h)
SEM_SCAN_OPEN, SEM_SCAN_DONE = 12, 13  # split scan local flags (kernels/router_phase.h)
SEM_READY, SEM_GO, SEM_SIG, SEM_PARTIALS, SEM_LISTS, SEM_ROUTE, SEM_READY_SHARED = 0, 1, 2, 4, 5, 6, 7
SEM_SHARED_GO = 3  # the leader -> the shared cores: the router W has landed, start the shared weight reads
SEM_WEIGHTS = 8  # early publish: the leader -> the rectangle: the record's weights follow its ids
# two-RISC h pull (local flags between BRISC and NCRISC): the h rows' round k may land; its face 1 landed
SEM_HALL_OPEN, SEM_HALL_HALF = 10, 11
SEM_ROOM = 14  # and 15, staged: the down cores' free halves of cb_hall by round parity, counted on the aggregator
KERNELS = {role: fp.kernel_source(NAME, f"{role}_split_routed.cpp") for role in ("reader", "writer", "compute")}


def early_route() -> bool:
    """Publish the router record's ids before the softmax weights land (``QWEN38_SPLIT_EARLY_ROUTE=0``: one record)."""

    return os.environ.get("QWEN38_SPLIT_EARLY_ROUTE", "1") != "0"


def two_risc_reads() -> bool:
    """The down cores' h pulls (one-round unions) issue face 0 on BRISC and face 1 on NCRISC
    (``QWEN38_SPLIT_TWO_RISC_READS=0``: BRISC issues both)."""

    return os.environ.get("QWEN38_SPLIT_TWO_RISC_READS", "1") != "0"


def fast_route() -> bool:
    """The scan cores' top-10 on plain loads and the leader's merge stopping a list at its first candidate left out
    (``QWEN38_SPLIT_FAST_ROUTE=0``: every candidate, volatile loads). Same lists either way."""

    return os.environ.get("QWEN38_SPLIT_FAST_ROUTE", "1") != "0"


def x_quarter_first() -> bool:
    """A router helper lands and pushes its K quarter of the hidden row first; a gate/up helper reads the rest after
    its partial is sent (``QWEN38_SPLIT_X_QUARTER_FIRST=0``: every reader lands all 80 tiles at once)."""
    return os.environ.get("QWEN38_SPLIT_X_QUARTER_FIRST", "1") != "0"


def ids_first() -> bool:
    """The router leader pushes the record's union and ids before it builds the softmax inputs
    (``QWEN38_SPLIT_IDS_FIRST=0``: softmax inputs first)."""
    return os.environ.get("QWEN38_SPLIT_IDS_FIRST", "1") != "0"


def gu_rows_sfpu() -> bool:
    """A gate/up core's silu and products run on tile faces 0-1 only, the rows the down cores read
    (``QWEN38_SPLIT_GU_ROWS_SFPU=0``: whole tiles)."""
    return os.environ.get("QWEN38_SPLIT_GU_ROWS_SFPU", "1") != "0"


def sfpu_row_iter() -> bool:
    """The gate/up, shared and scalar cores' SFPU ops cover only the decode rows' iterations of faces 0-1
    (``QWEN38_SPLIT_SFPU_ROW_ITER=0``: tile rows 0-15 for gate/up, whole tiles for the shared and scalar cores)."""
    return os.environ.get("QWEN38_SPLIT_SFPU_ROW_ITER", "1") != "0"


def shared_go_writer() -> bool:
    """The router leader's writer, idle until the record, starts the shared expert's weight reads; its reader goes
    straight to its top-10 (``QWEN38_SPLIT_SHARED_GO_WRITER=0``: the reader does it)."""
    return os.environ.get("QWEN38_SPLIT_SHARED_GO_WRITER", "1") != "0"


def scan_split() -> bool:
    """A scan core's writer takes the top-10 of its second logit column while the reader takes the first, then the
    reader merges (``QWEN38_SPLIT_SCAN_TWO_RISC=0``: the reader scans both)."""
    return os.environ.get("QWEN38_SPLIT_SCAN_TWO_RISC", "1") != "0"


def lean_topk() -> bool:
    """The scan cores' column top-10 keeps the ten best keys and positions in registers (unrolled insertion), the
    values re-read at the end (``QWEN38_SPLIT_LEAN_TOPK=0``: the three-array insertion)."""
    return os.environ.get("QWEN38_SPLIT_LEAN_TOPK", "1") != "0"


def kway_merge() -> bool:
    """The router leader waits for every scan list, then merges the eight rank-ordered lists' heads
    (``QWEN38_SPLIT_KWAY_MERGE=0``: each list into a running top-10 as it lands)."""
    return os.environ.get("QWEN38_SPLIT_KWAY_MERGE", "1") != "0"


def kway_regs() -> bool:
    """The leader's head merge keeps the eight list heads in named scalars (``QWEN38_SPLIT_KWAY_REGS=0``: arrays)."""
    return os.environ.get("QWEN38_SPLIT_KWAY_REGS", "1") != "0"


def row_split() -> bool:
    """With more than one row, a scan core's reader and writer each take the top-10 of half the rows over both logit
    columns, and the leader's reader and writer each merge their rows (``QWEN38_SPLIT_ROW_SPLIT=0``: the whole rows on
    each; needs the two-RISC scan and the k-way merge). Same lists either way."""
    return os.environ.get("QWEN38_SPLIT_ROW_SPLIT", "1") != "0" and scan_split() and kway_merge()


def risc_split() -> bool:
    """With four rows, a scan core's unpack and pack RISCs take one row each beside the reader's and the writer's (with
    the row split; ``QWEN38_SPLIT_RISC_SPLIT=0``: two rows on each of those). Same lists either way."""
    return os.environ.get("QWEN38_SPLIT_RISC_SPLIT", "1") != "0" and row_split()


def union_net() -> bool:
    """The leader's expert union in ascending order: with one row by a sorting network on constant slots, with more
    rows by one bit per expert (``QWEN38_SPLIT_UNION_NET=0``: insertion into a sorted list). Same union either way."""
    return os.environ.get("QWEN38_SPLIT_UNION_NET", "1") != "0"


def gu_stream() -> bool:
    """Gate/up runs reach compute one by one as they land (``QWEN38_SPLIT_GU_STREAM=0``: all eight at once)."""

    return os.environ.get("QWEN38_SPLIT_GU_STREAM", "1") != "0"


def round_pipe() -> bool:
    """With more than one union round, compute runs round k + 1's gate/up before round k's down products and the
    writer fills round k's score and publishes its h rows before reserving round k's down runs, so the down cores pull
    round k + 1's h rows as soon as round k is summed (``QWEN38_SPLIT_ROUND_PIPE=0``: round by round). Same products,
    same order per accumulator."""

    return os.environ.get("QWEN38_SPLIT_ROUND_PIPE", "1") != "0"


def gu_run_pop() -> bool:
    """Compute frees each gate/up run as it is consumed and the reader reserves run by run, so a union round's reads
    start while the previous round's runs are still being multiplied (``QWEN38_SPLIT_GU_RUN_POP=0``: the whole slot at
    once; needs the gate/up stream). Same products in the same order either way."""

    return os.environ.get("QWEN38_SPLIT_GU_RUN_POP", "1") != "0" and gu_stream()


def staged_rows(rows: int) -> bool:
    """Whether ``rows`` rows take the :class:`Staged` form behind gr_span (``QWEN38_SPLIT_STAGED=0``: never)."""

    return rows <= SHORT_ROWS and os.environ.get("QWEN38_SPLIT_STAGED", "1") != "0"


def bank_memory_config(rows: int, cols: int, banks: int):
    """DRAM width-sharded ``[rows, cols]``: bank b holds columns [b * cols / banks, (b + 1) * cols / banks)."""

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    shard = ttnn.ShardSpec(grid, (rows, cols // banks), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard)


def bank_block_columns(cat: torch.Tensor, banks: int) -> torch.Tensor:
    """``[2560, 32 C]`` (C tile columns: one device's shared [gate | up | scalar | 0], C = 11, or the router, C = 16) ->
    ``[rows * 32, banks * 640]``: piece q = 4c + p (K quarter p of column c) in bank q % banks, row q // banks,
    rows = ceil(4 C / banks); the routed layout's gate/up addressing with one expert."""

    k_tiles, columns = cat.shape[0] // 32, cat.shape[1] // 32
    quarters = k_tiles // SPLIT_RUN_TILES
    pieces = columns * quarters
    rows = -(-pieces // banks)
    tiles = cat.reshape(k_tiles, 32, columns, 32).permute(0, 2, 1, 3)
    out = torch.zeros(banks, rows, SPLIT_RUN_TILES, 32, 32, dtype=cat.dtype)
    for q in range(pieces):
        c, p = divmod(q, quarters)
        out[q % banks, q // banks] = tiles[SPLIT_RUN_TILES * p : SPLIT_RUN_TILES * (p + 1), c]
    return out.permute(1, 3, 0, 2, 4).reshape(rows * 32, banks * SPLIT_RUN_TILES * 32)


def router_bank_plan(mesh, banks: int) -> tuple[tuple[int, int], ...]:
    """Per router helper h (8y + x), its router piece's (bank, run row): the bank whose optimal reader core is
    nearest the helper (Manhattan, logical grid), at most ceil(64 / banks) pieces per bank (the next nearest when full);
    The router's plan (r5: 2.6 MB at 105 GB/s instead of 66)."""

    near = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(mesh, ttnn.NOC.RISCV_1_default)
    per_bank = -(-64 // banks)
    used = [0] * banks
    plan = []
    for h in range(64):
        hx, hy = h % 8, h // 8
        order = sorted(range(banks), key=lambda b: (abs(near[b].x - hx) + abs(near[b].y - hy), b))
        bank = next(b for b in order if used[b] < per_bank)
        plan.append((bank, used[bank]))
        used[bank] += 1
    return tuple(plan)


def bank_block_router(router_t: torch.Tensor, plan, banks: int) -> torch.Tensor:
    """``[2560, 512]`` -> ``[ceil(64 / banks) * 32, banks * 640]``: helper h's piece (column h % 16, K quarter h // 16:
    tiles 20q .. 20q + 19 of the column) is run row ``plan[h][1]`` of bank ``plan[h][0]``."""

    per_bank = -(-64 // banks)
    tiles = router_t.reshape(80, 32, ROUTER_COLUMNS, 32).permute(0, 2, 1, 3)
    out = torch.zeros(banks, per_bank, SPLIT_RUN_TILES, 32, 32, dtype=router_t.dtype)
    for h, (bank, row) in enumerate(plan):
        c, q = h % ROUTER_COLUMNS, h // ROUTER_COLUMNS
        out[bank, row] = tiles[SPLIT_RUN_TILES * q : SPLIT_RUN_TILES * (q + 1), c]
    return out.permute(1, 3, 0, 2, 4).reshape(per_bank * 32, banks * SPLIT_RUN_TILES * 32)


def bank_block_shared_down(down: torch.Tensor, banks: int) -> torch.Tensor:
    """One device's shared down rows ``[160, 2560]`` -> the routed down layout with one expert."""

    return bank_block_down(down[None], banks)


def scan_ranges() -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, SCAN[1]), ttnn.CoreCoord(SCAN[0] - 1, SCAN[1]))])


_HANDSHAKE: dict[int, tuple] = {}


@dataclass(frozen=True)
class Staged:
    """What the program in front of split_routed left in L1 on every core."""

    hidden: ttnn.Tensor  # the gathered rows, packed as 80 tiles of SHORT_ROWS x 32
    router: ttnn.Tensor  # router helper h's run of the router weight (:func:`router_run`)


def router_run(core: tuple[int, int], router_plan) -> tuple[int, int] | None:
    """``(bank, offset in the bank)`` of the router run that ``core`` multiplies, None for a core without one."""

    x, y = core
    if x >= 8 or y >= 8:
        return None
    bank, row = router_plan[8 * y + x]
    return bank, row * ROUTER_RUN_BYTES


def handshake_semaphores(mesh) -> tuple[int, ...]:
    """Global semaphores (persistent L1 that no launch re-initialises; created on first use, which must run before any
    trace capture) for the peer-write handshakes (BRIEF "Cross-program peer writes"): started, writer calls, pulled,
    release, reader calls. All counts are monotonic over calls (the scheme of ``started_semaphores``)."""

    entry = _HANDSHAKE.get(id(mesh))
    if entry is None or entry[0] is not mesh:
        # the entry holds the mesh, so its id is not reused by a later mesh while the entry exists
        entry = (mesh, *[ttnn.create_global_semaphore(mesh, core_ranges(), 0) for _ in range(5)])
        _HANDSHAKE[id(mesh)] = entry
    return tuple(int(ttnn.get_global_semaphore_address(sem)) for sem in entry[1:])


def rect_ranges() -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(RECT[0] - 1, RECT[1] - 1))])


def aggregator_ranges() -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*AGG), ttnn.CoreCoord(*AGG))])


def routed_ranges() -> ttnn.CoreRangeSet:
    return rect_ranges().merge(aggregator_ranges())


def roles() -> tuple[ttnn.CoreRangeSet, ...]:
    """The rectangles in the order of kernels/roles.h: every kernel is compiled once per role."""

    return rect_ranges(), shared_ranges(), scan_ranges(), aggregator_ranges()


def shared_ranges() -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, SHARED[1]), ttnn.CoreCoord(SHARED[0] - 1, SHARED[1]))])


def core_ranges() -> ttnn.CoreRangeSet:
    return routed_ranges().merge(shared_ranges()).merge(scan_ranges())


def fits(mesh) -> bool:
    grid = mesh.compute_with_storage_grid_size()
    return grid.x > AGG[0] and grid.y > SCAN[1]


def _kernel(source, role, compile_time_args, common, config):
    return ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles()[role],
        defines=[("ROLE", str(role))],
        compile_time_args=[int(a) for a in compile_time_args],
        common_runtime_args=[int(a) for a in common],
        config=config,
    )


def split_routed_program(
    hidden,
    w_router,
    w_gate_up,
    w_down,
    shared_gate_up,
    shared_down,
    out,
    *,
    banks: int,
    router_plan,
    rows: int = 1,
    stamps=None,
    packed=None,
    staged: Staged | None = None,
) -> ttnn.ProgramDescriptor:
    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"split_routed takes 1..{ROWS_MAX} rows per program, got {rows}")
    if staged is not None and (rows > SHORT_ROWS or packed is None):
        raise ValueError(f"the staged split_routed takes up to {SHORT_ROWS} rows and writes packed rows, got {rows}")
    mesh = w_router.device()
    cores = core_ranges()
    bank_rows = split_runs_per_bank(banks)
    bf16, bf4, bf8, f32, u32 = ttnn.bfloat16, ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.float32, ttnn.uint32
    # the tiles made from the hidden rows: SHORT_ROWS x 32 when those lie packed in the stage
    short = dict(tile_rows=SHORT_ROWS) if staged is not None else {}
    t16, t32 = (SHORT_ROWS * 64, SHORT_ROWS * 128) if short else (2048, 4096)
    if staged is None:
        hidden_cb = fp.cb_descriptor(CB_X, bf16, 2048, 80, cores)
        router_cb = fp.cb_descriptor(CB_RW, w_router.dtype, fp.TILE_BYTES[w_router.dtype], 20, cores)
    else:
        hidden_cb = fp.cb_on_tensor(CB_X, staged.hidden, bf16, t16, 80, cores, tile=(SHORT_ROWS, fp.TILE))
        router_cb = fp.cb_on_tensor(CB_RW, staged.router, bf8, ROUTER_RUN_BYTES // 20, 20, cores)
        hidden = out = packed
    cbs = [
        hidden_cb,
        fp.cb_descriptor(CB_GU, bf16, t16, 2, cores, **short),
        fp.cb_descriptor(CB_SC, bf16, t16, 1, cores, **short),
        fp.cb_descriptor(CB_H, bf16, t16, ROUNDS_MAX, cores, **short),  # one h page per union round
        fp.cb_descriptor(CB_HALL, bf16, t16, (GU_CORES + 5) * (1 if staged is None else 2), cores, **short),
        fp.cb_descriptor(CB_WDS, bf8, 1088, 5, cores),
        fp.cb_descriptor(CB_SCRATCH, u32, 64, 1, cores),
        fp.cb_descriptor(CB_REC, u32, 1024, 1, cores),
        fp.cb_descriptor(CB_ACC, f32, 4096, 1, cores),
        fp.cb_descriptor(CB_CTL, u32, 64, 1, cores),
        fp.cb_descriptor(CB_OUT, bf16, t16, 1, cores, **short),
        router_cb,
        fp.cb_descriptor(CB_RP, f32, t32, 1, cores, **short),
        fp.cb_descriptor(
            CB_PART, f32, 4096, 2 * rows, cores
        ),  # per row, one tile per router column (K quarter q: row 4q)
        fp.cb_descriptor(CB_LOG, f32, 4096, 2 * rows, cores),
        fp.cb_descriptor(CB_CAND, u32, 8192, 1, cores),  # 8 slots x (8 rows' lists + flag)
    ] + [fp.cb_descriptor(i, f32, 4096, 1, cores) for i in (CB_TOP, CB_SHIFT, CB_EXPS, CB_RECIP, CB_WTS, CB_SCALER)]
    cbs.append(fp.cb_descriptor(CB_STAMP, u32, 64, 1, cores))
    cbs.append(fp.cb_descriptor(CB_SCAN, u32, ROWS_MAX * 20 * 4 + 64, 1, cores))
    # last, what only the shared cores or only the others hold
    routed = routed_ranges().merge(scan_ranges())
    for own, runs, down in ((routed, 160, 2 * GU_CORES), (shared_ranges(), 1, 1)):  # CB_WD: two union rounds
        cbs += [fp.cb_descriptor(CB_W, bf4, 576, runs, own), fp.cb_descriptor(CB_WD, bf4, 576, down, own)]
    cbs.append(fp.cb_descriptor(CB_WS, bf8, 1088, 160, shared_ranges()))
    sems = [
        fp.semaphore_descriptor(i, cores)
        for i in (SEM_READY, SEM_GO, SEM_SIG, SEM_SHARED_GO, SEM_PARTIALS, SEM_LISTS, SEM_ROUTE, SEM_READY_SHARED)
    ] + [
        fp.semaphore_descriptor(i, cores)
        for i in (SEM_WEIGHTS, SEM_HALL_OPEN, SEM_HALL_HALF, SEM_SCAN_OPEN, SEM_SCAN_DONE, SEM_ROOM, SEM_ROOM + 1)
    ]
    noc = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    agg, r0, r1, lead = noc(*AGG), noc(0, 0), noc(RECT[0] - 1, RECT[1] - 1), noc(0, SCAN[1])
    started, calls_w, pulled, release, calls_r = handshake_semaphores(mesh)
    two_risc, quarter_first = two_risc_reads() and staged is None, x_quarter_first() and staged is None
    stamps_address = 0 if stamps is None else stamps.buffer_address()
    reader = lambda role: _kernel(
        KERNELS["reader"],
        role,
        [CB_W, banks, bank_rows["w0_w1"], CB_WS, CB_RW, CB_PART, CB_LOG, CB_CAND, CB_TOP, CB_SHIFT, CB_SCALER, CB_REC]
        + [
            SEM_PARTIALS,
            SEM_LISTS,
            SEM_ROUTE,
            fp.TILE_BYTES[w_router.dtype],
            int(staged is not None),
            rows,
            int(gu_stream()),
        ]
        + [int(two_risc), CB_H, CB_HALL, SEM_GO, SEM_HALL_OPEN, SEM_HALL_HALF, int(fast_route())]
        + [
            int(ids_first()),
            int(shared_go_writer()),
            int(scan_split()),
            CB_SCAN,
            int(lean_topk()),
            int(kway_merge()),
            int(kway_regs()),
        ]
        + [int(union_net()), int(row_split()), int(gu_run_pop())]
        + [int(risc_split())],
        [w_router.buffer_address(), w_gate_up.buffer_address(), shared_gate_up.buffer_address(), lead.x, lead.y]
        + [bank | (row << 8) for bank, row in router_plan]
        + [stamps_address, CB_STAMP]  # stage stamps (kernels/stamps.h), 0 = off
        + [noc(0, 8).x, noc(0, 8).y, noc(SHARED[0] - 1, 8).x, noc(SHARED[0] - 1, 8).y, SHARED[0]]
        + [started, calls_r]
        + [noc(i, 0).x for i in range(RECT[0])]
        + [noc(0, j).y for j in range(SCAN[1] + 1)],
        ttnn.ReaderConfigDescriptor(),
    )
    writer = lambda role: _kernel(
        KERNELS["writer"],
        role,
        [
            CB_X,
            CB_SC,
            CB_H,
            CB_HALL,
            CB_WD,
            CB_OUT,
            CB_SCRATCH,
            SEM_READY,
            SEM_GO,
            banks,
            bank_rows["w2"],
            CB_WDS,
            SEM_SIG,
        ]
        + [CB_RP, CB_PART, CB_WTS, CB_REC, SEM_PARTIALS, SEM_ROUTE, rows, SEM_READY_SHARED, CB_CTL]
        + [SEM_WEIGHTS, int(early_route()), int(two_risc), SEM_HALL_OPEN, SEM_HALL_HALF]
        + [int(quarter_first), int(packed is not None), int(shared_go_writer())]
        + [int(scan_split()), CB_LOG, CB_SCAN, int(lean_topk()), int(row_split()), int(kway_regs()), CB_CAND]
        + [int(staged is not None), int(risc_split())]
        + fp.accessor_args(hidden)
        + fp.accessor_args(out)
        + fp.accessor_args(out if packed is None else packed),
        [
            hidden.buffer_address(),
            w_down.buffer_address(),
            out.buffer_address(),
            shared_down.buffer_address(),
            agg.x,
            agg.y,
            r0.x,
            r0.y,
            r1.x,
            r1.y,
            RECT[0] * RECT[1],
        ]
        + [noc(i, 0).x for i in range(RECT[0])]
        + [noc(0, j).y for j in range(SCAN[1] + 1)]
        + [stamps_address, CB_STAMP, started, calls_w, pulled, release]
        + [0 if packed is None else packed.buffer_address()]
        + [noc(0, 8).x, noc(0, 8).y, noc(SHARED[0] - 1, 8).x, noc(SHARED[0] - 1, 8).y, SHARED[0]],
        ttnn.WriterConfigDescriptor(),
    )
    compute_ct = [CB_X, CB_W, CB_GU, CB_SC, CB_H, CB_HALL, CB_WD, CB_OUT, CB_WS, CB_WDS, CB_RW, CB_RP, CB_PART]
    compute_ct += [CB_LOG, CB_TOP, CB_SHIFT, CB_EXPS, CB_SCALER, CB_RECIP, CB_WTS, CB_ACC, CB_CTL, rows]
    compute_ct += [int(gu_stream()), int(quarter_first), int(gu_rows_sfpu()), int(sfpu_row_iter())]
    compute_ct += [int(gu_run_pop()), int(round_pipe()), int(staged is not None)]
    compute_ct += [int(risc_split()), CB_CAND, CB_SCAN, int(lean_topk()), int(kway_regs())]
    # routed BF4 at LoFi (the router helpers' matmul selects HiFi4 itself); the shared expert's BF8 linears at
    # HiFi2 (decode_matmul's fidelity for BF8); the scan cores' sums and softmax unpack fp32 straight to dest
    # the running down sum between union rounds unpacks straight to the fp32 dest (exact)
    compute = fp.compute_kernel(
        KERNELS["compute"],
        rect_ranges(),
        compute_ct,
        defines=[("ROLE", "0")],
        fidelity=ttnn.MathFidelity.LoFi,
        fp32_dest=True,
        unpack_to_dest_fp32=(CB_ACC,),
    )
    compute_shared = _kernel(
        KERNELS["compute"],
        1,
        compute_ct,
        [],
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True),
    )
    compute_scan = fp.compute_kernel(
        KERNELS["compute"],
        scan_ranges(),
        compute_ct,
        defines=[("ROLE", "2")],
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=(CB_PART, CB_TOP, CB_SHIFT),
    )
    data = [reader(role) for role in range(3)] + [writer(role) for role in range(4)]  # the aggregator reads nothing
    return fp.program_descriptor([*data, compute, compute_shared, compute_scan], cbs=cbs, semaphores=sems)


def stamps_tensor(mesh):
    """The stage-stamp buffer (kernels/stamps.h): one DRAM page, 16 words per core page y * 12 + x."""

    return ttnn.from_torch(
        torch.zeros(1, 1, 1, 12 * 10 * 16, dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def split_routed(
    hidden,
    w_router,
    w_gate_up,
    w_down,
    shared_gate_up,
    shared_down,
    *,
    banks: int,
    router_plan,
    stamps=None,
    packed=None,
    staged: Staged | None = None,
    rows: int | None = None,
):
    """This chip's MoE partial ``[1, 1, rows, 2560]`` bf16 TILE in DRAM for ``rows`` = 1..8 decode rows (the rows of
    ``hidden``) in one program: each row's routed experts weighted by its in-program top-10 softmax plus its
    sigmoid-gated shared expert. The expert phase streams the union of the rows' experts once.

    ``hidden``: the gathered rows, an interleaved ``[1, 1, rows, 2560]`` bf16 TILE tensor; ``w_router``: the BF8
    router bank-blocked by ``router_plan`` (``bank_block_router``, replicated); weights: the split cache's bank-blocked
    pair; the shared expert's bank-blocked [gate | up | scalar | 0] and down (BF8). The output carries replicated
    placement (a per-chip partial; the reduce-scatter sums it).

    ``packed`` (up to ``row_ccl.ROWS_MAX`` rows): ``row_ccl.packed_partial``, which also receives the partial as the
    row reduce-scatter's packed rows.

    ``staged`` (then ``hidden`` is None and ``rows`` <= 4 is given): the hidden rows and the router weight are in L1, and
    the packed rows are the only output (returned)."""

    if staged is not None:
        descriptor = split_routed_program(
            None, w_router, w_gate_up, w_down, shared_gate_up, shared_down, None,
            banks=banks, router_plan=router_plan, rows=rows, stamps=stamps, packed=packed, staged=staged,
        )  # fmt: skip
        io = [staged.hidden, staged.router, w_router, w_gate_up, w_down, shared_gate_up, shared_down]
        return fp.run_program(io + ([] if stamps is None else [stamps]) + [packed], descriptor)
    mesh = hidden.device()
    rows = int(hidden.shape[-2])
    if packed is not None and rows > 4:
        raise ValueError(f"split_routed writes packed rows for at most 4 rows (row_ccl's slots), got {rows}")
    out = fp.allocate((1, 1, rows, HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    descriptor = split_routed_program(
        hidden,
        w_router,
        w_gate_up,
        w_down,
        shared_gate_up,
        shared_down,
        out,
        banks=banks,
        router_plan=router_plan,
        rows=rows,
        stamps=stamps,
        packed=packed,
    )
    meta = fp.program_meta(NAME, "decode", outputs=((out, None),))
    io = [hidden, w_router, w_gate_up, w_down, shared_gate_up, shared_down] + ([] if packed is None else [packed])
    # generic_op returns the last tensor: the stamps buffer goes before the output
    return fp.run_program(io + ([] if stamps is None else [stamps]) + [out], descriptor, meta=meta)
