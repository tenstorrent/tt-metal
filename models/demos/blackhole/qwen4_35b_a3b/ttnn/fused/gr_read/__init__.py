# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_read``: the Qwen4 hyper-connection read on a replicated residual as ONE program (B2-HCDENSE pass P2b).

``R [1, 4, 32, 2048]`` bf16 -> ``(block [1, 1, 32, 2048], coef [1, 1, 1, 128])``: per-stream rms norm, gamma, the down|inject
product (K = 8192 -> 256 rank + 4 inject), silu / 2 * sigmoid, the up product (256 -> 8192), sigmoid, gate * normalized, sum
over the 4 streams.  ``coef`` is the injection as the coefficient vector (branch * 32 + row) the fused ``gr_write`` takes.
No CCL: everything is on one chip, one ``generic_op`` program (JIT kernels, no C++ build).  The stock chain it replaces
(``HCStock.read``, ~12 programs) takes 74 us (bf16 weights) / 63 us (bf8).  Core roles on the 11 x 10 grid (``Layout``):

* 64 **workers** (7 x 10 block minus 6 spare cores; worker c owns hidden column c of all 4 branches).  ``worker_dm`` (NoC 0):
  residual + gamma reads, norm (x * r * gamma) in ``worker_compute``, the 9 partial tiles of the down|inject product from its
  4 K tiles (8 rank tiles first, the inject tile after) are sent to the reducers, later the 8 lr tiles are received, then the
  up product, sigmoid, gate * nws and the branch sum give block tile c.  ``worker_weights`` (NoC 1) streams the worker's 68
  weight tiles (``prepare_worker_weights``: 4 rank chunks of 8 tiles (one per branch), the 4 inject tiles, the 32 up tiles; DRAM
  sharded so a worker's tiles are contiguous in its bank): every chunk is its own read, pushed when it lands, so the compute
  kernel accumulates the down product branch by branch and (bf16) runs the gate branch by branch (``gate_pipe``) while the
  later chunks are in flight.  The up stream starts ``up_delay_us`` after the down stream so the up reads of early workers do
  not slow the down reads of the late ones.
* 32 **stats cores** (branch b, part h of 8): sum of squares of 8 residual tiles; the 4 stats reducers (one per branch) add the
  8 partials, rsqrt, and multicast the fp32 r tile to the worker rectangle.
* 9 **reducers** (one per down output tile): sum the 64 workers' partial tiles (in chunks of ``part_chunk`` slots as they
  land), silu (-> lr tile) or, for the inject tile, 2 * sigmoid -> the coefficient vector.  The 8 lr tiles are unicast to a
  gather core which multicasts them as ONE transaction.

Synchronisation is **flag in payload**: every landing page (r, lr, partial) is the tile plus a 16 B tail; the sender writes 1
into the tail word and the receivers poll it (they zero their tails at kernel start; the senders start later).  It relies on
in-order delivery of one packet stream, no semaphore and no ack.  One semaphore is used (stats tiles landed).
The worker rectangle must be one NoC rectangle (checked in ``Layout``).  Design history and measurements:
``qwen4_program/b2/b2-hcdense/RESULT.md``.
"""

from __future__ import annotations

import os

import torch

import ttnn

from .. import ar_pack
from .. import hc_program as fp

NAME = "gr_read"
BRANCHES = 4
HIDDEN = 2048
HIDDEN_TILES = HIDDEN // fp.TILE  # 64 hidden tiles per branch = workers
RANK_TILES = 8  # 256 / 32
NPART = RANK_TILES + 1  # down output tiles: 8 rank + the tile holding the 4 inject columns
INJECT_TILE = RANK_TILES
DOWN_TILES = BRANCHES * NPART  # 36 weight tiles per worker
UP_TILES = BRANCHES * RANK_TILES  # 32
WORKER_TILES = DOWN_TILES + UP_TILES  # 68
WORKERS = HIDDEN_TILES
STATS_PER_BRANCH = 8
STATS_TILES = HIDDEN_TILES // STATS_PER_BRANCH  # 8 residual tiles per stats core
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
KERNEL = {
    name: fp.kernel_source(NAME, f"hr_{name}.cpp")
    for name in (
        "worker_dm",
        "worker_compute",
        "worker_weights",
        "stats_dm",
        "stats_compute",
        "red_reader",
        "red_compute",
        "red_writer",
    )
}
NOC_PROBE = fp.kernel_source(NAME, "noc_probe.cpp")
SEM_SP = 0  # counting semaphore: stats tiles landed
AICLK_MHZ = 1350  # wall-clock cycles per us (the profiler's CHIP_FREQ)
DRAM_GBPS = 455.0  # DRAM-sharded read rate used to size the up-block delay
FLAG_TAIL = 16  # bytes after a multicast tile page: the arrival flag (kernels/hr_common.h)
R_PAGE = TILE_FP32 + FLAG_TAIL
LR_PAGE = TILE_BF16 + FLAG_TAIL
PART_PAGE = TILE_BF16 + FLAG_TAIL
# CB indices (one namespace for all core roles; a landing CB is declared on its receivers and its senders)
CB = dict(
    x=0, gs=1, g=2, r=3, u=4, nws=5, wd=6, wu=7, q=8, part=9, lr=10, zero=11, out=16,
    sx=17, sscaler=18, sx2=19, sstat=20, sp=21, savg=22, seps=23, svar=24, sr=25,
    dlr=26, dinj=27, dvec=28, lrg=29,
    axr=12, ared=13, acoef=14, aupd=15, arw=30, acv=31, saxr=12, sared=13, sacoef=14, saupd=15, sacv=30,
)  # fmt: skip
_NOC_MAPS: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}


def prepare_worker_weights(host_w: dict[str, torch.Tensor]) -> torch.Tensor:
    """``hc_stock.prepare_host_weights`` layouts -> ``[64 * 68 * 32, 32]`` fp32: worker c's 68 tiles contiguous: the 32 rank
    tiles of the down product (K tile 64 b + c, output tile n < 8) branch-major, the 4 inject tiles (n = 8, one per branch), then
    the 32 up tiles (rank tile k, up column tile 64 b + c) branch-major, k minor."""

    down = host_w["down_inject"].reshape(BRANCHES * HIDDEN, NPART * fp.TILE)
    up = host_w["up"].reshape(-1, BRANCHES * HIDDEN)[: RANK_TILES * fp.TILE]
    d = down.reshape(BRANCHES, HIDDEN_TILES, fp.TILE, NPART, fp.TILE).permute(1, 0, 3, 2, 4)  # c, b, n, 32, 32
    u = up.reshape(RANK_TILES, fp.TILE, BRANCHES, HIDDEN_TILES, fp.TILE).permute(3, 2, 0, 1, 4)  # c, b, k, 32, 32
    rank = d[:, :, :RANK_TILES].reshape(
        WORKERS, BRANCHES * RANK_TILES, fp.TILE, fp.TILE
    )  # branch-major, rank tile minor
    inject = d[:, :, INJECT_TILE].reshape(WORKERS, BRANCHES, fp.TILE, fp.TILE)
    tiles = torch.cat([rank, inject, u.reshape(WORKERS, UP_TILES, fp.TILE, fp.TILE)], 1)
    return tiles.reshape(WORKERS * WORKER_TILES * fp.TILE, fp.TILE).contiguous()


def worker_weight_memory_config(device) -> "ttnn.MemoryConfig":
    """HEIGHT_SHARDED over the DRAM banks: bank s holds workers 8 s .. 8 s + 7 (their tiles stay contiguous)."""

    banks = device.dram_grid_size().x
    rows = WORKERS * WORKER_TILES * fp.TILE // banks
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (rows, fp.TILE), ttnn.ShardOrientation.ROW_MAJOR),
    )


def noc_map(mesh) -> dict[tuple[int, int], tuple[int, int]]:
    """Logical compute core -> NoC-0 coordinates, read once per mesh by a probe program (Python has no such binding)."""

    key = id(mesh)
    if key not in _NOC_MAPS:
        grid = mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
        out = fp.allocate((1, 1, fp.TILE, fp.TILE * len(cores)), ttnn.uint32, ttnn.TILE_LAYOUT, mesh)
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        probe = fp.writer_kernel(
            NOC_PROBE, core_set, fp.accessor_args(out), [(c, [out.buffer_address(), i]) for i, c in enumerate(cores)]
        )
        fp.run_program(
            [out, out],
            fp.program_descriptor(
                [probe], cbs=[fp.cb_descriptor(0, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, core_set)]
            ),
        )
        words = ttnn.to_torch(out).reshape(fp.TILE, len(cores), fp.TILE)[0]
        _NOC_MAPS[key] = {(c.x, c.y): (int(words[i, 0]), int(words[i, 1])) for i, c in enumerate(cores)}
        ttnn.deallocate(out)
    return _NOC_MAPS[key]


def _cores(*ranges) -> "ttnn.CoreRangeSet":
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(a[0], a[1]), ttnn.CoreCoord(b[0], b[1])) for a, b in ranges]
    )


def _coords(cores) -> "ttnn.CoreRangeSet":
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])


class Layout:
    """Core roles of the single program on an 11 x 10 grid whose NoC columns break after logical x = 6.

    * x 0..6 (a 7 x 10 block, one NoC rectangle): 64 workers and the 6 stats cores (3, 4..9) that only ignore the multicasts;
    * x 7: the 9 reducers (items 0..8) and one stats core; x 8..9: stats cores; x 10: the 4 stats reducers (y 0..3, one per
      branch) and one stats core.  The multicast senders (reducers, stats reducers) are outside the worker rectangle."""

    def __init__(self, mesh, bank_noc: int | None = None):
        """``bank_noc``: the NoC of the weight stream; the 8 workers of DRAM bank s (workers 8 s .. 8 s + 7) are placed on the
        cores nearest to that bank's optimal reader core on that NoC (``None``: plain x-major order)."""

        grid = mesh.compute_with_storage_grid_size()
        if grid.x < 11 or grid.y < 10:
            raise RuntimeError(f"gr_read needs an 11 x 10 compute grid, got {grid.x} x {grid.y}")
        noc = noc_map(mesh)
        self.noc = noc
        block = [(x, y) for x in range(7) for y in range(10)]
        spare = [(3, y) for y in range(4, 10)]  # the stats cores that sit in the rectangle (middle column)
        cells = [c for c in block if c not in spare]
        if bank_noc is None:
            self.workers = cells
        else:
            optimal = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(
                mesh, ttnn.NOC.NOC_0 if bank_noc == 0 else ttnn.NOC.NOC_1
            )
            self.workers = [None] * WORKERS
            pairs = sorted(
                ((abs(c[0] - o.x) + abs(c[1] - o.y), bank, c) for bank, o in enumerate(optimal) for c in cells),
                key=lambda t: (t[0], t[1], t[2]),
            )
            taken, fill = set(), [0] * len(optimal)
            for _dist, bank, c in pairs:  # greedy: shortest bank-to-core distances first, 8 cores per bank
                if c in taken or fill[bank] == WORKERS // len(optimal):
                    continue
                self.workers[bank * (WORKERS // len(optimal)) + fill[bank]] = c
                taken.add(c)
                fill[bank] += 1
        self.reducers = [(7, y) for y in range(NPART)]
        self.stats_reducers = [(10, y) for y in range(BRANCHES)]
        others = (
            [(7, 9)] + [(x, y) for x in (8, 9) for y in range(10)] + [(10, BRANCHES)] + spare
        )  # 22 outside + 6 inside
        self.stats = []
        it = iter(others)
        for b in range(BRANCHES):
            self.stats.append(self.stats_reducers[b])
            self.stats.extend(next(it) for _ in range(STATS_PER_BRANCH - 1))
        # the worker rectangle in NoC coordinates (checked to be contiguous: a multicast must not cross a NoC gap)
        (x0, y0), (x1, y1) = noc[(0, 0)], noc[(6, 9)]
        xs = sorted({noc[c][0] for c in block})
        ys = sorted({noc[c][1] for c in block})
        if xs != list(range(x0, x1 + 1)) or ys != list(range(y0, y1 + 1)):
            raise RuntimeError(f"worker block is not one NoC rectangle: x {xs} y {ys}")
        self.rect = (x0, y0, x1, y1)
        self.worker_set = _cores(((0, 0), (2, 9)), ((3, 0), (3, 3)), ((4, 0), (6, 9)))
        self.rect_set = _cores(((0, 0), (6, 9)))  # workers + the 6 stats cores that receive (and ignore) the multicasts
        self.stats_set = _cores(((7, 9), (7, 9)), ((8, 0), (9, 9)), ((10, 0), (10, 4)), ((3, 4), (3, 9)))
        self.red_set = _cores(((7, 0), (7, 8)))
        self.stats_reducer_set = _cores(((10, 0), (10, 3)))


def prepare(device, host_w: dict[str, torch.Tensor], wdtype: str = "bf16") -> dict:
    """Resident tensors of one HC instance: worker weights (DRAM-sharded) and the gamma vector as 256 pages of 32 values."""

    dtype = {"bf16": BF16, "bf8": ttnn.bfloat8_b}[wdtype]
    weights = ttnn.from_torch(
        prepare_worker_weights(host_w),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=worker_weight_memory_config(device),
    )
    gamma = ttnn.from_torch(
        host_w["norm_scale"].reshape(1, 1, BRANCHES * HIDDEN_TILES, fp.TILE),
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return dict(weights=weights, gamma=gamma, wdtype=wdtype, wtile=fp.TILE_BYTES[dtype], wfmt=dtype)


def gate_params(live_rows: int | None) -> tuple[int, int]:
    """``(gate_r, gate_it)`` named compile-time args of the gate's SFPU ops (``QWEN4_HC_GATE_ROWS``): they visit only rows ``0 .. 2 * gate_it - 1`` of every tile.

    ``live_rows`` = the live rows, a PREFIX of the 32-row tile (plain decode B; the MTP V2 round 2 B, k = 2 / 3: (k + 1) B).  One iteration is 4 rows of one column parity, so
    the unit is 4 rows = 2 iterations: ``gate_it = 2 * ceil(live_rows / 4)``; up to 16 rows the faces 0 and 1 only (``VectorMode::R``, ``gate_r`` = 1), above that, or unknown
    (None), the whole tile (``gate_r`` = 0, 8 iterations: exactly the code of the full-tile gate)."""
    if live_rows is None or not 0 < int(live_rows) <= 16:
        return 0, 8
    return 1, 2 * -(-int(live_rows) // 4)


def gr_read(
    residual,
    state: dict,
    *,
    layout: Layout | None = None,
    block_memory=None,
    sigmoid_mode: int = 2,
    up_delay_us: float | None = None,
    weights_noc: int = 1,
    part_chunk: int = 8,
    gate_pipe: bool | None = None,
    up_depth: int = 1,
    down_depth: int = 1,
    absorb=None,
    rnew_memory=None,
    inplace: bool = False,
    gate_rows: int | None = None,
):
    """One HC read.  Returns ``(block [1, 1, rows, 2048] bf16 TILE, coef [1, 1, 1, 128] bf16 ROW_MAJOR)``.

    ``absorb = (reduced [1, 1, rows, 2048], coef_prev [1, 1, 1, 128])`` (bf16 TILE / ROW_MAJOR, the previous sub-block's all-reduced block output
    and coefficient vector): ``residual`` is then the PREVIOUS residual and this program first computes ``R' = R + bf16(reduced * coef_b)`` (the
    ``gr_write`` arithmetic, so the result is bit-identical to ``gr_write`` followed by this read on ``R'``) on the cores that need it (stats cores
    for their tiles, workers for their column; no data is exchanged for it), reads ``R'`` and also writes it: returns
    ``(block, coef, R')``.  One program instead of two (the HC write is a launch floor).

    ``gate_rows`` = the number of live rows (a prefix of the tile, see ``gate_params``): the gate's sigmoid / silu / product / branch-sum run on those rows only; the live rows of
    ``block`` / ``coef`` / ``R'`` are bit-identical, the dead rows hold finite junk (the matmul pre-activation: never stale, no sigmoid).
    In the MTP V2 round use it with ``v2_dead_rows="moe"`` (the default; ``"ple"`` + ``QWEN4_HC_GATE_ROWS=1`` raises a ValueError, ``mtp_v2.check_gate_rows``).
    """

    mesh = residual.device()
    layout = layout or Layout(mesh)
    rows = int(residual.shape[2])
    if tuple(int(v) for v in residual.shape) != (1, BRANCHES, rows, HIDDEN) or residual.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"gr_read residual must be TILE [1, 4, rows, 2048], got {tuple(residual.shape)}")
    block = fp.allocate((1, 1, rows, HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh, block_memory or ttnn.DRAM_MEMORY_CONFIG)
    coef = fp.allocate((1, 1, 1, BRANCHES * fp.TILE), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    rnew = reduced = coef_prev = packed = None
    if absorb is not None:
        reduced, coef_prev = absorb
        packed = ar_pack.is_packed(
            reduced
        )  # the packed all-reduce payload (F-HC PACK): gathered per tile by the consumers
        shape = (1, 1, fp.TILE, int(reduced.shape[-1])) if packed else (1, 1, rows, HIDDEN)
        if (
            tuple(int(v) for v in reduced.shape) != shape
            or reduced.layout != ttnn.TILE_LAYOUT
            or (packed and rows != fp.TILE)
        ):
            raise ValueError(
                f"gr_read absorb: reduced must be TILE [1, 1, rows, 2048] or packed, got {tuple(reduced.shape)}"
            )
        if (
            tuple(int(v) for v in coef_prev.shape) != (1, 1, 1, BRANCHES * fp.TILE)
            or coef_prev.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError(
                f"gr_read absorb: coef_prev must be ROW_MAJOR [1, 1, 1, 128], got {tuple(coef_prev.shape)}"
            )
        # inplace: R' overwrites R (the workers write it after the r flags, i.e. after every stats core has read R): one buffer instead of two.  Only for a residual
        # buffer the caller owns (not a persistent stage input that must stay R)
        rnew = (
            residual
            if inplace
            else fp.allocate(
                (1, BRANCHES, rows, HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh, rnew_memory or residual.memory_config()
            )
        )
    abs_defines = [("HR_ABSORB", "1")] if absorb is not None else []
    if absorb is not None and packed:
        abs_defines.append(("HR_PACK_USERS", str(packed)))
    if (
        absorb is not None and os.environ.get("QWEN4_ABSORB_HIFI2") == "1"
    ):  # measurement only: the 1-ulp-off program-fidelity multiply
        abs_defines.append(("HR_ABSORB_HIFI2", "1"))
    if (
        absorb is not None
    ):  # fault injection for the sim ordering demo (tests/perf/hcdense/sim_inplace_fault.py); never set in production
        if os.environ.get("QWEN4_HR_FAULT_RNEW_EARLY") == "1":
            abs_defines.append(("HR_FAULT_RNEW_EARLY", "1"))
        if int(os.environ.get("QWEN4_HR_FAULT_STATS_DELAY", "0")):
            abs_defines.append(("HR_FAULT_STATS_DELAY", os.environ["QWEN4_HR_FAULT_STATS_DELAY"]))
    gate_r, gate_it = gate_params(gate_rows)
    weights, gamma, wfmt, wtile = state["weights"], state["gamma"], state["wfmt"], state["wtile"]
    noc = layout.noc
    if gate_pipe is None:  # bf16: the up stream is on the critical path, so the gate follows the weight chunks
        gate_pipe = state["wdtype"] == "bf16"
    wd_fidelity = ttnn.MathFidelity.HiFi4 if state["wdtype"] == "bf16" else ttnn.MathFidelity.HiFi2
    if up_delay_us is None:  # the down blocks of all workers at the DRAM-sharded rate, plus a margin
        up_delay_us = WORKERS * DOWN_TILES * wtile / DRAM_GBPS / 1e3 + 1.0

    cb = lambda name, dtype, page, pages, cores: fp.cb_descriptor(CB[name], dtype, page, pages, cores)  # noqa: E731
    W, S, D = layout.worker_set, layout.stats_set, layout.red_set
    # landing CBs exist on the receivers (the whole worker rectangle) and on the senders (they take the address from them)
    r_set = ttnn.CoreRangeSet(list(layout.rect_set.ranges()) + list(layout.stats_reducer_set.ranges()))
    lr_set = ttnn.CoreRangeSet(list(layout.rect_set.ranges()) + list(D.ranges()))
    w_and_d = ttnn.CoreRangeSet(list(W.ranges()) + list(D.ranges()))
    sr_set = layout.stats_reducer_set
    cbs = [
        # workers
        cb("x", BF16, TILE_BF16, BRANCHES, W),
        cb("gs", BF16, 64, BRANCHES, W),
        cb("g", BF16, TILE_BF16, BRANCHES, W),
        cb("r", FP32, R_PAGE, BRANCHES, r_set),
        cb("u", BF16, TILE_BF16, BRANCHES, W),
        cb("nws", BF16, TILE_BF16, BRANCHES, W),
        cb("wd", wfmt, wtile, DOWN_TILES, W),
        cb("wu", wfmt, wtile, UP_TILES, W),
        cb("q", BF16, PART_PAGE, NPART, W),
        cb("part", BF16, PART_PAGE, WORKERS, w_and_d),
        cb("lr", BF16, LR_PAGE, RANK_TILES, lr_set),
        cb("zero", BF16, TILE_BF16, 1, w_and_d),
        cb("out", BF16, TILE_BF16, 1, W),
        # stats cores
        cb("sx", BF16, TILE_BF16, STATS_TILES, S),
        cb("sscaler", FP32, TILE_FP32, 1, S),
        cb("sx2", FP32, TILE_FP32, STATS_TILES, S),
        cb("sstat", BF16, TILE_BF16, 1, S),
        cb("sp", BF16, TILE_BF16, STATS_PER_BRANCH, S),
        cb("savg", BF16, TILE_BF16, 1, sr_set),
        cb("seps", BF16, TILE_BF16, 1, sr_set),
        cb("svar", FP32, TILE_FP32, 1, sr_set),
        cb("sr", FP32, R_PAGE, 1, sr_set),
        # reducers
        cb("dlr", BF16, LR_PAGE, 1, D),
        cb("lrg", BF16, LR_PAGE, RANK_TILES, D),
        cb("dinj", BF16, TILE_BF16, 1, D),
        cb("dvec", BF16, 2 * BRANCHES * fp.TILE, 1, D),
    ]
    if absorb is not None:  # indices 12..15, 30, 31 are free on the worker and stats cores (disjoint core sets)
        cbs += [
            cb("axr", BF16, TILE_BF16, BRANCHES, W),
            cb("ared", BF16, TILE_BF16, 1, W),
            cb("acoef", BF16, TILE_BF16, BRANCHES, W),
            cb("aupd", BF16, TILE_BF16, BRANCHES, W),
            cb("arw", BF16, TILE_BF16, BRANCHES, W),
            cb("acv", BF16, 2 * BRANCHES * fp.TILE, 1, W),
            cb("saxr", BF16, TILE_BF16, STATS_TILES, S),
            cb("sared", BF16, TILE_BF16, STATS_TILES, S),
            cb("sacoef", BF16, TILE_BF16, 1, S),
            cb("saupd", BF16, TILE_BF16, STATS_TILES, S),
            cb("sacv", BF16, 2 * BRANCHES * fp.TILE, 1, S),
        ]
    all_cores = ttnn.CoreRangeSet(list(W.ranges()) + list(S.ranges()) + list(D.ranges()))
    sems = [fp.semaphore_descriptor(i, all_cores) for i in (SEM_SP,)]

    # ---- stats cores
    stats_named = dict(
        cb_x=CB["sx"], cb_scaler=CB["sscaler"], cb_x2=CB["sx2"], cb_stat=CB["sstat"], cb_sp=CB["sp"], cb_avg=CB["savg"],
        cb_eps=CB["seps"], cb_var=CB["svar"], cb_r=CB["sr"], cb_r_land=CB["r"], sem_sp=SEM_SP, r_page=R_PAGE,
        part_tiles=STATS_TILES,
    )  # fmt: skip
    if absorb is not None:
        stats_named.update(
            cb_xr=CB["saxr"], cb_red=CB["sared"], cb_coef=CB["sacoef"], cb_upd=CB["saupd"], cb_cv=CB["sacv"]
        )
    first_pages = lambda s: (s // STATS_PER_BRANCH) * HIDDEN_TILES + (s % STATS_PER_BRANCH) * STATS_TILES  # noqa: E731
    # data movement on NOC 0 (the writer slot): the weight stream owns NOC 1
    stats_args = []
    for s, c in enumerate(layout.stats):
        b, h = divmod(s, STATS_PER_BRANCH)
        rx, ry = noc[layout.stats_reducers[b]]
        stats_args.append(
            (
                ttnn.CoreCoord(*c),
                [residual.buffer_address(), first_pages(s), int(h == 0), rx, ry, h, b, *layout.rect]
                + ([reduced.buffer_address(), coef_prev.buffer_address()] if absorb is not None else []),
            )
        )
    stats_cargs = fp.accessor_args(residual) + (
        fp.accessor_args(reduced) + fp.accessor_args(coef_prev) if absorb is not None else []
    )
    stats_dm = fp.writer_kernel(KERNEL["stats_dm"], S, stats_cargs, stats_args, defines=abs_defines, named=stats_named)
    stats_compute = fp.compute_kernel(
        KERNEL["stats_compute"],
        S,
        [],
        [(ttnn.CoreCoord(*c), [int(s % STATS_PER_BRANCH == 0)]) for s, c in enumerate(layout.stats)],
        defines=abs_defines,
        named=stats_named,
        fp32_dest=True,
    )

    # ---- workers: NOC 0 kernel = residual / gamma / exchange / block, NOC 1 kernel = the weight stream
    worker_named = dict(
        cb_x=CB["x"], cb_gs=CB["gs"], cb_g=CB["g"], cb_r=CB["r"], cb_u=CB["u"], cb_nws=CB["nws"], cb_wd=CB["wd"],
        cb_wu=CB["wu"], cb_q=CB["q"], cb_part=CB["part"], cb_lr=CB["lr"], cb_zero=CB["zero"], cb_out=CB["out"],
        hidden_tiles=HIDDEN_TILES, branches=BRANCHES,
        down_tiles=DOWN_TILES, up_tiles=UP_TILES, lr_tiles=RANK_TILES, npart=NPART, k_tiles=RANK_TILES,
        sigmoid_mode=sigmoid_mode, gate_r=gate_r, gate_it=gate_it, r_page=R_PAGE, lr_page=LR_PAGE, part_page=PART_PAGE, gate_pipe=int(gate_pipe), up_chunks=BRANCHES if gate_pipe else 1, up_depth=up_depth, down_depth=down_depth, up_delay_cycles=int(up_delay_us * AICLK_MHZ),
    )  # fmt: skip
    if absorb is not None:
        worker_named.update(
            cb_xr=CB["axr"], cb_red=CB["ared"], cb_coef=CB["acoef"], cb_upd=CB["aupd"], cb_rw=CB["arw"], cb_cv=CB["acv"]
        )
    red_xy = [v for c in layout.reducers for v in noc[c]]
    dm_kernel, weights_kernel = (
        (fp.writer_kernel, fp.reader_kernel) if weights_noc == 1 else (fp.reader_kernel, fp.writer_kernel)
    )
    worker_dm = dm_kernel(
        KERNEL["worker_dm"],
        W,
        fp.accessor_args(residual)
        + fp.accessor_args(gamma)
        + fp.accessor_args(block)
        + (
            fp.accessor_args(reduced) + fp.accessor_args(coef_prev) + fp.accessor_args(rnew)
            if absorb is not None
            else []
        ),
        [
            (
                ttnn.CoreCoord(*c),
                [residual.buffer_address(), gamma.buffer_address(), block.buffer_address(), i, *red_xy]
                + (
                    [reduced.buffer_address(), coef_prev.buffer_address(), rnew.buffer_address()]
                    if absorb is not None
                    else []
                ),
            )
            for i, c in enumerate(layout.workers)
        ],
        defines=abs_defines,
        named=worker_named,
    )
    worker_compute = fp.compute_kernel(
        KERNEL["worker_compute"],
        W,
        [],
        [],
        defines=abs_defines,
        named=worker_named,
        fp32_dest=True,
        dst_full_sync=True,
        fidelity=wd_fidelity,
    )
    worker_weights = weights_kernel(
        KERNEL["worker_weights"],
        W,
        fp.accessor_args(weights),
        [(ttnn.CoreCoord(*c), [weights.buffer_address(), i]) for i, c in enumerate(layout.workers)],
        named=worker_named,
    )

    # ---- reducers (items 0..7: lr multicast; item 8: the injection / coefficient vector): one kernel set, runtime item / inject
    red_named = dict(
        cb_part=CB["part"], cb_zero=CB["zero"], cb_lr=CB["dlr"], cb_inj=CB["dinj"], cb_vec=CB["dvec"],
        cb_lr_land=CB["lr"], cb_lrg=CB["lrg"], gate_r=gate_r, gate_it=gate_it, lr_tiles=RANK_TILES, part_page=PART_PAGE, part_chunk=part_chunk, lr_page=LR_PAGE, workers=WORKERS, devices=WORKERS,
    )  # fmt: skip
    cores = [ttnn.CoreCoord(*c) for c in layout.reducers]
    kernels = [stats_dm, stats_compute, worker_dm, worker_compute, worker_weights]
    kernels.append(fp.reader_kernel(KERNEL["red_reader"], D, [], [(c, []) for c in cores], named=red_named))
    kernels.append(
        fp.compute_kernel(
            KERNEL["red_compute"],
            D,
            [],
            [(c, [int(i == INJECT_TILE)]) for i, c in enumerate(cores)],
            named=red_named,
            fp32_dest=True,
        )
    )
    kernels.append(
        fp.writer_kernel(
            KERNEL["red_writer"],
            D,
            fp.accessor_args(coef),
            [
                (
                    c,
                    [
                        i,
                        coef.buffer_address(),
                        int(i == INJECT_TILE),
                        int(i == 0),
                        *noc[layout.reducers[0]],
                        *layout.rect,
                    ],
                )
                for i, c in enumerate(cores)
            ],
            named=red_named,
        )
    )
    if absorb is None:
        fp.run_program(
            [residual, gamma, weights, block, coef], fp.program_descriptor(kernels, cbs=cbs, semaphores=sems)
        )
        return block, coef
    fp.run_program(
        [residual, reduced, coef_prev, gamma, weights, block, coef, rnew],
        fp.program_descriptor(kernels, cbs=cbs, semaphores=sems),
    )
    rnew.update_tensor_topology(
        residual.tensor_topology()
    )  # generic_op leaves the allocation's default placement (as gr_write)
    return block, coef, rnew
