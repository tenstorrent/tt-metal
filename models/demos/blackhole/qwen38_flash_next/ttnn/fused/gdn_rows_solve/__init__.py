# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_rows_solve``: the MTP verify's GDN body (four rows) without stepping the 128 x 128 state through the rows.

The recurrence per value head is ``S'_r = d_r S_{r-1}``, ``delta_r = b_r (v_r - k_r S'_r)``, ``S_r = S'_r + k_r^T delta_r``,
``o_r = q_r S_r / sqrt(128)``.  Substituting the earlier rows, with ``D_r = d_0 .. d_r`` and ``c_ri = d_{i+1} .. d_r``:

    k_r S'_r = D_r (k_r S) + sum_{i < r}  c_ri (k_r . k_i) delta_i
    q_r S_r  = D_r (q_r S) + sum_{i <= r} c_ri (q_r . k_i) delta_i
    S_r      = D_r S       + sum_{i <= r} c_ri k_i^T delta_i

so the rows need one product ``[k; q] S`` with the pass's base state, the 8 x 8 Gram matrix of the k and q rows (its
diagonal also gives their norms) and a triangular solve on 32-column rows, which fits in dest (kernels/solve_sfpu.h).
The state itself is only needed after the accepted rows, and the accept count is known when the next pass starts: that pass
forms it first (the *fold*) from this pass's record, the k columns, the delta rows and the coefficients of every accept
count.  This replaces the prefix states of ``gdn_rows_scan``, whose commit-free life cycle it keeps: ``seed`` when verify
mode starts, ``materialize`` when it ends.

One item (value head, 32-column block) per core, 48 cores, as ``gdn_rows_scan``.  The gated rows go to a hub, which
multicasts all of them once to the out-projection workers (gdn_in's matmul on ``ROWS x 32`` tiles in place); their
output is row_ccl's packed partial.

:func:`run_lanes` is the same body for two users of four rows, on a core per user and item, or for four on the same cores.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import gdn_in, gdn_step, halfprog, row_ccl, started
from .. import gr_read
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "gdn_rows_solve"
ROWS, HEADS, HEAD_TILES, TILE = 4, 12, 4, fp.TILE
HEADS_PER_KEY, TAPS = 3, 4
ITEMS = HEADS * HEAD_TILES
QKV_WIDTH, VALUE_WIDTH, HEAD_DIM = 2560, 1536, 128
K_TILE0, V_TILE0 = 16, 32
BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
S16, S32, T16, T32 = ROWS * 64, ROWS * 128, 2048, 4096
CONST_BYTES = 2 * TAPS * S16 + S16 + 64
# kernels/solve.h: index -> (dtype, page bytes, pages[, tile rows])
CBS = {
    0: (BF16, S16, 2 * TAPS, ROWS),
    1: (BF16, S16, 2 * TAPS, ROWS),
    2: (BF16, S16, 1, ROWS),
    3: (BF16, S16, 2, ROWS),
    4: (FP32, 64, 1),
    5: (BF16, S16, 1, ROWS),
    6: (FP32, T32, HEAD_TILES),
    7: (BF16, T16, HEAD_TILES),
    8: (FP32, S32, 1, ROWS),
    9: (FP32, S32, 1, ROWS),
    10: (FP32, T32, 1),
    11: (FP32, T32, HEAD_TILES),
    12: (BF16, 64, 1),
    13: (BF16, S16, 1, ROWS),
    14: (BF16, S16, 1, ROWS),
    15: (BF16, T16, HEAD_TILES),
    16: (FP32, T32, 2),
    17: (FP32, S32, 3, ROWS),
    18: (FP32, S32, 1, ROWS),
    19: (FP32, S32, 1, ROWS),
    20: (FP32, S32, 1, ROWS),
    21: (BF16, T16, 1),
    22: (FP32, S32, 1, ROWS),
    23: (FP32, S32, HEAD_TILES, ROWS),
    24: (FP32, S32, 1, ROWS),
    25: (FP32, S32, 1, ROWS),
    26: (BF16, S16, 1, ROWS),
    27: (BF16, T16, HEAD_TILES),
    28: (BF16, 64 + 256 + 4 * 256, 1),
    29: (BF16, 256, 1),
    30: (FP32, S32, 1, ROWS),
}
CB_STATE_IN, CB_STATE, CB_SCRATCH = 6, 11, 28
SHARED_CBS = (1, 4, 5, 21)  # an item's constants
FOLD_CBS = (6, 7, 8, 9, 10, 11, 12, 27, 28)
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("reader", "writer", "compute", "hub", "out_writer", "seed", "hold_items")
}
# the out-projection workers: gdn_rows_scan's cores and columns; the weight stream's delay
OUT_WORKERS_PER_BANK, OUT_BANK_TILES, OUT_NC, OUT_KB, OUT_DEPTH = 5, 10, 2, 8, 4
OUT_DELAY_US = 3
CB_OUT_IN0, CB_OUT_W, CB_OUT_OUT = 0, 1, 16


def serves(mesh, rows: int) -> bool:
    return (
        rows == ROWS
        and TP_SIZE == 4
        and enabled(NAME)
        and enabled("gdn_rows_scan")
        and enabled("gdn_in_rows")
        and row_ccl.packed_input()
        and isinstance(mesh, ttnn.MeshDevice)
        and int(mesh.dram_grid_size().x) == 8
    )


def own_pages(head: int, block: int) -> list[int]:
    """The projection's (and window's) tiles this item convolves: its q / k tile of the key head, if any, then its v."""

    own = gdn_step.own_qk_tile(head, block, HEAD_TILES)
    key = head // HEADS_PER_KEY * HEAD_TILES
    qk = [] if own >= 2 * HEAD_TILES else [key + own if own < HEAD_TILES else K_TILE0 + key + own - HEAD_TILES]
    return qk + [V_TILE0 + head * HEAD_TILES + block]


def item_constants(taps, norm, dt_bias, rate) -> torch.Tensor:
    """One device's kernels/solve.h constants pages ``[ITEMS, CONST_BYTES / 4]`` int32: the taps (4 x 2560) of the item's
    two conv tiles and its columns of the norm weight (128) as row 0 of short tiles, then its head's dt bias and rate.
    """

    def short(row32):
        tile = torch.zeros(S16 // 2, dtype=torch.bfloat16)
        tile[:16], tile[ROWS * 16 : ROWS * 16 + 16] = row32[:16], row32[16:]
        return tile

    pages = torch.zeros(ITEMS, CONST_BYTES // 4, dtype=torch.int32)
    for item in range(ITEMS):
        head, block = divmod(item, HEAD_TILES)
        tiles = own_pages(head, block)
        parts = [torch.zeros(S16 // 2 * TAPS, dtype=torch.bfloat16)] * (2 - len(tiles))
        parts += [short(taps[tap][page * TILE : (page + 1) * TILE]) for page in tiles for tap in range(TAPS)]
        parts.append(short(norm[block * TILE : (block + 1) * TILE]))
        packed = torch.cat(parts).view(torch.int32)
        pages[item, : packed.numel()] = packed
        words = torch.tensor([dt_bias[head], rate[head]], dtype=torch.float32).view(torch.int32)
        pages[item, packed.numel() : packed.numel() + 2] = words
    return pages


def _item_constants(gdn, constants):
    """Every device's :func:`item_constants` pages on the mesh, ``constants`` the decode step's gate constants."""

    host = lambda tensor: [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]
    taps = [host(tap) for tap in gdn.weights.conv_taps]
    norm, gates = host(gdn.weights.norm), host(constants)
    pages = [
        item_constants(
            [tap[d].reshape(-1).to(torch.bfloat16) for tap in taps],
            norm[d].reshape(-1).to(torch.bfloat16),
            gates[d][0, :HEADS, 0, 0],
            gates[d][0, HEADS:, 0, 0],
        )
        for d in range(TP_SIZE)
    ]
    return ttnn.from_torch(
        torch.stack(pages)[:, None],
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=gdn.mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(gdn.mesh_device, dim=0),
    )


class Buffers:
    """The per-layer tensors, allocated with the rows state (``gdn_rows_scan.attach``) and freed with it. ``cand`` (the FIR
    window) marks the commit-free life cycle; ``accepted`` is the verify's device scalar, bound by ``seed``."""

    solve, lanes = True, 1

    def __init__(self, gdn, rows_state, constants) -> None:
        mesh = gdn.mesh_device
        resources(mesh)
        zeros = lambda shape, dtype: ttnn.zeros(shape, dtype, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        self.base = zeros((1, HEADS, HEAD_DIM, HEAD_DIM), FP32)
        self.kcols = zeros((1, ITEMS, TILE, TILE), BF16)  # page item: its key head's k rows, 4 short tiles
        self.record = zeros((1, ITEMS, TILE, 2 * TILE), FP32)  # pages 2 item: delta rows, 2 item + 1: coefficients
        self.cand = zeros((1, 1, TILE, QKV_WIDTH), BF16)  # rows 0..6: the pass's FIR window
        fp.stamp_topology(self.base, rows_state.v, shard_dim=1)
        fp.stamp_topology(self.cand, rows_state.history, shard_dim=3)
        self.item_constants = _item_constants(gdn, constants)
        self.accepted = None

    rows = ROWS

    @property
    def prefix(self):
        """The base state: what a synchronization on the rows state's buffers waits for."""

        return self.base

    def deallocate(self) -> None:
        for tensor in (self.base, self.kcols, self.record, self.cand, self.item_constants):
            if tensor.is_allocated():
                ttnn.deallocate(tensor)


class Resources:
    """The cores and counters of one mesh (created before any trace capture)."""

    def __init__(self, mesh, stage) -> None:
        self.mesh = mesh
        self.stage = stage  # halfprog.CastBuffer: at least ITEMS short tiles on every core of the grid
        work = fp.split_work(ITEMS, mesh)
        if len(work) != ITEMS:
            raise RuntimeError(f"{NAME} places one item per core; {ITEMS} items got {len(work)} cores")
        self.cores = [(int(w.core.x), int(w.core.y)) for w in work]
        grid = mesh.compute_with_storage_grid_size()
        self.grid = [(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))]
        from .. import gdn_rows_scan

        self.out_workers = gdn_rows_scan._out_workers(mesh, self.cores)
        taken = set(self.cores) | {c for c, _, _ in self.out_workers}
        center = (int(grid.x) / 2, int(grid.y) / 2)
        self.hub = min(
            (c for c in self.grid if c not in taken), key=lambda c: abs(c[0] - center[0]) + abs(c[1] - center[1])
        )
        busy = taken | {self.hub}  # ``idle``: cores for ``expert_rows.Prediction``, idle in the boundary program too
        self.lanes, self.idle = 1, [c for c in _idle_before(mesh, ROWS) if c not in busy][-USER_IDLE:]
        self.peers = started.started_globals(mesh, (NAME, "peers"), halfprog.core_set(self.cores))
        self.landed = started.started_globals(mesh, (NAME, "landed"), halfprog.core_set(self.grid))

    def noc(self, core) -> tuple[int, int]:
        return gr_read.noc_map(self.mesh)[core]


_RESOURCES: dict[int, Resources] = {}


def resources(mesh) -> Resources:
    if id(mesh) not in _RESOURCES:
        _RESOURCES[id(mesh)] = Resources(mesh, gdn_in.rows_resources(mesh, ROWS).stage)
    return _RESOURCES[id(mesh)]


def _solve_kernels(res: Resources, buffers: Buffers, target, projected=None, held=None):
    """The items' three kernels; without ``projected`` the fold only, its state written to ``target``. ``held``: the items'
    :class:`HeldItems`."""

    fold = projected is None
    cores = halfprog.core_set(res.cores)
    defines = [("INP_FLOAT32", "1")] + ([("SOLVE_FOLD", "1")] if fold else [])
    sources = [buffers.accepted, buffers.base, buffers.kcols, buffers.record, buffers.cand, buffers.item_constants]
    sources.append(buffers.cand if fold else projected)
    addresses = [t.buffer_address() for t in sources]
    sinks = [target, buffers.kcols, buffers.record]
    sink_addresses = [t.buffer_address() for t in sinks]
    hub = res.noc(res.hub)
    reader_rt, writer_rt, compute_rt = [], [], []
    for item, c in enumerate(res.cores):
        head, block = divmod(item, HEAD_TILES)
        own = gdn_step.own_qk_tile(head, block, HEAD_TILES)
        core = ttnn.CoreCoord(*c)
        first = head // HEADS_PER_KEY * HEADS_PER_KEY * HEAD_TILES
        same_head = [head * HEAD_TILES + b for b in range(HEAD_TILES) if b != block]
        others = [i for i in range(first, first + HEADS_PER_KEY * HEAD_TILES) if i // HEAD_TILES != head]
        peers = [v for i in same_head + others for v in res.noc(res.cores[i])]
        reader_rt.append((core, [*addresses, item, head, block, own, *([] if held is None else held.args(res, item))]))
        writer_rt.append(
            (
                core,
                [*sink_addresses, item, head, block, own, *res.peers, *hub, res.stage.address(), res.landed[0], *peers],
            )
        )
        compute_rt.append((core, [head, len(own_pages(head, block))]))
    return [
        fp.reader_kernel(
            KERNELS["reader"],
            cores,
            [a for t in sources for a in fp.accessor_args(t)],
            reader_rt,
            defines=defines + [("SOLVE_HELD", "1")] * (held is not None),
        ),
        fp.writer_kernel(
            KERNELS["writer"], cores, [a for t in sinks for a in fp.accessor_args(t)], writer_rt, defines=defines
        ),
        fp.compute_kernel(
            KERNELS["compute"],
            cores,
            [],
            compute_rt,
            defines=defines,
            fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest=True,
            unpack_to_dest_fp32=(CB_STATE_IN,),
        ),
    ]


def out_stage(workers, stage, items: int, landed, out_weight, packed, delay_us: int, *, rows: int = ROWS):
    """The out-projection workers (core, bank, index) and their CBs: ``items`` tiles of ``rows`` x 32 of ``stage``, multicast
    by a hub that then writes its call number to their ``landed`` word, x ``out_weight`` into row_ccl's ``packed`` partial.
    The weight stream starts ``delay_us`` after the program, behind the critical reads. A bank's workers share its columns in
    chunks of OUT_NC; those of a bank with fewer workers than chunks take two or more."""

    bank_chunks, short = OUT_BANK_TILES // OUT_NC, rows * 64
    per_bank = Counter(b for _, b, _ in workers)
    groups: dict[int, list] = {}  # chunks per worker -> (core, bank, first column)
    for c, b, i in workers:
        first, last = (bank_chunks * k // per_bank[b] for k in (i, i + 1))
        groups.setdefault(last - first, []).append((c, b, first * OUT_NC))
    bf8 = fp.TILE_BYTES[BF8]
    core = lambda c: ttnn.CoreCoord(*c)
    kernels, cbs = [], []
    for chunks, group in groups.items():
        cores, per = halfprog.core_set([c for c, _, _ in group]), chunks * OUT_NC
        cbs += [
            fp.cb_on_tensor(CB_OUT_IN0, stage.tensor, BF16, short, items, cores, tile=(rows, TILE)),
            fp.cb_descriptor(CB_OUT_W, BF8, bf8, items * per, cores),
            fp.cb_descriptor(CB_OUT_OUT, BF16, short, per, cores, rows),
        ]
        reader_ct = [CB_OUT_W, items, OUT_KB, chunks, OUT_NC, OUT_BANK_TILES, bf8, 1, gdn_in.NONE, gdn_in.NONE]
        kernels += [
            fp.reader_kernel(
                gdn_in.MM_READER,
                cores,
                reader_ct,
                [(core(c), [out_weight.buffer_address(), b, first, 0, 0]) for c, b, first in group],
                defines=[("GDN_W_START_DELAY", str(delay_us * 1350))] if delay_us else (),
                named={"start_semaphore": gdn_in.NONE, "blocked": 0, "depth": OUT_DEPTH},
            ),
            fp.compute_kernel(
                gdn_in.MM_COMPUTE,
                cores,
                [CB_OUT_IN0, CB_OUT_W, CB_OUT_OUT, items, OUT_KB, chunks, OUT_NC, 1],
                fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest=True,
            ),
            fp.writer_kernel(
                KERNELS["out_writer"],
                cores,
                [CB_OUT_IN0, CB_OUT_OUT, items, per, QKV_WIDTH // TILE // TP_SIZE, *fp.accessor_args(packed)],
                [(core(c), [packed.buffer_address(), b * OUT_BANK_TILES + first, *landed]) for c, b, first in group],
                defines=[("SOLVE_LANES", str(rows // ROWS))],
            ),
        ]
    return kernels, cbs


def _out_kernels(res: Resources, out_weight, packed, prediction=None):
    """The hub and the out-projection workers, with their CBs, and ``prediction``'s on ``res.idle``."""

    hub = halfprog.core_set([res.hub])
    corners = res.noc(res.grid[0]), res.noc(res.grid[-1])
    hub_rt = [res.stage.address(), *res.landed, *corners[0], *corners[1], len(res.grid) - 1]
    hub_rt.append(len(res.idle) if prediction is None else 0)
    readers = [("SOLVE_READERS", str(len(res.idle)))]
    kernels, cbs = out_stage(res.out_workers, res.stage, ITEMS, res.landed, out_weight, packed, OUT_DELAY_US)
    if prediction is not None:
        more = prediction.build(res.mesh, res.idle, res.stage, (*res.noc(res.hub), res.landed[0]))
        kernels, cbs = kernels + more[0], cbs + more[1]
    hub_kernel = fp.writer_kernel(KERNELS["hub"], hub, [], [(ttnn.CoreCoord(*res.hub), hub_rt)], defines=readers)
    return [hub_kernel, *kernels], cbs + [fp.cb_descriptor(CB_SCRATCH, BF16, 64, 1, hub)]


def _cbs(cores, indices=None, users: int = 1):
    """``users`` of an item on each of ``cores``: SHARED_CBS once, the others' pages for each."""

    return [
        fp.cb_descriptor(i, *spec[:2], spec[2] * (1 if i in SHARED_CBS else users), cores, *spec[3:])
        for i, spec in CBS.items()
        if indices is None or i in indices
    ]


def run(projected, buffers: Buffers, out_weight, packed, prediction=None, held=None) -> None:
    """The four rows of ``projected`` ([1, 1, 32, 4160] bf16 tiles in L1) through the recurrence and the out-projection
    (``out_weight``: the 2-reader DRAM-sharded [1536, 2560] BF8) into row_ccl's ``packed`` partial. ``prediction``: an
    ``expert_rows.Prediction`` from the stage's rows of before; ``held``: this layer's :class:`HeldItems`."""

    if buffers.accepted is None:
        raise RuntimeError(f"{NAME} starts from the previous pass's accept count: seed the rows state first")
    if projected.memory_config().buffer_type != ttnn.BufferType.L1:
        raise ValueError(f"{NAME} reads single rows of the projection: it must be in L1")
    res = resources(projected.device())
    cores = halfprog.core_set(res.cores)
    kernels = _solve_kernels(res, buffers, buffers.base, projected, held)
    out_kernels, out_cbs = _out_kernels(res, out_weight, packed, prediction)
    descriptor = fp.program_descriptor(
        kernels + out_kernels,
        _cbs(cores) + out_cbs,
        semaphores=[fp.semaphore_descriptor(i, cores) for i in range(2)],
    )
    io = [
        projected,
        buffers.accepted,
        buffers.base,
        buffers.kcols,
        buffers.record,
        buffers.cand,
        buffers.item_constants,
    ]
    io += ([] if held is None else [held.region]) + ([] if prediction is None else prediction.io)
    fp.run_program(io + [out_weight, packed], descriptor)


def _edge(buffers: Buffers, state, history, *, out: bool) -> None:
    """kernels/seed.cpp: the committed state and history into the buffers, or (``out``) the history back."""

    res = resources(buffers.base.device())
    cores = halfprog.core_set(res.cores)
    tensors = [buffers.accepted, state, buffers.base, buffers.record, buffers.cand, history]
    runtime = []
    for item, c in enumerate(res.cores):
        pages = own_pages(*divmod(item, HEAD_TILES))
        runtime.append(
            (
                ttnn.CoreCoord(*c),
                [*(t.buffer_address() for t in tensors), item, *divmod(item, HEAD_TILES), len(pages), *pages],
            )
        )
    kernel = fp.reader_kernel(
        KERNELS["seed"],
        cores,
        [a for t in tensors for a in fp.accessor_args(t)],
        runtime,
        defines=[("SOLVE_HISTORY_OUT", "1")] if out else (),
    )
    fp.run_program(tensors, fp.program_descriptor([kernel], _cbs(cores, (CB_STATE, CB_SCRATCH))))


def seed(rows_state, buffers: Buffers, state, accepted) -> None:
    """Verify mode starts: the committed state and history become the first pass's base and window."""

    buffers.accepted = accepted
    _edge(buffers, state.recurrent, rows_state.history, out=False)


def materialize(rows_state, buffers: Buffers, state) -> None:
    """Verify mode ends: the state after the last pass's accepted rows into ``state.recurrent``, and the history."""

    if buffers.accepted is None:
        raise RuntimeError(f"{NAME} was never seeded")
    res = resources(buffers.base.device())
    cores = halfprog.core_set(res.cores)
    kernels = _solve_kernels(res, buffers, state.recurrent)
    io = [buffers.accepted, buffers.base, buffers.kcols, buffers.record, state.recurrent]
    fp.run_program(io, fp.program_descriptor(kernels, _cbs(cores, FOLD_CBS)))
    fp.stamp_topology(state.recurrent, rows_state.v, shard_dim=1)
    _edge(buffers, state.recurrent, rows_state.history, out=True)


# ------------------------------------------------------------------------------------------- several users in one pass


class LaneBuffers:
    """What a layer of the lanes pass keeps of its last rows (``gdn_lanes.Buffers``' role): per user and item the k
    columns, the delta rows and the coefficients. The users' states are the lane state's own, brought up to date by the
    counted rows of the last pass; the lane rows state's ``history`` holds each user's FIR window, rows 0 .. 2 the
    history before the last pass's rows. ``counts`` (0: a user's state and history stay) is set by the owner."""

    solve = True

    def __init__(self, gdn, lanes: int, rows: int) -> None:
        mesh = gdn.mesh_device
        lane_resources(mesh, lanes)
        self.lanes, self.rows, self.counts = lanes, rows, None
        zeros = lambda shape, dtype: ttnn.zeros(shape, dtype, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        self.kcols = zeros((1, lanes * ITEMS, TILE, TILE), BF16)  # page lane x ITEMS + item: the k rows, 4 short tiles
        self.record = zeros((1, lanes * ITEMS, TILE, 2 * TILE), FP32)  # pages 2 i: delta rows, 2 i + 1: coefficients
        self.item_constants = _item_constants(gdn, gdn_step._constants(gdn))

    def deallocate(self) -> None:
        for tensor in (self.kcols, self.record, self.item_constants):
            if tensor.is_allocated():
                ttnn.deallocate(tensor)

    def settled(self, state, history, lane: int):
        """User ``lane``'s recurrent state [1, 12, 128, 128] and three history rows [1, 1, 3, 2560] per device on the host,
        with the last pass's counted rows applied as the next pass would apply them."""

        shards = lambda tensor: [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]
        first = lane * ITEMS
        states, histories = [], []
        for s, h, k, record, counts in zip(*map(shards, (state, history, self.kcols, self.record, self.counts))):
            count = int(counts.reshape(-1)[lane])
            value = s[lane].to(torch.float32).clone()
            if count:
                for item in range(ITEMS):
                    head, block = divmod(item, HEAD_TILES)
                    columns = slice(block * TILE, (block + 1) * TILE)
                    # the pages are written as short tiles and words: read them back through the tile's face order
                    delta = _faces(record[0, first + item, :, :TILE])[: 2 * ROWS * 16].reshape(2, ROWS, 16)
                    delta = torch.cat([delta[0], delta[1]], dim=1)
                    row = _faces(record[0, first + item, :, TILE:])[(count - 1) * 16 :][: 1 + ROWS]
                    keys = _faces(k[0, first + item])[: HEAD_DIM * ROWS].reshape(HEAD_TILES, 2, ROWS, 16)
                    keys = keys.permute(0, 1, 3, 2).reshape(HEAD_DIM, ROWS)
                    update = torch.einsum("kr,r,rv->kv", keys.float(), row[1:], delta)
                    value[head, :, columns] = value[head, :, columns] * row[0] + update
            states.append(value.unsqueeze(0))
            histories.append(h[0, lane, count : count + 3].reshape(1, 1, 3, -1))
        return states, histories


def _faces(tile) -> torch.Tensor:
    """A 32 x 32 tile's values in the order its page holds them."""

    return tile.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(-1)


def _idle_before(mesh, rows: int) -> list:
    """The cores that neither ``gr_span`` nor an input projection beside it uses for ``rows`` rows: ``lanes_ahead`` fills
    their L1 there."""

    from .. import gr_span

    hub = (int(row_ccl.HUB.x), int(row_ccl.HUB.y))
    projection = set(gdn_in.rows_resources(mesh, rows).placement.worker_cores)
    taken = projection | {hub} | set(halfprog.rectangle(mesh, gr_span.WORKERS, hub, projection | {hub}))
    grid = mesh.compute_with_storage_grid_size()
    return [(x, y) for y in range(int(grid.y)) for x in range(int(grid.x)) if (x, y) not in taken]


def core_lanes(lanes: int) -> int:
    """The users with cores of their own (kernels/solve.h CORE_LANES): user u is on those of user u % core_lanes."""

    return min(lanes, 2)


class LaneResources:
    """The cores and counters of ``lanes`` users: user u's items on rows 4 u .. 4 u + 3 of the grid, a key head's a row, the
    first OUT_COLUMNS of them with a column of the out-projection (kernels/out_column.h); the hub on the rows left. On a grid
    narrower than a key head's items: row by row over the cores that are neither ``idle`` nor the hub. Users 2 and 3 of four
    are on the cores of users 0 and 1."""

    def __init__(self, mesh, lanes: int) -> None:
        grid = mesh.compute_with_storage_grid_size()
        width, height = int(grid.x), int(grid.y)
        group = HEADS_PER_KEY * HEAD_TILES
        own = core_lanes(lanes) * ITEMS
        used = own // group
        self.mesh, self.lanes = mesh, lanes
        self.grid = [(x, y) for y in range(height) for x in range(width)]
        self.stage = gdn_in.rows_resources(mesh, lanes * ROWS).stage
        if width >= group and lanes > 1:
            self.items = [(x, y) for y in range(used) for x in range(group)]
            free = [c for c in self.grid if c not in set(self.items)]
            self.hub = min((c for c in free if c[1] == used), key=lambda c: abs(c[0] - width / 2))
            self.idle = [c for c in free if c != self.hub][:LANE_IDLE]
        else:
            # one user's items leave cores over: as many as the out-projection has columns, for ``qsa_lanes.attend``
            count = max(own, OUT_COLUMNS)
            self.idle = resources(mesh).idle if lanes == 1 else _idle_before(mesh, lanes * ROWS)[-LANE_IDLE:]
            left = [c for c in self.grid if c not in set(self.idle)]
            self.hub = min(left[count:], key=lambda c: abs(c[0] - width / 2))
            self.items = [c for c in left if c != self.hub][:count]
        # neighbours read from different banks
        self.columns = {c: i % 8 * OUT_BANK_TILES + i // 8 for i, c in enumerate(self.items[:OUT_COLUMNS])}
        self.peers = started.started_globals(mesh, (NAME, lanes, "peers"), halfprog.core_set(self.items))
        self.landed = started.started_globals(mesh, (NAME, lanes, "landed"), halfprog.core_set(self.grid))
        self.reads = started.started_globals(mesh, (NAME, lanes, "reads"), halfprog.core_set(self.grid))

    def noc(self, core) -> tuple[int, int]:
        return gr_read.noc_map(self.mesh)[core]


OUT_COLUMNS, LANE_IDLE = QKV_WIDTH // TILE, 8
USER_IDLE = 16  # one user's: a column of the router each, so that what they hold is small
CB_COLUMN_IN, CB_COLUMN_W, CB_COLUMN_OUT, NO_COLUMN = 40, 41, 42, 0xFFFF  # kernels/out_column.h
_LANE_RESOURCES: dict[tuple[int, int], LaneResources] = {}


def lane_resources(mesh, lanes: int) -> LaneResources:
    key = (id(mesh), lanes)
    if key not in _LANE_RESOURCES:
        _LANE_RESOURCES[key] = LaneResources(mesh, lanes)
    return _LANE_RESOURCES[key]


def serves_lanes(mesh, lanes: int, rows: int) -> bool:
    """Whether ``lanes`` users of ``rows`` rows run :func:`run_lanes`: two or four, of four rows."""

    if not isinstance(mesh, ttnn.MeshDevice) or TP_SIZE != 4 or int(mesh.dram_grid_size().x) != 8:
        return False
    grid = mesh.compute_with_storage_grid_size()
    group = HEADS_PER_KEY * HEAD_TILES
    items = core_lanes(lanes) * ITEMS
    free = int(grid.x) * int(grid.y) - items
    fits = int(grid.x) < group or int(grid.y) > items // group  # a row for the hub behind the items' own
    return lanes in (2, 4) and rows == ROWS and fits and free > LANE_IDLE


@dataclass(frozen=True)
class HeldItems:
    """The inputs of a layer's :func:`run_lanes` (or :func:`run`: ``buffers`` of one user) that lie in DRAM, brought to L1 by :meth:`kernels` in the program before it:
    ``region`` holds, from its first byte on, HELD_BYTES for each item of a grid column on that column's one of ``cores``: the
    items' reads then share no NoC link with another column's."""

    buffers: LaneBuffers
    state: Any
    window: Any
    region: Any
    cores: list

    @property
    def io(self) -> list:
        b = self.buffers
        return [self.state, b.kcols, b.record, self.window, b.item_constants]

    def kernels(self, delay_us: int) -> list:
        lanes, columns = self.buffers.lanes, len(self.cores)
        each = lanes * ITEMS // columns
        fixed = [*(t.buffer_address() for t in self.io), self.region.buffer_address()]
        runtime = []
        for i, c in enumerate(self.cores):
            args = list(fixed)
            for lane, item in (divmod(k, ITEMS) for k in range(i, lanes * ITEMS, columns)):
                head, block = divmod(item, HEAD_TILES)
                args += [lane, item, head, block, gdn_step.own_qk_tile(head, block, HEAD_TILES)]
            runtime.append((ttnn.CoreCoord(*c), args))
        compile_args = [delay_us * 1350, each, *(a for t in self.io for a in fp.accessor_args(t))]
        defines = [("SOLVE_LANES", str(lanes))]
        cores = halfprog.core_set(self.cores)
        make = fp.reader_kernel, fp.writer_kernel
        return [kernel(KERNELS["hold_items"], cores, compile_args, runtime, defines=defines) for kernel in make]

    def args(self, res: LaneResources, index: int) -> list[int]:
        """The reader's of the item of core ``index``, for each of its users."""

        args = []
        for own in range(index, self.buffers.lanes * ITEMS, core_lanes(self.buffers.lanes) * ITEMS):
            slot, column = divmod(own, len(self.cores))
            args += [*res.noc(self.cores[column]), self.region.buffer_address() + slot * HELD_BYTES]
        return args


HELD_COLUMNS = HEADS_PER_KEY * HEAD_TILES  # LaneResources.items
HELD_BYTES = HEAD_TILES * T32 + S32 + ROWS * 64 + 2 * HEAD_TILES * ROWS * 32 + 4 * 256 + (CONST_BYTES + 63) // 64 * 64


@dataclass(frozen=True)
class LaneOut:
    """The end of a program on ``res.items``: the hub, which multicasts the ITEMS gated tiles of every user's rows once
    ``lanes`` x ITEMS arrivals are counted, and the out-projection on the items' own cores (kernels/out_column.h, which their
    three kernels include), ``out_weight`` into ``packed``. ``prediction``: an ``expert_rows.Prediction`` from the stage's rows
    of before, on ``res.idle``."""

    res: LaneResources
    out_weight: Any
    packed: Any
    prediction: Any = None

    @property
    def defines(self) -> list:
        return [("SOLVE_LANES", str(self.res.lanes)), ("SOLVE_OUT", "1")]

    def reader_args(self, core) -> list[int]:
        hub = self.res.noc(self.res.hub)
        return [self.out_weight.buffer_address(), self.res.columns.get(core, NO_COLUMN), *hub, *self.res.reads]

    def compute_args(self, core) -> list[int]:
        return [int(core in self.res.columns)]

    def writer_args(self, core) -> list[int]:
        return [self.packed.buffer_address(), self.res.columns.get(core, NO_COLUMN), *self.res.landed]

    @property
    def io(self) -> list:
        return [self.out_weight, *([] if self.prediction is None else self.prediction.io), self.packed]

    def kernels(self):
        """The other cores' kernels, and every CB."""

        res = self.res
        short = res.lanes * ROWS * 64
        cores, hub = halfprog.core_set(list(res.columns)), halfprog.core_set([res.hub])
        corners = res.noc(res.grid[0]), res.noc(res.grid[-1])
        runtime = [res.stage.address(), *res.landed, *corners[0], *corners[1], len(res.grid) - 1]
        runtime += [len(res.idle) if self.prediction is None else 0, *res.reads]
        defines = [*self.defines, ("SOLVE_READERS", str(len(res.idle)))]
        kernels = [fp.writer_kernel(KERNELS["hub"], hub, [], [(ttnn.CoreCoord(*res.hub), runtime)], defines=defines)]
        cbs = [
            fp.cb_on_tensor(CB_COLUMN_IN, res.stage.tensor, BF16, short, ITEMS, cores, tile=(res.lanes * ROWS, TILE)),
            fp.cb_descriptor(CB_COLUMN_W, BF8, fp.TILE_BYTES[BF8], ITEMS, cores),
            fp.cb_descriptor(CB_COLUMN_OUT, BF16, short, 1, cores, res.lanes * ROWS),
            fp.cb_descriptor(CB_SCRATCH, BF16, 64, 1, hub),
        ]
        if self.prediction is not None:
            more = self.prediction.build(res.mesh, res.idle, res.stage, (*res.noc(res.hub), res.landed[0]))
            kernels, cbs = kernels + more[0], cbs + more[1]
        return kernels, cbs


def run_lanes(projected, buffers: LaneBuffers, state, window, out_weight, packed, prediction=None, held=None) -> None:
    """:func:`run` for the rows of ``buffers.lanes`` users: ``projected`` [1, 1, 32, 4160] with user u's at rows 4 u ..,
    ``state`` [lanes, 12, 128, 128] fp32 and ``window`` [1, lanes, 32, 2560] bf16, both updated in place, into ``packed``,
    whose pages hold ``lanes`` x 4 rows (``gr_span``'s for that many). ``prediction``: :class:`LaneOut`'s. ``held``: this layer's :class:`HeldItems`.
    """

    if buffers.counts is None:
        raise RuntimeError(f"{NAME} needs the pass's committed-rows tensor on its buffers")
    if projected.memory_config().buffer_type != ttnn.BufferType.L1:
        raise ValueError(f"{NAME} reads single rows of the projection: it must be in L1")
    lanes = buffers.lanes
    users = lanes // core_lanes(lanes)
    res = lane_resources(projected.device(), lanes)
    out = LaneOut(res, out_weight, packed, prediction)
    cores, hub = halfprog.core_set(res.items), res.noc(res.hub)
    sources = [buffers.counts, state, buffers.kcols, buffers.record, window, buffers.item_constants, projected]
    sinks = [state, buffers.kcols, buffers.record]
    at = lambda tensors: [t.buffer_address() for t in tensors]
    acc = lambda tensors: [a for t in tensors for a in fp.accessor_args(t)]
    reader_rt, writer_rt, compute_rt = [], [], []
    for index, c in enumerate(res.items):
        (lane, item), core = divmod(index, ITEMS), ttnn.CoreCoord(*c)  # the core's first user
        head, block = divmod(item, HEAD_TILES)
        own = gdn_step.own_qk_tile(head, block, HEAD_TILES)
        first = head // HEADS_PER_KEY * HEADS_PER_KEY * HEAD_TILES
        same_head = [head * HEAD_TILES + b for b in range(HEAD_TILES) if b != block]
        others = [i for i in range(first, first + HEADS_PER_KEY * HEAD_TILES) if i // HEAD_TILES != head]
        peers = [v for i in same_head + others for v in res.noc(res.items[lane * ITEMS + i])]
        reader_rt.append(
            (
                core,
                [
                    *at(sources),
                    item,
                    head,
                    block,
                    own,
                    lane,
                    *out.reader_args(c),
                    *([] if held is None else held.args(res, index)),
                ],
            )
        )
        gated = [*hub, res.stage.address(), res.landed[0]]
        writer_rt.append(
            (core, [*at(sinks), item, head, block, own, *res.peers, *gated, *peers, lane, *out.writer_args(c)])
        )
        compute_rt.append((core, [head, len(own_pages(head, block)), *out.compute_args(c)]))
    defines = [("INP_FLOAT32", "1"), *out.defines]
    kernels = [
        fp.reader_kernel(KERNELS["reader"], cores, acc(sources), reader_rt, defines=defines + [("SOLVE_HELD", "1")] * (held is not None)),
        fp.writer_kernel(KERNELS["writer"], cores, acc([*sinks, packed]), writer_rt, defines=defines),
        fp.compute_kernel(
            KERNELS["compute"], cores, [], compute_rt, defines=defines,
            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, unpack_to_dest_fp32=(CB_STATE_IN,),
        ),
    ]  # fmt: skip
    out_kernels, out_cbs = out.kernels()
    descriptor = fp.program_descriptor(
        kernels + out_kernels,
        _cbs(cores, users=users) + out_cbs,
        semaphores=[fp.semaphore_descriptor(i, cores) for i in range(2 * users)],
    )
    fp.run_program([*sources, *([] if held is None else [held.region]), *out.io], descriptor)


register(
    FusedKernel(
        name=NAME,
        replaces="gdn_rows_scan's row loop with its prefix states and out-projection, for the verify's four rows",
        tolerance=COMPONENT,
        fused=run,
        composed=None,
        component_proof="tests/test_gdn_rows_solve_device.py: output rows, materialized state and history against the "
        "float recurrence, beside gdn_rows_scan's own error",
    )
)
