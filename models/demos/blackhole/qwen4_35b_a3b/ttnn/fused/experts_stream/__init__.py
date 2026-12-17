# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS P2: Qwen4-35B-A3B routed experts of ONE chip as DRAM-streaming ttnn.generic_op kernels.

Pattern of gpt-oss ``models/demos/gpt_oss/tt/fused_decode/stream.py`` (ExpertGateUpStream / ExpertDownStream): bank-local
column-major BFP4 weights (one contiguous byte range per (expert, reader core)), trid-pipelined reads, a worker core per
reader.  Differences: 32 tokens (full 32-row activation tiles, no bias tile), a DATA-DEPENDENT active-expert list
(``ids`` page [A, e_0 .. e_{A-1}], local expert indices), the routing weights as a dense [E_local, 32] score matrix, and
(P2b) expert-outer accumulation of the down projection in DEST.

Plumbing copied from gpt_oss ``fused_decode/stream.py`` (bank_workers, row_placement, _BankStreamOp), reduced to the
non-robust branches (one device, mesh (1, 1)).
"""

from __future__ import annotations

import random
import struct
from pathlib import Path

import torch

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
TILE = 32
BFP4_TILE_BYTES = 576
BF16_TILE_BYTES = 2048
MAX_PACKET_BYTES = 16384  # Blackhole NOC max burst
IDS_PAGE_BYTES = 256  # uint16 [128]: [A, e_0 .. e_{A-1}, pad]
MAX_ACTIVE = 64


# ------------------------------------------------------------------ weights layout (host)


def _bank_columns(cols: torch.Tensor, banks: int) -> torch.Tensor:
    """[E, C * banks, k, 32, 32] -> [rows, banks * 32]: bank b's shard = its C columns of tiles per expert, expert-major."""
    C = cols.shape[1] // banks
    return torch.cat([cols[:, b * C : (b + 1) * C].reshape(-1, TILE) for b in range(banks)], dim=-1)


def _tile_columns(w: torch.Tensor) -> torch.Tensor:
    """[E, K, N] -> [E, N / 32, K / 32, 32, 32] (column of K tiles per N tile)."""
    E, K, N = w.shape
    return w.reshape(E, K // TILE, TILE, N // TILE, TILE).permute(0, 3, 1, 2, 4)


def gate_up_layout(w0: torch.Tensor, w1: torch.Tensor, banks: int) -> torch.Tensor:
    """gate w0, up w1 [E, K, I] -> [rows, banks * 32]: per bank, per expert: (gate j, up j) for its P = I/32/banks column
    pairs j, each column = K/32 tiles contiguous (reader r of R takes pairs [r P/R, (r + 1) P/R))."""
    it = w0.shape[2] // TILE
    P = it // banks
    assert P * banks == it, f"{it} intermediate tiles do not split over {banks} banks"
    cols = torch.cat([_tile_columns(w0), _tile_columns(w1)], dim=1)  # gate cols 0..it-1, up cols it..2it-1
    order = [c for b in range(banks) for j in range(b * P, (b + 1) * P) for c in (j, it + j)]
    return _bank_columns(cols[:, order], banks)


def down_layout(w2: torch.Tensor, banks: int) -> torch.Tensor:
    """down w2 [E, I, H] -> [rows, banks * 32]: bank b holds the output columns [b C, (b + 1) C) (C = H / 32 / banks), per
    expert: column -> K/32 tiles."""
    ht = w2.shape[2] // TILE
    assert ht % banks == 0
    return _bank_columns(_tile_columns(w2), banks)


def stream_memory_config(mesh, rows: int):
    banks = mesh.dram_grid_size().x
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
            (rows, TILE),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


def to_stream_tensor(mesh, layout: torch.Tensor, dtype=ttnn.bfloat4_b):
    return ttnn.from_torch(
        layout,
        dtype=dtype,
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        memory_config=stream_memory_config(mesh, layout.shape[0]),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


# ------------------------------------------------------------------ routing forms (host reference of what the router emits)


def stream_routing(local_lo: int, local_experts: int, idx: torch.Tensor, scores: torch.Tensor):
    """Router outputs (idx [T, k] global expert ids, scores [T, k] bf16) -> (ids int32 [1, 128], S bf16 [E_local, T]).
    ids[0] = A (>= 1), ids[1 .. A] = the active local experts in ascending order; S[e, t] = routing weight of token t
    on local expert e (0 when it did not pick it).  No active local expert: A = 1, expert 0, all-zero scores."""
    T = idx.shape[0]
    S = torch.zeros(local_experts, T, dtype=torch.float32)
    for t in range(T):
        for k in range(idx.shape[1]):
            e = int(idx[t, k]) - local_lo
            if 0 <= e < local_experts:
                S[e, t] += float(scores[t, k])
    active = [e for e in range(local_experts) if bool((S[e] != 0).any())] or [0]
    assert len(active) <= MAX_ACTIVE
    ids = torch.zeros(1, IDS_PAGE_BYTES // 2, dtype=torch.int32)
    ids[0, 0] = len(active)
    ids[0, 1 : 1 + len(active)] = torch.tensor(active, dtype=torch.int32)
    return ids, S.to(torch.bfloat16)  # ids int32 [1, 128]: upload as ttnn.uint16 ROW_MAJOR


# ------------------------------------------------------------------ placement (gpt_oss fused_decode/stream.py)


def _f32_bits(v) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _page_bytes(tiles: int, tile_bytes: int) -> int:
    """Largest NOC packet holding whole tiles that divides a `tiles`-tile block."""
    return max(d for d in range(1, tiles + 1) if tiles % d == 0 and d * tile_bytes <= MAX_PACKET_BYTES) * tile_bytes


def bank_workers(mesh):
    """[logical worker core] per DRAM bank: the optimal NOC0 reader cores (one device)."""
    a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, 0))
    return [a[b] for b in sorted(a)]


def row_placement(mesh, per_bank: int, exclude=()):
    """per_bank logical reader cores per DRAM bank, on the row of the bank's optimal NOC0 worker: nearest that worker
    first, a row shared by two banks split at the right bank's worker column, a bank short of cores on its segment
    topped up from the rest of its row, then the row above (then below) (gpt_oss: 490 GB/s vs 464 for readers spread
    over neighbouring rows).  Returns {bank: [CoreCoord] * per_bank}."""
    opt = bank_workers(mesh)
    grid = mesh.compute_with_storage_grid_size()
    used = {tuple(c) for c in exclude}
    out, cand = {}, {}
    for b, w in enumerate(opt):
        mates = sorted(c.x for c in opt if c.y == w.y)
        k, n = mates.index(w.x), len(mates)
        lo = w.x if k else 0
        hi = mates[k + 1] if k + 1 < n else grid.x
        cand[b] = [(w.y, range(lo, hi)), (w.y, range(grid.x)), (w.y - 1, range(grid.x)), (w.y + 1, range(grid.x))]
        out[b] = []
    for phase in range(len(next(iter(cand.values())))):  # every bank's segment before any bank takes leftovers
        for b, w in enumerate(opt):
            y, xs = cand[b][phase]
            if not 0 <= y < grid.y:
                continue
            for x in sorted(xs, key=lambda x: (abs(x - w.x), x)):
                if len(out[b]) < per_bank and (x, y) not in used:
                    used.add((x, y))
                    out[b].append(ttnn.CoreCoord(x, y))
    for b in out:
        assert len(out[b]) == per_bank, f"row placement: {len(out[b])} cores for bank {b}"
    return out


EXCLUDE_EXTRA: list = []  # logical cores every placement keeps free (bench hook: an emulated harvested column)


def group_placement(opt, grid, noc, per_bank: int, group: int, exclude=()):
    """K-M: `per_bank` row-group windows per DRAM bank.  A window = `group` adjacent logical cores of ONE grid row whose NoC (virtual) x
    are consecutive (a multicast rectangle must not span a non-worker column), sender = the end nearest the bank's optimal worker
    (it reads DRAM), the other cores = receivers (block 1 .. group - 1 by increasing x); the sender is ALWAYS the low-x end: the NoC0 multicast
    then runs east (+x, the NoC0 direction) over the receivers only; a sender at the high-x end would send west on NoC0 and wrap round the
    whole row (audit D-790 finding 2).  Nearest row first (the bank's own row, then y -/+ 1, 2 ...), then the sender x nearest the bank's worker.  opt: [(x, y)] per bank; grid: (gx, gy); noc: (x, y) -> (nx, ny).
    Returns {bank: [[(x, y)] * group, ...]}: every group sender first (block 0)."""
    gx, gy = grid
    used = {tuple(c) for c in exclude}

    def ok(y, x0):
        cells = [(x0 + i, y) for i in range(group)]
        if any(c in used for c in cells):
            return False
        n = [noc(c) for c in cells]
        return all(n[i + 1][0] == n[i][0] + 1 and n[i + 1][1] == n[i][1] for i in range(group - 1))

    def greedy(order):
        used.clear()
        used.update(tuple(c) for c in exclude)
        out = {b: [] for b in range(len(opt))}
        for _ in range(per_bank):
            for b in order:
                wx, wy = opt[b]
                best = None
                for dy in sorted(range(-gy + 1, gy), key=lambda d: (abs(d), d)):
                    if not 0 <= wy + dy < gy:
                        continue
                    for x0 in range(gx - group + 1):
                        if ok(wy + dy, x0):
                            d = abs(x0 - wx)  # the sender is cells[0] = x0
                            if best is None or (d, x0) < best[:2]:
                                best = (d, x0, wy + dy)
                    if best:
                        break  # the nearest row with a free window
                if not best:
                    return None, b
                _, x0, y = best
                cells = [(x0 + i, y) for i in range(group)]  # sender first (low x), receivers east of it
                used.update(cells)
                out[b].append(cells)
        return out, None

    # greedy in bank order; if that fragments the rows (a later bank finds no free window) retry with other bank orders (fallback)
    order = list(range(len(opt)))
    rnd = random.Random(0)
    tries = [order] + [order[i:] + order[:i] for i in range(1, len(order))] + [order[::-1]]
    out, bad = None, None
    for k in range(400):
        out, bad = greedy(tries[k] if k < len(tries) else rnd.sample(order, len(order)))
        if out is not None:
            return out
    assert False, f"group placement: no free window of {group} cores for bank {bad} (greedy + {k + 1} bank orders)"


class _BankStreamOp:
    """`readers` cores per DRAM bank (row_placement), each with a NOC virtual channel distinct from earlier cores on the
    same row (as the DeepSeek DRAM-streaming matmul assigns them), coalesced into one CoreRangeSet.

    `group` > 1 (K-M, 32 rows): every reader is the SENDER of a row group of `group` cores (``group_placement``): it streams its
    weights from DRAM, the other cores of the group get every chunk by multicast and compute the other row blocks.  ``assignments``
    then lists ALL cores (sender first per group), ``blk[(x, y)]`` is the core's row block, ``rg_args[(x, y)]`` its 8 multicast
    runtime args (``rg_mc.h``)."""

    def __init__(self, mesh, readers: int, exclude=(), group: int = 1):
        self.mesh, self.readers, self.group = mesh, readers, group
        self.banks = mesh.dram_grid_size().x
        self.blk, self.rg_args = {}, {}
        if group > 1:
            self._group_assignments(mesh, readers, group, list(exclude) + EXCLUDE_EXTRA)
            return
        placed = row_placement(mesh, readers, exclude)
        placed = [(c, b, r) for b in range(self.banks) for r, c in enumerate(placed[b])]
        vcs = []
        for i, (core, bank, r) in enumerate(placed):
            vc = (bank + r) & 0x3
            for j in range(i):
                if placed[j][0].y == core.y and vcs[j] == vc:
                    vc = (vc + 1) & 0x3
            vcs.append(vc)
        self.assignments = [(c, b, r, v) for (c, b, r), v in zip(placed, vcs)]
        self._merge_cores()

    def _merge_cores(self):
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.assignments[0][0], self.assignments[0][0])])
        for c, *_ in self.assignments[1:]:
            self.cores = self.cores.merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]))

    def _group_assignments(self, mesh, readers, group, exclude):
        opt = [(int(c.x), int(c.y)) for c in bank_workers(mesh)]
        g = mesh.compute_with_storage_grid_size()

        def noc(c):
            w = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
            return int(w.x), int(w.y)

        placed = group_placement(opt, (g.x, g.y), noc, readers, group, exclude)
        self.groups, self.assignments, vcs = [], [], {}
        for b in range(self.banks):
            for r, cells in enumerate(placed[b]):
                s = cells[0]  # sender: a distinct VC among the senders of its row (as the K2a placement)
                vc = (b + r) & 0x3
                while any(k[1] == s[1] and v == vc for k, v in vcs.items()):
                    vc = (vc + 1) & 0x3
                vcs[s] = vc
                rx = [noc(c) for c in cells[1:]]
                rect = (min(p[0] for p in rx), min(p[1] for p in rx), max(p[0] for p in rx), max(p[1] for p in rx))
                sx, sy = noc(s)
                self.groups.append(dict(bank=b, r=r, cells=cells, rect=rect, sender_noc=(sx, sy)))
                for m, c in enumerate(cells):
                    cc = ttnn.CoreCoord(*c)
                    self.assignments.append((cc, b, r, vcs[s]))
                    self.blk[c] = m
                    self.rg_args[c] = [m, group - 1, *rect, sx, sy]
        self._merge_cores()

    def _cb(self, index, dtype, page, pages, tile=None):
        kwargs = dict(buffer_index=index, data_format=dtype, page_size=page)
        if tile is not None:
            kwargs["tile"] = ttnn.TileDescriptor(ttnn.Tile(tile))
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=self.cores, format_descriptors=[ttnn.CBFormatDescriptor(**kwargs)]
        )


# ------------------------------------------------------------------ gate|up stream (P2a)


class GateUpStream(_BankStreamOp):
    """(x, ids, scores, weights, act): act[j] = score_j[:, None] * silu(x @ Wg_e) * (x @ Wu_e) for the active experts
    e = ids[1 + j], j < A.  x: bf16 TILE [32, K] (DRAM); ids: uint16 ROW_MAJOR [1, 128]; scores: bf16 ROW_MAJOR
    [E_local, 32]; weights: gate_up_layout stream tensor; act: bf16 TILE [max_active * 32, I] (slot j = rows 32 j ..).
    """

    def __init__(
        self,
        mesh,
        hidden: int,
        inter: int,
        readers: int = 2,
        fidelity=ttnn.MathFidelity.LoFi,
        fp32_acc: bool = True,
        defines=None,
        score_depth: int = 4,
        x_rows: int = 32,
    ):
        super().__init__(mesh, readers)
        self.x_rows = x_rows  # != 32 only with COMPUTE_ONLY (timing experiments with short in0 tiles)
        self.kt, self.it = hidden // TILE, inter // TILE
        self.P = self.it // self.banks
        assert self.P % readers == 0, f"{self.P} column pairs per bank do not split over {readers} readers"
        self.pairs = self.P // readers
        self.col_bytes = self.kt * BFP4_TILE_BYTES
        self.expert_stride = 2 * self.P * self.col_bytes
        self.page_bytes = _page_bytes(self.kt, BFP4_TILE_BYTES)
        self.fidelity, self.fp32_acc, self.defines, self.score_depth = fidelity, fp32_acc, defines or [], score_depth
        # custom_mm audit 1 guards (E2): a short in0 tile is only consistent where the dataflow does not touch x / act pages
        names = {(d[0] if isinstance(d, (tuple, list)) else str(d).split("=")[0]) for d in self.defines}
        if x_rows != 32:
            assert (
                "COMPUTE_ONLY" in names
            ), "x_rows != 32 needs COMPUTE_ONLY: xg_writer/xd_* hard-code 2048 B tiles (audit F3)"
        if "USE_CUSTOM_MM" in names:
            assert x_rows in (1, 2, 4, 8), f"custom_mm in0 tile height must be 1/2/4/8, got {x_rows}"
            assert self.kt <= 255, "custom_mm: kt above 255 needs the in0 page to be exactly the two faces"
            assert "NO_EPI" in names, "USE_CUSTOM_MM needs NO_EPI in xg_compute.cpp (audit F1/F2; #error in the kernel)"

    def weight_rows(self, experts: int) -> int:
        return experts * 2 * self.P * self.kt * TILE

    def __call__(self, x, ids, scores, weights, act):
        cb_x, cb_w, cb_idx, cb_meta, cb_ids, cb_scr, cb_score, cb_pre, cb_act = 0, 1, 2, 3, 4, 5, 6, 16, 17
        cbs = [
            self._cb(
                cb_x,
                ttnn.bfloat16,
                self.x_rows * 64,
                self.kt,
                tile=None if self.x_rows == 32 else [self.x_rows, TILE],
            ),
            self._cb(cb_w, ttnn.bfloat4_b, BFP4_TILE_BYTES, 3 * self.kt),
            self._cb(cb_idx, ttnn.uint16, IDS_PAGE_BYTES, 1),
            self._cb(cb_meta, ttnn.bfloat16, 64, 1, tile=[1, TILE]),
            self._cb(cb_ids, ttnn.uint16, IDS_PAGE_BYTES, 1),
            self._cb(cb_scr, ttnn.bfloat16, 64 * MAX_ACTIVE, 1),
            self._cb(cb_score, ttnn.bfloat16, BF16_TILE_BYTES, self.score_depth),
            self._cb(
                cb_pre, ttnn.bfloat16, self.x_rows * 64, 2, tile=None if self.x_rows == 32 else [self.x_rows, TILE]
            ),
            self._cb(
                cb_act, ttnn.bfloat16, self.x_rows * 64, 2, tile=None if self.x_rows == 32 else [self.x_rows, TILE]
            ),
        ]
        for i in (cb_x, cb_pre, cb_act):  # E4: the tiny-tile descriptors cannot be dropped by a refactor
            f = next(c for c in cbs if c.format_descriptors[0].buffer_index == i).format_descriptors[0]
            assert f.page_size == self.x_rows * 64, f"cb {i}: page {f.page_size} != x_rows * 64"
            assert (f.tile.height == self.x_rows) if self.x_rows != 32 else True, f"cb {i}: tile height != x_rows"
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, bank, r, vc in self.assignments:
            reader_rt[core.x][core.y] = [
                weights.buffer_address(),
                ids.buffer_address(),
                bank,
                vc,
                r * 2 * self.pairs * self.col_bytes,
            ]
            writer_rt[core.x][core.y] = [
                x.buffer_address(),
                act.buffer_address(),
                ids.buffer_address(),
                scores.buffer_address(),
                bank * self.P + r * self.pairs,
            ]
        reader_ct = [cb_w, cb_idx, cb_meta, self.kt, 2 * self.pairs, self.expert_stride, BFP4_TILE_BYTES]
        reader_ct += [self.page_bytes, IDS_PAGE_BYTES] + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
        writer_ct = [cb_x, cb_act, cb_score, cb_ids, cb_scr, self.kt, self.pairs, self.it, self.score_depth]
        writer_ct += [IDS_PAGE_BYTES, 64]
        for t in (x, act, ids, scores):
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        compute_ct = [cb_x, cb_w, cb_meta, cb_score, cb_pre, cb_act, self.kt, self.pairs]
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xg_reader.cpp"),
                core_ranges=self.cores,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                defines=self.defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xg_writer.cpp"),
                core_ranges=self.cores,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                defines=self.defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xg_compute.cpp"),
                core_ranges=self.cores,
                compile_time_args=compute_ct,
                runtime_args=[],
                defines=self.defines,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=self.fidelity, fp32_dest_acc_en=self.fp32_acc, math_approx_mode=False
                ),
            ),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return ttnn.generic_op([weights, x, ids, scores, act], program)
