# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PACKED_SELECTIVE_FETCH (IX.2, OWNER 2026-12-02): index first, then a bulk fetch of only the selected history rows.

A packed chunk's KV source s (layer 2 first) sends every segment's whole compressed history to that segment's chips
(tt/gather_hide.Hide: the gather engine's H(s) / T(s) pieces, ~81 MB a chip at 1M), although each chip's queries read
only the rows their top-k names (IX.1: ~6-7.5 % of layer 2's history a chip at 1M). With this switch the history of a
selective source is not sent ahead. After the source's indexer top-k, ONE launch of ttnn.bringup.gather_engine's
SELECT program (gather_engine_ttnn/device/kernels/select_*.cpp; the expert exchange's logic: each owner knows which
rows go to which chip and sends them in bulk, full payloads):

  1. every chip turns its top-k rows (tt/sparse_attention._topk_rows: history-buffer rows v = q R + l, owner q's local
     row l) into one request bitmap an owner, on 32 worker cores, and exchanges them (one packet an owner);
  2. each owner reads the requested records of its history (the segment's packed record buffers, as the engine's
     pieces read them) and sends each requester ITS rows, ascending, packed 19 a packet (one DRAM bank class of the
     destination a packet, <= 6208 B) into the requester's history buffer at [q R, q R + count): the buffer's own
     layout with only the selected rows a owner (the compact staging table);
  3. the top-k rows are remapped in place on the device: v -> q R + (selected rows of owner q below l), the row of v
     in the compact table.

sparse_sdpa of the layers reading the source (2-7 for source 2) then reads the same record bytes in the same order:
bit-identical to the gather-all path. The history is still packed whole ahead (the packs are hidden in the engine's
regions; the owners' sends read the records) and the index keys are still sent ahead (the indexer reads every key).

Per-chunk values (rule 20): the generation, the slab rows R and its reciprocal, the destination map (each chip's
segment) and every segment's record buffers / packed split are runtime values of one cached program a plan
(geometry: mesh, cores, links, top-k shape, request page size); the top-k rows, the history buffer and the scratch
are io tensors (addresses patched). No host table, no host transfer.
"""

from __future__ import annotations

import time

import ttnn

from .settings import settings

NW = 8  # destination-map words (tt/gather_engine.NW)
WORKERS = 32  # request / remap cores a chip
SPIN = 1 << 28
SLOTS = 8 * 19  # record slots a port's block (8 DRAM bank classes x 19 records of 320 B: a 6208 B payload each)
STATS = {"calls": 0, "host_s": 0.0}


def sources() -> frozenset:
    """The KV sources whose history is fetched selectively (PACKED_SELECTIVE_FETCH, read per packed chunk): "off" none,
    "on" / "2" layer 2, "2,8" ..."""
    v = str(settings.get("PACKED_SELECTIVE_FETCH")).strip()
    if v in ("off", "", "0"):
        return frozenset()
    if v == "on":
        return frozenset({2})
    if v == "all":
        return frozenset({2, 8, 14})
    return frozenset(int(x) for x in v.replace("+", ",").split(",") if x)


def min_hist() -> int:
    return int(settings.get("SELECTIVE_FETCH_MIN_HIST"))


def request_bytes(R: int) -> int:
    """Bytes of one owner's request bitmap page: R bits in 32-bit words, padded to 64 B."""
    return -(-(-(-int(R) // 32) * 4) // 64) * 64


def worker_cores(mesh, exclude: set, n: int = WORKERS) -> list:
    """``n`` logical cores of the compute grid (row-major from (0, 0)) not in ``exclude`` (the engine's column)."""
    g = mesh.compute_with_storage_grid_size()
    out = []
    for y in range(int(g.y)):
        for x in range(int(g.x)):
            if (x, y) in exclude:
                continue
            out.append(ttnn.CoreCoord(x, y))
            if len(out) == n:
                return out
    return out


class Select:
    """The SELECT plan of one mesh, engine placement, top-k shape [q_rows, kw] and request page RB (made once)."""

    def __init__(self, mesh, eng, q_rows: int, kw: int, rb: int, ns: int):
        self.mesh, self.eng = mesh, eng
        self.n, self.C, self.L = eng.n, eng.C, eng.L
        self.q_rows, self.kw, self.rb, self.ns = int(q_rows), int(kw), int(rb), int(ns)
        assert self.rb % 64 == 0 and self.rb <= eng.payload, (self.rb, eng.payload)
        busy = {(int(c.x), int(c.y)) for c in eng.cores}
        self.workers = worker_cores(mesh, busy)
        assert len(self.workers) == WORKERS, len(self.workers)
        hc = eng.cores[0]
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
        go = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in list(eng.cores[1:]) + list(self.workers)])
        # (load time: requests, data, barrier, expected on the home core; the go word on every port and worker)
        self.sems = [ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL) for _ in range(4)]
        self.sems.append(ttnn.create_global_semaphore(mesh, go, 0, ttnn.BufferType.L1_SMALL))
        sem_addr = [int(ttnn.get_global_semaphore_address(s)) for s in self.sems]
        self.scratch = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 3 * self.n, self.rb]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        consts = [self.n, self.C, self.L, SPIN, eng.payload, self.ns, len(self.workers), self.rb]
        consts += [self.q_rows, self.kw, SLOTS, int(hc.x), int(hc.y), len(eng.cores) - 1]
        for pc in eng.cores[1:]:
            consts += [int(pc.x), int(pc.y)]
        for wc in self.workers:
            consts += [int(wc.x), int(wc.y)]
        groups = []
        for r in range(eng.R_mesh):
            for c in range(eng.C):
                gq = []
                for d in sorted(eng.chips[(r, c)]):
                    p = eng.chips[(r, c)][d]
                    for li in range(eng.L):
                        gq += [int(p["peer"][0]), int(p["peer"][1]), int(p["links"][li]), li]
                groups.append(gq)
        self.plan = ttnn.bringup.gather_engine_plan(2, eng.R_mesh, eng.C, consts, groups, sem_addr)
        self.gen = 0
        self.diag = 0  # (diagnostic, tests only: kernel phase skips, select_common.hpp diag_bits; outputs then wrong)

    def __call__(self, pos: ttnn.Tensor, out: ttnn.Tensor, entries: list, dest: list, R: int) -> None:
        """``pos`` [1, 1, q_rows, kw] uint32 (history-buffer rows q R + l, 0xFFFFFFFF none; remapped in place to the
        compact rows), ``out`` the history buffer [1, 1, n R, page] (each chip receives its selected rows, owner q's
        at [q R, ..)), ``entries`` [(record buffer A, record buffer B, h)] a segment (rows < h from A, else B),
        ``dest`` per chip (chip-linear) its entry index or None."""
        t0 = time.perf_counter()
        R = int(R)
        assert len(entries) <= self.ns and len(dest) == self.n, (len(entries), len(dest))
        assert request_bytes(R) <= self.rb, (R, self.rb)
        assert int(pos.shape[-2]) == self.q_rows and int(pos.shape[-1]) == self.kw, (pos.shape, self.q_rows)
        assert int(out.shape[-2]) >= self.n * R, (out.shape, self.n, R)
        self.gen = (self.gen + 1) & 0x3FFFFFFF or 1
        words = [0] * NW
        for d, e in enumerate(dest):
            v = 0xF if e is None else int(e)
            words[d // 8] |= v << (4 * (d % 8))
        assert R < (1 << 24), R
        vals = [self.gen, R | ((int(self.diag) & 0xFF) << 24), (1 << 32) // R + 1] + words
        for k in range(self.ns):
            if k < len(entries) and entries[k] is not None:
                a, b, h = entries[k]
                vals += [int(a.buffer_address()), int(b.buffer_address()), int(h)]
            else:
                vals += [0, 0, 0]
        ttnn.bringup.gather_engine([pos, out, self.scratch], self.plan, [v & 0xFFFFFFFF for v in vals])
        STATS["calls"] += 1
        STATS["host_s"] += time.perf_counter() - t0


_SEL: dict = {}


def select(mesh, q_rows: int, kw: int, R: int, ns: int) -> Select:
    """The mesh's SELECT plan for this top-k shape and slab size (made once; the engine's cores and links)."""
    from . import gather_engine

    eng = gather_engine.engine(mesh)
    rb = request_bytes(R)
    key = (id(mesh), int(q_rows), int(kw), rb, int(ns), id(eng))
    hit = _SEL.get(key)
    if hit is None or hit[0] is not mesh:
        hit = _SEL[key] = (mesh, Select(mesh, eng, q_rows, kw, rb, ns))
    return hit[1]
