# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone Ph2 (relpf/pone/PLAN.md, track "apc"): rel7's device-resident paged APC as P's prefix cache, working on P's state in
rel7's store (tt/p_store.py, track "store"). Switch ``DSV41_PONE_APC=1`` (default off; with ``DSV41_APC_PAGED=1``).

What is reused as it is: the block index (tt/apc_paged.BlockIndex: 512 grid, chained sha256 keys, refcounted pool pages,
key / halo slots, LRU, reservations, image key salt), the pool allocator on top of it (apc_paged_model.IndexAllocator:
a hit's shared pages ARE the pool pages P reads, no latent copy), the plugin hook, the Engram history restore, the image
keys (tt/image_keys.py, DSV41_APC_IMG_KEYS). What changes (``PoneApc``):

  keys    the key store holds bfloat8_b tiles in the DECODE key slab layout (``k_cache`` of the index-key owners 2 / 8 / 14
          / 20; column-sharded: entry e on column e % cols at local row e // cols, so a 512-token block is 1 (ratio 2) or 2
          (ratio 1) tile rows on every column). Save = k_cache block -> slot, load = slot -> k_cache block: raw tile-page
          copies (paged_kernels/key_blocks.cpp), bit-exact, 21.25 KiB a block a chip (rel7's bf16 store: 40 KiB).
          ``k_head`` (the replicated head slab, entries < n_head) is rebuilt from k_cache after a load (the fast key
          hand-off's own all_gather over the row, rel7 dsv41_model._kx_fast) when the decode can score it (``head_needed``).
  halos   part A = P's layers whose window carry exists at every chunk end (PONE_APC_PART_A, default 0-19: DECODER_SKIP=
          decode; TODO(D4) layer 20), part B = layers that run only inside the zone (PONE_APC_PART_B, default none until the
          tail track lands; TODO(tail)). A record is the 128 window rows [s - 128, s) of every layer of the part, bf16
          ROW_MAJOR (P's carry format), copied page by page (paged_kernels/halo_rows.cpp) from P's carry rows (save) / into
          the store's per-user halos (restore; ST-3, TODO(store)).
  publish ``commit`` after each P chunk [lo, hi): every 512-block that ends in (lo, hi] is published with its keys; a halo A
          (and B) record only where P's carry exists: the chunk end hi (thinned like rel7: at most about HALO_BUDGET records
          a prompt) and the TIP (the last multiple of 512 <= n, the next turn's resume point), taken by a halo TAP inside
          the last chunk (P's window pin, d_p tt/halo_tap.py) or at the chunk end when the tip is one.
  resume  ``begin`` binds the reservation (``plan_hit`` on the scheduler thread, hit <= n - 128), adopts the shared pages, loads
          the keys into k_cache / k_head and the halos into the store's per-user halos; P then starts at h (write_from = h,
          no replay). A lost reservation starts at 0. Hits are not planned while the store cannot resume (ST-2: P reads its
          history from the store; ``resume_ok``).
  release a request's references go back through the pool release (IndexAllocator.release -> drop_user), as in rel7; the
          scheduler's cancel (plugin cancel_model_hit) drops an unbound reservation.

``ApcBackend`` is the PBackend (tt/pone_driver.py, track "sched") side: it wraps the store / P backend and adds the bind,
restore, tap and commit around its chunks. ``supported()`` (apc_paged_model) needs no single chunk trace, chunk 512 or Up == U
in this mode: the APC runs at B=16 too. Cross-row copies (DSV41_APC_PAGED_XROW) stay off here (TODO).

Allocation rule: ``build`` allocates every store / table before rel7's first trace capture and compiles every program
(``warm``); the per-call temporaries (P's carry rows, the head rebuild) are freed before the call returns.
"""

from __future__ import annotations

import itertools
import os
import time

import numpy as np
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as APM
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.deepseek_v41_flash_d_p.tt.pf2_flags import on as pf2_on

GRID = 512
WINDOW = 128
HALO_W = 512
KEY_DIM = 128
BFP8_TILE = 1088
TILES_W = KEY_DIM // 32
SKIP = 0xFFFFFFFF
ROW_B = HALO_W * 2  # one bf16 window row
HALO_PAGES_RM = WINDOW  # ROW_MAJOR: one page per row

DEFAULT_KEY_BLOCKS = 2048
DEFAULT_HALO_A = 128
DEFAULT_HALO_B = 48


def _ttnn():
    import ttnn

    return ttnn


# ---- switches -------------------------------------------------------------------------------------------------------------------------
def enabled():
    """``DSV41_PONE_APC=1`` (default off): the paged APC runs on P's state (with ``DSV41_APC_PAGED=1``)."""
    return os.environ.get("DSV41_PONE_APC", "0") == "1"


def _layers(spec):
    """'0-19' / '0,1,5' / '' -> tuple of layers"""
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return tuple(sorted(set(out)))


def tail_on():
    """the tail track's switch (``PONE_TAIL=1``: P runs layers 20-39 in the zone, D4)"""
    return os.environ.get("PONE_TAIL", "0") == "1"


def part_layers():
    """{"A": layers whose carry exists at every chunk end, "B": layers run only inside the zone (empty: no part B)}. D4 (user 12-03): R = 3072, layer 20
    KV-only outside the zone (no window rows there) -> A = 0-19 (PONE_APC_PART_A), B = 20-39 with the tail (PONE_APC_PART_B; default 20-39 when
    PONE_TAIL=1, else empty)."""
    a = _layers(os.environ.get("PONE_APC_PART_A", "0-19"))
    b = _layers(os.environ.get("PONE_APC_PART_B", "20-39" if tail_on() else ""))
    assert not set(a) & set(b), (a, b)
    return {"A": a, "B": b}


def zone_tokens():
    """the zone R (the prompt's last R tokens run part B): PONE_APC_ZONE, else the tail's PONE_TAIL_R (default 3072, D4) when PONE_TAIL=1, else 0 (no
    tail: part B empty, and zone 0 puts p0 at the prompt's last block: no hit needs a halo B)."""
    v = os.environ.get("PONE_APC_ZONE")
    if v is None:
        v = os.environ.get("PONE_TAIL_R", "3072") if tail_on() else "0"
    return max(0, int(v))


B_EXACT_ROWS = (
    19 * 127 + 128
)  # (tail's p_tail.halo_exact, uniform zone: layer L's input exact from zf + (L - 19) 127; rows [s - 128, s) of 20-39)


def halo_b_ok(s, total, zf=None, carried=None):
    """may a halo B record (layers 20-39's window rows [s - 128, s)) be published at block end ``s`` of a prompt of ``total`` tokens (state/pone_apc_to_tail.md,
    tail's p_tail.halo_exact)? ``zf``: the start of this request's first zone chunk (None: no zone chunk ran yet); ``carried``: the decoder layers' carry was
    restored at that position (a resume with a halo B record: their rows are complete from there). PONE_APC_B_RULE: ``zone`` (default, D4's uniform zone: exact
    iff s >= zf + 2541 (B_EXACT_ROWS); everywhere when zf == 0 or after a restored carry), ``exact:<k>`` (n - s <= k: a staircase anchored at n), ``tip`` (only the
    tip: the staircase anchored at the tip, T-stair). The index's own zone rule (block start inside the zone) applies on top.
    """
    rule = os.environ.get("PONE_APC_B_RULE", "zone")
    if rule == "tip":
        return int(s) == tip_of(total)
    if rule.startswith("exact:"):
        return int(total) - int(s) <= int(rule.split(":", 1)[1])
    if carried is not None and int(s) > int(carried):
        return True
    if zf is None:
        return False
    return int(zf) == 0 or int(s) >= int(zf) + int(os.environ.get("PONE_APC_B_EXACT_ROWS", str(B_EXACT_ROWS)))


def env_sizes():
    g = lambda k, d: int(os.environ.get(k, str(d)))
    return (
        g("DSV41_APC_PAGED_HALO_A", DEFAULT_HALO_A),
        g("DSV41_APC_PAGED_HALO_B", DEFAULT_HALO_B),
        g("DSV41_APC_PAGED_KEYBLOCKS", DEFAULT_KEY_BLOCKS),
    )


def head_mode():
    """PONE_APC_HEAD: auto (default: rebuild k_head after a key load when the request can decode in head mode, i.e. its prompt ends
    below the head range), 1 (always), 0 (never)."""
    return os.environ.get("PONE_APC_HEAD", "auto")


# ---- CPU geometry ---------------------------------------------------------------------------------------------------------------------
class KeyBlockGeom:
    """512-token key blocks of one decode key slab (``k_cache`` [U, 1, NL, 128] bfloat8_b per chip): block i = entries
    [Cc i, Cc (i + 1)), Cc = 512 / ratio. Column-sharded (entry e on column e % cols, local row e // cols): block i is
    local rows [i * Cc / cols, (i + 1) * Cc / cols) on every column; unsharded: rows [i Cc, (i + 1) Cc). ``nrb`` tile rows,
    ``NP`` tile pages (4 tile columns) a block; user u's block i = slab pages u * DP + i * NP + [0, NP)."""

    def __init__(self, ratio, cs, nl_local, cols):
        self.ratio, self.cs, self.cols = int(ratio), bool(cs), int(cols)
        c = self.cols if self.cs else 1
        Cc = GRID // self.ratio
        assert Cc % (32 * c) == 0, f"a 512-token block (ratio {ratio}) must be whole tile rows on each of {c} column(s)"
        self.NL = int(nl_local)
        assert self.NL % 32 == 0, self.NL
        self.nrb = Cc // c // 32
        self.NP = self.nrb * TILES_W
        self.DP = self.NL // 32 * TILES_W
        self.max_blocks = (self.NL // 32) // self.nrb
        self.block_bytes = self.NP * BFP8_TILE

    @classmethod
    def of(cls, ix, cols):
        return cls(ix.ratio, ix.cs, int(ix.k_cache.shape[2]), cols)

    def slab_pages(self, u, i):
        return [int(u) * self.DP + int(i) * self.NP + p for p in range(self.NP)]


def block_ends(lo, hi, total):
    """the 512-grid block ends s with lo < s <= min(hi, total): the blocks a chunk [lo, hi) completes"""
    s0 = (int(lo) // GRID + 1) * GRID
    return list(range(s0, min(int(hi), int(total)) + 1, GRID))


def tip_of(total):
    """the last 512-block end of a prompt of ``total`` tokens (the boundary its next turn resumes at)"""
    return int(total) // GRID * GRID


def halo_spacing(total, budget, thin=1):
    """tokens between two halo A records of one prompt (rel7's thinning: at most about ``budget`` records a prompt; the tip always)"""
    nb = int(total) // GRID
    t = max(int(thin), -(-nb // int(budget))) if int(budget) > 0 else int(thin)
    return max(1, t) * GRID


def block_row(i0, slots, width):
    """one key-block table row: [i0, n, slot_0, ..., slot_{n-1}, SKIP, ...] (None / negative slot = SKIP: that block is left alone)"""
    slots = list(slots)
    assert len(slots) + 2 <= width, f"{len(slots)} blocks do not fit a table row of {width}"
    row = [SKIP] * int(width)
    row[0], row[1] = int(i0), len(slots)
    for j, s in enumerate(slots):
        row[2 + j] = SKIP if (s is None or int(s) < 0) else int(s)
    return row


def table_host_values(n_rows, width, entries):
    """int64 [n_rows, width] all SKIP, row k = entries[k] (a full row list) -> the host values of a table"""
    t = torch.full((int(n_rows), int(width)), SKIP, dtype=torch.int64)
    for k, row in entries.items():
        t[int(k)] = torch.tensor(row, dtype=torch.int64)
    return t


def slot_row(slot):
    return [SKIP if (slot is None or int(slot) < 0) else int(slot)] + [SKIP] * 31


def head_entries(ix, total):
    """entries of the replicated head slab a request needs after a key load (0: none): with ``auto`` only a request whose prompt ends
    below the head range (it may decode in head mode); rel7's DSV41_KX_FAST_HEAD_SKIP rule"""
    if ix is None or not getattr(ix, "cs", False) or getattr(ix, "k_head", None) is None:
        return 0
    mode = head_mode()
    if mode == "0":
        return 0
    NH = int(ix.k_head.shape[2])
    if mode == "auto" and int(total) // int(ix.ratio) >= NH:
        return 0
    return NH


# ---- device: launches -----------------------------------------------------------------------------------------------------------------
def _acc(t):
    ttnn = _ttnn()
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _launch(kernel, core_args, ct, common, tensors, cb_bytes, tag):
    """one generic_op data-movement program: ``core_args`` [(CoreCoord, [runtime args])]; the last tensor is the one written"""
    ttnn = _ttnn()
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR

    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _ in core_args])
    cb = ttnn.CBDescriptor(
        total_size=int(cb_bytes),
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=int(cb_bytes))],
    )
    rta = ttnn.RuntimeArgs()
    for c, a in core_args:
        rta[c.x][c.y] = a
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{kernel}",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=rta,
        common_runtime_args=common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (int(tag) << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    ttnn.generic_op(tensors, prog)


def key_blocks(slab, tab, store, users, geom, direction, cpu=8):
    """save (store[slot_j] = slab block i0 + j) / load (the inverse) of every user's table row (paged_kernels/key_blocks.cpp)"""
    ttnn = _ttnn()
    d = {"save": 0, "load": 1}[direction]
    W = int(tab.shape[-1])
    K = int(store.shape[0])
    cpu = max(1, int(cpu))
    ct = [geom.NP, geom.DP, BFP8_TILE, 0, K, W, d, cpu, geom.max_blocks] + _acc(slab) + _acc(tab) + _acc(store)
    core_args = [(ttnn.CoreCoord(c, u), [u, c]) for u in range(int(users)) for c in range(cpu)]
    cb = (W * 4 + 63) // 64 * 64 + geom.NP * BFP8_TILE
    tensors = [slab, tab, store] if d == 0 else [store, tab, slab]
    _launch(
        "key_blocks.cpp",
        core_args,
        ct,
        [slab.buffer_address(), tab.buffer_address(), store.buffer_address()],
        tensors,
        cb,
        0xA1,
    )


def halo_rows(tab, store, halos, lanes, direction, ncores=8, page_b=ROW_B, ppu=HALO_PAGES_RM, addrs=None):
    """save (store record <- halos) / restore (halos <- store record) of every lane's slot (paged_kernels/halo_rows.cpp). ``addrs``
    (PONE_APC_CONTIG_ROWS, ``HaloRecords.run_contig``): the base address the kernel uses for each layer's halo instead of
    ``halos[l].buffer_address()`` (layer l's rows inside ONE interleaved tensor); a tensor listed several times is passed once
    """
    ttnn = _ttnn()
    NL = len(halos)
    d = {"save": 0, "restore": 1}[direction]
    assert NL and int(store.shape[0]) % NL == 0 and ppu % ncores == 0
    assert addrs is None or len(addrs) == NL, (NL, addrs)
    K = int(store.shape[0]) // NL
    PPC = ppu // ncores
    ct = [NL, int(lanes), ppu, PPC, d, int(page_b), 0, K] + _acc(tab) + _acc(store) + _acc(halos[0])
    core_args = [(ttnn.CoreCoord(c, 0), [c]) for c in range(ncores)]
    common = [tab.buffer_address(), store.buffer_address()] + (
        [int(a) for a in addrs] if addrs is not None else [h.buffer_address() for h in halos]
    )
    hs = list({id(h): h for h in halos}.values())  # (the per-layer path: every tensor distinct, the list as before)
    tensors = [tab] + hs + [store] if d == 0 else [tab, store] + hs
    _launch("halo_rows.cpp", core_args, ct, common, tensors, 128 + PPC * int(page_b), 0xA2)


# ---- device: stores -------------------------------------------------------------------------------------------------------------------
class KStore:
    """The key store: per index-key owner L a [K, 1, nrb * 32, 128] bfloat8_b TILE tensor per chip (a slot = one 512-block of every
    owner; each mesh row's chips hold that row's slots); tables ``save`` [rows * U, 32] and ``load`` [rows * U, WL] uint32 (row = global
    user), all SKIP at build. Allocate before rel7's first trace capture."""

    def __init__(self, md, owners, U, K=None, cpu=8):
        ttnn = _ttnn()
        self.md, self.U = md, int(U)
        self.rows, self.cols = (int(v) for v in tuple(md.shape))
        self.K = env_sizes()[2] if K is None else int(K)
        self.cpu = int(cpu)
        self.owners = dict(owners)
        self.geom = {}
        for L, ix in self.owners.items():
            assert (
                ix.k_cache.dtype == ttnn.bfloat8_b
            ), f"layer {L}: key slab {ix.k_cache.dtype}, the raw copy needs bfloat8_b"
            assert int(ix.k_cache.shape[0]) == self.U, (L, tuple(ix.k_cache.shape), self.U)
            self.geom[L] = KeyBlockGeom.of(ix, self.cols)
        maxb = max((g.max_blocks for g in self.geom.values()), default=0)
        self.WS = 32
        self.WL = -(-(maxb + 2) // 32) * 32
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.store = {
            L: ttnn.zeros(
                [self.K, 1, g.nrb * 32, KEY_DIM],
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=md,
                memory_config=dram,
            )
            for L, g in self.geom.items()
        }
        n = self.rows * self.U
        self.tab = {"save": self._table(n, self.WS), "load": self._table(n, self.WL)}

    def _table(self, n, width):
        ttnn = _ttnn()
        return ttnn.from_torch(
            torch.full((n, width), SKIP, dtype=torch.int64).to(torch.int32),
            device=self.md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )

    def _set(self, kind, entries):
        """entries {global user: (i0, [slots])} -> the table (h2d, non-blocking, CQ0-ordered)"""
        ttnn = _ttnn()
        dev = self.tab[kind]
        W = int(dev.shape[-1])
        vals = table_host_values(self.rows * self.U, W, {b: block_row(i0, sl, W) for b, (i0, sl) in entries.items()})
        host = ttnn.from_torch(
            vals.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )
        ttnn.copy_host_to_device_tensor(host, dev)

    def run(self, kind, entries):
        """kind save | load; entries {global user: (first block index, [slot per block])}"""
        direction = "save" if kind == "save" else "load"
        self._set(kind, entries)
        for L, g in self.geom.items():
            key_blocks(self.owners[L].k_cache, self.tab[kind], self.store[L], self.U, g, direction, self.cpu)

    def warm(self):
        """compile save and load with all-SKIP tables (before the first trace capture); touches no data"""
        for kind in ("save", "load"):
            self.run(kind, {})

    def bytes_per_chip(self):
        return self.K * sum(g.block_bytes for g in self.geom.values())

    def free(self):
        ttnn = _ttnn()
        for t in list(self.store.values()) + list(self.tab.values()):
            if t.is_allocated():
                ttnn.deallocate(t)


class HaloRecords:
    """Halo records of part A (and B): per part a [K * NL, 1, 128, 512] bf16 ROW_MAJOR tensor per chip (a record = the 128 window rows
    of every layer of the part at one block end; each mesh row's chips hold that row's records). Tables per (direction, lanes)
    [rows * lanes, 32] uint32, all SKIP at build: lanes 1 for P's carry rows (replicated: the row of the user picks the slot),
    lanes U for per-user halo tensors [U, 1, 128, 512]."""

    def __init__(self, md, parts, sizes, lanes=(1,)):
        ttnn = _ttnn()
        self.md = md
        self.rows, self.cols = (int(v) for v in tuple(md.shape))
        self.layers = {p: tuple(v) for p, v in parts.items() if v and int(sizes.get(p, 0)) > 0}
        self.K = {p: int(sizes[p]) for p in self.layers}
        self.store = {
            p: ttnn.zeros(
                [self.K[p] * len(self.layers[p]), 1, WINDOW, HALO_W],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for p in self.layers
        }
        self.tabs = {}
        for d in ("save", "restore"):
            for ln in sorted(set(int(x) for x in lanes)):
                self.tabs[(d, ln)] = self._table(self.rows * ln)

    def _table(self, n):
        ttnn = _ttnn()
        return ttnn.from_torch(
            torch.full((n, 32), SKIP, dtype=torch.int64).to(torch.int32),
            device=self.md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )

    def _set(self, direction, lanes, entries):
        """entries {table row (mesh row * lanes + lane): slot}"""
        ttnn = _ttnn()
        dev = self.tabs[(direction, int(lanes))]
        vals = table_host_values(self.rows * int(lanes), 32, {k: slot_row(s) for k, s in entries.items()})
        host = ttnn.from_torch(
            vals.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )
        ttnn.copy_host_to_device_tensor(host, dev)

    def run(self, part, direction, lanes, entries, halos):
        """``halos``: {layer: tensor [lanes, 1, 128, 512] bf16 ROW_MAJOR} of every layer of the part; entries {table row: slot}"""
        self._set(direction, lanes, entries)
        hl = [halos[L] for L in self.layers[part]]
        halo_rows(self.tabs[(direction, int(lanes))], self.store[part], hl, int(lanes), direction)

    def run_contig(self, part, entries, t, offs):
        """restore (lanes 1) of the part's layers into ONE interleaved [1, 1, nl x 128, 512] tensor ``t``: layer j's 128 rows at rows
        j x 128 (store_api.ContiguousRows). The same kernel and program (the same compile-time args) as ``run``; layer j's base address
        is t's + ``offs[j]`` (``contig_offsets``: with B DRAM banks dividing 128, page j x 128 + p of t is page p of a tensor based there)
        """
        self._set("restore", 1, entries)
        n = len(self.layers[part])
        a = int(t.buffer_address())
        halo_rows(
            self.tabs[("restore", 1)],
            self.store[part],
            [t] * n,
            1,
            "restore",
            addrs=[a + int(offs[j]) for j in range(n)],
        )

    def warm(self, halos_by_lanes):
        """compile every (part, direction, lanes) program with all-SKIP tables; ``halos_by_lanes`` {lanes: {layer: tensor}}"""
        for p in self.store:
            for d, ln in self.tabs:
                hs = halos_by_lanes.get(ln)
                if hs is not None and all(L in hs for L in self.layers[p]):
                    self.run(p, d, ln, {}, hs)

    def bytes_per_chip(self):
        return {p: self.K[p] * len(self.layers[p]) * WINDOW * ROW_B for p in self.store}

    def free(self):
        ttnn = _ttnn()
        for t in list(self.store.values()) + list(self.tabs.values()):
            if t.is_allocated():
                ttnn.deallocate(t)


def rebuild_head(ix, users_rows, n_entries, ids_cache):
    """k_head entries [0, n_entries) of local user u on mesh rows ``rows`` from the column-sharded k_cache (rel7 dsv41_model._kx_fast's
    head path: the row's local head rows gathered over the columns, de-interleaved, tiled, raw-copied). ``users_rows`` {local user: [mesh
    rows]}. ``ids_cache`` {key: persistent ids tensor} (allocated at build by ``PoneApc.build``: the warm-up call). Temporaries freed.
    """
    ttnn = _ttnn()
    from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

    md = ix.k_cache.device()
    rows, cols = (int(v) for v in tuple(md.shape))
    NH = int(ix.k_head.shape[2])
    HL = -(-(-(-NH // cols)) // 32) * 32
    NTh = HL * cols // 32 * TILES_W
    n = max(0, min(int(n_entries), NH))
    nth = -(-n // 32)
    key = ("head", NTh, int(ix.k_head.shape[0]), NH)
    ids_t = ids_cache.get(key)
    if ids_t is None:
        ids_t = ids_cache[key] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, NTh]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
    # warm-up (``users_rows`` empty): EVERY lane u, all ids SKIP: the slice program's hash holds its start [u, ...], so a lane first sliced after rel7's capture
    # would build its program then (one tracked buffer a new program: G1-op g1_ar / g1_c, store's F-S10)
    lanes = users_rows.items() if users_rows else [(u, []) for u in range(int(ix.k_cache.shape[0]))]
    for u, rsel in lanes:
        ids = torch.full((rows, NTh), SKIP, dtype=torch.int64)
        if nth and rsel:
            t = torch.arange(nth)
            pages = ((int(u) * (NH // 32) + t)[:, None] * TILES_W + torch.arange(TILES_W)[None, :]).reshape(-1)
            for r in rsel:
                ids[int(r), : pages.numel()] = pages
        host = ttnn.from_torch(
            ids.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(rows, cols)),
        )
        ttnn.copy_host_to_device_tensor(host, ids_t)
        # (each temporary is freed right after its consumer is enqueued (one queue, in order), by identity: an address-keyed dedup kept the slices alive
        # across a trace replay (G1-op g1_ar, the tracker: 2 SliceDeviceOperation outputs))
        own = (ix.k_cache, ix.k_head, ids_t)

        def done(*ts):
            for t_ in ts:
                if t_ is not None and not any(t_ is o for o in own) and t_.is_allocated():
                    ttnn.deallocate(t_)

        k8 = ttnn.slice(ix.k_cache, [int(u), 0, 0, 0], [int(u) + 1, 1, HL, KEY_DIM])
        k16 = ttnn.typecast(k8, ttnn.bfloat16)
        if k16 is not k8:
            done(k8)
        k = ttnn.to_layout(k16, ttnn.ROW_MAJOR_LAYOUT)
        if k is not k16:
            done(k16)
        g = ix.mc.allgather(k, ix.ccl, axis=1, dim=1)  # [1, cols, HL, 128]: g[:, c, l] = entry cols * l + c
        if g is not k:
            done(k)
        gp = ttnn.permute(g, (0, 2, 1, 3))
        if gp is not g:
            done(g)
        tab = ttnn.reshape(gp, [1, 1, HL * cols, KEY_DIM])  # (a view of gp where reshape can; a copy otherwise)
        tt_ = ttnn.to_layout(tab, ttnn.TILE_LAYOUT)
        if tt_ is not tab:
            # (c9z [M]: +4 live buffers a head restore = one per owner: tab was never freed. A view is gone with gp (done skips a
            # deallocated tensor); a copy is freed here)
            done(gp, tab)
        elif tab.buffer_address() != gp.buffer_address():
            done(gp)  # (tab is a copy that lives on as tt_: gp is not needed any more)
        hsrc = ttnn.typecast(tt_, ttnn.bfloat8_b)
        if hsrc is not tt_:
            done(tt_)
        row_copy_raw(ix.k_head, hsrc, ids_t, NTh, c0=0, dst_page_b=BFP8_TILE, row_b=BFP8_TILE)
        done(hsrc)


# ---- cross-row hits (DSV41_APC_PAGED_XROW=1) -------------------------------------------------------------------------------------------
XROW_KG = 128  # key blocks per staged group
XROW_KH = 32  # halo (slot, layer) blocks per stage (>= the layers of a part)


def xrow_on():
    """``DSV41_APC_PAGED_XROW=1`` (default off): a hit whose blocks live on another mesh row (no free user there) is copied into the user's row before the
    bind (d2d, rows mode), then restored like a local hit; the receiving row's blocks are published (its later hits are local)
    """
    return os.environ.get("DSV41_APC_PAGED_XROW", "0") == "1"


def dense_head():
    """PONE_APC_DENSE_HEAD=N (default 0 = off): a halo A record at EVERY chunk end inside the first N tokens of a prompt, whatever the per-prompt
    spacing (g4c_b16_44 [M]: branch points inside long prompts' heads had no record: spacing ceil(blocks / budget) ~ 40k at 645k)
    """
    return int(os.environ.get("PONE_APC_DENSE_HEAD", "0"))


def branch_record_on():
    """PONE_APC_BRANCH_RECORD=1 (default off): a request whose lookup found resident blocks past its deepest record (depth > the planned hit)
    leaves a record at that depth (the branch point) as it passes it: at a chunk end, or by a tap inside the request's FINAL chunk (the only
    eager one on the served path: a traced chunk fills no tap pin); a branch point inside any other chunk is skipped (stat branch_skipped)
    """
    return os.environ.get("PONE_APC_BRANCH_RECORD", "0") == "1"


def _takes_kw(fn, names):
    """does ``fn`` accept every keyword in ``names`` (named parameters or **kwargs)?"""
    import inspect

    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True  # (no signature to read: the call itself decides)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ps.values()):
        return True
    return all(n in ps for n in names)


def halo_refused(ex):
    """the inner's refusal to hand out a carry it does not keep (wire's pone_wire.HaloRowsRefused, a ValueError): matched by class name
    along the MRO (no import of the inner here)"""
    return any(c.__name__ == "HaloRowsRefused" for c in type(ex).__mro__)


def contig_rows_on():
    """PONE_APC_CONTIG_ROWS=1 (default off; store a60da985d5a ContiguousRows, device-checked 12-04): with PONE_APC_RING_PUT=0 (the rows
    path) a hit's restored halo records of a part go to ONE [1, 1, nl x 128, 512] tensor (nl = the store's load batch) and reach
    ``carry_restored`` as a store_api.ContiguousRows: one batched load a part instead of one a layer (~19-20 ms -> ~1-2 ms a part [E]).
    Needs PONE_STORE_LOAD_BATCH=1 + the store's attach_load_batch (the store raises otherwise)."""
    return os.environ.get("PONE_APC_CONTIG_ROWS", "0") == "1"


def contig_offsets(nl, banks, page_b=ROW_B, rows=WINDOW):
    """byte offsets of layer j's halo (``rows`` pages from page j x rows) inside one DRAM-interleaved tensor of ``page_b``-byte pages:
    page i lives on bank i % banks at base + (i // banks) x page_b, so page j x rows + p == page p of a tensor based at
    base + (j x rows / banks) x page_b, exactly when banks divides rows"""
    banks = int(banks)
    if banks <= 0 or rows % banks:
        raise ValueError(
            f"PONE_APC_CONTIG_ROWS: {banks} DRAM banks do not divide {rows} rows (the halo kernel's per-layer base)"
        )
    return [(j * rows // banks) * int(page_b) for j in range(int(nl))]


def contiguous_rows(tensor, layers):
    """store_api.ContiguousRows(tensor, layers) (the store's class: load_window_carry tests isinstance)"""
    try:
        from models.demos.deepseek_v41_flash_d_p.tt.store_api import ContiguousRows
    except ImportError as e:  # (apc's branch alone: the store's a60da985d5a is composed by wire)
        raise RuntimeError("PONE_APC_CONTIG_ROWS=1 needs store_api.ContiguousRows (store a60da985d5a)") from e
    return ContiguousRows(tensor, list(layers))


def view_prefix_on():
    """the store's PONE_STORE_VIEW_PREFIX=1 (default off; store 60ac9510753): a bind at h keeps the read views' prefix of the same request's
    pool rows. The APC then tracks block sources (``BlockIndex.track_src`` -> ``HitPlan.src_rid``) and ``ApcBackend.begin`` passes
    ``keys`` / ``src`` to ``inner.begin`` (one switch for the composition)"""
    return os.environ.get("PONE_STORE_VIEW_PREFIX", "0") == "1"


def diag_on():
    """``PONE_APC_DIAG`` (default 1: PoneApc exists only in the pone composition): one ``pone APC lookup:`` line per plan_hit (the miss
    reason by tier) and one ``pone APC split:`` line per request (apc's host ms: plan / key restore / halo restore / host history / commit)
    """
    return os.environ.get("PONE_APC_DIAG", "1") == "1"


def lookup_line(d, protect_live=False):
    """the per-lookup miss-reason line from ``BlockIndex.last_diag``. Tiers, deepest first (tokens lost to each; 0 = not the limit):
    new = never published (n - ever: the request's new tokens + anything never committed), blocks_evicted = published earlier and evicted
    (ever - depth), halo_a = resident blocks past the deepest halo A record (depth - a_depth), halo_b = the deepest A record needs B (past the
    zone start p0) and has none / a later zone (a_depth - max(any_hit, slot_cap)), busy_row = the deepest valid hit sits on a row without a free user and no
    cross-row copy was planned (any_hit - planned), slot = a deeper valid hit whose chunks would run past P's slot (pone_driver.resume_fits;
    slot_cap - any_hit). Key blocks / Engram are no lookup tier: a published block always has its key slot (no slot
    -> no block: counted under new), the Engram history is rebuilt from the tokens. reason = the tier that lost the most tokens.
    """
    n, top, ever, depth, a_depth, anyh = d["n"], d["top"], d["ever"], d["depth"], d["a_depth"], d["any_hit"]
    planned = d["xrow"] or d["hit"]
    cap = int(d.get("slot_cap") or 0)
    lost = dict(
        busy_row=max(anyh - planned, 0),
        slot=max(cap - anyh, 0),
        halo_b=max(a_depth - max(anyh, cap), 0),
        halo_a=max(depth - a_depth, 0),
        blocks_evicted=max(ever - depth, 0),
    )
    worst = max(lost, key=lost.get)
    reason = "hit" if not lost[worst] else worst
    kind = (
        "full"
        if planned == 0 and max(lost.values()) > 0
        else ("partial" if lost[worst] else ("hit" if planned else "cold"))
    )
    return (
        f"pone APC lookup: req={d['req']} n={n} planned={planned} row={d['row']} xrow={int(bool(d['xrow']))} {kind} reason={reason} "
        + " ".join(f"{k}={v}" for k, v in lost.items())
        + f" new={max(top - ever, 0)} ever={ever} depth={depth} a_depth={a_depth} any_hit={anyh} p0={d['p0']} home_row={d['home']} "
        f"row_hits={d['row_hits']} free_users={d['free']} protect_live={int(bool(protect_live))}"
    )


def latent_row_pairs(src_pages, dst_pages, hit):
    """(donor pool rows, receiving pool rows) of the latents of a ``hit``-token prefix, the four sources concatenated in the same order (rel7's
    kv_paged.PageLayout.phys_rows over each page list; no page table needed)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageLayout

    lay = PageLayout()
    ps, pd = [], []
    for k, r in enumerate(lay.ratios):
        e = torch.arange(int(hit) // int(r))
        ps.append(torch.as_tensor(lay.phys_rows(src_pages, k, e)).long())
        pd.append(torch.as_tensor(lay.phys_rows(dst_pages, k, e)).long())
    return torch.cat(ps), torch.cat(pd)


def key_pairs(src, cps):
    """[(donor slot, new slot)] of the receiving blocks that got a key slot (rel7 xrow_d2d.key_pairs)"""
    out = []
    for i, cp in cps:
        if cp.key_slot >= 0:
            if src[i][2] < 0:
                raise RuntimeError(f"donor block {i} has no key slot")
            out.append((int(src[i][2]), int(cp.key_slot)))
    return out


def halo_pairs(src, cps):
    """[(part, donor slot, new slot)] of the donor tip's halo records (rel7 xrow_d2d.halo_pairs)"""
    tip = src[-1]
    out = []
    for _, cp in cps:
        for pn, dslot, sslot in (("A", cp.halo_a, tip[3]), ("B", cp.halo_b, tip[4])):
            if dslot >= 0 and sslot >= 0:
                out.append((pn, int(sslot), int(dslot)))
    return out


def slot_copy_pages(tab, src, dst, n, nt, NP, page_b, ncores=16):
    """rel7's paged_kernels/slot_copy.cpp with the page size and pages a block given (its rel7 launcher assumes bf16 tiles): dst block tab[nt + i] = src block
    tab[i] for i < n (a block = NP pages of ``page_b`` bytes; SKIP / out of range = left alone), in place on dst"""
    ttnn = _ttnn()
    ncores = max(1, min(int(ncores), int(n)))
    ct = (
        [int(NP), int(page_b), 0, int(nt), int(n), int(src.shape[0]), int(dst.shape[0]), ncores]
        + _acc(tab)
        + _acc(src)
        + _acc(dst)
    )
    core_args = [(ttnn.CoreCoord(c % 8, c // 8), [c]) for c in range(ncores)]
    _launch(
        "slot_copy.cpp",
        core_args,
        ct,
        [tab.buffer_address(), src.buffer_address(), dst.buffer_address()],
        [tab, src, dst],
        2 * int(nt) * 4 + int(NP) * int(page_b),
        0xA3,
    )


class PoneXrow:
    """The device copy of a cross-row hit (d2d, rows mode: no p2p semaphores in L1): latents through rel7's ``xrow_d2d.XrowD2D`` (pool rows: gather on the
    donor row, all_gather over the rows, scatter on the receiving row), key-store slots and halo records through a slot gather into a staging tensor, an
    all_gather over the rows and a slot scatter (``slot_copy_pages``). Persistent staging allocated here (before rel7's first capture); every call's tables and
    all_gather outputs are freed in the call (enqueued on CQ0, no sync)."""

    def __init__(self, model, ks, hs, lat=None, kg=XROW_KG, kh=XROW_KH):
        ttnn = _ttnn()
        self.m, self.md = model, model.md
        self.rows, self.cols = (int(v) for v in tuple(model.md.shape))
        self.ks, self.hs, self.kg, self.kh = ks, hs, int(kg), int(kh)
        if lat is None:
            from models.demos.blackhole.deepseek_v41_flash.tt.xrow_d2d import XrowD2D

            lat = XrowD2D(model, None, None)  # (latents only: its key / halo stages are rel7's bf16 formats)
        self.lat = lat
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.kst = {
            L: ttnn.zeros(
                [self.kg, 1, g.nrb * 32, KEY_DIM],
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=self.md,
                memory_config=dram,
            )
            for L, g in ks.geom.items()
        }
        nl = max((len(v) for v in hs.layers.values()), default=0)
        assert nl <= self.kh, (nl, self.kh)
        self.hst = (
            ttnn.zeros(
                [self.kh, 1, WINDOW, HALO_W],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.md,
                memory_config=dram,
            )
            if hs.store
            else None
        )

    def _tab(self, per_row_src, per_row_dst, nt):
        ttnn = _ttnn()
        t = torch.full((self.rows, 2 * int(nt)), SKIP, dtype=torch.int64)
        for r, v in per_row_src.items():
            t[int(r), : len(v)] = torch.as_tensor(list(v), dtype=torch.int64)
        for r, v in per_row_dst.items():
            t[int(r), int(nt) : int(nt) + len(v)] = torch.as_tensor(list(v), dtype=torch.int64)
        return ttnn.from_torch(
            t.to(torch.int32),
            device=self.md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )

    def _slots(self, st, stage, sri, dr, src_slots, dst_slots, K, NP, page_b):
        """st[dst_slots[i]] on row dr = st[src_slots[i]] on row sri (every column its own data), via ``stage``; empty lists = all SKIP (warm-up)"""
        ttnn = _ttnn()
        src_slots, dst_slots = list(src_slots or []), list(dst_slots or [])
        n = len(src_slots)
        assert n == len(dst_slots) and n <= K, (n, len(dst_slots), K)
        tg = self._tab({sri: src_slots}, {sri: list(range(n))}, K)
        slot_copy_pages(tg, st, stage, K, K, NP, page_b)
        full = ttnn.all_gather(
            stage, dim=0, cluster_axis=0, num_links=1, topology=ttnn.Topology.Ring
        )  # row r's stage at blocks [r K, (r + 1) K)
        ts = self._tab({dr: [int(sri) * K + i for i in range(n)]}, {dr: dst_slots}, K)
        slot_copy_pages(ts, full, st, K, K, NP, page_b)
        for t in (tg, full, ts):  # (enqueued before: freed in queue order)
            ttnn.deallocate(t)

    def move_latents(self, sri, dr, phys_src, phys_dst):
        ttnn = _ttnn()
        for t in self.lat.move_latents(int(sri), int(dr), phys_src, phys_dst) or []:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)

    def move_keys(self, sri, dr, pairs):
        for g0 in range(0, len(pairs), self.kg):
            grp = pairs[g0 : g0 + self.kg]
            for L, st in self.ks.store.items():
                g = self.ks.geom[L]
                self._slots(
                    st, self.kst[L], sri, dr, [a for a, _ in grp], [b for _, b in grp], self.kg, g.NP, BFP8_TILE
                )

    def move_halos(self, sri, dr, parts):
        for pn, sslot, dslot in parts:
            NL = len(self.hs.layers[pn])
            self._slots(
                self.hs.store[pn],
                self.hst,
                sri,
                dr,
                [int(sslot) * NL + l for l in range(NL)],
                [int(dslot) * NL + l for l in range(NL)],
                self.kh,
                HALO_PAGES_RM,
                ROW_B,
            )

    def warm(self):
        """compile every program (latents: XrowD2D.warm; slot gathers / all_gathers / scatters of every key store and halo part) with all-SKIP tables"""
        ttnn = _ttnn()
        self.lat.warm()
        for L, st in self.ks.store.items():
            self._slots(st, self.kst[L], 0, 1 % self.rows, [], [], self.kg, self.ks.geom[L].NP, BFP8_TILE)
        for pn in self.hs.store:
            self._slots(self.hs.store[pn], self.hst, 0, 1 % self.rows, [], [], self.kh, HALO_PAGES_RM, ROW_B)
        ttnn.synchronize_device(self.md)

    def bytes_per_chip(self):
        return (
            sum(self.kg * g.block_bytes for g in self.ks.geom.values())
            + (self.kh * WINDOW * ROW_B if self.hst is not None else 0)
            + 8192 * HALO_W * 2
        )  # (+ XrowD2D's latent slab, CH rows bf16)


# ---- the cache ------------------------------------------------------------------------------------------------------------------------
class PoneHook(AP.ApcPagedHook):
    """the plugin hook: no hit is planned while the store cannot resume P at a hit (``PoneApc.resume_ok``)"""

    def __init__(self, apc):
        super().__init__(apc.idx, apc._key_tokens)
        self.apc = apc

    def _count_partial(self, d):
        """counters of the lookups whose deepest block lacked a halo record (the tokens lost to the missing record: tier-visible halo loss): ``lookup_partial_halo_a / _b``, ``lookup_lost_tok_halo_a / _b``"""
        a_depth, depth, anyh, cap = d["a_depth"], d["depth"], d["any_hit"], int(d.get("slot_cap") or 0)
        lost = dict(a=max(depth - a_depth, 0), b=max(a_depth - max(anyh, cap), 0))
        c = self.apc.idx.counters
        for k, v in lost.items():
            if v > 0:
                c["lookup_partial_halo_" + k] = c.get("lookup_partial_halo_" + k, 0) + 1
                c["lookup_lost_tok_halo_" + k] = c.get("lookup_lost_tok_halo_" + k, 0) + v

    def plan_hit(self, request_id, tokens, num_tokens, max_hit=None, mm=None, salt=b"", finished_ids=(), pin=None):
        if not self.apc.resume_ok():
            self.apc.stats["hits_refused"] = self.apc.stats.get("hits_refused", 0) + 1
            return 0, -1
        out = super().plan_hit(
            request_id, tokens, num_tokens, max_hit=max_hit, mm=mm, salt=salt, finished_ids=finished_ids, pin=pin
        )
        d = self.apc.idx.last_diag if self.apc.idx.diag else None
        if d is not None and d.get("req") == request_id:
            self.apc.log(lookup_line(d, self.apc.idx.protect_live))
            self._count_partial(d)
        if d is not None and d.get("req") == request_id and branch_record_on():
            planned = int(d.get("xrow") or d.get("hit") or 0)
            depth = int(d.get("depth") or 0)
            if depth > planned:
                self.apc.branch_hint[request_id] = depth
                while len(self.apc.branch_hint) > 4096:
                    self.apc.branch_hint.pop(next(iter(self.apc.branch_hint)))
        return out


class PoneApc(APM.PagedApc):
    """rel7's ``PagedApc`` on P's state (module docstring). ``model``: rel7's model (``md``, ``rows``, ``cols``, ``U``, ``pool``,
    ``num_pages``, ``index_owner`` {kv source layer: decode indexer}, optional ``host_rows`` / ``hasher`` for the Engram history).
    """

    def __init__(
        self, model, log=print
    ):  # noqa: D401 - (no PagedApc.__init__: its supported() / prefill-model reads are rel7 prefill)
        self.model, self.chunk, self.log = model, GRID, log
        rows, U = int(model.rows), int(model.U)
        self.lanes = U
        self.parts = part_layers()
        self.zone = zone_tokens()
        ha, hb, kb = env_sizes()
        if not self.parts["B"]:
            hb = 0
        self.sizes = dict(halo_a=ha, halo_b=hb, key=kb)
        self.free_fn = None
        self.budget = int(os.environ.get("DSV41_APC_PAGED_HALO_BUDGET", "32"))
        self.idx = AP.BlockIndex(
            rows=rows,
            users_per_row=U,
            pages_per_row=int(model.num_pages) - APM.IDLE_PAGES * U,
            chunk=GRID,
            page=128,
            halo_a=ha,
            halo_b=max(hb, 1),  # (the index needs >= 1 slot; with no part B ``halo_b=False`` keeps it unused)
            key_slots=kb,
            zone=self.zone,
            margin=128,
            signature="",
            free_users=self._free_users,
            strict_spans=APM.img_keys_on(),
            halo_budget=self.budget,
            protect_fn=None,
            halo_tip=os.environ.get("DSV41_APC_PAGED_HALO_TIP", "0") == "1",
            # (wire F-W14: a live request's own records (multi-turn, preempt-resume) are evicted last, while it holds the blocks)
            protect_live=os.environ.get("PONE_APC_PROTECT_LIVE", "1") == "1",
            xrow=xrow_on(),  # (cross-row hits: PoneXrow, d2d rows mode)
            xrow_min=int(os.environ.get("DSV41_APC_PAGED_XROW_MIN", "2048")),
            xrow_max=int(os.environ.get("DSV41_APC_PAGED_XROW_MAX", "65536")),
            loss_log=self.log if os.environ.get("DSV41_APC_LOSS_LOG", "0") == "1" else None,
        )
        self.idx.diag = diag_on() or branch_record_on()
        # (P begins a request at its planned hit: every chunk from there must end inside P's slot)
        self.idx.hit_fits = PD.resume_fits
        self.idx.touch_path = os.environ.get("PONE_APC_TOUCH_PATH", "0") == "1"
        self.idx.track_src = view_prefix_on()
        self.branch_hint, self.branch = (
            {},
            {},
        )  # request id -> its lookup's branch point (depth); user -> the bound request's branch point
        self.t_halo = 0.0  # (host s of the halo record restores: apc's split)
        self.rid, self.auto, self.noc, self.plen = {}, set(), set(), {}
        self.ks = self.hs = None
        self.d2d = None
        self.xr = None  # PoneXrow (build, with DSV41_APC_PAGED_XROW=1)
        self.tio = None  # tier_io.PoneTierIO (DSV41_TIER=1: made with the tier at set_signature, built in ``build``)
        self.stage = {}  # layer -> the carry restore's staging (build)
        # PONE_APC_CONTIG_ROWS (build): the one staging tensor [1, 1, cnl x 128, 512], layer j of a part at rows j x 128 (byte offsets coff)
        self.cstage, self.cnl, self.coff = None, None, None
        self.host_fallback = False
        self._auto_n = itertools.count()
        self.stats = dict(
            hits=0, hit_tokens=0, lost=0, restores=0, restore_s=0.0, commits=0, commit_s=0.0, saves=0, halo_records=0,
            taps=0, tap_missed=0, head_rebuilds=0, xrow=0, xrow_tokens=0, xrow_s=0.0, xrow_failed=0,
        )  # fmt: skip
        self.info, self.ktok = {}, {}
        self.image_token_id = None
        self.last_halo = {}  # user -> position of its request's last halo A record (thinning)
        self.zf = {}  # user -> start of its request's first zone chunk (part B exactness)
        self.bcarry = {}  # user -> the position its decoder layers' carry was restored at (a halo B restore)
        self._resume_fn = None  # () -> bool: the store resumes P at a hit (ST-2 / ST-3); None = no
        self._head_ids = {}
        self.hook = PoneHook(self)

    def make_tier_io(self):
        """DSV41_TIER=1: the raw device IO of the tier (tt/tier_io.py ``PoneTierIO``). Made before the stores exist (``set_signature``); ``build`` allocates its staging and warms its programs
        before the first trace capture. None (tier off, logged) when the latents are not the fp8 pool of 512 B rows"""
        from models.demos.blackhole.deepseek_v41_flash.tt import tier_io as TIO

        pool = getattr(self.model, "pool", None)
        ttnn = _ttnn()
        if pool is None or getattr(pool, "dtype", None) != ttnn.fp8_e4m3:
            self.log("pone APC tier IO: the pool is not fp8_e4m3 (512 B rows): no raw tier IO")
            return None
        self.tio = TIO.PoneTierIO(self, log=self.log)
        if self.ks is not None:  # (stores already built: stage now; the model must still be before its first capture)
            try:
                self.tio.build()
            except Exception as ex:  # noqa: BLE001
                self.log(f"pone APC tier IO: build FAILED, the tier cannot read or restore: {ex!r}")
        return self.tio

    # ---- configuration
    def lane(self, user):
        return int(user)

    def set_resume(self, fn):
        """``fn() -> bool``: the store can resume P at a hit (P reads its history / keys / carry from the store at write_from); hits are
        planned only then"""
        self._resume_fn = fn

    def resume_ok(self):
        return self._resume_fn is not None and bool(self._resume_fn())

    def halo_b_on(self):
        return bool(self.parts["B"]) and self.sizes["halo_b"] > 0

    def owners(self):
        """({layer: ratio}, {layer: decode key slab}) of the index-key owners"""
        ow = {int(L): ix for L, ix in dict(getattr(self.model, "index_owner", {}) or {}).items()}
        return {L: int(ix.ratio) for L, ix in ow.items()}, {L: ix.k_cache for L, ix in ow.items()}

    # ---- stores (before the first trace capture)
    def build(self, carry_like=None, halo_dst=None, xrow_lat=None, contig_nl=None):
        """allocate the stores + compile their programs; idempotent. ``carry_like``: a [1, 1, 128, 512] bf16 ROW_MAJOR tensor of P's carry
        format (the save programs' warm-up; None: a zeros tensor made and freed here); ``halo_dst``: {layer: [U, 1, 128, 512]} the
        store's per-user halos (ST-3; the restore programs' warm-up, None: not warmed: TODO(store)). ``contig_nl`` (PONE_APC_CONTIG_ROWS):
        the store's load batch (store.load_nl, the warmed gather shape); None: PONE_WIRE_LOAD_NL, else the parts' layer count.
        """
        if self.ks is not None:
            return
        ttnn = _ttnn()
        m = self.model
        t0 = time.perf_counter()
        ow = {int(L): ix for L, ix in dict(getattr(m, "index_owner", {}) or {}).items()}
        self.ks = KStore(m.md, ow, m.U, K=self.sizes["key"])
        self.hs = HaloRecords(
            m.md, self.parts, {"A": self.sizes["halo_a"], "B": self.sizes["halo_b"]}, lanes=(1, int(m.U))
        )
        self.ks.warm()
        temps = []

        def tmp(lanes):  # (a tensor of the halo layout: the programs depend on the layout, not on the buffer)
            t = ttnn.zeros(
                [lanes, 1, WINDOW, HALO_W],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=m.md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            temps.append(t)
            return t

        try:
            if carry_like is None:
                carry_like = tmp(1)
            allL = [L for p in self.hs.layers.values() for L in p]
            by = {1: {L: carry_like for L in allL}}
            if (
                halo_dst is None and allL
            ):  # (the store's halos not passed (rel7's apc_paged_build()): warm the restore on one of the same layout)
                t_u = tmp(int(m.U))
                halo_dst = {L: t_u for L in allL}
            if halo_dst is not None:
                by[int(m.U)] = halo_dst
            self.hs.warm(by)
            for L, ix in ow.items():
                if head_entries(ix, 0) and head_mode() != "0":
                    rebuild_head(ix, {}, 0, self._head_ids)  # (compile + the persistent ids tensor; all SKIP)
            # (the carry restore's staging: one [1, 1, 128, 512] per layer of the parts, persistent; the restore into it is the (restore, lanes 1)
            # program warmed above)
            self.stage = {
                L: ttnn.zeros(
                    [1, 1, WINDOW, HALO_W],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=m.md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for L in allL
            }
            if contig_rows_on() and allL:
                self._build_contig(contig_nl, allL)
            if xrow_on():
                self.xr = PoneXrow(m, self.ks, self.hs, lat=xrow_lat)
                self.xr.warm()
            if self.tio is not None:  # (DSV41_TIER=1: the tier's staging and programs, before the first capture)
                try:
                    self.tio.build()
                except (
                    Exception
                ) as ex:  # noqa: BLE001 - the tier then misses (its device IO answers False), the server serves
                    self.log(f"pone APC tier IO: build FAILED, the tier cannot read or restore: {ex!r}")
        finally:
            ttnn.synchronize_device(m.md)
            for t in temps:
                ttnn.deallocate(t)
        kb = self.ks.bytes_per_chip()
        hb = self.hs.bytes_per_chip()
        self.log(
            f"pone APC: stores built (keys {self.sizes['key']} blocks bfp8 = {kb / 2**20:.1f} MiB, halo "
            + ", ".join(
                f"{p} {self.hs.K[p]} x {len(self.hs.layers[p])} layers = {v / 2**20:.0f} MiB" for p, v in hb.items()
            )
            + f" per chip), programs warmed in {time.perf_counter() - t0:.1f} s"
        )

    def _build_contig(self, contig_nl, allL):
        """PONE_APC_CONTIG_ROWS: the one staging tensor (persistent, before rel7's captures) + its warm restore of every part (all SKIP)"""
        ttnn = _ttnn()
        m = self.model
        nl = contig_nl if contig_nl is not None else os.environ.get("PONE_WIRE_LOAD_NL") or len(allL)
        nl = int(nl)
        big = max(len(v) for v in self.hs.layers.values())
        if nl < big:
            raise ValueError(f"PONE_APC_CONTIG_ROWS: the load batch nl={nl} holds fewer layers than a part ({big})")
        banks = ttnn.get_memory_view(m.md, ttnn.BufferType.DRAM).num_banks
        self.coff = contig_offsets(nl, banks)
        contiguous_rows(None, [])  # (the store's class is importable: fail at build, not at the first hit)
        self.cnl = nl
        self.cstage = ttnn.zeros(
            [1, 1, nl * WINDOW, HALO_W],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=m.md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for p in self.hs.store:
            self.hs.run_contig(p, {}, self.cstage, self.coff)
        self.log(
            f"pone APC: contiguous carry staging [1, 1, {nl} x 128, 512] ({nl * WINDOW * ROW_B / 2**20:.1f} MiB a chip, {banks} DRAM banks)"
        )

    def store_mib_per_bank(self):
        """[C] DRAM of the stores per bank (8 banks a chip)"""
        kb = self.sizes["key"] * sum(
            KeyBlockGeom(r, True, 32 * (GRID // r // 8 // 32), 8).block_bytes for r in (2, 2, 2, 1)
        )
        hb = sum(
            self.sizes[f"halo_{p.lower()}"] * len(self.parts[p]) * WINDOW * ROW_B for p in ("A", "B") if self.parts[p]
        )
        return (kb + hb) / 2**20 / 8

    # ---- request binding (model thread, PBackend.begin) ---------------------------------------------------------------------
    def begin(self, user, rid, start, total, nocommit=False):
        """bind the request of ``user`` before P's first chunk. ``start`` > 0: the reservation of ``rid`` (``plan_hit``) at that hit.
        -> (h, plan): P starts at ``h`` (= start for an honoured hit, 0 for a miss / a lost reservation); plan = the HitPlan to restore
        (``restore``) or None. Pages: a hit adopts the shared pages of the plan; the store's bind grows them to the total.
        """
        b, start, total = int(user), int(start), int(total)
        plan = None
        if start > 0 and rid is not None and self.rid.get(b) != rid and self.idx.reservation(rid) is not None:
            self.model.pool.release(b)  # (the previous request of the user, if the release has not come yet)
            try:
                plan = self.idx.bind(rid, start, user=b, prompt_len=total)
            except ValueError:
                plan = None
            if plan is not None and plan.xrow_src >= 0 and plan.hit_tokens == start:
                # a cross-row hit: the donor row's blocks are copied into this row's fresh pages / slots, then it is a local hit (None: the copy failed, released)
                self.model.pool.allocs[b // self.model.U].adopt(b, plan.page_ids)
                plan = self.xrow_copy(b, rid, plan, total)
            elif plan is not None and plan.tier and plan.hit_tokens == start:
                # a tier hit (DSV41_TIER): the blocks past the device's part of the chain come from the host / SSD tier, then it is a local hit. Shorter than planned (a restore that stopped
                # early): P starts at the effective hit (A-10 re-plans [h, start)); None: nothing usable, released, P computes from 0
                self.model.pool.allocs[b // self.model.U].adopt(b, plan.page_ids)
                plan = self.tier_restore(b, rid, plan, total)
                if plan is not None:
                    start = int(plan.hit_tokens)
            elif plan is not None and (plan.xrow_src >= 0 or plan.hit_tokens != start):
                self.idx.release(rid)
                plan = None
            if plan is not None:
                self.rid[b], self.plen[b] = rid, total
                self._consume_info(b)
                self.auto.discard(b)
                self.noc.discard(b)
                if nocommit:
                    self.noc.add(b)
                self.model.pool.allocs[b // self.model.U].adopt(b, plan.page_ids)
                self.last_halo[b] = start
                self.zf.pop(b, None)
                self.bcarry.pop(b, None)
                self._set_branch(b, rid, start)
                self.stats["hits"] += 1
                self.stats["hit_tokens"] += start
                return start, plan
            self.stats["lost"] += 1
            self.idx.cancel(rid)
            self.log(
                f"pone APC: request {rid} lost its reservation (hit {start} tokens): P computes it from position 0"
            )
        elif start > 0:
            self.stats["lost"] += 1
            self.log(f"pone APC: request {rid} starts at {start} with no reservation: P computes it from position 0")
        self.model.pool.release(b)
        self.bind_new(b, rid, total, nocommit=nocommit)
        self.last_halo[b] = 0
        self.zf.pop(b, None)
        self.bcarry.pop(b, None)
        self._set_branch(b, rid, 0)
        return 0, None

    def _set_branch(self, b, rid, h):
        """PONE_APC_BRANCH_RECORD: the bound request's branch point (its lookup's resident depth past the planned hit) as a record target"""
        d = self.branch_hint.pop(rid, None) if rid is not None else None
        if d is not None and int(d) > int(h) and int(d) % GRID == 0:
            self.branch[b] = int(d)
        else:
            self.branch.pop(b, None)

    def xrow_copy(self, b, rid, plan, total):
        """cross-row hit of request ``rid`` bound on user ``b``: the donor row ``plan.xrow_src`` holds the blocks, ``plan.page_ids`` are fresh pages of b's row.
        Device (CQ0, no sync): pool rows of the hit -> the fresh pages; the donor key-store slots -> new slots of this row; the donor tip's halo records ->
        new records here. Index: one copy chunk per donor block (``begin_chunk(copy=...)`` with the request's own chain), published, then ``xrow_finish``
        -> the now LOCAL plan (restored like any hit), or None (released: the request computes from 0)."""
        t0 = time.perf_counter()
        U = int(self.model.U)
        sri, dst, hit = int(plan.xrow_src), int(b) // U, int(plan.hit_tokens)
        try:
            if self.xr is None:
                raise RuntimeError("cross-row copy not built (build() with DSV41_APC_PAGED_XROW=1)")
            src = self.idx.xrow_source(rid)
            assert src and len(src) == hit // GRID, (len(src or []), hit)
            sp = torch.tensor([p for _, pages, *_ in src for p in pages], dtype=torch.long)
            dp = torch.tensor(list(plan.page_ids), dtype=torch.long)
            ps, pd = latent_row_pairs(sp, dp, hit)
            self.xr.move_latents(sri, dst, ps, pd)
            cps = []
            for i, (_, _, _, ha, hb, bz) in enumerate(src):
                last = i == len(src) - 1
                cp = self.idx.begin_chunk(
                    rid, i * GRID, (i + 1) * GRID, None, total, copy=(last and ha >= 0, last and hb >= 0, bz)
                )
                if cp is not None:
                    cps.append((i, cp))
            self.xr.move_keys(sri, dst, key_pairs(src, cps))
            self.xr.move_halos(sri, dst, halo_pairs(src, cps))
            for _, cp in cps:
                self.idx.finish_chunk(cp)
            new = self.idx.xrow_finish(rid)
            if new is None:
                raise RuntimeError("a receiving block is missing after the copy")
        except Exception as ex:  # (the request computes from 0; the index forgets it)
            self.stats["xrow_failed"] += 1
            self.log(f"pone APC: cross-row copy of request {rid} (row {sri} -> {dst}, {hit} tokens) failed: {ex!r}")
            self.idx.release(rid)
            return None
        dt = time.perf_counter() - t0
        self.stats["xrow"] += 1
        self.stats["xrow_tokens"] += hit
        self.stats["xrow_s"] += dt
        self.log(
            f"pone APC: cross-row hit {hit} tokens row {sri} -> {dst} enqueued in {1e3 * dt:.1f} ms ({len(src)} blocks)"
        )
        return new

    def restore_keys(self, user, plan, total, defer=None):
        """the hit's key blocks -> the user's k_cache (+ k_head when it can decode in head mode). Before the store's bind: its KeyCache view
        is rebuilt from k_cache at the bind (state/pone_apc_resume_contract.md). ``defer`` (a list): the k_head rebuilds are appended to it as
        callables instead of run (DSV41_PF2_HEAD_DEFER: nothing in the P chunk reads k_head)."""
        b = int(user)
        U = int(self.model.U)
        row, u = b // U, b % U
        nb = int(plan.hit_tokens) // GRID
        assert len(plan.key_slots) == nb, (len(plan.key_slots), nb)
        self.ks.run("load", {b: (0, list(plan.key_slots))})
        for L, ix in self.ks.owners.items():
            ne = head_entries(ix, total)
            if ne:
                args = (ix, {u: [row]}, min(ne, int(plan.hit_tokens) // int(ix.ratio)), self._head_ids)
                if defer is not None:
                    defer.append(lambda a=args: rebuild_head(*a))
                else:
                    rebuild_head(*args)
                self.stats["head_rebuilds"] += 1

    def restore_carry(self, user, plan, put_carry=None, halo_dst=None, on_part=None, rows_only=False):
        """the hit's halo records (part A; part B when the hit needs it) -> P's carry at h. ``put_carry(layer, rows, end)``: the store's ring write
        for the bound user (ST-3: P's carry at a chunk start is read from rel7's rings): each layer's record is restored into a persistent staging
        tensor (``stage``, [1, 1, 128, 512] per layer, the user's mesh row) and written to the user's ring slots of positions [h - 128, h). Else
        ``halo_dst`` {layer: [U, 1, 128, 512]} (per-user halos, lane user % U). After the store's bind. ``on_part(part, h, layers, rows)`` after
        each part's records are written (tail's row 6: "the carry of these layers at h is complete"; state/pone_apc_to_tail.md); ``rows`` on
        the ring path = {layer: stage[layer]} (the restored bf16 records, valid until the next restore: store's exact ring load,
        state/pone_apc_to_store.md 12-03), None on the per-user-halo path. ``rows_only`` (PONE_APC_RING_PUT=0, the backend decides): the records go to
        the stage and the hook only, no ring write (the store loads P's carry from the rows; rel7's rings are written at the request's end by the
        final carries before decode reads them: the resume-time ring write is the restore's largest host cost, wire pb8 [M] ~50-70 ms a hit).
        """
        b = int(user)
        U = int(self.model.U)
        h = int(plan.hit_tokens)
        for part, slot in (("A", plan.halo_a), ("B", plan.halo_b)):
            if part not in self.hs.store or slot is None or int(slot) < 0:
                continue
            if put_carry is not None or rows_only:
                contig = (
                    rows_only and self.cstage is not None
                )  # (PONE_APC_CONTIG_ROWS: the rows path only; a ring write needs per-layer rows)
                t_h = time.perf_counter()
                if contig:
                    self.hs.run_contig(part, {b // U: int(slot)}, self.cstage, self.coff)
                else:
                    self.hs.run(part, "restore", 1, {b // U: int(slot)}, self.stage)
                self.t_halo += time.perf_counter() - t_h
                if put_carry is not None and not rows_only:
                    for L in self.hs.layers[part]:
                        put_carry(L, self.stage[L], h)
                else:
                    self.stats["ring_puts_skipped"] = self.stats.get("ring_puts_skipped", 0) + len(self.hs.layers[part])
                if contig:
                    # (rewritten by the next part / hit: CQ order, as the per-layer stage; the store's batched load reads it first)
                    rows = contiguous_rows(self.cstage, self.hs.layers[part])
                    self.stats["contig_restores"] = self.stats.get("contig_restores", 0) + 1
                else:
                    rows = {L: self.stage[L] for L in self.hs.layers[part]}
            elif halo_dst is not None:
                t_h = time.perf_counter()
                self.hs.run(part, "restore", U, {b: int(slot)}, halo_dst)
                self.t_halo += time.perf_counter() - t_h
                rows = None
            else:
                continue
            if part == "B":
                self.bcarry[b] = h
            if on_part is not None:
                on_part(part, h, list(self.hs.layers[part]), rows)

    def restore_host(self, user, plan, total, tokens):
        """host state of the hit: rel7's Engram history [0, h) (rel7 parity) and the halo pin release"""
        b = int(user)
        if tokens is not None:
            self.engram_history({b: plan}, [(b, tokens, int(plan.hit_tokens), int(total))])

    def restore(self, user, plan, total, halo_dst=None, tokens=None, put_carry=None):
        """the whole restore in one call (keys, carry, host state) -> seconds (host); ApcBackend runs the pieces in the bind's order"""
        t0 = time.perf_counter()
        self.restore_keys(user, plan, total)
        self.restore_carry(user, plan, put_carry=put_carry, halo_dst=halo_dst)
        self.restore_host(user, plan, total, tokens)
        self.restored_done(user, t0)
        return time.perf_counter() - t0

    def restored_done(self, user, t0, apc_s=None):
        """``t0``: the bind's start; ``apc_s``: apc's own host seconds of the restore (key restore + halo restore + host history; the
        store's bind, P's carry load and the wait for the first chunk are not apc's: wire's split). Without it, the wall since t0.
        """
        self.idx.restored(self.rid[int(user)])
        self.stats["restores"] += 1
        wall = time.perf_counter() - t0
        self.stats["restore_wall_s"] = self.stats.get("restore_wall_s", 0.0) + wall
        self.stats["restore_s"] += wall if apc_s is None else float(apc_s)

    # ---- publish (after each P chunk is enqueued) -----------------------------------------------------------------------------
    def committing(self, user):
        b = int(user)
        return self.rid.get(b) is not None and b not in self.auto and b not in self.noc and self.ks is not None

    def tap_at(self, user, lo, hi, final):
        """the position a halo tap must take inside the chunk [lo, hi), or None: the prompt's tip when it lies strictly inside its last
        chunk (a tip at a chunk end is the chunk end's carry). P's legal grid keeps lo on the 512 grid, so the tap rows [tip - 128, tip)
        are inside the chunk."""
        b = int(user)
        if not self.committing(b):
            return None
        tip_tap = None
        if final:
            tip = tip_of(self.plen.get(b, hi))
            if lo < tip < hi and tip - WINDOW >= lo:
                tip_tap = tip
        # PONE_APC_BRANCH_RECORD: the branch point when it lies strictly inside this chunk. A tap fills P's pin only in an EAGER chunk: the
        # served path replays the non-final chunks from traces, whose pin keeps its own position, and P's ring then holds only the last 192
        # rows of the chunk (g4e2_b16_44 [M]: a branch tap at 1536 inside the traced [0, 5120) raised in attention._ring_carry and killed the
        # engine). So only in the request's final chunk, and the tip has priority; anywhere else: skipped (stat branch_skipped).
        bt = self.branch.get(b)
        if bt is not None and lo < bt < hi:
            if final and tip_tap is None and bt - WINDOW >= lo:
                return bt
            self.stats["branch_skipped"] = self.stats.get("branch_skipped", 0) + 1
        return tip_tap

    def halo_want(self, user, s, hi, tip, tapped):
        b = int(user)
        if not (s == hi or tapped):
            return False
        if s == tip or s == self.branch.get(b):
            return True
        if tapped:
            return False
        dh = dense_head()
        if dh and s <= dh:  # (PONE_APC_DENSE_HEAD: every chunk end of the head)
            return True
        return s - self.last_halo.get(b, 0) >= halo_spacing(self.plen.get(b, s), self.budget)

    def commit(self, user, tokens, lo, hi, carry_rows=None, tap_rows=None, tapped_at=None):
        """publish the 512-blocks of ``user``'s request that end in (lo, hi] (P's chunk [lo, hi) just ENQUEUED: the saves queue behind
        it on CQ0). ``carry_rows(layers)`` -> {layer: [1, 1, 128, 512] bf16 ROW_MAJOR on every chip} = P's carry at hi (None: no halo at
        the chunk end); ``tap_rows(layers)`` -> the same at ``tapped_at`` (the armed tap). The returned rows are freed by the callables'
        owner (``free``). -> [(s, ChunkPlan)] published."""
        b = int(user)
        if not self.committing(b):
            return []
        t0 = time.perf_counter()
        rid, total = self.rid[b], self.plen.get(b) or int(hi)
        ends = block_ends(lo, hi, total)
        if not ends:
            return []
        tip = tip_of(total)
        if b not in self.zf and self.zone > 0 and int(hi) > int(total) - self.zone:
            self.zf[b] = int(lo)  # (the request's first zone chunk: the decoder layers run from here)
        ent = self.ktok.get(b)
        if ent is None or ent[0] is not tokens:
            t = tokens if isinstance(tokens, torch.Tensor) else torch.as_tensor(np.asarray(tokens))
            ent = (tokens, self._key_array(b, t.reshape(-1)))
            self.ktok[b] = ent
        cps = []
        for s in ends:
            want = self.halo_want(b, s, hi, tip, tapped_at == s and tap_rows is not None)
            if want and s == hi and carry_rows is None:
                want = False
            try:
                cp = self.idx.begin_chunk(
                    rid,
                    s - GRID,
                    s,
                    ent[1],
                    total,
                    salt=self._salt(b),
                    halo=want,
                    halo_b=(
                        None
                        if (self.halo_b_on() and halo_b_ok(s, total, self.zf.get(b), self.bcarry.get(b)))
                        else False
                    ),
                )
            except (KeyError, ValueError) as ex:
                self.log(f"pone APC: no commit for user {b} at {s}: {ex}")
                cp = None
            cps.append((s, cp))
        live = [(s, cp) for s, cp in cps if cp is not None]
        if not live:
            return []
        i0 = ends[0] // GRID - 1
        slots = [cp.key_slot if (cp is not None and cp.key_slot >= 0) else None for _, cp in cps]
        if any(x is not None for x in slots):
            self.ks.run("save", {b: (i0, slots)})
            self.stats["saves"] += 1
        for s, cp in live:
            if cp.halo_a < 0 and cp.halo_b < 0:
                continue
            src = carry_rows if s == hi else (tap_rows if s == tapped_at else None)
            assert (
                src is not None
            ), f"pone APC: a halo record at {s} without P's carry there (chunk [{lo}, {hi}), tap {tapped_at})"
            wrote = False
            for part in ("A", "B"):
                slot = cp.halo_a if part == "A" else cp.halo_b
                if part not in self.hs.store or slot < 0:
                    continue
                try:
                    rows = src(self.hs.layers[part])
                except Exception as ex:  # noqa: BLE001 - only the inner's refusal is caught (re-raised otherwise)
                    if not halo_refused(ex):
                        raise
                    # (wire's HaloRowsRefused: no window holds [s - 128, s); the block publishes with its keys only, never a record of
                    # rows that do not exist; part A refused drops B too)
                    self.idx.drop_halo(cp, a=(part == "A"), b=True)
                    self.stats["halo_refused"] = self.stats.get("halo_refused", 0) + 1
                    self.log(f"pone APC: halo record of user {b} at {s} skipped (part {part}): {ex}")
                    break
                self.hs.run(part, "save", 1, {b // int(self.model.U): slot}, rows)
                wrote = True
            if wrote:
                self.stats["halo_records"] += 1
                self.last_halo[b] = s
        published = []
        for s, cp in live:
            if self.idx.finish_chunk(cp):
                published.append((s, cp))
        self.stats["commits"] += len(published)
        self.stats["commit_s"] += time.perf_counter() - t0
        return published

    # ---- park / unpark (wire's rr scheduling: a P slot holder that cannot park through the switch halos parks through a record) --------
    def park_record(self, user, end, carry_rows):
        """a halo record at ``end`` (a chunk end the request's commit already published) from P's carry there (``carry_rows(layers)`` ->
        {layer: [1, 1, 128, 512]}), so the request resumes exactly from it (rel7's PagedApc.snapshot, DSV41_SNAPSHOT_ON_EVICT). An existing
        record is kept. Part B when the zone rule allows. -> None (resumable at ``end``) or why not"""
        b, end = int(user), int(end)
        rid = self.rid.get(b)
        if rid is None or b in self.auto:
            return "no named request on the user"
        if b in self.noc:
            return "a nocommit request"
        if end <= 0 or end % GRID:
            return f"{end} is not a 512-block end"
        total = self.plen.get(b) or end
        if end >= total:
            return "the request's end (nothing to resume)"
        if self.idx.record_at(rid, end) is None:
            return f"no published block of the request ends at {end}"
        ent = self.ktok.get(b)
        if ent is None:
            return "no commit yet (the key tokens)"
        hb = None if (self.halo_b_on() and halo_b_ok(end, total, self.zf.get(b), self.bcarry.get(b))) else False
        cp = self.idx.begin_chunk(rid, end - GRID, end, ent[1], total, salt=self._salt(b), halo=True, halo_b=hb)
        if cp is not None:
            try:
                for part, slot in (("A", cp.halo_a), ("B", cp.halo_b)):
                    if part in self.hs.store and slot >= 0:
                        self.hs.run(part, "save", 1, {b // int(self.model.U): slot}, carry_rows(self.hs.layers[part]))
                self.stats["halo_records"] += 1
                self.stats["park_saves"] = (
                    self.stats.get("park_saves", 0) + 1
                )  # (the forced save: no record at c before the park)
            except Exception:
                self.idx.abort_chunk(cp)
                raise
            self.idx.finish_chunk(cp)
        rec = self.idx.record_at(rid, end)
        if rec is None or rec[0] < 0:
            return "no halo A slot (every record pinned)"
        self.last_halo[b] = end
        self.stats["snapshots"] = self.stats.get("snapshots", 0) + 1
        return None

    def park_plan(self, user, end):
        """the restore plan of a parked request at ``end`` (its own record): hit_tokens / halo_a / halo_b (B only past the zone start)"""
        b = int(user)
        rec = self.idx.record_at(self.rid.get(b), int(end)) if self.rid.get(b) is not None else None
        if rec is None or rec[0] < 0:
            return None
        from types import SimpleNamespace

        p0 = AP.zone_start(int(self.plen.get(b) or end), self.zone, GRID)
        return SimpleNamespace(hit_tokens=int(end), halo_a=int(rec[0]), halo_b=int(rec[1]) if int(end) > p0 else -1)

    # ---- release ------------------------------------------------------------------------------------------------------------
    def drop_user(self, user):
        super().drop_user(user)
        self.last_halo.pop(int(user), None)
        self.zf.pop(int(user), None)
        self.bcarry.pop(int(user), None)
        self.branch.pop(int(user), None)

    # ---- rel7's PagedApc entry points that rel7's model / generator still call (A-9, state/pone_apc_to_wire.md) ------------------
    # (they use rel7's key-store / halo API and rel7's prefill; PoneApc's stores differ and build() already allocated + warmed everything,
    # cross-row buffers included (PoneXrow); P is the only prefill)
    def init_d2d(self):
        """rel7's ``apc_paged_build`` calls it after ``build``: PoneXrow owns the cross-row buffers (allocated in ``build``)"""
        return None

    def warm_xrow(self, user=0, tokens=1024):
        """rel7's pre-capture warm (DSV41_WARM_XROW): PoneXrow's programs were warmed in ``build``"""
        return 0.0

    def warm_xrow_late(self):
        """rel7's post-capture warm (DSV41_WARM_XROW_LATE): nothing is built after the captures in pone (D8)"""
        return 0.0

    def snapshot(self, user, end):
        """rel7's prefill slot eviction (``on_evict``): rel7's prefill does not run under pone (P's records come from ``commit``; a P slot
        holder's park point from ``park_record`` through ``ApcBackend.park``)"""
        return False

    def prepare_hits(self, items, rids, tots, rep=False, vis=None):
        raise RuntimeError(
            "pone APC: rel7's prefill path called prepare_hits; under DSV41_PONE_APC=1 every prefill runs on P (ApcBackend)"
        )

    def tier_fingerprint_parts(self, sig):
        """a stored block's bytes depend on P's part layers and zone as well (the pone state a record holds)"""
        d = super().tier_fingerprint_parts(sig)
        d.update(parts={k: list(v) for k, v in self.parts.items()}, zone=self.zone, tail=tail_on())
        return d

    def line(self):
        s = self.idx.stats()
        return (
            f"pone APC: lookups {s['lookups']} hits {s['hits']} ({s['hit_tokens']} tokens) lost {s['lost']} commits {s['commits']} dup {s['dup_commits']} "
            f"evictions block/haloA/haloB {s['ev_block']}/{s['ev_halo_a']}/{s['ev_halo_b']}; restores {self.stats['restores']} ({1e3 * self.stats['restore_s']:.1f} ms) "
            f"saves {self.stats['saves']} halo records {self.stats['halo_records']} taps {self.stats['taps']} (missed {self.stats['tap_missed']}) commit {1e3 * self.stats['commit_s']:.1f} ms"
            # (appended 12-03: the restore ms above = apc's own host time (key + halo restore + host history); the wall bind -> first chunk
            # includes the store's bind and the driver's wait; busy-row / halo loss as rel7's line)
            f"; restore wall {1e3 * self.stats.get('restore_wall_s', 0.0):.1f} ms; busy-row loss {s['busy_loss']} ({s['busy_loss_tokens']} tok), "
            f"halo loss {s['halo_loss']} ({s['halo_loss_tokens']} tok)"
            # (PONE_STORE_VIEW_PREFIX: hits bound with a view source / without one (cross-row, dup block below the tip, re-bound id))
            + (
                f"; view src {self.stats.get('view_src', 0)} none {self.stats.get('view_src_none', 0)}"
                if self.idx.track_src
                else ""
            )
            + self.tier_line()
        )


def plan_chunks(start, end, sizes):
    """[start, end) -> [(lo, hi, size)]: full chunks of the largest size, then the smallest legal size that holds the rest (tt/pone_driver.plan_chunks)"""
    sizes = tuple(sorted(int(s) for s in sizes))
    out, lo = [], int(start)
    while int(end) - lo > sizes[-1]:
        out.append((lo, lo + sizes[-1], sizes[-1]))
        lo += sizes[-1]
    out.append((lo, int(end), next(s for s in sizes if s >= int(end) - lo)))
    return out


def catchup_sizes(sizes, size):
    """the sizes a lost-hit catch-up [h, st) is planned at: every size (as before), or with DSV41_RFP2_FINAL_SIZES the request's own ``size``
    (the wire refuses a chunk of another size than the request's, and with three sizes the rest of a piece can fit a middle one)
    """
    return (int(size),) if PD.final_sizes() else tuple(sizes)


# ---- the PBackend side (tt/pone_driver.py) --------------------------------------------------------------------------------------------
class ApcBackend:
    """``PBackend`` (tt/pone_driver.py: begin / chunk / wait / first / drop) = the store / P backend ``inner`` + the APC. What the APC needs
    from ``inner`` besides the PBackend methods (all optional; missing = that feature off):

      halo_rows(user, at, layers) -> {layer: [1, 1, 128, 512] bf16 ROW_MAJOR on every chip}: P's carry [at - 128, at) after the chunk that
                                     ends at ``at`` (or contains the armed tap at ``at``); ``free_rows(user, rows)`` frees them
      tap_arm(user, at) -> bool / tap_disarm(user)   a halo tap at ``at`` inside the next chunk (d_p tt/halo_tap.py on P's window pins)
      halo_dst(user) -> {layer: [U, 1, 128, 512]}    the store's per-user halos P's carry is read from at write_from (ST-3)
      resume_ok() -> bool                            the store resumes P at write_from (ST-2: history, keys, carry from the store)

    ``begin`` binds the APC first (the pool allocator needs the request id), then ``inner.begin`` at the effective start (the store's bind
    grows the pages to the total and syncs the page table), then the restore, and RETURNS the effective start h (sched A-10: PPrefill
    re-plans a text request from h < start, an image request restarts from 0 through the plugin). Every chunk must start where the
    user's P state ends (a driver that ignored h would compute without history: raises). ``PONE_APC_CATCHUP=1`` (stopgap, default off):
    a driver without A-10 gets [h, start) computed inside its first chunk call instead (text only; an image request raises).
    ``drop`` forgets the host plan; the APC references go back through the pool release (Model.release_user), once.
    """

    def epre_first(self, user, tokens, lo, hi, size):
        """DSV41_PFINT_EEARLY (pone_driver.PPrefill.run): the inner backend's first-chunk Engram prepack, if it has one"""
        f = getattr(self.inner, "epre_first", None)
        return f(user, tokens, lo, hi, size) if f is not None else 0

    def epre_at(self, user, tokens, lo, hi, size):
        """DSV41_PH_EARLY (pone_driver.PPrefill.run, before the bind): the inner backend's Engram prepack of a new request's first chunk"""
        f = getattr(self.inner, "epre_at", None)
        return f(user, tokens, lo, hi, size) if f is not None else 0

    def __init__(self, inner, apc, sizes=(1024, 2048, 3072, 4096, 5120), log=print):
        self.inner, self.apc, self.sizes, self.log = inner, apc, tuple(sorted(sizes)), log
        self.lag = {}  # user -> (h, start): a lost hit to compute before the driver's first chunk
        self.pending_restore = (
            {}
        )  # user -> (plan, total): restored at the first chunk (it has the tokens for the Engram history)
        self.pos = {}  # user -> where its P state ends (the next chunk starts here)
        self.head_pending = {}  # user -> the deferred k_head rebuilds of its begin() (DSV41_PF2_HEAD_DEFER)
        if hasattr(inner, "resume_ok"):
            apc.set_resume(inner.resume_ok)
        self.stats = {"catchup_chunks": 0}
        self.calls, self.hit_users = 0, set()  # (first() calls; users whose request restored a hit, for the stats line)
        # PONE_APC_DIAG: apc's host ms per request (complementary to wire's PONE_WIRE_SPLIT_LOG: the store's bind, P's carry load / hooks and
        # P's chunks are wire's; these are the APC's own calls): plan = index bind (+ a cross-row copy), keys = key-block restore, halo = halo
        # record restore, host = rel7's host n-gram history [0, h), commit = publish after each chunk (index + key / halo saves; P's carry
        # read-out through inner.halo_rows excluded), tap = the tap decision
        self.diag = diag_on()
        self.split = {}
        self.parked = {}  # user -> the position its request parked at through a record (park / unpark)
        # PONE_STORE_VIEW_PREFIX=1 (default off): begin passes keys= (the request's key tokens) and src= (whose pool rows [0, h) are) to
        # inner.begin -> store.bind; vkeys: user -> the keys its request was bound with (``view_keys``: wire's unpark passes the same)
        self.vp, self.vkeys = view_prefix_on(), {}
        if self.vp and not _takes_kw(inner.begin, ("keys", "src")):
            raise RuntimeError(
                "pone APC: PONE_STORE_VIEW_PREFIX=1 but inner.begin takes no keys= / src= (compose wire's VIEW_PREFIX bind)"
            )
        if hasattr(inner, "set_apc"):
            inner.set_apc(
                self
            )  # (wire's rr scheduling parks / unparks through park() / unpark() when its switch halos cannot)

    # PBackend
    def begin(self, user, rid, start, total, nocommit, keys=None, **kw):
        """the bind, in the resume contract's order (state/pone_apc_resume_contract.md): (1) APC bind (pages); (2) a hit's key blocks -> k_cache /
        k_head; (3) the store's bind at h (page table; its views rebuilt from the pool and k_cache); (4) the hit's carry -> the user's rings
        (``inner.put_carry``) or per-user halos (``inner.halo_dst``); (5) at the first chunk, with the tokens: P's slot id history [0, h)
        (``inner.seed_history``) and rel7's Engram history. -> h
        ``kw`` goes to ``inner.begin`` as it is. VIEW_PREFIX (wire 04:1xZ: PPrefill passes ``keys`` = the request's token ids, int64
        [total], only under PONE_STORE_VIEW_PREFIX=1): ``inner.begin(..., keys=keys, src=)``, src = rid from 0, a hit's
        ``HitPlan.src_rid`` (None when not provable: a full rebuild). With the flag on and no ``keys``: the key tokens from ``tokens=`` in
        ``kw`` or the hook's key-token cache of ``rid`` (None when neither has them: the store tracks nothing). Keys shorter than h -> None.
        """
        self.flush_postq()  # (DSV41_PH_POSTQ: a deferred commit runs before any later P work)
        u = int(user)
        tp = time.perf_counter()
        h, plan = self.apc.begin(user, rid, start, total, nocommit)
        t0 = time.perf_counter()
        sp = self.split[u] = dict(rid=rid, n=int(total), start=int(start), h=int(h), plan=1e3 * (t0 - tp), keys=0.0, halo=0.0, host=0.0,
                                  commit=0.0, tap=0.0, chunks=0) if self.diag else None  # fmt: skip
        dk = 0.0
        if plan is not None:
            tk = time.perf_counter()
            if pf2_on("DSV41_PF2_HEAD_DEFER"):
                self.head_pending[u] = []
                self.apc.restore_keys(u, plan, total, defer=self.head_pending[u])
            else:
                self.apc.restore_keys(u, plan, total)
            dk = time.perf_counter() - tk
            if sp is not None:
                sp["keys"] = 1e3 * dk
        if self.vp or keys is not None:
            kw = dict(
                kw, keys=self._view_keys(u, rid, total, h, kw.get("tokens"), keys), src=self._view_src(rid, h, plan)
            )
        self.inner.begin(user, rid, h, total, nocommit, **kw)
        if plan is not None:
            put = getattr(self.inner, "put_carry", None)
            dst = self.inner.halo_dst(u) if (put is None and hasattr(self.inner, "halo_dst")) else None
            done = getattr(self.inner, "carry_restored", None)
            th0 = self.apc.t_halo
            self.apc.restore_carry(
                u,
                plan,
                put_carry=(lambda L, rows, end: put(u, L, rows, end)) if put is not None else None,
                halo_dst=dst,
                on_part=(
                    (
                        lambda part, hh, layers, rows: (
                            done(u, part, hh, layers) if rows is None else done(u, part, hh, layers, rows=rows)
                        )
                    )
                    if done is not None
                    else None
                ),
                rows_only=self._rows_only(put, done),
            )
            if sp is not None:
                sp["halo"] = 1e3 * (self.apc.t_halo - th0)
            self.pending_restore[u] = (plan, int(total), t0, (self.apc.t_halo - th0) + dk)
            self.hit_users.add(u)
        self.pos[u] = h
        if h < int(start) and os.environ.get("PONE_APC_CATCHUP", "0") == "1":
            self.lag[u] = (h, int(start))
        return h

    def _view_src(self, rid, h, plan):
        """(PONE_STORE_VIEW_PREFIX) the request whose pool rows the binding's [0, h) bytes are: its own rid from 0; a hit's src_rid"""
        if int(h) <= 0:
            return rid
        src = getattr(plan, "src_rid", None)
        k = "view_src" if src is not None else "view_src_none"
        self.apc.stats[k] = self.apc.stats.get(k, 0) + 1
        return src

    def _view_keys(self, u, rid, total, h, tokens, keys=None):
        """(PONE_STORE_VIEW_PREFIX) the keys the store compares with its views' contents, in ONE form for every bind: APC key tokens (image
        spans as identifier values; text = the token ids). First the plugin hook's key-token cache of (rid, total) (plan_hit's, also for
        a pre-bind that has no tokens); else the caller's ``keys`` (wire's token ids) or ``tokens`` through ``_key_array`` (the request's
        image spans from set_info). Mixed forms would never LCP-match across an image span (safe, a longer rebuild). Keys only shorten
        the kept prefix: with a valid src the views' [0, min(h, end)) are the hit's pool rows whatever the keys. None when nothing has
        them or they are shorter than h (the store then tracks nothing: full rebuilds, exact). ``view_keys(user)`` returns them.
        """
        k = self._hook_keys(rid, total)
        if k is None and (keys is not None or tokens is not None):
            raw = keys if keys is not None else tokens
            t = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(np.asarray(raw))
            k = self.apc._key_array(u, t.reshape(-1).long())
            if keys is None:
                self.apc.ktok[u] = (tokens, k)  # (commit reuses them for the same tokens object)
        if k is not None and int(np.shape(k)[0]) < int(h):
            k = None
        if k is None:
            self.vkeys.pop(u, None)
        else:
            self.vkeys[u] = k
        return k

    def _hook_keys(self, rid, total):
        """the hook's cached key tokens of request ``rid`` at ``total`` tokens (ApcPagedHook._key_tokens_cached; the scheduler thread
        writes the cache: a snapshot of its items, a race only loses the lookup)"""
        if rid is None:
            return None
        cache = getattr(self.apc.hook, "__dict__", {}).get("_kt_cache")
        if not cache:
            return None
        try:
            items = list(cache.items())
        except RuntimeError:
            return None
        for key, kt in reversed(items):
            if key[0] == rid and int(key[1]) == int(total) and kt is not None:
                return kt
        return None

    def view_keys(self, user):
        """the keys ``user``'s request was bound with (PONE_STORE_VIEW_PREFIX; None: none): wire's unpark passes the same keys"""
        return self.vkeys.get(int(user))

    def _restore(self, user, tokens):
        got = self.pending_restore.pop(int(user), None)
        if got is not None:
            plan, total, t0, apc_s = got
            h = int(plan.hit_tokens)
            seed = getattr(self.inner, "seed_history", None)
            if seed is not None and h > 0:
                seed(int(user), tokens, h)
            th = time.perf_counter()
            self.apc.restore_host(user, plan, total, tokens)
            dh = time.perf_counter() - th
            sp = self.split.get(int(user))
            if sp is not None:
                sp["host"] = 1e3 * dh
            self.apc.restored_done(user, t0, apc_s=apc_s + dh)

    def _rebind(self, u, lo):
        """parkfix (g4k5_b16_43 [M], 12-05 02:05:33 'pone wire: user 13 holds no request in prefill'): a hit whose restore is still pending
        (pending_restore: no chunk ran since begin) and whose request the inner parked meanwhile (wire: a pre-bound resume parked by the begin
        of the request srpt picked instead; or pre-unparked since) has no P slot bound, and _restore's seed_history needs one. The inner binds
        it again at c = h (``unpark_with``) and its carry comes from the hit's records again, parts A and B, exactly as begin restored it (the
        records stay pinned until restored_done; an APC park record taken at h is superseded): the first chunk then sees the state a run
        without the park has, bit for bit. No-op for every other chunk (an unpark after a chunk stays inside the inner's chunk).
        """
        got = self.pending_restore.get(u)
        f = getattr(self.inner, "unpark_with", None)
        if got is None or f is None:
            return

        def restore():
            self.parked.pop(u, None)
            self._carry(u, got[0])

        if f(u, lo, restore):
            self.apc.stats["unparks_hit_restore"] = self.apc.stats.get("unparks_hit_restore", 0) + 1

    def _carry(self, u, plan):
        """``plan``'s carry -> P through the inner's hooks (begin's step 4; unpark's and _rebind's after their bind)"""
        put = getattr(self.inner, "put_carry", None)
        dst = self.inner.halo_dst(u) if (put is None and hasattr(self.inner, "halo_dst")) else None
        done = getattr(self.inner, "carry_restored", None)
        self.apc.restore_carry(
            u,
            plan,
            put_carry=(lambda L, rows, end: put(u, L, rows, end)) if put is not None else None,
            halo_dst=dst,
            on_part=(
                (
                    lambda part, hh, layers, rows: (
                        done(u, part, hh, layers) if rows is None else done(u, part, hh, layers, rows=rows)
                    )
                )
                if done is not None
                else None
            ),
            rows_only=self._rows_only(put, done),
        )

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        self.flush_postq()  # (DSV41_PH_POSTQ: a deferred commit runs before any later P work)
        u = int(user)
        self._rebind(u, lo)
        self._restore(u, tokens)
        lag = self.lag.pop(u, None)
        if lag is not None:
            h, st = lag
            if vis is not None:
                raise RuntimeError(
                    f"pone APC: the image request on user {u} lost its prefix hit at {st}: its stripped images cannot be recomputed here (restart from 0)"
                )
            for clo, chi, csz in plan_chunks(h, st, catchup_sizes(self.sizes, size)):
                self._one(u, tokens, clo, chi, csz, False, None, want_logits)
                self.stats["catchup_chunks"] += 1
        return self._one(u, tokens, lo, hi, size, final, vis, want_logits)

    def _one(self, u, tokens, lo, hi, size, final, vis, want_logits):
        at = self.pos.get(u)
        if at is not None and int(lo) != at:
            raise RuntimeError(
                f"pone APC: chunk [{lo}, {hi}) of user {u}, its P state ends at {at} (a lost prefix hit: the driver must re-plan from begin()'s start, sched A-10)"
            )
        tt = time.perf_counter()
        tap = self.apc.tap_at(u, lo, hi, final)
        sp = self.split.get(u)
        if sp is not None:
            sp["tap"] += 1e3 * (time.perf_counter() - tt)
            sp["chunks"] += 1
        armed = tap is not None and hasattr(self.inner, "tap_arm") and bool(self.inner.tap_arm(u, tap))
        if tap is not None and not armed:
            self.apc.stats["tap_missed"] += 1
        deferred = False
        try:
            rep0 = self._replays()
            ev = self.inner.chunk(u, tokens, lo, hi, size, final, vis, want_logits)
            self.pos[u] = int(hi)
            for fn in self.head_pending.pop(
                u, ()
            ):  # (the k_head rebuilds of begin(): after the chunk is enqueued, before any decode step)
                fn()
            if self.apc.committing(u):
                hr = getattr(self.inner, "halo_rows", None)

                def commit():
                    held = []
                    inner_s = [0.0]

                    def rows_at(at):
                        def get(layers):
                            ti = time.perf_counter()
                            r = hr(u, at, layers)
                            inner_s[0] += time.perf_counter() - ti
                            held.append(r)
                            return r

                        return get

                    tc = time.perf_counter()
                    try:
                        self.apc.commit(
                            u,
                            tokens,
                            lo,
                            hi,
                            carry_rows=rows_at(hi) if hr is not None else None,
                            tap_rows=rows_at(tap) if (armed and hr is not None) else None,
                            tapped_at=tap if armed else None,
                        )
                        if armed:
                            self.apc.stats["taps"] += 1
                        if sp is not None:
                            sp["commit"] += 1e3 * (time.perf_counter() - tc - inner_s[0])
                    finally:
                        fr = getattr(self.inner, "free_rows", None)
                        for r in held:
                            if fr is not None:
                                fr(u, r)

                if final and self._postq_wanted(size, rep0):
                    deferred = self._postq_add(u, commit, armed)
                if not deferred:
                    commit()
            return ev
        finally:
            if armed and not deferred:
                self.inner.tap_disarm(u)

    # ---- DSV41_PH_POSTQ (lane rf-phost, default off): a final chunk's APC commit in the next decode round's shadow ------------------------
    def _replays(self):
        """P's chunk-trace replays so far (None: no trace set): a final chunk with no new replay ran eager"""
        ts = getattr(getattr(getattr(self.inner, "p", None), "runtime", None), "ptraces", None)
        return None if ts is None else int(ts.stats.get("replayed", 0))

    def _postq_wanted(self, size, rep0):
        """DSV41_PH_POSTQ (read per P call, ph_flags): 1 = a final chunk that ran eager (the device is done before the host reaches the
        commit: its host time is the call's tail); 2 = also a final chunk of a size below P's main one (the 1024 lane: host after the
        replay ~ device); 3 = every final chunk. The commit then runs in the next decode round's shadow (admit_shadow's queue, a must
        item), before any later P work of any user (flush_postq) and before the user's pages go (drop)."""
        from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS
        from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags as PF

        mode = PF.value("DSV41_PH_POSTQ")
        if mode in ("", "0") or AS.Q is None:
            return False
        eager = rep0 is not None and self._replays() == rep0
        if mode == "1":
            return eager
        if mode == "2":
            return eager or int(size) < max(self.sizes)
        return mode == "3"

    def _postq_add(self, u, commit, armed):
        from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS

        q = self.__dict__.setdefault("_postq", {})
        if u in q:  # (never two pending for one user: the older runs first)
            self.flush_postq(u)

        def run():
            try:
                commit()
            finally:
                if armed:
                    self.inner.tap_disarm(u)

        q[u] = run
        self.__dict__.setdefault("postq_stats", {"deferred": 0, "ran_shadow": 0, "ran_flush": 0})["deferred"] += 1
        AS.Q.add(("ph_postq", u, id(run)), "ph_postq", lambda: self._postq_shadow(u, run), must=True)
        return True

    def _postq_shadow(self, u, run):
        q = self.__dict__.get("_postq", {})
        if q.get(u) is run:
            q.pop(u)
            self.postq_stats["ran_shadow"] += 1
            run()

    def flush_postq(self, user=None):
        """every deferred commit (or ``user``'s) now: before any P work that could reuse P's slot / the user's pages / the APC binding"""
        q = self.__dict__.get("_postq")
        if not q:
            return 0
        us = [int(user)] if user is not None else list(q)
        n = 0
        for x in us:
            run = q.pop(x, None)
            if run is not None:
                self.postq_stats["ran_flush"] += 1
                run()
                n += 1
        return n

    def wait(self, ev):
        return self.inner.wait(ev)

    def first(self, users, want_logits):
        out = self.inner.first(users, want_logits)
        # the APC stats line (rel7 logs it from rel7's prefill only): on a call that finished a restored hit, else every
        # DSV41_APC_PAGED_LOG_EVERY calls (server smoke checks P1 / H*: state/pone_apc_to_sched.md)
        self.calls += 1
        hit = any(int(u) in self.hit_users for u in users)
        self.hit_users.difference_update(int(u) for u in users)
        every = int(os.environ.get("DSV41_APC_PAGED_LOG_EVERY", "10"))
        if hit or (every > 0 and self.calls % every == 0):
            self.log(self.apc.line())
        for u in users:
            self._log_split(int(u), "final")
        return out

    def park(self, user):
        """user's request gives up its P slot at its position c (a chunk end, right after that chunk: P's carry at c is still in P's window):
        a halo record at c (``PoneApc.park_record``: rel7's snapshot-on-evict for P). Call BEFORE the inner frees P's slot. -> None (parked: ``unpark`` resumes it exactly at c)
        or why not"""
        self.flush_postq()  # (DSV41_PH_POSTQ: a deferred commit runs before any later P work)
        u = int(user)
        c = self.pos.get(u)
        if c is None:
            return "no request on the user"
        hr = getattr(self.inner, "halo_rows", None)
        if hr is None:
            return "the backend has no halo_rows (P's carry)"
        held = []

        def rows(layers):
            r = hr(u, c, layers)
            held.append(r)
            return r

        try:
            why = self.apc.park_record(u, c, rows)
        finally:
            fr = getattr(self.inner, "free_rows", None)
            for r in held:
                if fr is not None:
                    fr(u, r)
        if why is None:
            self.parked[u] = c
        return why

    def unpark(self, user):
        """the parked request of user back at c: AFTER the inner's store bind at c (its views rebuilt) and with P's slot fresh: the record's
        carry -> the rings (``inner.put_carry``) / per-user halos + the hooks (``carry_restored(rows=)``: the store's exact ring load);
        the user's k_cache / pages / host history are its own and untouched. -> c"""
        self.flush_postq()  # (DSV41_PH_POSTQ: a deferred commit runs before any later P work)
        u = int(user)
        c = self.parked.pop(u)
        plan = self.apc.park_plan(u, c)
        if plan is None:
            raise RuntimeError(
                f"pone APC: the record of user {u}'s parked request at {c} is gone (every halo slot pinned / reset)"
            )
        put = getattr(self.inner, "put_carry", None)
        dst = self.inner.halo_dst(u) if (put is None and hasattr(self.inner, "halo_dst")) else None
        done = getattr(self.inner, "carry_restored", None)
        self.apc.restore_carry(
            u,
            plan,
            put_carry=(lambda L, rows, end: put(u, L, rows, end)) if put is not None else None,
            halo_dst=dst,
            on_part=(
                (
                    lambda part, hh, layers, rows: (
                        done(u, part, hh, layers) if rows is None else done(u, part, hh, layers, rows=rows)
                    )
                )
                if done is not None
                else None
            ),
            rows_only=self._rows_only(put, done),
        )
        self.pos[u] = c
        self.apc.stats["unparks"] = self.apc.stats.get("unparks", 0) + 1
        return c

    def _rows_only(self, put, done):
        """PONE_APC_RING_PUT=0 (default 1: the ring write stays): skip the resume-time ring write when the inner loads P's carry from the
        restored rows (``carry_restored(rows=)``) and has a ring write to skip; without the hook the rows would reach nobody -> ring write
        """
        on = os.environ.get("PONE_APC_RING_PUT", "1") == "0" and put is not None and done is not None
        if on and self.apc.cstage is not None:
            # (PONE_APC_CONTIG_ROWS: the staging must have the store's warmed batch shape, else its load asserts after the restore)
            nl = getattr(getattr(self.inner, "store", None), "load_nl", None)
            if nl is not None and int(nl) != int(self.apc.cnl):
                raise RuntimeError(
                    f"pone APC: PONE_APC_CONTIG_ROWS staging has {self.apc.cnl} layers, the store's load batch {nl} (build(contig_nl=))"
                )
        return on

    def _log_split(self, u, end):
        sp = self.split.pop(int(u), None)
        if sp is None:
            return
        parts = ("plan", "keys", "halo", "host", "commit", "tap")
        tot = sum(sp[k] for k in parts)
        self.log(
            f"pone APC split: user={u} req={sp['rid']} n={sp['n']} start={sp['start']} h={sp['h']} end={end} chunks={sp['chunks']} "
            + " ".join(f"{k}_ms={sp[k]:.2f}" for k in parts)
            + f" apc_ms={tot:.2f}"
        )

    def idle_check(self):
        """the abort / release check of an idle server (smoke A1): the index invariants, no request / reservation left, every block's refs 0.
        -> (ok, why)"""
        idx = self.apc.idx
        try:
            idx.check()
        except AssertionError as e:
            return False, f"index invariants: {e}"
        s = idx.stats()
        if s["requests"] or idx.reserved_all():
            return False, f"requests {s['requests']} reservations {sorted(idx.reserved_all())} left"
        held = [blk.id for row in idx._rows for blk in row.lru.values() if blk.refs] + [
            blk.id for row in idx._rows for blk in row.pending.values()
        ]
        if held:
            return False, f"blocks still referenced / pending: {held[:16]}"
        return True, f"idle ok: pages free per row {[r['pages_free'] for r in s['rows']]}"

    def drop(self, user):
        self.flush_postq()  # (DSV41_PH_POSTQ: a deferred commit runs before any later P work)
        u = int(user)
        self._log_split(u, "drop")
        self.parked.pop(u, None)
        self.lag.pop(u, None)
        self.pending_restore.pop(u, None)
        self.pos.pop(u, None)
        self.vkeys.pop(u, None)
        self.inner.drop(u)
