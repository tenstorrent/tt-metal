# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device side of the tiered prefix cache (DSV41_TIER=1, lane T4 of 0.30.1; tiercache/DESIGN.md sections 1.2, 3.2, 3.4): ``PoneTierIO`` is the ``tier_store.DeviceTierIO`` of P's APC.

Raw bytes both ways (no conversion, so a restored block is bit-identical to the one that was read):

  block payload = 4 pool pages of the block (chain order, each 320 rows x 512 B = 163,840 B, rows in pool order) + the key slot of the 4 index owners on the 8 mesh columns
                  (per column c = 0..7, per owner in sorted layer order: the owner's NP bfp8 tile pages of 1,088 B: 21,760 B a column) = 655,360 + 174,080 = 829,440 B
  halo record   = NL x 128 x 512 bf16 rows of one halo slot of part A / B (NL layers of the part: 2,621,440 B for 20 layers)

Chip ownership (D1 shows it on device): the pool pages and the halo records are REPLICATED over the 8 chips of a mesh row (one chip of the row is read; a restore writes every chip of the row
from the same bytes); the key slots are COLUMN-SHARDED (entry e on column e % 8: all 8 column chips are read, a restore gives every column its own bytes).

Read: ``p_views.gather_raw`` kernel (row_gather_raw.cpp; 512 B pool rows / 1,088 B bfp8 tile pages / 1,024 B halo rows as they are) into a persistent uint8 ROW_MAJOR staging tensor, then
``ttnn.from_device`` of the staging tensor of ONE chip (latents, halos) or of the 8 chips of the row (keys, queued reads, one sync). Write: ``copy_host_to_device_tensor`` of the bytes into the
persistent staging tensor (replicated to the mesh / sharded over the columns), then the ``kx_raw_copy.row_copy_raw`` kernel (row_copy_raw_v2.cpp) into the pool rows / key-store tile pages / halo rows
with the destination ids of the target mesh row (SKIP on every other row). Everything is eager on CQ0 between replays (single model thread, in queue order with the trace replays: no events needed), no
CCL, no allocation after ``build`` (persistent staging and id tensors are allocated before the first trace capture; programs warmed with all-SKIP ids; the program descriptors are built once per call shape).

Batching (device measurements, tiercache/dev/io_timing.py: one block through the IO costs about 2 ms to write and 4 ms to read, all host enqueue; the fixed cost of a call dominates a 640 KB transfer):
two staging sets, ``nb = 1`` for single calls and ``nb = DSV41_TIER_IO_BATCH`` (default 8) blocks per call. ``write_blocks`` (the tier restore) and ``prefetch`` (the write-through flush: one batched read of
the blocks about to be demoted, then served by ``read_block`` from the host copy) move up to ``nb`` blocks per upload / gather. Staging of the batch set: nb x (640 KiB latents + 68 KiB keys) a chip.

Pure index / layout maths (``TierLayout``) and the device primitives (``TtnnOps``) are separate so that CPU tests can run the whole class on a numpy device (tests/test_tier_io_cpu.py).
"""
from __future__ import annotations

import collections
import os
import threading
import time

import numpy as np

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import tier_store as TS

SKIP = 0xFFFFFFFF
PAGES_PER_BLOCK = 4  # a 512-token block = 4 pool pages of 128 tokens
ROW_B = 512  # a pool row (fp8)
BFP8_TILE = 1088  # a bfp8 tile page
KEY_REGION = 16  # tile pages reserved for one (owner, block) in the key staging (a multiple of 16: gather_raw c0 % 16 == 0; max NP = 8)
WINDOW = 128
HALO_ROW_B = 1024  # a bf16 halo row of 512 values
GATHER_CORES = 16
KEY_COPY_CORES = int(os.environ.get("DSV41_TIER_IO_KEY_CORES", "8"))


def _page_rows():
    from models.demos.blackhole.deepseek_v41_flash.tt.kv_paged import PageLayout

    return PageLayout().rows_per_page  # 320


class TierLayout:
    """CPU maths of where a tier record lives on the device and how its bytes are laid out in the payload"""

    def __init__(self, cols, owners, halo_layers, page_rows=None):
        """``owners``: {layer: pages per key slot (NP)} ; ``halo_layers``: {'A': NL, 'B': NL} (0 / absent: no such part)"""
        self.cols = int(cols)
        self.page_rows = int(page_rows or _page_rows())
        self.page_b = self.page_rows * ROW_B
        self.lat_rows = PAGES_PER_BLOCK * self.page_rows
        self.lat_bytes = self.lat_rows * ROW_B
        self.owners = [(int(L), int(owners[L])) for L in sorted(owners)]
        assert all(np_ <= KEY_REGION for _, np_ in self.owners), self.owners
        self.n_owners = len(self.owners)
        self.key_col_bytes = sum(np_ for _, np_ in self.owners) * BFP8_TILE  # one column's share of a block
        self.key_bytes = self.cols * self.key_col_bytes
        self.block_bytes = self.lat_bytes + self.key_bytes
        self.halo_nl = {p: int(n) for p, n in dict(halo_layers).items() if int(n) > 0}
        self.halo_bytes = {p: n * WINDOW * HALO_ROW_B for p, n in self.halo_nl.items()}
        self.halo_rows = max([n * WINDOW for n in self.halo_nl.values()], default=0)
        self._off = {}
        o = 0
        for L, np_ in self.owners:
            self._off[L] = o
            o += np_ * BFP8_TILE

    # ---- staging geometry of a set of ``nb`` blocks
    def key_rows(self, nb=1):
        return self.n_owners * nb * KEY_REGION

    def key_c0(self, L, nb=1):
        """first staging row of owner L in a key staging of ``nb`` blocks (the owner's region holds block b at rows c0 + 16 b)"""
        return [x for x, _ in self.owners].index(L) * nb * KEY_REGION

    # ---- ids (uint32, SKIP = leave)
    def latent_ids(self, pages, nb=1):
        """pool row of every staged row: ``pages`` = one block's 4 pages, or a list of such (block b at staging rows [1280 b, 1280 (b + 1))); the pages are whole and contiguous (page p = pool rows
        [p x 320, (p + 1) x 320)); blocks not given stay SKIP"""
        blocks = [pages] if len(pages) and not hasattr(pages[0], "__len__") else list(pages)
        if len(blocks) > nb:
            raise ValueError(f"{len(blocks)} blocks for a staging of {nb}")
        ids = np.full(nb * self.lat_rows, SKIP, dtype=np.uint32)
        for b, pg in enumerate(blocks):
            pg = [int(p) for p in pg]
            if len(pg) != PAGES_PER_BLOCK or min(pg) < 0:
                raise ValueError(f"a block has {PAGES_PER_BLOCK} pages, got {pg}")
            for j, p in enumerate(pg):
                a = b * self.lat_rows + j * self.page_rows
                ids[a : a + self.page_rows] = p * self.page_rows + np.arange(self.page_rows)
        return ids

    def key_ids(self, slots, nb=1):
        """ids over the key staging: owner o, block b, tile page i at row (o nb + b) 16 + i = slot_b x NP + i"""
        slots = [slots] if not hasattr(slots, "__len__") else list(slots)
        if len(slots) > nb:
            raise ValueError(f"{len(slots)} blocks for a staging of {nb}")
        ids = np.full(self.key_rows(nb), SKIP, dtype=np.uint32)
        for b, slot in enumerate(slots):
            if slot < 0:
                raise ValueError("no key slot")
            for o, (L, np_) in enumerate(self.owners):
                r = (o * nb + b) * KEY_REGION
                ids[r : r + np_] = slot * np_ + np.arange(np_)
        return ids

    def halo_ids(self, part, slot):
        if slot < 0:
            raise ValueError("no halo slot")
        n = self.halo_nl[part] * WINDOW
        ids = np.full(self.halo_rows, SKIP, dtype=np.uint32)
        ids[:n] = slot * n + np.arange(n)
        return ids

    # ---- payload packing (the key section of a block: [column][owner])
    def _key_off(self, L, c):
        return c * self.key_col_bytes + self._off[L]

    def pack_key_stage(self, srcs, nb=1, out=None):
        """key sections (one buffer, or a list: block b) -> the upload array [cols x key_rows(nb), 1088]: column c's staging at rows [c key_rows, (c + 1) key_rows)"""
        srcs = [srcs] if isinstance(srcs, (bytes, bytearray, memoryview, np.ndarray)) else list(srcs)
        kr = self.key_rows(nb)
        if out is None:
            out = np.zeros((self.cols * kr, BFP8_TILE), dtype=np.uint8)
        for b, src in enumerate(srcs):
            for o, (L, np_) in enumerate(self.owners):
                n = np_ * BFP8_TILE
                r = (o * nb + b) * KEY_REGION
                for c in range(self.cols):
                    out[c * kr + r : c * kr + r + np_] = np.frombuffer(
                        src, dtype=np.uint8, count=n, offset=self._key_off(L, c)
                    ).reshape(np_, BFP8_TILE)
        return out

    def unpack_key_stages(self, stages, dsts, nb=1):
        """``stages``: [cols] uint8 arrays [key_rows(nb), 1088]; ``dsts``: one writable uint8 key-section array, or a list (block b)"""
        dsts = [dsts] if isinstance(dsts, np.ndarray) else list(dsts)
        for b, dst in enumerate(dsts):
            for o, (L, np_) in enumerate(self.owners):
                n = np_ * BFP8_TILE
                r = (o * nb + b) * KEY_REGION
                for c in range(self.cols):
                    off = self._key_off(L, c)
                    dst[off : off + n] = np.ascontiguousarray(stages[c][r : r + np_]).reshape(-1)


# ---- the device primitives ---------------------------------------------------------------------------------------------------------------
class TtnnOps:
    """what PoneTierIO needs from ttnn (the CPU tests substitute a numpy device with the same methods). Program descriptors of gather / raw copy are built once per call shape (their Python build was
    a third of the host cost of a call)"""

    def __init__(self, md):
        import ttnn

        self.ttnn, self.md = ttnn, md
        self.rows, self.cols = (int(v) for v in tuple(md.shape))
        self._dev = {}
        self._progs = {}
        self._pin = []  # (keeps the tensors of the cached programs alive: the cache keys are their ids)

    def stage(self, rows, width):
        """persistent uint8 ROW_MAJOR [1, 1, rows, width] on every chip (DRAM)"""
        t = self.ttnn
        return t.zeros(
            [1, 1, int(rows), int(width)],
            dtype=t.uint8,
            layout=t.ROW_MAJOR_LAYOUT,
            device=self.md,
            memory_config=t.DRAM_MEMORY_CONFIG,
        )

    def ids(self, nt):
        """persistent uint32 [rows, 1, nt]: row r's shard is [1, nt] on its 8 chips, all SKIP"""
        return self._ids_tensor(np.full((self.rows, 1, int(nt)), SKIP, dtype=np.uint32), device=True)

    def _ids_tensor(self, vals, device):
        t = self.ttnn
        return t.from_torch(
            self._torch(vals.astype(np.int64).astype(np.int32)),
            device=self.md if device else None,
            dtype=t.uint32,
            layout=t.ROW_MAJOR_LAYOUT,
            memory_config=t.DRAM_MEMORY_CONFIG if device else None,
            mesh_mapper=t.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )

    @staticmethod
    def _torch(a):
        import torch

        return torch.from_numpy(np.ascontiguousarray(a))

    def set_ids(self, dev_ids, row, vals):
        """ids on mesh row ``row`` = vals (uint32 [nt]), SKIP on the other rows (host -> device, enqueued). -> the host tensor (keep it alive until the next sync)"""
        nt = int(dev_ids.shape[-1])
        full = np.full((self.rows, 1, nt), SKIP, dtype=np.uint32)
        full[int(row), 0, : len(vals)] = vals
        host = self._ids_tensor(full, device=False)
        self.ttnn.copy_host_to_device_tensor(host, dev_ids)
        return host

    def _prog(self, key, tensors, build):
        ent = self._progs.get(key)
        if ent is None:
            ent = build()
            self._progs[key] = ent
            self._pin.append(tensors)
        return ent

    def gather(self, pool, ids, out, n, c0, row_b):
        """out[c0 + i] = pool[ids[c0 + i]] for i < n (p_views.gather_raw's program, descriptor cached per shape)"""
        ttnn = self.ttnn

        def build():
            from models.demos.blackhole.deepseek_v41_flash.tt.p_views import CALL_ROWS
            from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

            NT = int(ids.shape[-1])
            n_max = min(NT, CALL_ROWS)
            assert c0 % 16 == 0 and c0 + n <= NT and 0 < n <= n_max, (c0, n, NT, n_max)
            n_cores, g = max(1, min(GATHER_CORES, int(n))), 8
            cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(n_cores)]
            core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            total = ((n_max * 4 + 63) // 64) * 64 + g * int(row_b)
            cb = ttnn.CBDescriptor(
                total_size=total,
                core_ranges=core_set,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
            )
            ct = [n_max, n_cores, 0, int(row_b), g, NT] + _acc(ids) + _acc(pool) + _acc(out)
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rt[c.x][c.y] = [i]
            k = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/row_gather_raw.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=[
                    ids.buffer_address(),
                    pool.buffer_address(),
                    out.buffer_address(),
                    0,
                    int(c0),
                    int(n),
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
            prog.custom_program_hash = (0x9B3 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
            return prog

        prog = self._prog(("g", id(pool), id(ids), id(out), int(n), int(c0), int(row_b)), (pool, ids, out), build)
        return ttnn.generic_op([ids, pool, out], prog)

    def copy(self, dst, src, ids, n, c0, dst_page_b=None, row_b=None, max_cores=64):
        """dst[ids[c0 + i]] = src[c0 + i] for i < n (kx_raw_copy.row_copy_raw's program, descriptor cached per shape)"""
        ttnn = self.ttnn

        def build():
            from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import KDIR, _acc

            src_b = int(src.shape[-1]) * (1 if src.dtype in (ttnn.fp8_e4m3, ttnn.uint8) else 2)
            rb = src_b if row_b is None else int(row_b)
            dpb = dst_page_b
            if dpb is None:
                el = 1 if dst.dtype in (ttnn.fp8_e4m3, ttnn.uint8) else 2
                dpb = 32 * 32 * el if dst.layout == ttnn.TILE_LAYOUT else int(dst.shape[-1]) * el
            assert dpb % rb == 0
            NT = int(ids.shape[-1])
            n_cores, g = max(1, min(int(max_cores), int(n))), 8
            cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(n_cores)]
            core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            total = ((n * 4 + 63) // 64) * 64 + g * rb
            cb = ttnn.CBDescriptor(
                total_size=total,
                core_ranges=core_set,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
            )
            ct = [int(n), n_cores, 0, rb, g, NT, int(dpb)] + _acc(src) + _acc(ids) + _acc(dst)
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rt[c.x][c.y] = [i]
            k = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/row_copy_raw_v2.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=[src.buffer_address(), ids.buffer_address(), dst.buffer_address(), 0, int(c0)],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
            prog.custom_program_hash = (0x2C8 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
            return prog

        prog = self._prog(
            ("c", id(dst), id(src), id(ids), int(n), int(c0), dst_page_b, row_b, int(max_cores)), (dst, src, ids), build
        )
        return ttnn.generic_op([src, ids, dst], prog)

    def _dev_tensors(self, stage):
        key = id(stage)
        if key not in self._dev:
            self._dev[key] = (stage, self.ttnn.get_device_tensors(stage))
        return self._dev[key][1]

    def download(self, stage, row, col, nrows=None):
        """uint8 array [rows, width] of one chip's staging"""
        t = self.ttnn
        host = t.from_device(self._dev_tensors(stage)[int(row) * self.cols + int(col)])
        a = t.to_torch(host).numpy().reshape(-1, int(stage.shape[-1]))
        return a if nrows is None else a[:nrows]

    def download_row(self, stage, row):
        """the staging of every column chip of mesh row ``row``: queued reads, one sync"""
        t = self.ttnn
        dev = self._dev_tensors(stage)
        hs = [t.from_device(dev[int(row) * self.cols + c], blocking=False) for c in range(self.cols)]
        t.synchronize_device(self.md)
        w = int(stage.shape[-1])
        return [t.to_torch(h).numpy().reshape(-1, w) for h in hs]

    def host_buffer(self, rows, width, shard_cols=False):
        """a persistent host staging: (numpy uint8 [rows, width], host tensor BORROWING it). ``shard_cols``: rows = cols x the staging's rows, each column chip gets its slice. Refill the array in place and
        ``push`` again: a NEW host buffer costs about 3x a reused one on every first copy (0.6 vs 2-3 GB/s a chip, tiercache/dev M2 / io_timing), so the staging is never re-made per call
        """
        t = self.ttnn
        arr = np.zeros((int(rows), int(width)), dtype=np.uint8)
        a = self._torch(arr).reshape(1, 1, int(rows), int(width))
        if shard_cols:
            mm = t.ShardTensor2dMesh(self.md, dims=(None, 2), mesh_shape=(self.rows, self.cols))
        else:
            mm = t.ReplicateTensorToMesh(self.md)
        host = t.from_torch(a, dtype=t.uint8, layout=t.ROW_MAJOR_LAYOUT, mesh_mapper=mm)
        return arr, host

    def push(self, stage, host):
        """host staging -> the device staging tensor (enqueued on CQ0, in order)"""
        self.ttnn.copy_host_to_device_tensor(host, stage)

    def sync(self):
        self.ttnn.synchronize_device(self.md)

    def free(self, ts):
        for x in ts:
            if x is not None and x.is_allocated():
                self.ttnn.deallocate(x)


class _Set:
    """persistent staging of ``nb`` blocks (latents + keys) and its id tensors"""

    def __init__(self, ops, lay, nb):
        self.nb = nb
        self.lat_stage = ops.stage(nb * lay.lat_rows, ROW_B)
        self.lat_ids = ops.ids(nb * lay.lat_rows)
        self.key_stage = ops.stage(lay.key_rows(nb), BFP8_TILE)
        self.key_ids = ops.ids(lay.key_rows(nb))
        self.lat_np, self.lat_host = ops.host_buffer(nb * lay.lat_rows, ROW_B)
        self.key_np, self.key_host = ops.host_buffer(lay.cols * lay.key_rows(nb), BFP8_TILE, shard_cols=True)

    def bytes_per_chip(self, lay):
        return self.nb * lay.lat_bytes + lay.key_rows(self.nb) * BFP8_TILE


class PoneTierIO(AP.LocatedIO, TS.DeviceTierIO):
    """``DeviceTierIO`` of PoneApc (see the module docstring). ``apc``: the PoneApc (``model.md / rows / cols / pool``, ``ks`` the KStore, ``hs`` the HaloRecords, ``log``). Constructed when the tier is
    initialised (before the stores exist); ``build()`` (called from ``PoneApc.build``, before the first trace capture) allocates the staging and warms the programs. Until then every call
    raises (the tier counts a miss)."""

    def __init__(self, apc, ops=None, log=None, batch=None):
        self.apc = apc
        self.log = log or getattr(apc, "log", print)
        self.ops = ops
        self.lay = None
        self.built = False
        self.batch = int(os.environ.get("DSV41_TIER_IO_BATCH", "8") if batch is None else batch)
        self._lock = threading.RLock()
        self._keep = collections.deque(
            maxlen=32
        )  # host tensors of the last uploads (an enqueued copy must not lose its source)
        self.sync_writes = True  # (a write returns after the device consumed its host staging: the staging buffers are reused by the next call)
        self.stats = collections.Counter()
        self.times = collections.Counter()
        self._pre = {}  # digest -> block bytes read ahead by ``prefetch``

    # ---- build (before the first trace capture)
    def build(self):
        if self.built:
            return
        apc = self.apc
        m = apc.model
        if self.ops is None:
            self.ops = TtnnOps(m.md)
        ops = self.ops
        ks, hs = apc.ks, apc.hs
        if ks is None or hs is None:
            raise RuntimeError("PoneTierIO.build before the stores exist")
        self.pool = m.pool.pool
        self.rows, self.cols = int(m.rows), int(m.cols)
        self.lay = TierLayout(
            self.cols, {L: g.NP for L, g in ks.geom.items()}, {p: len(v) for p, v in hs.layers.items()}
        )
        lay = self.lay
        t0 = time.perf_counter()
        self.s1 = _Set(ops, lay, 1)
        self.sb = _Set(ops, lay, self.batch) if self.batch > 1 else None
        self.halo_stage = ops.stage(lay.halo_rows, HALO_ROW_B) if lay.halo_rows else None
        self.halo_ids = ops.ids(lay.halo_rows) if lay.halo_rows else None
        self.halo_np, self.halo_host = ops.host_buffer(lay.halo_rows, HALO_ROW_B) if lay.halo_rows else (None, None)
        self.built = True
        self.warm()
        self.log(
            f"pone APC tier IO: staging built ({self.bytes_per_chip() / 2**20:.2f} MiB a chip: single {self.s1.bytes_per_chip(lay) >> 10} KiB, batch of {self.batch} "
            f"{(self.sb.bytes_per_chip(lay) if self.sb else 0) >> 10} KiB, halo {lay.halo_rows * HALO_ROW_B >> 10} KiB), block payload {lay.block_bytes} B, programs warmed in {time.perf_counter() - t0:.1f} s"
        )

    def bytes_per_chip(self):
        lay = self.lay
        return (
            self.s1.bytes_per_chip(lay) + (self.sb.bytes_per_chip(lay) if self.sb else 0) + lay.halo_rows * HALO_ROW_B
        )

    def _sets(self):
        return [s for s in (self.s1, self.sb) if s is not None]

    def warm(self):
        """compile every program (gather and raw copy of latents / keys / halos, both staging sets) with all-SKIP ids: touches no data. The descriptors cached here are the ones the calls reuse"""
        ops, lay, ks, hs = self.ops, self.lay, self.apc.ks, self.apc.hs
        for s in self._sets():
            nb = s.nb
            for n in sorted({lay.lat_rows, nb * lay.lat_rows}):
                ops.gather(self.pool, s.lat_ids, s.lat_stage, n, 0, ROW_B)
            ops.copy(self.pool, s.lat_stage, s.lat_ids, nb * lay.lat_rows, 0)
            for L, np_ in lay.owners:
                c0 = lay.key_c0(L, nb)
                for n in sorted({np_ + (k - 1) * KEY_REGION for k in range(1, nb + 1)}):
                    ops.gather(ks.store[L], s.key_ids, s.key_stage, n, c0, BFP8_TILE)
                ops.copy(
                    ks.store[L],
                    s.key_stage,
                    s.key_ids,
                    nb * KEY_REGION,
                    c0,
                    dst_page_b=BFP8_TILE,
                    row_b=BFP8_TILE,
                    max_cores=KEY_COPY_CORES,
                )
        for p, nl in lay.halo_nl.items():
            n = nl * WINDOW
            ops.gather(hs.store[p], self.halo_ids, self.halo_stage, n, 0, HALO_ROW_B)
            ops.copy(hs.store[p], self.halo_stage, self.halo_ids, n, 0)
        for (
            s_
        ) in (
            self._sets()
        ):  # (the first copy out of a host buffer is slow: pay it here, with all-SKIP ids nothing is written)
            ops.push(s_.lat_stage, s_.lat_host)
            ops.push(s_.key_stage, s_.key_host)
        if self.halo_host is not None:
            ops.push(self.halo_stage, self.halo_host)
        ops.sync()

    # ---- helpers
    def _check(self, n_expect, buf, what):
        if not self.built:
            raise RuntimeError("PoneTierIO not built")
        if len(buf) != n_expect:
            raise ValueError(f"{what}: buffer of {len(buf)} B, the device record is {n_expect} B")

    def _fin(self, hosts):
        self._keep.extend(hosts)
        if self.sync_writes:
            self.ops.sync()

    def _loc_ok(self, loc):
        return loc.key_slot >= 0 and len(loc.pages) == PAGES_PER_BLOCK

    # ---- block moves of one staging set (``s``): at most s.nb blocks of one mesh row
    def _read_set(self, s, locs, outs):
        """read the blocks at ``locs`` into the uint8 arrays ``outs`` (block_bytes each)"""
        lay, ops = self.lay, self.ops
        row = int(locs[0].row)
        nb, n = s.nb, len(locs)
        hosts = [
            ops.set_ids(s.lat_ids, row, lay.latent_ids([l.pages for l in locs], nb)),
            ops.set_ids(s.key_ids, row, lay.key_ids([l.key_slot for l in locs], nb)),
        ]
        ops.gather(self.pool, s.lat_ids, s.lat_stage, n * lay.lat_rows, 0, ROW_B)
        for L, np_ in lay.owners:
            ops.gather(
                self.apc.ks.store[L], s.key_ids, s.key_stage, (n - 1) * KEY_REGION + np_, lay.key_c0(L, nb), BFP8_TILE
            )
        lat = ops.download(s.lat_stage, row, 0)
        stages = ops.download_row(s.key_stage, row)
        for b, out in enumerate(outs):
            out[: lay.lat_bytes] = lat[b * lay.lat_rows : (b + 1) * lay.lat_rows].reshape(-1)
        lay.unpack_key_stages(stages, [o[lay.lat_bytes :] for o in outs], nb)
        self._keep.extend(hosts)

    def _write_set(self, s, locs, srcs):
        lay, ops = self.lay, self.ops
        row = int(locs[0].row)
        nb, n = s.nb, len(locs)
        a = [np.frombuffer(x, dtype=np.uint8) for x in srcs]
        flat = s.lat_np.reshape(-1)
        for b, x in enumerate(a):
            flat[b * lay.lat_bytes : (b + 1) * lay.lat_bytes] = x[: lay.lat_bytes]
        lay.pack_key_stage([x[lay.lat_bytes :] for x in a], nb, out=s.key_np)
        hosts = [
            ops.set_ids(s.lat_ids, row, lay.latent_ids([l.pages for l in locs], nb)),
            ops.set_ids(s.key_ids, row, lay.key_ids([l.key_slot for l in locs], nb)),
        ]
        ops.push(s.lat_stage, s.lat_host)
        ops.push(s.key_stage, s.key_host)
        ops.copy(self.pool, s.lat_stage, s.lat_ids, nb * lay.lat_rows, 0)
        for L, np_ in lay.owners:
            ops.copy(
                self.apc.ks.store[L],
                s.key_stage,
                s.key_ids,
                nb * KEY_REGION,
                lay.key_c0(L, nb),
                dst_page_b=BFP8_TILE,
                row_b=BFP8_TILE,
                max_cores=KEY_COPY_CORES,
            )
        self._fin(hosts)

    # ---- DeviceTierIO
    def read_block(self, digest, dst):
        t0 = time.perf_counter()
        with self._lock:
            lay = self.lay
            self._check(lay.block_bytes if lay else 0, dst, "read_block")
            pre = self._pre.pop(digest, None)
            if pre is not None:
                np.frombuffer(dst, dtype=np.uint8)[:] = pre
                self.stats["read_block_prefetched"] += 1
                return True
            loc = self.loc(digest)
            if not self._loc_ok(loc):
                return False
            self._read_set(self.s1, [loc], [np.frombuffer(dst, dtype=np.uint8)])
        self.stats["read_block"] += 1
        self.times["read_block"] += time.perf_counter() - t0
        return True

    def prefetch(self, locs):
        """read ahead the blocks {digest: TierLoc} in batches (up to ``batch`` blocks of one mesh row a call); ``read_block`` then serves them from the host copy (the entries the caller does not read
        are dropped at the next prefetch). A failure only means that ``read_block`` reads the block itself. -> blocks read
        """
        t0 = time.perf_counter()
        n_ok = 0
        with self._lock:
            if not self.built or self.sb is None:
                return 0
            self._pre = {}
            by_row = collections.defaultdict(list)
            for d, l in locs.items():
                if self._loc_ok(l):
                    by_row[int(l.row)].append((d, l))
            for row, items in by_row.items():
                for i in range(0, len(items), self.sb.nb):
                    chunk = items[i : i + self.sb.nb]
                    if len(chunk) < 2:
                        continue  # (a single block: read_block's own set)
                    outs = [np.empty(self.lay.block_bytes, dtype=np.uint8) for _ in chunk]
                    try:
                        self._read_set(self.sb, [l for _, l in chunk], outs)
                    except Exception as ex:  # noqa: BLE001
                        self.log(f"pone APC tier IO: prefetch of {len(chunk)} blocks failed: {ex!r}")
                        continue
                    for (d, _), o in zip(chunk, outs):
                        self._pre[d] = o
                    n_ok += len(chunk)
        self.stats["prefetch_blocks"] += n_ok
        self.times["prefetch"] += time.perf_counter() - t0
        return n_ok

    def read_halo(self, kind, digest, dst):
        t0 = time.perf_counter()
        part = kind.upper()
        with self._lock:
            lay, ops = self.lay, self.ops
            self._check(lay.halo_bytes.get(part, -1) if lay else 0, dst, "read_halo")
            loc = self.loc(digest)
            slot = loc.halo_a if part == "A" else loc.halo_b
            if slot < 0:
                return False
            row = int(loc.row)
            n = lay.halo_nl[part] * WINDOW
            self._keep.append(ops.set_ids(self.halo_ids, row, lay.halo_ids(part, slot)))
            ops.gather(self.apc.hs.store[part], self.halo_ids, self.halo_stage, n, 0, HALO_ROW_B)
            np.frombuffer(dst, dtype=np.uint8)[:] = ops.download(self.halo_stage, row, 0, nrows=n).reshape(-1)
        self.stats["read_halo"] += 1
        self.times["read_halo"] += time.perf_counter() - t0
        return True

    def write_block(self, digest, src, meta):
        t0 = time.perf_counter()
        with self._lock:
            lay = self.lay
            self._check(lay.block_bytes if lay else 0, src, "write_block")
            loc = self.loc(digest)
            if not self._loc_ok(loc):
                return False
            self._write_set(self.s1, [loc], [src])
        self.stats["write_block"] += 1
        self.times["write_block"] += time.perf_counter() - t0
        return True

    def write_blocks(self, items):
        """``items``: [(digest, src, meta)] in restore order. Written ``batch`` blocks a call per mesh row (single calls for the remainder); stops at the first failure. -> blocks written"""
        t0 = time.perf_counter()
        done = 0
        with self._lock:
            lay = self.lay
            if not self.built:
                raise RuntimeError("PoneTierIO not built")
            locs = []
            for d, src, _ in items:
                self._check(lay.block_bytes, src, "write_blocks")
                loc = self.loc(d)
                if not self._loc_ok(loc):
                    break
                locs.append(loc)
            i = 0
            while i < len(locs):
                row = int(locs[i].row)
                j = i
                while j < len(locs) and int(locs[j].row) == row:
                    j += 1
                while i < j:
                    if self.sb is not None and j - i >= self.sb.nb:
                        k, s = self.sb.nb, self.sb
                    else:
                        k, s = 1, self.s1
                    self._write_set(s, locs[i : i + k], [items[x][1] for x in range(i, i + k)])
                    i += k
                    done += k
        self.stats["write_block"] += done
        self.times["write_block"] += time.perf_counter() - t0
        return done

    def write_halo(self, kind, digest, src, meta):
        t0 = time.perf_counter()
        part = kind.upper()
        with self._lock:
            lay, ops = self.lay, self.ops
            self._check(lay.halo_bytes.get(part, -1) if lay else 0, src, "write_halo")
            loc = self.loc(digest)
            slot = loc.halo_a if part == "A" else loc.halo_b
            if slot < 0:
                return False
            row = int(loc.row)
            n = lay.halo_nl[part] * WINDOW
            self.halo_np[:n] = np.frombuffer(src, dtype=np.uint8).reshape(n, HALO_ROW_B)
            hosts = [ops.set_ids(self.halo_ids, row, lay.halo_ids(part, slot))]
            ops.push(self.halo_stage, self.halo_host)
            ops.copy(self.apc.hs.store[part], self.halo_stage, self.halo_ids, n, 0)
            self._fin(hosts)
        self.stats["write_halo"] += 1
        self.times["write_halo"] += time.perf_counter() - t0
        return True

    def device_has_block(self, digest):
        return False
