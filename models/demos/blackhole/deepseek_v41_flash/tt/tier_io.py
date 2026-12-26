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
CCL in the classic path, no allocation after ``build`` (persistent staging and id tensors are allocated before the first trace capture; programs warmed with all-SKIP ids; the program descriptors are built once per call shape).

Batching (device measurements, tiercache/dev/io_timing.py: one block through the IO costs about 2 ms to write and 4 ms to read, all host enqueue; the fixed cost of a call dominates a 640 KB transfer):
two staging sets, ``nb = 1`` for single calls and ``nb = DSV41_TIER_IO_BATCH`` (default 8) blocks per call. ``write_blocks`` (the tier restore) and ``prefetch`` (the write-through flush: one batched read of
the blocks about to be demoted, then served by ``read_block`` from the host copy) move up to ``nb`` blocks per upload / gather. Staging of the batch set: nb x (640 KiB latents + 68 KiB keys) a chip.

Sharded restore (lane T9, ``DSV41_TIER_IO_RESTORE=sharded``, default ``classic`` = everything above): the restore moved every latent byte over PCIe to each of the 8 chips of the row (0.45-0.6 GB/s a chip
of latents, DEVICE-MEASURED: 1.0-1.25 ms a block). Here the host sends every column chip ONE EIGHTH of the batch's latent rows (``ShardTensor2dMesh``, dims (None, 2): chip c = rows [c R / 8, (c + 1) R / 8)),
a column all-gather on device (``all_gather_async`` dim 2, cluster axis 1, ring, PERSISTENT output buffer, own semaphores) rebuilds the whole batch on every chip, then the same ``row_copy_raw`` into the
pool pages. The keys are column-sharded anyway; their staging is COMPACT (no 16-page padding a block: 3x fewer bytes) and ONE launch (``row_copy_segs.cpp``) copies all four owners; the latent and key ids are
one tensor (one upload). Two host buffer sets alternate (the fill of the next batch does not wait for the device; a reuse syncs first); ``DSV41_TIER_IO_ASYNC=1`` also drops the sync at the end of ``write_blocks``
(the copies are in CQ0 order with the next trace replays). Batch: ``DSV41_TIER_IO_RESTORE_BATCH`` blocks a call (default 16, at most 25: CALL_ROWS), ``tier_store.restore`` groups its leases by it
(``restore_batch``). Everything is allocated in ``build`` (before the first capture): lat_shard nb x 80 KiB, lat_gather nb x 640 KiB, keys, ids a chip (``staging_report``). Bit-identical to classic (same bytes, same copies).

Pure index / layout maths (``TierLayout``) and the device primitives (``TtnnOps``) are separate so that CPU tests can run the whole class on a numpy device (tests/test_tier_io_cpu.py).
"""
from __future__ import annotations

import collections
import concurrent.futures
import os
import threading
import time

import numpy as np

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import tier_store as TS

SKIP = 0xFFFFFFFF
AG_PAGE = int(
    os.environ.get("DSV41_TIER_IO_AG_PAGE", "4096")
)  # bytes of a page of the latent staging of the sharded restore (a multiple of 512): the row-major all-gather needs pages of a fabric packet (4,096 B; 512 B pages fail its scatter static assert)
PAGES_PER_BLOCK = 4  # a 512-token block = 4 pool pages of 128 tokens
ROW_B = 512  # a pool row (fp8)
BFP8_TILE = 1088  # a bfp8 tile page
KEY_REGION = 16  # tile pages reserved for one (owner, block) in the key staging (a multiple of 16: gather_raw c0 % 16 == 0; max NP = 8)
WINDOW = 128
HALO_ROW_B = 1024  # a bf16 halo row of 512 values
GATHER_CORES = 16
RS_MIN_BLOCKS = int(
    os.environ.get("DSV41_TIER_IO_RESTORE_MIN", "2")
)  # sharded restore: a rest of fewer blocks goes through the single-block path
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
        for pg in blocks:
            if len(pg) != PAGES_PER_BLOCK or min(int(p) for p in pg) < 0:
                raise ValueError(f"a block has {PAGES_PER_BLOCK} pages, got {[int(p) for p in pg]}")
        if blocks:
            pages = np.asarray([[int(p) for p in pg] for pg in blocks], dtype=np.int64).reshape(-1)
            rows = pages[:, None] * self.page_rows + np.arange(self.page_rows, dtype=np.int64)
            ids[: rows.size] = rows.reshape(-1).astype(np.uint32)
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

    # ---- restore staging of the sharded path (DSV41_TIER_IO_RESTORE=sharded): compact key staging, ONE ids tensor [latent ids | key ids]
    def rkey_period(self):
        """([(layer, NP, first page)], P) of one block's key pages in the compact key staging of the sharded restore: block b's P = sum NP tile pages at rows [b P, (b + 1) P) of the column's staging, owner o's NP
        pages at (first page) from there: exactly one column's section of the block payload (21,760 B), so the host copies it with one strided assignment a block
        """
        out, r = [], 0
        for L, np_ in self.owners:
            out.append((L, np_, r))
            r += np_
        return out, r

    def rkey_rows(self, nb):
        """rows of the key staging of ``nb`` blocks, rounded up to 16 (the ids of a copy call are read from a 64-byte aligned offset; the tail rows have SKIP ids)"""
        return -(-nb * self.rkey_period()[1] // 16) * 16

    def rids_len(self, nb):
        return nb * self.lat_rows + self.rkey_rows(nb)

    def restore_ids(self, blocks, nb):
        """ids of one restore call: ``blocks`` = [(4 pages, key slot)]; [0, nb x 1280) the pool row of every gathered latent row, then (from nb x 1280) the key-page row of every key staging row"""
        if len(blocks) > nb:
            raise ValueError(f"{len(blocks)} blocks for a staging of {nb}")
        ids = np.full(self.rids_len(nb), SKIP, dtype=np.uint32)
        ids[: nb * self.lat_rows] = self.latent_ids([p for p, _ in blocks], nb)
        k0 = nb * self.lat_rows
        per, P = self.rkey_period()
        for b, (_, slot) in enumerate(blocks):
            if slot < 0:
                raise ValueError("no key slot")
            for L, np_, off in per:
                ids[k0 + b * P + off : k0 + b * P + off + np_] = slot * np_ + np.arange(np_)
        return ids

    def pack_restore_key_block(self, src, b, out):
        """one block's key section -> ``out`` [cols x rkey_rows, 1088] (column c's staging at rows [c rkey_rows, (c + 1) rkey_rows)): block b's P pages of every column at once"""
        P = self.rkey_period()[1]
        o3 = out.reshape(self.cols, -1, BFP8_TILE)
        o3[:, b * P : (b + 1) * P] = np.frombuffer(src, dtype=np.uint8, count=self.key_bytes).reshape(
            self.cols, P, BFP8_TILE
        )

    def pack_restore_keys(self, srcs, nb, out):
        for b, src in enumerate(srcs):
            self.pack_restore_key_block(src, b, out)
        return out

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
        self._ccl = None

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
            self._torch(vals.view(np.int32) if vals.dtype == np.uint32 else vals.astype(np.int64).astype(np.int32)),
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

    def set_ids_segs(self, dev_ids, segs):
        """ONE upload for several id lists: ``segs`` = [(mesh row, offset, uint32 vals)]; every other entry is SKIP. -> the host tensor (keep it alive until the next sync)"""
        nt = int(dev_ids.shape[-1])
        full = np.full((self.rows, 1, nt), SKIP, dtype=np.uint32)
        for row, off, vals in segs:
            full[int(row), 0, int(off) : int(off) + len(vals)] = vals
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

    def gather(self, pool, ids, out, n, c0, row_b, ids_off=None, nmax=None):
        """out[c0 + i] = pool[ids[c0 + i]] for i < n (p_views.gather_raw's program, descriptor cached per shape). ``ids_off`` (a multiple of 16; the split read's merged ids tensor): the ids of this call
        start at ids[ids_off + c0] (row_gather_raw_o.cpp); ``nmax``: the most rows of the call (the L1 staging of its ids)
        """
        ttnn = self.ttnn

        def build():
            from models.demos.blackhole.deepseek_v41_flash.tt.p_views import CALL_ROWS
            from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

            NT = int(ids.shape[-1])
            n_max = min(NT if nmax is None else int(nmax), CALL_ROWS)
            io_ = int(ids_off or 0)
            assert c0 % 16 == 0 and io_ % 16 == 0 and io_ + c0 + n <= NT and 0 < n <= n_max, (c0, io_, n, NT, n_max)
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
                kernel_source=f"{KDIR}/row_gather_raw.cpp" if ids_off is None else f"{KDIR}/row_gather_raw_o.cpp",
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
                ]
                + ([] if ids_off is None else [io_]),
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
            prog.custom_program_hash = ((0x9B3 if ids_off is None else 0x9B4) << 40) | (
                hash(tuple(ct)) & ((1 << 40) - 1)
            )
            return prog

        prog = self._prog(
            ("g", id(pool), id(ids), id(out), int(n), int(c0), int(row_b), ids_off, nmax), (pool, ids, out), build
        )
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

    def copy_multi(self, dsts, src, ids, n, ids_c0, starts, row_b, dst_page_b=None, max_cores=64, period=0):
        """dsts[s][ids[ids_c0 + i]] = src row i for i < n, s = the segment of row i (segment s = rows [starts[s], starts[s + 1])), rows of ``row_b`` bytes (a row of ``src`` = a page of src.shape[-1] bytes holds
        k rows): row_copy_segs.cpp, ONE launch for the key slots of every owner / for the latent pages. ``period`` P > 0: the segment of row i is that of row i % P (``starts`` within a block of P rows)
        """
        ttnn = self.ttnn

        def build():
            from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import KDIR, _acc

            src_b = int(src.shape[-1]) * (1 if src.dtype in (ttnn.fp8_e4m3, ttnn.uint8) else 2)
            rb = int(row_b)
            dpb = rb if dst_page_b is None else int(dst_page_b)
            acc0 = _acc(dsts[0])
            assert all(_acc(d) == acc0 for d in dsts), "the destination tensors must share one accessor layout"
            assert len(starts) == len(dsts) and starts[0] == 0 and ids_c0 % 16 == 0
            assert src_b % rb == 0 and dpb % rb == 0 and n % (src_b // rb) == 0, (src_b, rb, dpb, n)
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
            ct = [int(n), n_cores, 0, rb, g, NT, dpb, len(dsts), src_b, int(period)] + _acc(src) + _acc(ids) + acc0
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                rt[c.x][c.y] = [i]
            k = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/row_copy_segs.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=[src.buffer_address(), ids.buffer_address(), int(ids_c0)]
                + [d.buffer_address() for d in dsts]
                + [int(x) for x in starts],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
            prog.custom_program_hash = (0x2C9 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
            return prog

        prog = self._prog(
            (
                "m",
                tuple(id(d) for d in dsts),
                id(src),
                id(ids),
                int(n),
                int(ids_c0),
                tuple(starts),
                int(row_b),
                dst_page_b,
                int(max_cores),
                int(period),
            ),
            (tuple(dsts), src, ids),
            build,
        )
        return ttnn.generic_op([src, ids] + list(dsts), prog)

    def ccl_prealloc(self):
        """the semaphores of ``gather_cols`` (2 ping-pong sets of 2 + 2 barrier semaphores, own: no sharing with the model's CCL sets), on the whole compute grid; BEFORE the first trace capture"""
        if self._ccl is not None:
            return
        t = self.ttnn
        g = self.md.compute_with_storage_grid_size()
        allc = t.CoreRangeSet([t.CoreRange(t.CoreCoord(0, 0), t.CoreCoord(g.x - 1, g.y - 1))])
        mk = lambda: t.create_global_semaphore(self.md, allc, 0)
        self._ccl = dict(ag=[[mk(), mk()] for _ in range(2)], bar=[mk(), mk()], i=0)

    def gather_cols(self, src, out, num_links=None):
        """out = all_gather(src, dim=2) over the 8 chips of every mesh row (cluster axis 1, ring): src [1, 1, R, W] a chip -> out [1, 1, 8 R, W] a PERSISTENT output buffer (no allocation), column c's
        rows at [c R, (c + 1) R). Eager on CQ0 (the queue order of the trace replays), on the semaphores of ``ccl_prealloc``
        """
        t = self.ttnn
        self.ccl_prealloc()
        c = self._ccl
        i = c["i"]
        c["i"] ^= 1
        return t.experimental.all_gather_async(
            src,
            dim=2,
            cluster_axis=1,
            mesh_device=self.md,
            topology=t.Topology.Ring,
            multi_device_global_semaphore=c["ag"][i],
            persistent_output_tensor=out,
            num_links=int(num_links or int(os.environ.get("DSV41_TIER_IO_LINKS", "1"))),
            memory_config=t.DRAM_MEMORY_CONFIG,
            use_broadcast=True,  # (the ROW_MAJOR op: the default variant hands a row-major tensor to the composite all-gather, which ignores the persistent output buffer and allocates)
            barrier_semaphore=c["bar"][i],
        )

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

    # ---- split read (DSV41_TIER_WORKER): the model thread only ENQUEUES; another thread waits for the landing. Nothing below blocks on the device except ``wait_event`` (event spin, no API lock, GIL released)
    def after_gathers(self):
        """CQ0: an event behind everything enqueued so far (the gathers); CQ1 waits for it (no program is ever issued on CQ1: the sub-device stays owned by CQ0)"""
        t = self.ttnn
        ev = t.record_event(self.md, cq_id=t.QueueId(0))
        t.wait_for_event(cq_id=t.QueueId(1), mesh_event=ev)

    def read_async(self, stage, row, cols):
        """non-blocking CQ1 reads of the staging of the chips (row, c) for c in ``cols`` -> host tensors (valid once the next ``mark`` event has landed)"""
        t = self.ttnn
        dev = self._dev_tensors(stage)
        return [t.from_device(dev[int(row) * self.cols + int(c)], blocking=False, queue_id=t.QueueId(1)) for c in cols]

    def mark(self):
        t = self.ttnn
        return t.record_event(self.md, cq_id=t.QueueId(1))

    def wait_event(self, ev, timeout=None):
        """until the reads before ``ev`` landed (``event_synchronize`` cannot time out: a read that never lands holds the CALLING thread, never the model thread). -> True"""
        self.ttnn.event_synchronize(ev)
        return True

    def host_rows(self, h, width):
        return self.ttnn.to_torch(h).numpy().reshape(-1, int(width))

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
        # ids of a split read (one upload): [latent ids | key ids | one halo record's ids]
        self.rd_key_off = nb * lay.lat_rows
        self.rd_halo_off = self.rd_key_off + lay.key_rows(nb)
        self.rd_ids = ops.ids(self.rd_halo_off + lay.halo_rows)
        self.rd_bytes = 4 * (self.rd_halo_off + lay.halo_rows)
        self.lat_np, self.lat_host = ops.host_buffer(nb * lay.lat_rows, ROW_B)
        self.key_np, self.key_host = ops.host_buffer(lay.cols * lay.key_rows(nb), BFP8_TILE, shard_cols=True)

    def bytes_per_chip(self, lay):
        return self.nb * lay.lat_bytes + lay.key_rows(self.nb) * BFP8_TILE + self.rd_bytes


class _RSet:
    """persistent staging of the SHARDED restore of ``nb`` blocks (DSV41_TIER_IO_RESTORE=sharded). Device (every chip): ``lat_shard`` = 1/8 of the batch's latent rows (the host sends each column chip
    its eighth: 8x fewer PCIe bytes than the replicated upload), ``lat_gath`` = the column all-gather of the 8 shards (the whole batch, the source of the pool copy), ``key_stage`` = this column's key pages
    (compact regions), ``ids`` = [latent ids | key ids]. Host: two sets of host buffers (the fill of the next batch runs while the device may still read the last upload)
    """

    def __init__(self, ops, lay, nb):
        if (nb * lay.lat_bytes // AG_PAGE) % lay.cols or (nb * lay.lat_bytes) % AG_PAGE:
            raise ValueError(f"{nb} blocks do not shard over {lay.cols} columns")
        self.nb = nb
        self.period, self.P = lay.rkey_period()
        self.starts = [off for _, _, off in self.period]
        self.key_rows = lay.rkey_rows(nb)
        self.lat_pages = (
            nb * lay.lat_bytes // AG_PAGE
        )  # (the latent staging as pages of AG_PAGE bytes: the row-major all-gather moves whole pages, see ``AG_PAGE``)
        self.lat_shard = ops.stage(self.lat_pages // lay.cols, AG_PAGE)
        self.lat_gath = ops.stage(self.lat_pages, AG_PAGE)
        self.key_stage = ops.stage(self.key_rows, BFP8_TILE)
        self.ids = ops.ids(lay.rids_len(nb))
        self.host = []
        for _ in range(2):
            lat_np, lat_host = ops.host_buffer(self.lat_pages, AG_PAGE, shard_cols=True)
            key_np, key_host = ops.host_buffer(lay.cols * self.key_rows, BFP8_TILE, shard_cols=True)
            self.host.append((lat_np, lat_host, key_np, key_host))
        self.busy = [False, False]
        self.turn = 0
        nth = int(os.environ.get("DSV41_TIER_IO_FILL_THREADS", "4"))
        self.pool = concurrent.futures.ThreadPoolExecutor(nth, thread_name_prefix="tier_fill") if nth > 1 else None
        self._bytes = dict(
            lat_shard=nb * lay.lat_bytes // lay.cols,
            lat_gather=nb * lay.lat_bytes,
            key_stage=self.key_rows * BFP8_TILE,
            ids=lay.rids_len(nb) * 4,
        )

    def map(self, fn, n):
        """fn(0..n-1), on the fill threads when there are several blocks (the numpy copies release the GIL)"""
        if self.pool is None or n < 4:
            for b in range(n):
                fn(b)
        else:
            for _ in self.pool.map(fn, range(n)):
                pass

    def take(self, ops):
        """the host buffer set of the next call; waits for the device when its previous upload may still be read"""
        h = self.turn
        self.turn ^= 1
        if self.busy[h]:
            ops.sync()
            self.busy = [False, False]
        return h

    def bytes_per_chip(self, lay=None):
        return sum(self._bytes.values())


class AsyncRead:
    """one split read in flight (``PoneTierIO.read_set_async`` / ``read_halo_async``): ``n`` blocks and / or one halo record. It is a persist-worker job part: ``wait`` (worker thread) blocks until the
    reads landed in host memory and gives the staging back; ``blocks()`` / ``halo()`` unpack (host work, any thread); ``abort`` (a job that is dropped) still waits for the landing (the read is on
    the device already) so the staging is never reused under it"""

    def __init__(self, io, kinds, n, keep, st, h_lat, h_key, h_halo, hrows, ev):
        self.io, self.kinds, self.n, self.keep, self.st, self.ev = io, tuple(kinds), n, keep, st, ev
        self.h_lat, self.h_key, self.h_halo, self.hrows = h_lat, h_key, h_halo, hrows
        self.landed = False
        self._lk = threading.Lock()
        self.t_enq = time.perf_counter()

    def wait(self, timeout=None):
        with self._lk:
            if self.landed:
                return True
            try:
                ok = bool(self.io.ops.wait_event(self.ev, timeout))
            except BaseException:
                ok = False
            if ok:
                self.landed = True
                with self.io._acv:
                    for k in self.kinds:
                        self.io._apend[k] -= 1
                    self.io._acv.notify_all()
                self.keep = None
            return ok

    def abort(self, why=None):
        self.wait(60.0)

    def blocks(self):
        """-> [uint8 array of block_bytes] in the order of the locs (after ``wait``)"""
        io, lay, st = self.io, self.io.lay, self.st
        lat = io.ops.host_rows(self.h_lat[0], st.lat_stage.shape[-1])
        stages = [io.ops.host_rows(h, st.key_stage.shape[-1]) for h in self.h_key]
        outs = [np.empty(lay.block_bytes, dtype=np.uint8) for _ in range(self.n)]
        for b, out in enumerate(outs):
            out[: lay.lat_bytes] = lat[b * lay.lat_rows : (b + 1) * lay.lat_rows].reshape(-1)
        lay.unpack_key_stages(stages, [o[lay.lat_bytes :] for o in outs], st.nb)
        return outs

    def halo(self):
        """-> the uint8 halo record (after ``wait``)"""
        return self.io.ops.host_rows(self.h_halo[0], HALO_ROW_B)[: self.hrows].reshape(-1).copy()


class JobIO:
    """the ``DeviceTierIO`` view of one landed split read for ``TierStore.demote_block`` / ``demote_halo``: reads are served from the job's host bytes, nothing touches the device or the shared IO state"""

    def __init__(self, blocks=None, halos=None):
        self.blocks, self.halos = blocks or {}, halos or {}

    def read_block(self, digest, dst):
        b = self.blocks.get(digest)
        if b is None:
            return False
        np.frombuffer(dst, dtype=np.uint8)[:] = b
        return True

    def read_halo(self, kind, digest, dst):
        h = self.halos.get((kind, digest))
        if h is None:
            return False
        np.frombuffer(dst, dtype=np.uint8)[:] = h
        return True


class PoneTierIO(AP.LocatedIO, TS.DeviceTierIO):
    """``DeviceTierIO`` of PoneApc (see the module docstring). ``apc``: the PoneApc (``model.md / rows / cols / pool``, ``ks`` the KStore, ``hs`` the HaloRecords, ``log``). Constructed when the tier is
    initialised (before the stores exist); ``build()`` (called from ``PoneApc.build``, before the first trace capture) allocates the staging and warms the programs. Until then every call
    raises (the tier counts a miss)."""

    def __init__(self, apc, ops=None, log=None, batch=None, restore=None, restore_batch=None):
        self.apc = apc
        self.log = log or getattr(apc, "log", print)
        self.ops = ops
        self.lay = None
        self.built = False
        self.batch = int(os.environ.get("DSV41_TIER_IO_BATCH", "8") if batch is None else batch)
        self.restore_mode = str(
            os.environ.get("DSV41_TIER_IO_RESTORE", "classic") if restore is None else restore
        ).lower()
        if self.restore_mode not in ("classic", "sharded"):
            raise ValueError(f"DSV41_TIER_IO_RESTORE={self.restore_mode!r}: classic or sharded")
        self.restore_batch = (
            self.batch
        )  # (blocks of one ``tier_store.restore`` group: the staging batch of the restore path)
        self.rs = None
        self._rs_nb = int(
            os.environ.get("DSV41_TIER_IO_RESTORE_BATCH", "16") if restore_batch is None else restore_batch
        )
        self.async_writes = (
            os.environ.get("DSV41_TIER_IO_ASYNC", "0") == "1"
        )  # sharded restore: no device sync at the end of ``write_blocks``
        self._lock = threading.RLock()
        self._keep = collections.deque(
            maxlen=32
        )  # host tensors of the last uploads (an enqueued copy must not lose its source)
        self.sync_writes = True  # (a write returns after the device consumed its host staging: the staging buffers are reused by the next call)
        self.stats = collections.Counter()
        self.times = collections.Counter()
        self._pre = {}  # digest -> block bytes read ahead by ``prefetch``
        self._acv = threading.Condition()
        self._apend = (
            collections.Counter()
        )  # 'sets' / 'halo': split reads enqueued whose landing has not been waited for (their staging must not be reused)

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
        if self.restore_mode == "sharded":
            from models.demos.blackhole.deepseek_v41_flash.tt.p_views import CALL_ROWS

            nb = min(self._rs_nb, CALL_ROWS // lay.lat_rows)
            ops.ccl_prealloc()  # (the CCL semaphores first: before any staging / transient buffer, as ag_push)
            self.rs = _RSet(ops, lay, nb)
            self.restore_batch = nb
        self.s1 = _Set(ops, lay, 1)
        self.sb = _Set(ops, lay, self.batch) if self.batch > 1 else None
        self.halo_stage = ops.stage(lay.halo_rows, HALO_ROW_B) if lay.halo_rows else None
        self.halo_ids = ops.ids(lay.halo_rows) if lay.halo_rows else None
        self.halo_np, self.halo_host = ops.host_buffer(lay.halo_rows, HALO_ROW_B) if lay.halo_rows else (None, None)
        self.built = True
        self.warm()
        self.log(
            f"pone APC tier IO: staging built ({self.bytes_per_chip() / 2**20:.2f} MiB a chip: single {self.s1.bytes_per_chip(lay) >> 10} KiB, batch of {self.batch} "
            f"{(self.sb.bytes_per_chip(lay) if self.sb else 0) >> 10} KiB, halo {lay.halo_rows * HALO_ROW_B >> 10} KiB"
            + (f", sharded restore of {self.rs.nb} blocks {self.rs.bytes_per_chip() >> 10} KiB" if self.rs else "")
            + f"), restore {self.restore_mode}, block payload {lay.block_bytes} B, programs warmed in {time.perf_counter() - t0:.1f} s"
        )

    def bytes_per_chip(self):
        lay = self.lay
        return (
            self.s1.bytes_per_chip(lay)
            + (self.sb.bytes_per_chip(lay) if self.sb else 0)
            + lay.halo_rows * HALO_ROW_B
            + (self.rs.bytes_per_chip() if self.rs else 0)
        )

    def staging_report(self, banks=8):
        """DRAM the IO holds on every chip, in bytes and per DRAM bank (the staging is interleaved over the ``banks`` of the chip)"""
        lay = self.lay
        parts = dict(
            single=self.s1.bytes_per_chip(lay),
            batch_read=self.sb.bytes_per_chip(lay) if self.sb else 0,
            halo=lay.halo_rows * HALO_ROW_B,
        )
        if self.rs:
            parts.update({f"restore_{k}": v for k, v in self.rs._bytes.items()})
        tot = sum(parts.values())
        return dict(parts=parts, total=tot, per_bank=tot / banks, banks=banks)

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
        rs = self.rs
        if rs is not None:  # (all-SKIP ids: the copies write nothing; the all-gather moves the zeroed staging)
            ops.gather_cols(rs.lat_shard, rs.lat_gath)
            ops.copy_multi([self.pool], rs.lat_gath, rs.ids, rs.nb * lay.lat_rows, 0, [0], ROW_B)
            ops.copy_multi(
                [ks.store[L] for L, *_ in rs.period],
                rs.key_stage,
                rs.ids,
                rs.key_rows,
                rs.nb * lay.lat_rows,
                rs.starts,
                BFP8_TILE,
                max_cores=KEY_COPY_CORES,
                period=rs.P,
            )
        for p, nl in lay.halo_nl.items():
            n = nl * WINDOW
            ops.gather(hs.store[p], self.halo_ids, self.halo_stage, n, 0, HALO_ROW_B)
            ops.copy(hs.store[p], self.halo_stage, self.halo_ids, n, 0)
        if hasattr(ops, "set_ids_segs") and hasattr(
            ops, "after_gathers"
        ):  # (the split read's gathers read ONE merged ids tensor: another kernel signature, compiled here too)
            for s in self._sets():
                nb = s.nb
                for n in sorted({lay.lat_rows, nb * lay.lat_rows}):
                    ops.gather(self.pool, s.rd_ids, s.lat_stage, n, 0, ROW_B, ids_off=0, nmax=s.rd_key_off)
                for L, np_ in lay.owners:
                    for n in sorted({np_, np_ + (nb - 1) * KEY_REGION}):
                        ops.gather(
                            ks.store[L],
                            s.rd_ids,
                            s.key_stage,
                            n,
                            lay.key_c0(L, nb),
                            BFP8_TILE,
                            ids_off=s.rd_key_off,
                            nmax=lay.key_rows(nb),
                        )
                for p, nl in lay.halo_nl.items():
                    ops.gather(
                        hs.store[p],
                        s.rd_ids,
                        self.halo_stage,
                        nl * WINDOW,
                        0,
                        HALO_ROW_B,
                        ids_off=s.rd_halo_off,
                        nmax=lay.halo_rows,
                    )
        for (
            s_
        ) in (
            self._sets()
        ):  # (the first copy out of a host buffer is slow: pay it here, with all-SKIP ids nothing is written)
            ops.push(s_.lat_stage, s_.lat_host)
            ops.push(s_.key_stage, s_.key_host)
        if rs is not None:
            for lat_np, lat_host, key_np, key_host in rs.host:
                ops.push(rs.lat_shard, lat_host)
                ops.push(rs.key_stage, key_host)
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
    def _quiesce(self, kind):
        """a split read in flight owns its staging until it landed: the in-line paths (restore, read_block, halo reads) wait for it (a few ms, the worker is already waiting on the event)"""
        if self._apend[kind]:
            with self._acv:
                if not self._acv.wait_for(lambda: self._apend[kind] == 0, timeout=60.0):
                    raise RuntimeError(f"a split tier read ({kind}) did not land in 60 s")

    def _read_set(self, s, locs, outs):
        """read the blocks at ``locs`` into the uint8 arrays ``outs`` (block_bytes each)"""
        lay, ops = self.lay, self.ops
        self._quiesce("sets")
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
        self._quiesce("sets")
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

    def _write_rset(self, locs, srcs):
        """the sharded restore of up to ``rs.nb`` blocks of one mesh row: fill a host set (latents: one memcpy a block; keys: compact pages), upload the eighth of the latents and the column's keys to
        every chip, all-gather the latents over the row on device, raw copy into the pool pages and (one launch) into the key slots of the 4 owners
        """
        s, lay, ops = self.rs, self.lay, self.ops
        row = int(locs[0].row)
        h = s.take(ops)
        lat_np, lat_host, key_np, key_host = s.host[h]
        flat = lat_np.reshape(-1)
        lb = lay.lat_bytes

        def fill(b):
            a = np.frombuffer(srcs[b], dtype=np.uint8)
            flat[b * lb : (b + 1) * lb] = a[:lb]
            lay.pack_restore_key_block(a[lb:], b, key_np)

        s.map(fill, len(srcs))
        ids_host = ops.set_ids(s.ids, row, lay.restore_ids([(l.pages, l.key_slot) for l in locs], s.nb))
        ops.push(s.lat_shard, lat_host)
        ops.push(s.key_stage, key_host)
        ops.gather_cols(s.lat_shard, s.lat_gath)
        ops.copy_multi([self.pool], s.lat_gath, s.ids, s.nb * lay.lat_rows, 0, [0], ROW_B)
        ops.copy_multi(
            [self.apc.ks.store[L] for L, *_ in s.period],
            s.key_stage,
            s.ids,
            s.key_rows,
            s.nb * lay.lat_rows,
            s.starts,
            BFP8_TILE,
            max_cores=KEY_COPY_CORES,
            period=s.P,
        )
        self._keep.append(ids_host)
        s.busy[h] = True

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
            self._quiesce("halo")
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
                    if self.rs is not None and j - i >= RS_MIN_BLOCKS:
                        k = min(self.rs.nb, j - i)
                        self._write_rset(locs[i : i + k], [items[x][1] for x in range(i, i + k)])
                    else:
                        if self.sb is not None and self.rs is None and j - i >= self.sb.nb:
                            k, s = self.sb.nb, self.sb
                        else:
                            k, s = 1, self.s1
                        self._write_set(s, locs[i : i + k], [items[x][1] for x in range(i, i + k)])
                    i += k
                    done += k
            if self.rs is not None and self.sync_writes and not self.async_writes:
                self.ops.sync()
                self.rs.busy = [False, False]
        self.stats["write_block"] += done
        self.times["write_block"] += time.perf_counter() - t0
        return done

    def write_halo(self, kind, digest, src, meta):
        t0 = time.perf_counter()
        part = kind.upper()
        with self._lock:
            lay, ops = self.lay, self.ops
            self._check(lay.halo_bytes.get(part, -1) if lay else 0, src, "write_halo")
            self._quiesce("halo")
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

    # ---- split reads (DSV41_TIER_WORKER=1; tt/tier_worker.py): MODEL THREAD enqueues, the worker waits (``AsyncRead.wait``) and unpacks
    def async_blocks(self):
        """blocks one split read carries (the batch staging)"""
        st = self.sb if self.sb is not None else self.s1
        return st.nb if st is not None else 0

    def async_free(self, kind="sets"):
        """True when no split read owns the staging (the model thread enqueues the next one only then)"""
        return self._apend[kind] == 0

    def read_set_async(self, locs, halo=None):
        """ENQUEUE the read of ``locs`` (TierLoc, one mesh row, at most ``async_blocks()``) and optionally one halo record ``halo`` = (kind, TierLoc): ONE ids upload, the gathers into the staging (CQ0, in
        order with the replays), an event, the CQ1 reads, an event. Non-blocking. -> AsyncRead (``wait``, then ``blocks`` / ``halo``). The staging belongs to it until ``wait`` returned
        """
        t0 = time.perf_counter()
        with self._lock:
            if not self.built:
                raise RuntimeError("PoneTierIO not built")
            lay, ops = self.lay, self.ops
            st = self.sb if self.sb is not None else self.s1
            locs = list(locs)
            n = len(locs)
            if not 0 < n <= st.nb or not all(self._loc_ok(l) for l in locs) or len({int(l.row) for l in locs}) != 1:
                raise ValueError(
                    f"split read of {n} blocks: need 1..{st.nb} blocks with pages and a key slot on one mesh row"
                )
            if self._apend["sets"] or (halo is not None and self._apend["halo"]):
                raise RuntimeError("split read while another one owns the staging")
            row, nb = int(locs[0].row), st.nb
            segs = [
                (row, 0, lay.latent_ids([l.pages for l in locs], nb)),
                (row, st.rd_key_off, lay.key_ids([l.key_slot for l in locs], nb)),
            ]
            hpart = hslot = hrow = None
            if halo is not None:
                hpart, hl = halo[0].upper(), halo[1]
                hslot = hl.halo_a if hpart == "A" else hl.halo_b
                if hslot < 0:
                    raise ValueError("halo record without a slot")
                hrow = int(hl.row)
                segs.append((hrow, st.rd_halo_off, lay.halo_ids(hpart, hslot)))
            t1 = time.perf_counter()
            hosts = [ops.set_ids_segs(st.rd_ids, segs)]
            t2 = time.perf_counter()
            ops.gather(self.pool, st.rd_ids, st.lat_stage, n * lay.lat_rows, 0, ROW_B, ids_off=0, nmax=st.rd_key_off)
            for L, np_ in lay.owners:
                ops.gather(
                    self.apc.ks.store[L], st.rd_ids, st.key_stage, (n - 1) * KEY_REGION + np_, lay.key_c0(L, nb), BFP8_TILE,
                    ids_off=st.rd_key_off, nmax=lay.key_rows(nb),
                )  # fmt: skip
            if halo is not None:
                ops.gather(
                    self.apc.hs.store[hpart], st.rd_ids, self.halo_stage, lay.halo_nl[hpart] * WINDOW, 0, HALO_ROW_B,
                    ids_off=st.rd_halo_off, nmax=lay.halo_rows,
                )  # fmt: skip
            t3 = time.perf_counter()
            ops.after_gathers()
            t4 = time.perf_counter()
            h_lat = ops.read_async(st.lat_stage, row, [0])
            h_key = ops.read_async(st.key_stage, row, range(lay.cols))
            h_halo = ops.read_async(self.halo_stage, hrow, [0]) if halo is not None else None
            t5 = time.perf_counter()
            ev = ops.mark()
            kinds = ["sets"] + (["halo"] if halo is not None else [])
            with self._acv:
                for k in kinds:
                    self._apend[k] += 1
        t6 = time.perf_counter()
        self.stats["async_sets"] += 1
        self.stats["async_blocks"] += n
        self.stats["async_halos"] += halo is not None
        tm = self.times
        tm["async_ids"] += (t2 - t1) + (t1 - t0)
        tm["async_gathers"] += t3 - t2
        tm["async_event0"] += t4 - t3
        tm["async_reads"] += t5 - t4
        tm["async_event1"] += t6 - t5
        return AsyncRead(
            self, kinds, n, hosts, st, h_lat, h_key, h_halo, lay.halo_nl[hpart] * WINDOW if halo is not None else 0, ev
        )

    def read_halo_async(self, kind, digest, loc=None):
        """ENQUEUE the read of one halo record (A / B) of the block ``digest`` (``loc`` or the locs set by ``set_locs``). -> AsyncRead, or None when the block has no such slot"""
        t0 = time.perf_counter()
        part = kind.upper()
        with self._lock:
            lay, ops = self.lay, self.ops
            loc = loc or self.loc(digest)
            slot = loc.halo_a if part == "A" else loc.halo_b
            if slot < 0:
                return None
            if self._apend["halo"]:
                raise RuntimeError("split halo read while another one owns the staging")
            row, n = int(loc.row), lay.halo_nl[part] * WINDOW
            hosts = [ops.set_ids(self.halo_ids, row, lay.halo_ids(part, slot))]
            ops.gather(self.apc.hs.store[part], self.halo_ids, self.halo_stage, n, 0, HALO_ROW_B)
            ops.after_gathers()
            h = ops.read_async(self.halo_stage, row, [0])
            ev = ops.mark()
            with self._acv:
                self._apend["halo"] += 1
        self.stats["async_halos"] += 1
        self.times["async_halo_only"] += time.perf_counter() - t0
        return AsyncRead(self, ["halo"], 0, hosts, None, None, None, h, n, ev)

    def device_has_block(self, digest):
        return False
