# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device side of the tiered prefix cache (DSV41_TIER=1, lane T4 of 0.30.1; tiercache/DESIGN.md sections 1.2, 3.2, 3.4): ``PoneTierIO`` is the ``tier_store.DeviceTierIO`` of P's APC.

Raw bytes both ways (no conversion, so a restored block is bit-identical to the one that was read):

  block payload = 4 pool pages of the block (chain order, each 320 rows x 512 B = 163,840 B, rows in pool order) + the key slot of the 4 index owners on the 8 mesh columns
                  (per owner in sorted layer order, per column c = 0..7: the owner's NP bfp8 tile pages of 1,088 B: 21,760 B a column) = 655,360 + 174,080 = 829,440 B
  halo record   = NL x 128 x 512 bf16 rows of one halo slot of part A / B (NL layers of the part: 2,621,440 B for 20 layers)

Chip ownership (D1 shows it on device): the pool pages and the halo records are REPLICATED over the 8 chips of a mesh row (one chip of the row is read; a restore writes every chip of the row
from the same bytes); the key slots are COLUMN-SHARDED (entry e on column e % 8: all 8 column chips are read, a restore gives every column its own bytes).

Read: ``p_views.gather_raw`` (row_gather_raw.cpp; 512 B pool rows / 1,088 B bfp8 tile pages / 1,024 B halo rows as they are) into a persistent uint8 ROW_MAJOR staging tensor, then
``ttnn.from_device`` of the staging tensor of ONE chip (latents, halos) or of the 8 chips of the row (keys). Write: ``copy_host_to_device_tensor`` of the bytes into the persistent staging
tensor (replicated to the mesh / sharded over the columns), then ``kx_raw_copy.row_copy_raw`` (row_copy_raw_v2.cpp) into the pool rows / key-store tile pages / halo rows with the destination
ids of the target mesh row (SKIP on every other row). Everything is eager on CQ0 between replays (single model thread, in queue order with the trace replays: no events needed), no CCL,
no allocation after ``build`` (the persistent staging and id tensors are allocated before the first trace capture, ~3.3 MiB a chip; the programs are warmed with all-SKIP ids).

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
KEY_C0 = 16  # owner o's pages sit at rows 16 o.. of the key staging (gather_raw: c0 % 16 == 0)
WINDOW = 128
HALO_ROW_B = 1024  # a bf16 halo row of 512 values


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
        self.key_c0 = {L: KEY_C0 * i for i, (L, _) in enumerate(self.owners)}
        assert all(np_ <= KEY_C0 for _, np_ in self.owners), self.owners
        self.key_rows = KEY_C0 * len(self.owners)
        self.key_col_bytes = sum(np_ for _, np_ in self.owners) * BFP8_TILE  # one column's share of a block
        self.key_bytes = self.cols * self.key_col_bytes
        self.block_bytes = self.lat_bytes + self.key_bytes
        self.halo_nl = {p: int(n) for p, n in dict(halo_layers).items() if int(n) > 0}
        self.halo_bytes = {p: n * WINDOW * HALO_ROW_B for p, n in self.halo_nl.items()}
        self.halo_rows = max([n * WINDOW for n in self.halo_nl.values()], default=0)

    # ---- ids (uint32, SKIP = leave)
    def latent_ids(self, pages):
        """pool row of every staged row of a block: its pages in chain order, rows in pool order (the pages are whole and contiguous: page p = pool rows [p rows_per_page, (p + 1) rows_per_page))"""
        pages = [int(p) for p in pages]
        if len(pages) != PAGES_PER_BLOCK or min(pages) < 0:
            raise ValueError(f"a block has {PAGES_PER_BLOCK} pages, got {pages}")
        ids = np.empty(self.lat_rows, dtype=np.uint32)
        for j, p in enumerate(pages):
            ids[j * self.page_rows : (j + 1) * self.page_rows] = p * self.page_rows + np.arange(self.page_rows)
        return ids

    def key_ids(self, slot):
        """ids over the key staging (``key_rows`` long): owner o's NP tile pages of ``slot`` at rows key_c0[L] + [0, NP)"""
        if slot < 0:
            raise ValueError("no key slot")
        ids = np.full(self.key_rows, SKIP, dtype=np.uint32)
        for L, np_ in self.owners:
            c0 = self.key_c0[L]
            ids[c0 : c0 + np_] = slot * np_ + np.arange(np_)
        return ids

    def halo_ids(self, part, slot):
        if slot < 0:
            raise ValueError("no halo slot")
        n = self.halo_nl[part] * WINDOW
        ids = np.full(self.halo_rows, SKIP, dtype=np.uint32)
        ids[:n] = slot * n + np.arange(n)
        return ids

    # ---- payload packing
    def key_stage_slices(self, L):
        c0 = self.key_c0[L]
        np_ = dict(self.owners)[L]
        return c0, c0 + np_

    def _key_off(self, L, c):
        """byte offset of owner L's slot on column c inside the key section: [column][owner]"""
        off = 0
        for L2, np_ in self.owners:
            if L2 == L:
                break
            off += np_ * BFP8_TILE
        return c * self.key_col_bytes + off

    def pack_key_stage(self, src, out=None):
        """key section bytes -> the upload array [cols * key_rows, 1088] (column c's staging at rows [c key_rows, (c + 1) key_rows))"""
        out = np.zeros((self.cols * self.key_rows, BFP8_TILE), dtype=np.uint8) if out is None else out
        for L, np_ in self.owners:
            a, b = self.key_stage_slices(L)
            n = np_ * BFP8_TILE
            for c in range(self.cols):
                o = self._key_off(L, c)
                out[c * self.key_rows + a : c * self.key_rows + b] = np.frombuffer(
                    src, dtype=np.uint8, count=n, offset=o
                ).reshape(np_, BFP8_TILE)
        return out

    def unpack_key_stages(self, stages, dst):
        for L, np_ in self.owners:
            a, b = self.key_stage_slices(L)
            n = np_ * BFP8_TILE
            for c in range(self.cols):
                o = self._key_off(L, c)
                dst[o : o + n] = np.ascontiguousarray(stages[c][a:b]).reshape(-1)


# ---- the device primitives ---------------------------------------------------------------------------------------------------------------
class TtnnOps:
    """what PoneTierIO needs from ttnn (the CPU tests substitute a numpy device with the same methods)"""

    def __init__(self, md):
        import ttnn

        self.ttnn, self.md = ttnn, md
        self.rows, self.cols = (int(v) for v in tuple(md.shape))
        self._dev = {}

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
        """ids on mesh row ``row`` = vals (uint32 [nt]), SKIP on the other rows (host -> device, enqueued)"""
        nt = int(dev_ids.shape[-1])
        full = np.full((self.rows, 1, nt), SKIP, dtype=np.uint32)
        full[int(row), 0, : len(vals)] = vals
        host = self._ids_tensor(full, device=False)
        self.ttnn.copy_host_to_device_tensor(host, dev_ids)
        return host

    def gather(self, pool, ids, out, n, c0, row_b):
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import gather_raw

        return gather_raw(pool, ids, out, n, c0=c0, row_b=row_b)

    def copy(self, dst, src, ids, n, c0, dst_page_b=None, row_b=None):
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        return row_copy_raw(dst, src, ids, n, c0=c0, dst_page_b=dst_page_b, row_b=row_b)

    def download(self, stage, row, col, nrows=None):
        """uint8 array [rows, width] of one chip's staging"""
        t = self.ttnn
        key = id(stage)
        if key not in self._dev:
            self._dev[key] = (stage, t.get_device_tensors(stage))
        dev = self._dev[key][1][int(row) * self.cols + int(col)]
        host = t.from_device(dev)
        a = t.to_torch(host).numpy().reshape(-1, int(stage.shape[-1]))
        return a if nrows is None else a[:nrows]

    def upload(self, stage, arr, shard_cols=False):
        """host uint8 array -> the staging tensor: replicated to every chip, or (``shard_cols``: arr [cols x rows, width]) each column chip gets its own rows. Enqueued (CQ0, in order). -> the host tensor (keep it alive)"""
        t = self.ttnn
        w = int(stage.shape[-1])
        if shard_cols:
            a = self._torch(np.ascontiguousarray(arr)).reshape(1, 1, -1, w)
            mm = t.ShardTensor2dMesh(self.md, dims=(None, 2), mesh_shape=(self.rows, self.cols))
        else:
            a = self._torch(np.ascontiguousarray(arr)).reshape(1, 1, -1, w)
            mm = t.ReplicateTensorToMesh(self.md)
        host = t.from_torch(a, dtype=t.uint8, layout=t.ROW_MAJOR_LAYOUT, mesh_mapper=mm)
        t.copy_host_to_device_tensor(host, stage)
        return host

    def sync(self):
        self.ttnn.synchronize_device(self.md)

    def free(self, ts):
        for x in ts:
            if x is not None and x.is_allocated():
                self.ttnn.deallocate(x)


class PoneTierIO(AP.LocatedIO, TS.DeviceTierIO):
    """``DeviceTierIO`` of PoneApc (see the module docstring). ``apc``: the PoneApc (``model.md / rows / cols / pool``, ``ks`` the KStore, ``hs`` the HaloRecords, ``log``). Constructed when the tier is
    initialised (before the stores exist); ``build()`` (called from ``PoneApc.build``, before the first trace capture) allocates the staging and warms the programs. Until then every call
    returns False (a miss)."""

    def __init__(self, apc, ops=None, log=None):
        self.apc = apc
        self.log = log or getattr(apc, "log", print)
        self.ops = ops
        self.lay = None
        self.built = False
        self._lock = threading.RLock()
        self._keep = collections.deque(
            maxlen=16
        )  # host tensors of the last uploads (an enqueued copy must not lose its source)
        self.sync_writes = os.environ.get("DSV41_TIER_IO_SYNC", "1") == "1"
        self.stats = collections.Counter()
        self.times = collections.Counter()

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
            self.cols,
            {L: g.NP for L, g in ks.geom.items()},
            {p: len(v) for p, v in hs.layers.items()},
        )
        lay = self.lay
        t0 = time.perf_counter()
        self.lat_stage = ops.stage(lay.lat_rows, ROW_B)
        self.lat_ids = ops.ids(lay.lat_rows)
        self.key_stage = ops.stage(lay.key_rows, BFP8_TILE)
        self.key_ids = ops.ids(lay.key_rows)
        self.halo_stage = ops.stage(lay.halo_rows, HALO_ROW_B) if lay.halo_rows else None
        self.halo_ids = ops.ids(lay.halo_rows) if lay.halo_rows else None
        self.built = True
        self.warm()
        self.log(
            f"pone APC tier IO: staging built ({self.bytes_per_chip() / 2**20:.2f} MiB a chip: latents {lay.lat_bytes >> 10} KiB, keys {lay.key_rows * BFP8_TILE >> 10} KiB, halo {lay.halo_rows * HALO_ROW_B >> 10} KiB), "
            f"block payload {lay.block_bytes} B, programs warmed in {time.perf_counter() - t0:.1f} s"
        )

    def bytes_per_chip(self):
        lay = self.lay
        return lay.lat_bytes + lay.key_rows * BFP8_TILE + lay.halo_rows * HALO_ROW_B

    def warm(self):
        """compile every program (gather and raw copy of latents / keys / halos) with all-SKIP ids: touches no data. The staging contents are irrelevant"""
        ops, lay, ks, hs = self.ops, self.lay, self.apc.ks, self.apc.hs
        keep = []
        ops.gather(self.pool, self.lat_ids, self.lat_stage, lay.lat_rows, 0, ROW_B)
        ops.copy(self.pool, self.lat_stage, self.lat_ids, lay.lat_rows, 0)
        for L, np_ in lay.owners:
            c0 = lay.key_c0[L]
            ops.gather(ks.store[L], self.key_ids, self.key_stage, np_, c0, BFP8_TILE)
            ops.copy(ks.store[L], self.key_stage, self.key_ids, np_, c0, dst_page_b=BFP8_TILE, row_b=BFP8_TILE)
        for p, nl in lay.halo_nl.items():
            n = nl * WINDOW
            ops.gather(hs.store[p], self.halo_ids, self.halo_stage, n, 0, HALO_ROW_B)
            ops.copy(hs.store[p], self.halo_stage, self.halo_ids, n, 0)
        ops.sync()
        return keep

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

    # ---- DeviceTierIO
    def read_block(self, digest, dst):
        t0 = time.perf_counter()
        with self._lock:
            lay, ops = self.lay, self.ops
            self._check(lay.block_bytes if lay else 0, dst, "read_block")
            loc = self.loc(digest)
            if loc.key_slot < 0 or len(loc.pages) != PAGES_PER_BLOCK:
                return False
            row = int(loc.row)
            out = np.frombuffer(dst, dtype=np.uint8)
            self._keep.extend(
                [
                    ops.set_ids(self.lat_ids, row, lay.latent_ids(loc.pages)),
                    ops.set_ids(self.key_ids, row, lay.key_ids(loc.key_slot)),
                ]
            )
            ops.gather(self.pool, self.lat_ids, self.lat_stage, lay.lat_rows, 0, ROW_B)
            for L, np_ in lay.owners:
                ops.gather(self.apc.ks.store[L], self.key_ids, self.key_stage, np_, lay.key_c0[L], BFP8_TILE)
            out[: lay.lat_bytes] = ops.download(self.lat_stage, row, 0).reshape(-1)
            stages = [ops.download(self.key_stage, row, c) for c in range(self.cols)]
            lay.unpack_key_stages(stages, out[lay.lat_bytes :])
        self.stats["read_block"] += 1
        self.times["read_block"] += time.perf_counter() - t0
        return True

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
            lay, ops = self.lay, self.ops
            self._check(lay.block_bytes if lay else 0, src, "write_block")
            loc = self.loc(digest)
            if loc.key_slot < 0 or len(loc.pages) != PAGES_PER_BLOCK:
                return False
            row = int(loc.row)
            a = np.frombuffer(src, dtype=np.uint8)
            hosts = [
                ops.set_ids(self.lat_ids, row, lay.latent_ids(loc.pages)),
                ops.set_ids(self.key_ids, row, lay.key_ids(loc.key_slot)),
                ops.upload(self.lat_stage, a[: lay.lat_bytes]),
                ops.upload(self.key_stage, lay.pack_key_stage(a[lay.lat_bytes :]), shard_cols=True),
            ]
            ops.copy(self.pool, self.lat_stage, self.lat_ids, lay.lat_rows, 0)
            for L, np_ in lay.owners:
                ops.copy(
                    self.apc.ks.store[L],
                    self.key_stage,
                    self.key_ids,
                    np_,
                    lay.key_c0[L],
                    dst_page_b=BFP8_TILE,
                    row_b=BFP8_TILE,
                )
            self._fin(hosts)
        self.stats["write_block"] += 1
        self.times["write_block"] += time.perf_counter() - t0
        return True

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
            buf = np.zeros((lay.halo_rows, HALO_ROW_B), dtype=np.uint8)
            buf[:n] = np.frombuffer(src, dtype=np.uint8).reshape(n, HALO_ROW_B)
            hosts = [ops.set_ids(self.halo_ids, row, lay.halo_ids(part, slot)), ops.upload(self.halo_stage, buf)]
            ops.copy(self.apc.hs.store[part], self.halo_stage, self.halo_ids, n, 0)
            self._fin(hosts)
        self.stats["write_halo"] += 1
        self.times["write_halo"] += time.perf_counter() - t0
        return True

    def device_has_block(self, digest):
        return False
