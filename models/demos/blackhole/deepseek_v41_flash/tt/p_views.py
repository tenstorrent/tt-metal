# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone Ph1 ST-2, the parts common to every D1 option (relpf/pone/DECISIONS.md: D2 = raw fp8 KV rows read by sdpa's
FP8_E4M3 mode, D3 = rel7's own keys as P's key view). Views of rel7's store (tt/p_store.PagedPStore) for P's reads:

  KVView   a KV source's history, entries [0, n), as raw fp8 rows in natural entry order, gathered DMA-only from the user's
           pages (paged_kernels/row_gather_raw.cpp: out[c0 + i] = pool[ids[c0 + i] + base], bytes as they are; audit-p G4
           [M]: 0.0094 us a row on 64 cores, the converting gather 0.149). ids = rel7's page translation of each entry
           (the store's verified pool_row_ids + the source's row offset), SKIP past n; one persistent id list and one
           persistent output of ``max_rows`` per source ratio, made before any capture; a view longer than one call's id list
           (CALL_ROWS, in L1) is gathered in pieces (runtime start c0). Rows of the output past n are stale: the reader
           indexes rows < n only.
  KeyView  rel7's index keys (bfp8(fp4(k)), D3) of entries [0, n) in natural order, bfloat8_b TILE [1, 1, nb, 128]: the
           replicated head slab's rows while n <= n_head (one slice); else the column-sharded k_cache (entry e on column
           e % cols, local slot e // cols): the user's local slots gathered over the row's columns, then put in natural
           order by one embedding over a static per-bucket id list ((e % cols) nl + e // cols). The values are rel7's bfp8
           values (bf16 round trip exact).

Both build on the USER'S MESH ROW (the store's binding). Where a view then lives is D1's question and stays TODO(D1):
row-local (P's chunk on that row: as built), spread (P on all 32 chips: broadcast to every row, ``place``), or a view
cache kept across chunks (append only the new rows). P's block-cyclic key layout for the ring score (fixed block vs
no-ring) is TODO(D1/G1). Host id math is plain torch (G0: tests/test_p_store_cpu.py).
"""
from __future__ import annotations

import torch

from models.demos.blackhole.deepseek_v41_flash.tt.p_store import (
    PAGE_TOKENS,
    SKIP,
    SRC_OFF,
    SRC_RATIO,
    mesh_rows_ids,
    pool_row_ids,
)

ROW_B = 512  # an fp8 pool row
CALL_ROWS = 32768  # rows a gather call (its id list in L1: 128 KiB)
KEY_STEP = 32  # key views in tile rows


def view_rows(pages: torch.Tensor, layer: int, n: int, nb: int) -> torch.Tensor:
    """Pool rows of source ``layer``'s entries [0, n), int64 [nb], SKIP past n (= PagedKVPool.phys_rows(b, layer, e))."""
    r = SRC_RATIO[int(layer)]
    ids = pool_row_ids(pages, r, 0, int(nb), int(n))
    ids[: int(n)] += SRC_OFF[int(layer)]
    return ids


def key_natural_ids(nb: int, nl: int, cols: int) -> torch.Tensor:
    """int32 [1, nb]: row of entry e in the column-gathered key rows [cols x nl] (column c's local slots at rows c nl ..):
    (e % cols) nl + e // cols."""
    e = torch.arange(int(nb))
    return ((e % cols) * nl + e // cols).to(torch.int32).reshape(1, -1)


def gather_raw(pool, ids, out, n, c0=0, base_row=0, n_cores=64, g=8, n_max=None):
    """out[c0 + i] = pool[ids[c0 + i] + base_row] for i < n (512 B rows as they are; SKIP ids leave the row). ids uint32 [1, NT]
    per device (c0 % 16 == 0), out ROW_MAJOR with 512 B rows. One program per (n_max, NT, cores, g): n, c0 and base_row are
    runtime values (F-S10: no program per view length). ``n_max`` (default min(NT, CALL_ROWS)): the most rows a call takes
    (its ids staged in each core's L1: 4 n_max bytes)."""
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

    md = pool.device()
    NT = int(ids.shape[-1])
    n_max = min(NT, CALL_ROWS) if n_max is None else int(n_max)
    assert int(c0) % 16 == 0 and int(c0) + int(n) <= NT and 0 < int(n) <= n_max, (c0, n, NT, n_max)
    n_cores = max(1, int(n_cores))  # (cores past n return at once: the core count is not tied to n)
    gx = 8 if n_cores <= 64 else int(md.compute_with_storage_grid_size().x)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    total = ((n_max * 4 + 63) // 64) * 64 + g * ROW_B
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    ct = [n_max, n_cores, 0, ROW_B, g, NT] + _acc(ids) + _acc(pool) + _acc(out)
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
            int(base_row),
            int(c0),
            int(n),
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x9B2 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    return ttnn.generic_op([ids, pool, out], prog)


class KVView:
    """Natural-order raw fp8 views of a PagedPStore's KV sources (see the module docstring). ``max_rows``: {ratio: rows} of the
    persistent outputs (default: the pool's max context / r); ``step``: views are built in multiples of it (programs: one per
    piece size). TODO(D1): ``place`` (row-local as built; spread: broadcast to every mesh row; a cache across chunks).
    """

    def __init__(self, store, max_rows=None, step=4096, n_cores=64):
        ttnn = store.ttnn
        self.ttnn, self.store, self.step, self.n_cores = ttnn, store, int(step), int(n_cores)
        max_ctx = int(store.pool.max_pages) * PAGE_TOKENS
        max_rows = dict(max_rows or {r: max_ctx // r for r in (1, 2)})
        self.max_rows = {r: -(-int(v) // self.step) * self.step for r, v in max_rows.items()}
        self.out, self.ids, self._cur = {}, {}, {}
        for r, m in self.max_rows.items():
            self.out[r] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m, ROW_B]),
                store.pool.pool.dtype,
                ttnn.ROW_MAJOR_LAYOUT,
                store.md,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            self.ids[r] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, m]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.md, ttnn.DRAM_MEMORY_CONFIG
            )

    def build(self, layer, n):
        """The view of source ``layer``'s entries [0, n) of the bound user: (out [1, 1, max_rows, 512] on the user's mesh row,
        nb = the rows gathered). TODO(D1): placement."""
        st = self.store
        b = st._bound()
        r = SRC_RATIO[int(layer)]
        n = int(n)
        nb = max(self.step, -(-n // self.step) * self.step)
        assert nb <= self.max_rows[r], (n, nb, self.max_rows[r])
        tag = (b.user, int(layer), n)
        if self._cur.get(r) != tag:  # (one h2d of the whole id list, the user's mesh row only)
            per = torch.full((self.max_rows[r],), SKIP, dtype=torch.long)
            per[:nb] = view_rows(st._pages, layer, n, nb)
            host = st._host(mesh_rows_ids(per, st.rows, b.row), dims=(0, None))
            self.ttnn.copy_host_to_device_tensor(host, self.ids[r])
            self._cur[r] = tag
            st.stats["h2d"] += 1
        for c0 in range(0, nb, CALL_ROWS):
            gather_raw(st.pool.pool, self.ids[r], self.out[r], min(CALL_ROWS, nb - c0), c0=c0, n_cores=self.n_cores)
        return self.out[r], nb

    def free(self):
        for t in [*self.out.values(), *self.ids.values()]:
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self.out, self.ids = {}, {}


class KeyView:
    """rel7's keys of an owner layer in natural order (see the module docstring). ``all_gather(t, dim, axis)``: the process's
    gather over the mesh columns (axis 1; the shared CCL, never a second CCLManager: TODO(D1) owner). ``max_entries``: the
    largest view (the persistent natural-order id lists are per bucket of ``step`` entries, made before any capture).
    TODO(D1/G1): P's block-cyclic layout for the ring score."""

    def __init__(self, store, all_gather, max_entries, step=4096):
        ttnn = store.ttnn
        self.ttnn, self.store, self.all_gather = ttnn, store, all_gather
        self.cols = store.cols
        assert step % (32 * self.cols) == 0, (step, self.cols)
        self.step = int(step)
        self._ids = {}
        for nb in range(self.step, -(-int(max_entries) // self.step) * self.step + 1, self.step):
            nl = nb // self.cols
            self._ids[nb] = store._upload(key_natural_ids(nb, nl, self.cols), dims=(None, None))

    def _slice(self, t, u, rows):
        ttnn = self.ttnn
        return ttnn.slice(t, [u, 0, 0, 0], [u + 1, 1, rows, int(t.shape[-1])])

    def build(self, layer, n):
        """bfloat8_b TILE [1, 1, nb, 128]: the keys of owner ``layer``'s entries [0, n) for the bound user (rows past n: the
        slab's later rows / pad). The caller frees it."""
        ttnn, st = self.ttnn, self.store
        b = st._bound()
        ix = st.owners[int(layer)]
        u = b.user % st.U
        n = int(n)
        if not ix.cs:
            return self._slice(ix.k_cache, u, -(-n // 32) * 32)
        if ix.k_head is not None and n <= int(ix.n_head):
            return self._slice(ix.k_head, u, -(-n // 32) * 32)
        nb = -(-n // self.step) * self.step
        nl = nb // self.cols
        assert nl <= int(ix.k_cache.shape[2]) and nb in self._ids, (n, nb, nl)
        tmp = []
        loc = self._slice(ix.k_cache, u, nl)  # [1, 1, nl, 128] this column's slots
        g = self.all_gather(loc, 2, 1)  # [1, 1, cols nl, 128]: column c's slots at rows c nl ..
        tb = ttnn.typecast(g, ttnn.bfloat16)  # (bfp8 -> bf16: exact)
        rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT)
        tab = ttnn.reshape(rm, [self.cols * nl, int(ix.k_cache.shape[-1])])
        tmp += [loc, g, tb, rm, tab]
        emb = ttnn.embedding(self._ids[nb], tab, layout=ttnn.TILE_LAYOUT)  # [1, nb, 128] natural order
        out = ttnn.typecast(
            ttnn.reshape(emb, [1, 1, nb, int(ix.k_cache.shape[-1])]), ttnn.bfloat8_b
        )  # (exact: bfp8 values)
        tmp.append(emb)
        st._free(tmp, keep=(ix.k_cache, ix.k_head, out))
        return out

    def free(self):
        for t in self._ids.values():
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self._ids = {}
