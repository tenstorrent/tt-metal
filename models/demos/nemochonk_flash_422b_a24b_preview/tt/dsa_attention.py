# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DSA sparse MQA (dsa_moe attention; layers 3, 7, ... 48) on the [SP, TP] = [8, 4] mesh. NoPE, 32 query heads x 256,
one shared K / V head of 256, softmax scale 256^-0.5 = 1/16.

Per chip: attn_norm's full row for the SP row's 640 positions [1, 1, 640, 5632] (identical on the TP chips of a row)
and the indexer's top-k of the chip's 160 query rows [1, 1, 160, 2048] uint32 (best first or ascending; the
0xFFFFFFFF sentinel, or -1, marks a pad).

    k, v    = x wk^T, x wv^T                                 the row's 640 keys / values, bf16, identical on the 4 TP
                                                             chips (wk / wv replicated)
    cache   : permuted per 32-row block into decode's page view (kv_pages: tile column j = the bfp8 page of tokens
              4 j .. 4 j + 3, one face per token; tt/kv_layout.py:kv_page_view), update_padded_kv_cache writes them
              (bfp8) at the chunk's block-cyclic offset into the served key / value caches (bfp8 TILE, ND-sharded
              [1, 1, 32, 256] ROUND_ROBIN_1D; SP row r's local row l holds position (l / 640) 5120 + 640 r + l % 640;
              replicated over TP)
    table   = [v | k] of the caches' first C x 640 rows (C = ceil(end / 5120)), bf16, back in token order (kv_rows),
              all_gathered over axis 0 and permuted to natural order [C x 5120, 512] (row = absolute position)
    q       = x_c wq^T                                       x_c: the chip's 160 query rows (mesh_partition, axis 1)
    per block of DSA_ROW_BLOCK query rows:
      kv    = embedding(top-k ids, table)                    [b, 2048, 512]: the rows' selected keys / values
      s     = q k^T / 16 + pad mask                          [b, 32, 2048] fp32 (HiFi4, fp32 acc); pads -1e9
      o     = bf16(softmax_fp32(s)) v                        [b, 32, 256]
    attn    = all_gather(o, axis 1)                          [640, 8192]: the SP row's 640 rows, natural order
    out     = attn wo_c^T                                    [640, 1408]: wo column-parallel over the output hidden

The explicit gather path (the plan's fallback) is used because stock sparse_sdpa keeps its flash running state in bf16
with an approximate exp (known issue: GLM-5.3 rel 0.0076 vs a 0.003 bf16 model), and this tt-metal has no fork of it.
Chunk starts must be multiples of the SP row length (640), as tt/indexer.py. Pad rows (positions >= ``actual_end``)
write zero keys / values, so the record holding actual_end ships zero past it.
"""

from __future__ import annotations

import torch

import ttnn

from .gdp import compute_config
from .indexer import block_cyclic_positions, cache_memory_config
from .kv_layout import kv_page_view, kv_row_view
from .positions import RowOffsets
from .settings import settings

PAD_SCORE = -1e9  # added to a pad column's score (fp32): exp underflows to exactly 0

# [n, 256] rows <-> decode's page view (tt/kv_layout.py:kv_page_view), as 4D row-major permutes (0, 2, 1, 3) of these
# shapes (b = n / 32 blocks): token order (b, j, r / 16, cb, r % 16, c) -> stored (b, r / 16, r % 16, j, cb, c)
_TO_PAGES = (lambda b: (b, 8, 2, 512), lambda b: (b * 16, 2, 16, 16), lambda b: (b * 2, 8, 16, 32))
_TO_ROWS = (lambda b: (b * 2, 16, 8, 32), lambda b: (b * 16, 16, 2, 16), lambda b: (b, 2, 8, 512))


def _swap12(x: ttnn.Tensor, shape) -> ttnn.Tensor:
    """permute (0, 2, 1, 3) of ``x`` viewed as ``shape`` (row-major); frees ``x``."""
    r = ttnn.reshape(x, shape)
    out = ttnn.permute(r, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if r.buffer_address() != x.buffer_address():
        ttnn.deallocate(r)
    ttnn.deallocate(x)
    return out


def kv_reorder(x: ttnn.Tensor, steps) -> ttnn.Tensor:
    """[1, 1, n, 256] bf16 TILE (n a multiple of 32) -> the same rows through ``steps`` (_TO_PAGES / _TO_ROWS), bf16
    TILE; frees ``x``. Device only (reshape / permute)."""
    n, w = int(x.shape[2]), int(x.shape[3])
    assert n % 32 == 0 and w == 256, (n, w)
    t = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(x)
    for shape in steps:
        t = _swap12(t, shape(n // 32))
    r = ttnn.reshape(t, (1, 1, n, w))
    out = ttnn.to_layout(r, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if r.buffer_address() != t.buffer_address():
        ttnn.deallocate(r)
    ttnn.deallocate(t)
    return out


class TtDsaAttention:
    def __init__(
        self,
        mesh,
        cfg: dict,
        w: dict,
        chunk: int,
        max_seq: int,
        slots: int = 1,
        sp_axis: int = 0,
        tp_axis: int = 1,
        key=None,
        value=None,
    ):
        assert (sp_axis, tp_axis) == (0, 1), "mesh [SP, TP]"
        self.mesh, self.sp_axis, self.tp_axis = mesh, sp_axis, tp_axis
        self.shape = shape = tuple(mesh.shape)
        self.sp, self.tp = sp, tp = shape
        self.chunk, self.blk = chunk, chunk // sp
        self.rows = self.blk // tp  # query rows per chip
        assert self.blk * sp == chunk and self.rows * tp == self.blk and self.rows % 32 == 0
        assert max_seq % chunk == 0, f"max_seq {max_seq} not a multiple of the chunk {chunk}"
        self.max_seq, self.local, self.slots, self.slot = max_seq, max_seq // sp, slots, 0
        self.heads, self.dim, self.vdim = cfg["num_attention_heads"], cfg["head_dim"], cfg["v_head_dim"]
        assert w["wk.weight"].shape[0] == self.dim and w["wv.weight"].shape[0] == self.vdim, "one shared K / V head"
        self.topk = cfg["index_topk"]
        self.scale = self.dim**-0.5
        self.row_block = int(settings.get("DSA_ROW_BLOCK"))
        assert self.rows % self.row_block == 0 and self.row_block % 32 == 0
        H = w["wk.weight"].shape[1]
        hid = w["wo.weight"].shape[0]
        assert hid % tp == 0
        dram = ttnn.DRAM_MEMORY_CONFIG
        wdt = ttnn.bfloat8_b

        def put(t, mapper):
            return ttnn.from_torch(
                t.contiguous(), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram, mesh_mapper=mapper
            )

        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.wq = put(w["wq.weight"].float().T.reshape(1, 1, H, self.heads * self.dim), rep)
        self.wk = put(w["wk.weight"].float().T.reshape(1, 1, H, self.dim), rep)
        self.wv = put(w["wv.weight"].float().T.reshape(1, 1, H, self.vdim), rep)
        # wo [hid, heads x vdim]: column c holds output hidden [c hid / tp, (c + 1) hid / tp)
        self.wo = put(
            w["wo.weight"].float().T.reshape(1, 1, self.heads * self.vdim, hid),
            ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, 3)),
        )
        self.cfg = compute_config(mesh, settings.get("DSA_FIDELITY"), settings.get("DSA_FP32_ACC"))
        self.k_mc, self.v_mc = cache_memory_config(mesh, self.dim), cache_memory_config(mesh, self.vdim)
        self.offsets = RowOffsets(mesh, chunk, sp_axis)
        # the served key / value caches: the engine's (tt/kv_cache.py, never reallocated; its rows per chip cover the
        # table's extent, >= max_seq / sp), else the module's own
        self.key, self.value = key, value
        if key is not None:
            self.slots, self.local = int(key.shape[0]), int(key.shape[2])
        self.pos = block_cyclic_positions(sp, self.local, self.blk)
        if key is None:
            self.reset()

    # ---------------------------------------------------------------- state (harness boundary / runtime setup)
    def _upload(self, host: torch.Tensor, mc, cache) -> ttnn.Tensor:
        """host [slots, 1, sp x local, width]: SP row r's block at rows [r local, (r + 1) local). An existing cache is
        written in place (its address is in the KV table)."""
        kw = dict(
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=self.shape, dims=(2, None)),
        )
        if cache is None:
            return ttnn.from_torch(host.float(), device=self.mesh, memory_config=mc, **kw)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(host.float(), **kw), cache)
        return cache

    def _set(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.key, self.value = self._upload(key, self.k_mc, self.key), self._upload(value, self.v_mc, self.value)

    def _block_cyclic(self, rows: torch.Tensor, length: int, width: int) -> torch.Tensor:
        """Token rows [0, length) -> the stored cache (block-cyclic, each 32-row block in decode's page view)."""
        host = torch.zeros(self.slots, 1, self.sp, self.local, width)
        valid = self.pos < length
        host[self.slot, 0][valid] = rows[:length].float()[self.pos[valid]]
        return kv_page_view(host).reshape(self.slots, 1, self.sp * self.local, width)

    def reset(self) -> None:
        self._set(
            torch.zeros(self.slots, 1, self.sp * self.local, self.dim),
            torch.zeros(self.slots, 1, self.sp * self.local, self.vdim),
        )

    def load_state(self, tensors: dict, length: int) -> None:
        """The reference's key / value [n, 256] rows [0, length) into the slot, block-cyclic."""
        self._set(
            self._block_cyclic(tensors["key"], length, self.dim),
            self._block_cyclic(tensors["value"], length, self.vdim),
        )

    def cache_to_torch(self, name: str, length: int) -> torch.Tensor:
        """The slot's ``key`` / ``value`` rows [0, length) in natural order (SP rows of TP column 0)."""
        cache = self.key if name == "key" else self.value
        t = ttnn.to_torch(cache, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=self.shape, dims=(2, 3)))
        width = t.shape[-1] // self.tp
        t = t[self.slot, 0].float().reshape(self.sp, self.local, self.tp, width)[:, :, 0]
        out = torch.zeros(int(self.pos.max()) + 1, width)
        out[self.pos.flatten()] = kv_row_view(t).reshape(-1, width)
        return out[:length]

    # ---------------------------------------------------------------- forward
    def _write(self, x: ttnn.Tensor, w: ttnn.Tensor, cache: ttnn.Tensor, start: int, valid) -> None:
        dram = ttnn.DRAM_MEMORY_CONFIG
        y = ttnn.linear(x, w, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=self.cfg)
        if valid is not None:  # pad rows -> zero rows
            ym = ttnn.multiply(y, valid, memory_config=dram)
            ttnn.deallocate(y)
            y = ym
        y = kv_reorder(y, _TO_PAGES)  # decode's page view: tile column j = tokens 4 j .. 4 j + 3
        yb = ttnn.typecast(y, ttnn.bfloat8_b, memory_config=dram)  # the op needs the cache's dtype
        ttnn.deallocate(y)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, yb, slot_idx=self.slot, layer_idx=0, num_layers=1, kv_actual_global=start, cluster_axis=self.sp_axis
        )
        ttnn.deallocate(yb)

    def _prefix(self, cache: ttnn.Tensor, n: int, width: int) -> ttnn.Tensor:
        dram = ttnn.DRAM_MEMORY_CONFIG
        mine = ttnn.slice(cache, [self.slot, 0, 0, 0], [self.slot + 1, 1, n, width], memory_config=dram)
        out = ttnn.typecast(mine, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(mine)
        return kv_reorder(out, _TO_ROWS)  # back to token order

    def __call__(self, x: ttnn.Tensor, top: ttnn.Tensor, start: int, actual_end: int | None = None) -> ttnn.Tensor:
        """x [1, 1, blk, H] bf16 (the SP row's positions of the chunk at ``start``), top [1, 1, 160, topk] uint32
        ROW_MAJOR (the chip's query rows) -> [1, 1, blk, hid / tp] bf16. Keys / values of positions >= actual_end
        (default: the chunk's end) are written as zeros."""
        assert start % self.blk == 0, f"chunk start {start} not a multiple of the SP row length {self.blk}"
        dram, cfg = ttnn.DRAM_MEMORY_CONFIG, self.cfg
        end = start + self.chunk
        assert end <= self.max_seq

        # keys / values of the SP row -> the served caches
        valid = self.offsets.valid(start, self.chunk if actual_end is None else actual_end - start, ttnn.bfloat16)
        self._write(x, self.wk, self.key, start, valid)
        self._write(x, self.wv, self.value, start, valid)
        if valid is not None:
            ttnn.deallocate(valid)

        # the [v | k] table of the prefix [0, C x chunk) in natural order on every chip
        C = -(-end // self.chunk)
        n = C * self.blk
        L = C * self.chunk
        vp, kp = self._prefix(self.value, n, self.vdim), self._prefix(self.key, n, self.dim)
        vk = ttnn.concat([vp, kp], dim=3, memory_config=dram)  # [1, 1, n, vdim + dim]
        ttnn.deallocate(vp)
        ttnn.deallocate(kp)
        gat = ttnn.all_gather(vk, dim=2, cluster_axis=self.sp_axis, memory_config=dram)  # [1, 1, sp x n, W]
        ttnn.deallocate(vk)
        W = self.vdim + self.dim
        perm = ttnn.permute(ttnn.reshape(gat, [self.sp, C, self.blk, W]), (1, 0, 2, 3), memory_config=dram)
        ttnn.deallocate(gat)
        table = ttnn.to_layout(ttnn.reshape(perm, [1, 1, L, W]), ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(perm)

        # ids: pads (the uint32 sentinel, or -1) -> row 0 with a PAD_SCORE mask
        tt = ttnn.to_layout(top, ttnn.TILE_LAYOUT, memory_config=dram)
        f = ttnn.typecast(tt, ttnn.float32, memory_config=dram)
        ttnn.deallocate(tt)
        hi = ttnn.ge(f, float(L), memory_config=dram)
        lo = ttnn.lt(f, 0.0, memory_config=dram)
        pad = ttnn.logical_or(hi, lo, memory_config=dram)
        ttnn.deallocate(hi)
        ttnn.deallocate(lo)
        mask = ttnn.where(pad, PAD_SCORE, 0.0, memory_config=dram)  # [1, 1, 160, topk] fp32
        idf = ttnn.where(pad, 0.0, f, memory_config=dram)
        ttnn.deallocate(pad)
        ttnn.deallocate(f)
        idu = ttnn.typecast(idf, ttnn.uint32, memory_config=dram)
        ttnn.deallocate(idf)
        ids = ttnn.to_layout(idu, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(idu)

        # queries of the chip's rows
        xc = ttnn.mesh_partition(x, dim=2, cluster_axis=self.tp_axis, memory_config=dram)  # [1, 1, 160, H]
        q = ttnn.linear(xc, self.wq, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=cfg)
        ttnn.deallocate(xc)

        b, outs = self.row_block, []
        for r0 in range(0, self.rows, b):
            idb = ttnn.reshape(ttnn.slice(ids, [0, 0, r0, 0], [1, 1, r0 + b, self.topk]), [b, self.topk])
            kv = ttnn.embedding(idb, table, layout=ttnn.TILE_LAYOUT, memory_config=dram)  # [b, topk, W]
            ttnn.deallocate(idb)
            kv = ttnn.reshape(kv, [1, b, self.topk, W])
            vb = ttnn.slice(kv, [0, 0, 0, 0], [1, b, self.topk, self.vdim], memory_config=dram)
            kb = ttnn.slice(kv, [0, 0, 0, self.vdim], [1, b, self.topk, W], memory_config=dram)
            ttnn.deallocate(kv)
            qb = ttnn.slice(q, [0, 0, r0, 0], [1, 1, r0 + b, self.heads * self.dim], memory_config=dram)
            qb = ttnn.reshape(qb, [1, b, self.heads, self.dim])
            s = ttnn.matmul(qb, kb, transpose_b=True, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=cfg)
            ttnn.deallocate(qb)
            ttnn.deallocate(kb)
            mb = ttnn.reshape(
                ttnn.slice(mask, [0, 0, r0, 0], [1, 1, r0 + b, self.topk], memory_config=dram), [1, b, 1, self.topk]
            )
            s2 = ttnn.multiply(s, self.scale, memory_config=dram)
            ttnn.deallocate(s)
            s3 = ttnn.add(s2, mb, memory_config=dram)  # [1, b, heads, topk]
            ttnn.deallocate(s2)
            ttnn.deallocate(mb)
            p = ttnn.softmax(s3, dim=-1, memory_config=dram, compute_kernel_config=cfg, numeric_stable=True)
            ttnn.deallocate(s3)
            pb = ttnn.typecast(p, ttnn.bfloat16, memory_config=dram)
            ttnn.deallocate(p)
            o = ttnn.matmul(pb, vb, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=cfg)
            ttnn.deallocate(pb)
            ttnn.deallocate(vb)
            outs.append(ttnn.reshape(o, [1, 1, b, self.heads * self.vdim]))
        ttnn.deallocate(q)
        ttnn.deallocate(ids)
        ttnn.deallocate(mask)
        ttnn.deallocate(table)
        att = ttnn.concat(outs, dim=2, memory_config=dram) if len(outs) > 1 else outs[0]
        for t in outs if len(outs) > 1 else ():
            ttnn.deallocate(t)

        full = ttnn.all_gather(att, dim=2, cluster_axis=self.tp_axis, memory_config=dram)  # [1, 1, blk, heads x vdim]
        ttnn.deallocate(att)
        out = ttnn.linear(full, self.wo, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=cfg)
        ttnn.deallocate(full)
        return out


def topk_to_device(mesh, top: torch.Tensor, start: int) -> ttnn.Tensor:
    """[T, k] int (chunk order, pads -1) -> per chip [1, 1, 160, k] uint32 ROW_MAJOR, pads 0xFFFFFFFF: SP row r's
    positions, TP chip c its rows 160 c .. (the indexer's output layout; tt/indexer.py:topk_to_host inverted)."""
    from .layout import sp_order

    sp, tp = tuple(mesh.shape)
    T, k = top.shape
    x = top.to(torch.int64)[sp_order(start, T, sp)]
    x = torch.where(x < 0, torch.full_like(x, 0xFFFFFFFF), x)
    x = (x - (x >= 1 << 31).long() * (1 << 32)).to(torch.int32)  # the uint32 bit pattern in an int32
    return ttnn.from_torch(
        x.reshape(sp, tp, T // (sp * tp), k),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1)),
    )
