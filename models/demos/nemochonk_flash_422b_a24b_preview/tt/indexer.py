# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DSA lightning indexer (dsa_moe indexer; layers 3, 7, ... 48) on the [SP, TP] = [8, 4] mesh. NoPE, 8 heads x 128.

Per chip: attn_norm's full row for the SP row's 640 positions [1, 1, 640, 5632] (identical on the TP chips of a row).

    k       = layer_norm(x wk^T, k_norm)                      the row's 640 keys, fp32 linear + norm, bf16; identical
                                                             on the 4 TP chips (wk replicated)
    cache   : update_padded_kv_cache writes them at the chunk's block-cyclic offset into the served index_key cache
              (bf16 TILE, ND-sharded [1, 1, 32, 128] ROUND_ROBIN_1D over the DRAM banks; SP row r's local row l holds
              position (l / 640) 5120 + 640 r + l % 640; replicated over TP)
    keys    = the cache's first C x 640 rows (C = ceil(end / 5120)), all_gathered over axis 0 and permuted to natural
              order [C x 5120, 128] (key column = absolute position)
    q       = layer_norm(x_c, q_input_norm) wq_b^T            x_c: the chip's 160 query rows (mesh_partition, axis 1)
    w       = x_c (weights_proj^T x 128^-0.5 x 8^-0.5)       fp32
    score   = sum_h w_h relu(q_h . keys)                     per head matmul (HiFi4, fp32 acc), fp32 head sum
    score   = -inf where key position > query position       positions from load-time tables (the dense rows p < 2048
                                                             then keep exactly their p + 1 causal keys)
    out     = topk_large_indices(bf16(score), 2048)          [1, 1, 160, 2048] uint32 ROW_MAJOR, best first; the -inf
                                                             (future) columns come out as the 0xFFFFFFFF sentinel tail

The fused indexer_score_dsa sums the heads in bf16 (known issue), so the heads are scored one by one with fp32 sums.
Chunk starts must be multiples of the SP row length (640), as tt/gdp.py: the query position table is per row block.
Pad rows (positions >= ``end``, the server's actual_end) write zero keys, so the record holding end ships zero past it;
a real query never selects them (they lie past it, causal mask).
"""

from __future__ import annotations

import torch

import ttnn

from .gdp import compute_config
from .positions import RowOffsets
from .settings import settings

CACHE_RECORD = 32  # tokens per DRAM bank record (serving contract: [1, 1, 32, width] ND shards)
SENTINEL = 0xFFFFFFFF


def cache_memory_config(mesh, width: int) -> ttnn.MemoryConfig:
    banks = mesh.dram_grid_size().x
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    return ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.DRAM,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape=[1, 1, CACHE_RECORD, width],
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )


def block_cyclic_positions(sp: int, local: int, blk: int) -> torch.Tensor:
    """[sp, local]: the absolute position SP row r's local cache row l holds."""
    l = torch.arange(local)
    return (l // blk)[None] * (sp * blk) + torch.arange(sp)[:, None] * blk + (l % blk)[None]


class TtDsaIndexer:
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
        cache=None,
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
        self.heads, self.dim, self.topk = cfg["index_n_heads"], cfg["index_head_dim"], cfg["index_topk"]
        self.eps = float(cfg["indexer_norm_eps"])
        H = w["wk.weight"].shape[1]
        dram = ttnn.DRAM_MEMORY_CONFIG

        def rep(t, dtype, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        # INDEXER_WEIGHT_DTYPE (bf16 default): top-k selection is precision-bound, bfp8 weights cost ~4 % of a row
        wdt = getattr(ttnn, settings.get("INDEXER_WEIGHT_DTYPE"))
        self.wq = rep(w["wq_b.weight"].float().T.reshape(1, 1, H, self.heads * self.dim), wdt)
        self.wk = rep(w["wk.weight"].float().T.reshape(1, 1, H, self.dim), wdt)
        scale = self.dim**-0.5 * self.heads**-0.5  # folded in fp32 before the weight rounding
        self.wp = rep((w["weights_proj.weight"].float() * scale).T.reshape(1, 1, H, self.heads), wdt)
        # TILE gammas: a ROW_MAJOR one keeps the norm on its whole-row kernel, which overflows L1 at 5632 (tt/norm.py)
        g = lambda n, width: rep(w[n].float().reshape(1, 1, 1, width), ttnn.float32)  # noqa: E731
        self.qn_w, self.qn_b = g("q_input_norm.weight", H), g("q_input_norm.bias", H)
        self.kn_w, self.kn_b = g("k_norm.weight", self.dim), g("k_norm.bias", self.dim)
        # positions (exact in fp32): every key position, and per rotation m = (start / blk) % sp the chip's query rows'
        # offset from the chunk start (SP row r holds the chunk's row block (r - m) % sp; TP chip c its rows 160 c ..)
        self.kpos = rep(torch.arange(max_seq, dtype=torch.float32).reshape(1, 1, 1, max_seq), ttnn.float32)
        self.qoff = []
        for m in range(sp):
            off = torch.empty(sp, tp, self.rows, 1)
            for r in range(sp):
                for c in range(tp):
                    off[r, c, :, 0] = ((r - m) % sp) * self.blk + c * self.rows + torch.arange(self.rows)
            self.qoff.append(
                ttnn.from_torch(
                    off,
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=dram,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(0, 1)),
                )
            )
        self.cfg = compute_config(mesh, settings.get("INDEXER_FIDELITY"), settings.get("INDEXER_FP32_ACC"))
        self.cache_mc = cache_memory_config(mesh, self.dim)
        self.offsets = RowOffsets(mesh, chunk, sp_axis)
        # the served index_key cache: the engine's (tt/kv_cache.py, never reallocated; its rows per chip cover the
        # table's extent, >= max_seq / sp), else the module's own
        self.cache = cache
        if cache is not None:
            self.slots, self.local = int(cache.shape[0]), int(cache.shape[2])
        self.pos = block_cyclic_positions(sp, self.local, self.blk)
        if cache is None:
            self.reset()

    # ---------------------------------------------------------------- state (harness boundary / runtime setup)
    def _upload_cache(self, host: torch.Tensor) -> None:
        """host [slots, 1, sp x local, dim]: SP row r's block at rows [r local, (r + 1) local). An existing cache is
        written in place (its address is in the KV table)."""
        kw = dict(
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=self.shape, dims=(2, None)),
        )
        if self.cache is None:
            self.cache = ttnn.from_torch(host.to(torch.bfloat16), device=self.mesh, memory_config=self.cache_mc, **kw)
        else:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(host.to(torch.bfloat16), **kw), self.cache)

    def reset(self) -> None:
        self._upload_cache(torch.zeros(self.slots, 1, self.sp * self.local, self.dim))

    def load_state(self, tensors: dict, length: int) -> None:
        """The reference's index_key [n, 128] rows [0, length) into the slot, block-cyclic."""
        ik = tensors["index_key"][:length].float()
        host = torch.zeros(self.slots, 1, self.sp, self.local, self.dim)
        valid = self.pos < length
        host[self.slot, 0][valid] = ik[self.pos[valid]]
        self._upload_cache(host.reshape(self.slots, 1, self.sp * self.local, self.dim))

    def index_key_to_torch(self, length: int) -> torch.Tensor:
        """The slot's index_key rows [0, length) in natural order (SP rows of TP column 0)."""
        t = ttnn.to_torch(
            self.cache, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=self.shape, dims=(2, 3))
        )
        t = t[self.slot, 0].float().reshape(self.sp, self.local, self.tp, self.dim)[:, :, 0]
        out = torch.zeros(int(self.pos.max()) + 1, self.dim)
        out[self.pos.flatten()] = t.reshape(-1, self.dim)
        return out[:length]

    # ---------------------------------------------------------------- forward
    def __call__(self, x: ttnn.Tensor, start: int, actual_end: int | None = None) -> ttnn.Tensor:
        """x [1, 1, blk, H] bf16 (the SP row's positions of the chunk at ``start``) -> [1, 1, 160, topk] uint32.
        Keys of positions >= actual_end (default: the chunk's end) are written as zeros."""
        assert start % self.blk == 0, f"chunk start {start} not a multiple of the SP row length {self.blk}"
        dram, cfg = ttnn.DRAM_MEMORY_CONFIG, self.cfg
        end = start + self.chunk
        assert end <= self.max_seq
        n_valid = self.chunk if actual_end is None else actual_end - start

        # keys of the SP row -> the served cache
        kl = ttnn.linear(x, self.wk, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=cfg)
        kn = ttnn.layer_norm(
            kl, weight=self.kn_w, bias=self.kn_b, epsilon=self.eps, memory_config=dram, compute_kernel_config=cfg
        )
        ttnn.deallocate(kl)
        k = ttnn.typecast(kn, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(kn)
        valid = self.offsets.valid(start, n_valid, ttnn.bfloat16)
        if valid is not None:
            km = ttnn.multiply(k, valid, memory_config=dram)
            ttnn.deallocate(k)
            ttnn.deallocate(valid)
            k = km
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.cache,
            k,
            slot_idx=self.slot,
            layer_idx=0,
            num_layers=1,
            kv_actual_global=start,
            cluster_axis=self.sp_axis,
        )
        ttnn.deallocate(k)

        # the prefix [0, C x chunk) in natural order on every chip
        C = -(-end // self.chunk)
        n = C * self.blk
        mine = ttnn.slice(self.cache, [self.slot, 0, 0, 0], [self.slot + 1, 1, n, self.dim], memory_config=dram)
        gat = ttnn.all_gather(mine, dim=2, cluster_axis=self.sp_axis, memory_config=dram)  # [1, 1, sp x n, dim]
        ttnn.deallocate(mine)
        L = C * self.chunk
        g4 = ttnn.reshape(gat, [self.sp, C, self.blk, self.dim])
        perm = ttnn.permute(g4, (1, 0, 2, 3), memory_config=dram)
        ttnn.deallocate(gat)
        keys = ttnn.reshape(perm, [1, 1, L, self.dim])

        # queries and head weights of the chip's rows
        xc = ttnn.mesh_partition(x, dim=2, cluster_axis=self.tp_axis, memory_config=dram)  # [1, 1, 160, H]
        xn = ttnn.layer_norm(
            xc, weight=self.qn_w, bias=self.qn_b, epsilon=self.eps, memory_config=dram, compute_kernel_config=cfg
        )
        q = ttnn.linear(xn, self.wq, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=cfg)
        ttnn.deallocate(xn)
        wts = ttnn.linear(xc, self.wp, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=cfg)
        ttnn.deallocate(xc)

        # sum_h w_h relu(q_h . k), fp32
        acc = None
        for h in range(self.heads):
            qh = ttnn.slice(q, [0, 0, 0, h * self.dim], [1, 1, self.rows, (h + 1) * self.dim], memory_config=dram)
            s = ttnn.matmul(
                qh, keys, transpose_b=True, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=cfg
            )
            ttnn.deallocate(qh)
            r = ttnn.relu(s, memory_config=dram)
            ttnn.deallocate(s)
            wh = ttnn.slice(wts, [0, 0, 0, h], [1, 1, self.rows, h + 1], memory_config=dram)
            t = ttnn.multiply(r, wh, memory_config=dram)
            ttnn.deallocate(r)
            ttnn.deallocate(wh)
            if acc is None:
                acc = t
            else:
                nxt = ttnn.add(acc, t, memory_config=dram)
                ttnn.deallocate(acc)
                ttnn.deallocate(t)
                acc = nxt
        ttnn.deallocate(q)
        ttnn.deallocate(wts)
        ttnn.deallocate(perm)

        # causal: key position > query position -> -inf
        qpos = ttnn.add(self.qoff[(start // self.blk) % self.sp], float(start), memory_config=dram)  # [1, 1, 160, 1]
        kpos = ttnn.slice(self.kpos, [0, 0, 0, 0], [1, 1, 1, L], memory_config=dram)
        future = ttnn.gt(kpos, qpos, memory_config=dram)  # [1, 1, 160, L]
        ttnn.deallocate(qpos)
        if L < self.max_seq:  # a full-extent slice is the table itself: freeing it breaks the next run
            ttnn.deallocate(kpos)
        sc = ttnn.where(future, float("-inf"), acc, memory_config=dram)
        ttnn.deallocate(future)
        ttnn.deallocate(acc)
        sb = ttnn.typecast(sc, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(sc)
        rm = ttnn.to_layout(sb, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(sb)
        top = ttnn.experimental.topk_large_indices(rm, k=self.topk)
        ttnn.deallocate(rm)
        return top


def topk_to_host(mesh, t: ttnn.Tensor, start: int) -> torch.Tensor:
    """per chip [1, 1, 160, k] uint32 (SP row r, TP chip c: the row's rows 160 c ..) -> [T, k] int32 in chunk order,
    the sentinel as -1. A host concat of the shards, not a device gather (known issue: a wide int32 ROW_MAJOR
    all_gather hung)."""
    from .layout import sp_order

    sp, tp = tuple(mesh.shape)
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(sp, tp), dims=(0, 2)))
    x = x.to(torch.int64).reshape(-1, x.shape[-1]) % (1 << 32)  # [sp x tp x 160, k], SP-row major
    x = torch.where(x >= SENTINEL, torch.full_like(x, -1), x)
    out = torch.empty_like(x)
    out[sp_order(start, x.shape[0], sp)] = x
    return out.to(torch.int32)
