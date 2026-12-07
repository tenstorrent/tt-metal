# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MLA + DSA prefill and decode, tensor parallel over heads (modeling_glm5_next.py:772-1276).

Absorbed NoPE MLA: ``q_a`` / ``kv_a`` (and their RMSNorms) replicated; ``q_b``, ``W_uk``, ``W_uv`` sharded by head
(``64 / tp`` heads per chip); ``o_proj`` row parallel + all-reduce. Queries attend the shared 512-wide latent as a
single KV head (K = V = latent), so the latent history is the per-sequence KV cache (replicated, grown per chunk and trimmed to the real tokens,
so a decode step -- a chunk of one real row at any position -- appends exactly one latent).

DSA: the indexer runs replicated on every chip. Its pooled keys (softmax-gated groups of ``kpool = 4`` tokens from
position 0) grow with the sequence; a query at position ``t`` selects the top ``index_topk / kpool`` complete pools
ending at or before ``t`` plus its incomplete tail ``[4 floor((t + 1) / 4), t]``. While every query of a chunk sees at
most ``index_topk / kpool`` complete pools (``t <= index_topk + kpool - 2``) the selection is all of the causal
context, so the indexer scores are skipped and plain causal attention is exact.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch

import ttnn

from .common import (
    pad_rows32,
    DRAM,
    DSA_DECODE_COMPACT,
    GATHER_BLOCK,
    ChunkInfo,
    TPContext,
    WeightLoader,
    decode_mm,
    decode_mm_ds,
    decode_rms_norm,
    dram_sharded_weight,
    norm_gamma_rm,
    to_rm,
    to_tile,
)

INDEX_ROW_BLOCK = 256  # query rows per indexer-score block
# sparse decode selection: the [P, P] 0 / 1 matrix in bfloat8_b from this pool width on (0 = always bf16)
DSA_PAIRWISE_BFP8_FROM = int(os.environ.get("GLM_PP_DSA_PAIRWISE_BFP8_FROM", 4096))
MLA_ABSORB_BF8 = os.environ.get("GLM_PP_MLA_ABSORB_BF8", "0") not in ("0", "", "false")  # off: costs ~1e-4 PCC


@dataclass
class MLAState:
    """Per-sequence cache of one MLA layer, trimmed to the ``length`` real tokens (ROW_MAJOR, replicated)."""

    length: int = 0
    latent: Optional[ttnn.Tensor] = None  # bf16 [1, 1, length, 512]
    pooled: Optional[ttnn.Tensor] = None  # fp32 [1, 1, length // kpool, 128] complete-pool indexer keys
    k_hist: Optional[ttnn.Tensor] = None  # fp32 [1, 1, length, 128] indexer keys (bf16 values)
    gate_hist: Optional[ttnn.Tensor] = None  # fp32 [1, 1, length, 128] their pool gate scores (bf16 values)


@dataclass
class MLADecodeCache:
    """Fixed-size (``max_seq`` rows) bf16 TILE caches of one MLA layer for traced decode, written in place."""

    latent: ttnn.Tensor  # [1, 1, max_seq, 512]
    k: ttnn.Tensor  # [1, 1, max_seq, 128]
    gate: ttnn.Tensor  # [1, 1, max_seq, 128]
    pooled: ttnn.Tensor  # [1, 1, max_seq / kpool, 128] complete-pool keys (valid from ``seed_pooled`` on)


def _cat_rows(a: Optional[ttnn.Tensor], b: ttnn.Tensor) -> ttnn.Tensor:
    return b if a is None else ttnn.concat([a, b], dim=2)


def _rows(x: ttnn.Tensor, r0: int, r1: int) -> Optional[ttnn.Tensor]:
    """Rows [r0, r1) of an RM [1, 1, R, W] tensor (None when empty)."""
    if r1 <= r0:
        return None
    return ttnn.slice(x, (0, 0, r0, 0), (1, 1, r1, x.shape[-1]))


def _pad_rows_to(ctx: TPContext, x: ttnn.Tensor, rows: int) -> ttnn.Tensor:
    """RM [1, 1, R, W] -> [1, 1, rows, W] with zero rows appended."""
    r = x.shape[-2]
    return x if r == rows else ttnn.concat([x, ctx.zeros_rm(rows - r, x.shape[-1], x.dtype)], dim=2)


def _norm_gamma(t):
    return t.float().reshape(1, 1, 1, -1)


class MLAPrefill:
    def __init__(self, ctx: TPContext, cfg, src, load: WeightLoader):
        self.ctx = ctx
        tp = ctx.tp
        self.H = cfg.num_attention_heads
        assert self.H % tp == 0
        self.h = self.H // tp
        self.dqk = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.dv = cfg.v_head_dim
        self.q_lora = cfg.q_lora_rank
        self.kv_lora = cfg.kv_lora_rank
        self.eps = cfg.rms_norm_eps
        self.scale = self.dqk**-0.5
        self.kpool = cfg.index_kpool
        self.topk_pools = cfg.index_topk // cfg.index_kpool
        self.ctx_hidden = cfg.hidden_size
        self._consts = {}
        self.n_idx = cfg.index_n_heads
        self.d_idx = cfg.index_head_dim
        sa = lambda n: src[f"self_attn.{n}"]

        def kv_b():  # [H, dqk + dv, kv_lora]
            return sa("kv_b_proj.weight").reshape(self.H, self.dqk + self.dv, self.kv_lora)

        self.w_qa_kva = load(
            "w_qa_kva",
            lambda: torch.cat([sa("q_a_proj.weight").t(), sa("kv_a_proj_with_mqa.weight").t()], 1),
            dtype=ttnn.bfloat8_b,
        )
        self.qa_norm = load("qa_norm", lambda: _norm_gamma(sa("q_a_layernorm.weight")))
        self.kva_norm = load("kva_norm", lambda: _norm_gamma(sa("kv_a_layernorm.weight")))
        rm = lambda n, k: load(n, lambda: norm_gamma_rm(sa(k)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.qa_norm_rm = rm("qa_norm.rm", "q_a_layernorm.weight")
        self.kva_norm_rm = rm("kva_norm.rm", "kv_a_layernorm.weight")
        self.w_qb = load("w_qb", lambda: sa("q_b_proj.weight").t(), dtype=ttnn.bfloat8_b, shard_dim=-1)
        self.w_uk = load("w_uk", lambda: kv_b()[:, : self.dqk, :][None], shard_dim=1)  # [1, H, dqk, 512]
        self.w_uv = load("w_uv", lambda: kv_b()[:, self.dqk :, :].transpose(1, 2)[None], shard_dim=1)  # [1, H, 512, dv]
        # decode's per-head absorptions run one core a head (~70 us each); GLM_PP_MLA_ABSORB_BF8=1 reads bf8 copies
        # (~40 us) but costs ~1e-4 output PCC on the DSA-sparse steps, so it is off
        if MLA_ABSORB_BF8:
            self.w_uk_d = ttnn.typecast(self.w_uk, ttnn.bfloat8_b)
            self.w_uv_d = ttnn.typecast(self.w_uv, ttnn.bfloat8_b)
        else:
            self.w_uk_d, self.w_uv_d = self.w_uk, self.w_uv
        self.w_o = load("w_o", lambda: sa("o_proj.weight").t(), dtype=ttnn.bfloat8_b, shard_dim=0)
        self.w_o_ds = dram_sharded_weight(ctx, self.w_o)

        ix = lambda n: src[f"self_attn.indexer.{n}"]
        self.w_idx_x = load(
            "idx.w_x",
            lambda: torch.cat(
                [ix("wk.weight").t(), ix("index_kpool_compress_gate").t(), ix("weights_proj.weight").t()], 1
            ),
        )  # [D, 128 + 128 + 32]: key, pool gate, head weights
        self.w_idx_x_ds = dram_sharded_weight(ctx, self.w_idx_x)  # the decode step's copy
        self.w_idx_q = load("idx.wq_b", lambda: ix("wq_b.weight").t())
        self.k_norm_w = load("idx.k_norm_w", lambda: _norm_gamma(ix("k_norm.weight")), dtype=ttnn.float32)
        self.k_norm_b = load("idx.k_norm_b", lambda: _norm_gamma(ix("k_norm.bias")), dtype=ttnn.float32)
        self.ape = [
            load(
                f"idx.ape{j}",
                (lambda j=j: ix("index_kpool_compress_ape")[j].float().reshape(1, 1, 1, -1)),
                dtype=ttnn.float32,
            )
            for j in range(self.kpool)
        ]

        def ape_rows():  # rows 0 .. kpool - 1 the ape of each pool slot, the rest -1e30 (out of the softmax)
            a = torch.full((32, self.d_idx), -1e30)
            a[: self.kpool] = ix("index_kpool_compress_ape").float()
            return a.reshape(1, 1, 32, -1)

        self.ape_rows = load("idx.ape_rows", ape_rows, dtype=ttnn.float32)
        grid = ctx.device.compute_with_storage_grid_size()
        self.sdpa_decode_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=32, k_chunk_size=128, exp_approx_mode=False
        )
        # the masked (sparse) form also buffers mask chunks: half the K chunk keeps its circular buffers clear of the
        # traced decoder's L1 buffers (sockets, packet)
        self.sdpa_decode_masked_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False
        )
        self.row_shard = lambda w: ttnn.create_sharded_memory_config(
            (32, w),
            core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    # ---------------------------------------------------------------------------------------------------------
    def _pool(self, k_rm, gate_rm, n):
        """``n`` complete pools from RM fp32 [1, 1, kpool n, 128] keys / gate scores -> pooled keys RM fp32
        [1, 1, n, 128] (softmax over each group's gate + ape, rounded to bf16 as HF keeps them)."""
        P, d = self.kpool, self.d_idx
        group = lambda x: to_tile(ttnn.reshape(x, (1, 1, n, P * d)))
        kg, gg = group(k_rm), group(gate_rm)
        cols = lambda x, j: ttnn.slice(x, (0, 0, 0, j * d), (1, 1, n, (j + 1) * d))
        logits = [ttnn.add(cols(gg, j), self.ape[j]) for j in range(P)]
        m = logits[0]
        for lg in logits[1:]:
            m = ttnn.maximum(m, lg)
        e = [ttnn.exp(ttnn.subtract(lg, m)) for lg in logits]
        den = e[0]
        for x in e[1:]:
            den = ttnn.add(den, x)
        num = ttnn.multiply(e[0], cols(kg, 0))
        for j in range(1, P):
            num = ttnn.addcmul(num, e[j], cols(kg, j))
        pooled = ttnn.typecast(ttnn.typecast(ttnn.div(num, den), ttnn.bfloat16), ttnn.float32)
        return to_rm(pooled, ttnn.float32)

    def _layer_norm(self, x):
        mu = ttnn.mean(x, dim=-1, keepdim=True)
        xc = ttnn.subtract(x, mu)
        var = ttnn.mean(ttnn.multiply(xc, xc), dim=-1, keepdim=True)
        y = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, 1e-6)))
        return ttnn.add(ttnn.multiply(y, self.k_norm_w), self.k_norm_b)

    def _indexer_keys(self, x, t, decode: bool = False):
        """Indexer keys / pool gate scores (fp32 holding HF's bf16 values) and head weights of the chunk rows."""
        ctx, d = self.ctx, self.d_idx
        bf = lambda u: ttnn.typecast(ttnn.typecast(u, ttnn.bfloat16), ttnn.float32)  # HF's bf16 module outputs
        if decode and self.w_idx_x_ds is not None:  # 288 columns: 16 cores in the default config
            ix = decode_mm_ds(ctx, x, self.w_idx_x_ds, self.w_idx_x.shape[-1], dtype=ttnn.float32, ckc=ctx.hifi4)
        else:
            ix = ttnn.matmul(x, self.w_idx_x, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        k_idx = bf(self._layer_norm(bf(ttnn.slice(ix, (0, 0, 0, 0), (1, 1, t, d)))))
        gate = bf(ttnn.slice(ix, (0, 0, 0, d), (1, 1, t, 2 * d)))
        wts = ttnn.slice(ix, (0, 0, 0, 2 * d), (1, 1, t, 2 * d + self.n_idx))
        return k_idx, gate, wts

    def _indexer_cache(self, x, state: MLAState, info: ChunkInfo):
        """This chunk's indexer keys / gates appended to the history -> (all complete pooled keys RM fp32, new key
        history, new gate history, head weights of the chunk rows [1, 1, t, 32] fp32)."""
        L, n, P = state.length, info.n_valid, self.kpool
        k_idx, gate, wts = self._indexer_keys(x, info.t)
        k_ext = _cat_rows(state.k_hist, to_rm(k_idx, ttnn.float32))
        g_ext = _cat_rows(state.gate_hist, to_rm(gate, ttnn.float32))
        p0, p1 = L // P, (L + n) // P
        pooled = state.pooled
        if p1 > p0:
            new = self._pool(_rows(k_ext, P * p0, P * p1), _rows(g_ext, P * p0, P * p1), p1 - p0)
            pooled = _cat_rows(pooled, new)
        return pooled, _rows(k_ext, 0, L + n), _rows(g_ext, 0, L + n), wts

    def _dsa_mask(self, q_r, pooled, info: ChunkInfo, wts):
        """Additive bf16 [1, 1, t, kv_pad] mask of the indexer's selection for every query row."""
        ctx = self.ctx
        t, kv_pad, width = info.t, info.kv_pad, info.pool_width
        qi = ttnn.matmul(q_r, self.w_idx_q, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        qi = ttnn.permute(ttnn.reshape(qi, (1, t, self.n_idx, self.d_idx)), (0, 2, 1, 3))  # [1, 32, t, 128]
        pk_t = ttnn.transpose(to_tile(_pad_rows_to(ctx, pooled, width)), -2, -1)  # [1, 1, 128, width]
        wts = ttnn.permute(ttnn.multiply(wts, self.n_idx**-0.5), (0, 3, 2, 1))  # [1, 32, t, 1]
        pool_valid, tail = info.pool_valid(), info.tail()
        masks = []
        for r0 in range(0, t, INDEX_ROW_BLOCK):
            r1 = min(t, r0 + INDEX_ROW_BLOCK)
            rows = r1 - r0
            qb = ttnn.slice(qi, (0, 0, r0, 0), (1, self.n_idx, r1, self.d_idx))
            sc = ttnn.matmul(qb, pk_t, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
            sc = ttnn.relu(ttnn.multiply(sc, self.d_idx**-0.5))
            sc = ttnn.multiply(sc, ttnn.slice(wts, (0, 0, r0, 0), (1, self.n_idx, r1, 1)))
            score = ttnn.sum(sc, dim=1, keepdim=True)  # [1, 1, rows, width]
            ttnn.deallocate(sc)
            pv = ttnn.slice(pool_valid, (0, 0, r0, 0), (1, 1, r1, width))
            score = ttnn.where(pv, score, -1e30)
            if width > self.topk_pools:
                vals, idx = ttnn.topk(score, k=self.topk_pools, dim=-1, largest=True, sorted=True)
                ttnn.deallocate(idx)
                kth = ttnn.slice(vals, (0, 0, 0, self.topk_pools - 1), (1, 1, rows, self.topk_pools))
                sel = ttnn.multiply(ttnn.ge(score, kth), pv)
            else:
                sel = pv
            sel = ttnn.repeat_interleave(ttnn.typecast(sel, ttnn.bfloat16), self.kpool, dim=3)  # [1, 1, rows, 4 width]
            if self.kpool * width >= kv_pad:
                sel = ttnn.slice(sel, (0, 0, 0, 0), (1, 1, rows, kv_pad))
            else:
                pad = ttnn.zeros(
                    (1, 1, rows, kv_pad - self.kpool * width),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=ctx.device,
                    memory_config=DRAM,
                )
                sel = ttnn.concat([sel, pad], dim=3)
            vis = ttnn.add(sel, ttnn.slice(tail, (0, 0, r0, 0), (1, 1, r1, kv_pad)))
            masks.append(ttnn.where(ttnn.gtz(vis), 0.0, ChunkInfo.NEG))
        mask = masks[0] if len(masks) == 1 else ttnn.concat(masks, dim=2)
        return ttnn.typecast(mask, ttnn.bfloat16)

    def _dsa_mask_decode(self, q_r, pooled, info, wts, row: int = 0):
        """The token's (row 0's) selection mask, additive bf16 [1, 1, 1, kv_pad]. The top ``topk_pools`` pools are
        found without a top-k: pool p is kept iff fewer than ``topk_pools`` pools score strictly higher, which is
        ``score >= kth largest`` exactly (ties included). The count is one [P, P] compare and a multi-core row sum,
        where ttnn's top-k with k = 512 runs on one core."""
        ctx = self.ctx
        kv_pad, width = info.kv_pad, info.pool_width
        qi = decode_mm(ctx, q_r, self.w_idx_q, ckc=ctx.hifi4)
        qi = ttnn.slice(qi, (0, 0, row, 0), (1, 1, row + 1, qi.shape[-1]))
        w = ttnn.multiply(ttnn.slice(wts, (0, 0, row, 0), (1, 1, row + 1, self.n_idx)), self.n_idx**-0.5)
        if DSA_DECODE_COMPACT:  # heads as the rows of one tile row: [1, 1, heads, P]
            qi = ttnn.reshape(qi, (1, 1, self.n_idx, self.d_idx))
            sc = ttnn.matmul(
                qi, pooled, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM
            )  # [1, 1, heads, P]
            sc = ttnn.relu(ttnn.multiply(sc, self.d_idx**-0.5))
            score = ttnn.sum(ttnn.multiply(sc, ttnn.transpose(w, -2, -1)), dim=-2, keepdim=True)  # [1, 1, 1, P]
        else:
            qi = ttnn.reshape(qi, (1, self.n_idx, 1, self.d_idx))
            sc = ttnn.matmul(
                qi, pooled, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM
            )  # [1, heads, 1, P]
            sc = ttnn.relu(ttnn.multiply(sc, self.d_idx**-0.5))
            w = ttnn.permute(w, (0, 3, 2, 1))  # [1, heads, 1, 1]
            score = ttnn.sum(ttnn.multiply(sc, w), dim=1, keepdim=True)  # [1, 1, 1, P]
        pv = ttnn.slice(info.pool_valid(), (0, 0, 0, 0), (1, 1, 1, width))
        score = ttnn.where(pv, score, -1e30)
        # [P, P]: (i, j) = s_j > s_i. 0 / 1 is exact in bfloat8_b: half the bytes of the (memory-bound) compare and
        # count matmul once P is wide (P = 8224: 3.79 -> 2.63 ms; at P = 2080 bf16 is faster)
        wide = DSA_PAIRWISE_BFP8_FROM and width >= DSA_PAIRWISE_BFP8_FROM
        higher = ttnn.gt(score, ttnn.transpose(score, -2, -1), dtype=ttnn.bfloat8_b if wide else ttnn.bfloat16)
        count = ttnn.matmul(
            higher, self._consts["ones", width], dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM
        )  # [P, 32], exact counts
        count = ttnn.slice(ttnn.transpose(count, -2, -1), (0, 0, 0, 0), (1, 1, 1, width))  # [1, 1, 1, P]
        sel = ttnn.multiply(ttnn.lt(count, float(self.topk_pools)), pv)
        sel = ttnn.repeat_interleave(ttnn.typecast(sel, ttnn.bfloat16), self.kpool, dim=3)  # [1, 1, 1, 4 P]
        assert self.kpool * width == kv_pad
        vis = ttnn.add(sel, ttnn.slice(info.tail(), (0, 0, 0, 0), (1, 1, 1, kv_pad)))
        return ttnn.typecast(ttnn.where(ttnn.gtz(vis), 0.0, ChunkInfo.NEG), ttnn.bfloat16)

    # ---------------------------------------------------------------------------------------------------------
    def forward(self, x: ttnn.Tensor, state: MLAState, info: ChunkInfo):
        """x: normalized sublayer input bf16 TILE [1, 1, t, D] of the chunk at ``info.start == state.length`` ->
        (bf16 TILE [1, 1, t, D] replicated, new state holding the cache of the ``start + n_valid`` real tokens)."""
        ctx = self.ctx
        t = x.shape[-2]
        assert info.start == state.length, f"chunk starts at {info.start}, cache holds {state.length} tokens"
        qk = ttnn.matmul(x, self.w_qa_kva, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        q_r = ttnn.slice(qk, (0, 0, 0, 0), (1, 1, t, self.q_lora))
        c = ttnn.slice(qk, (0, 0, 0, self.q_lora), (1, 1, t, self.q_lora + self.kv_lora))
        ttnn.deallocate(qk)
        q_r = ttnn.rms_norm(q_r, weight=self.qa_norm, epsilon=self.eps, compute_kernel_config=ctx.hifi4)
        c = ttnn.rms_norm(c, weight=self.kva_norm, epsilon=self.eps, compute_kernel_config=ctx.hifi4)
        latent_rm = _cat_rows(state.latent, to_rm(c))  # [1, 1, start + t, 512]: cached tokens + this chunk
        latent = to_tile(_pad_rows_to(ctx, latent_rm, info.kv_pad))

        pooled, k_hist, gate_hist, wts = self._indexer_cache(x, state, info)

        q = ttnn.matmul(q_r, self.w_qb, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        q = ttnn.permute(ttnn.reshape(q, (1, t, self.h, self.dqk)), (0, 2, 1, 3))  # [1, h, t, dqk]
        q_lat = ttnn.matmul(q, self.w_uk, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        ttnn.deallocate(q)

        sparse = info.last_pos > self.topk_pools * self.kpool + self.kpool - 2
        if sparse:
            mask = self._dsa_mask(q_r, pooled, info, wts)
        elif info.start > 0 or info.kv_pad != t:
            mask = info.causal()
        else:
            mask = None
        chunk = 128 if info.aligned else 32
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ctx.device.compute_with_storage_grid_size(),
            q_chunk_size=chunk,
            k_chunk_size=chunk,
            exp_approx_mode=False,
        )
        o = ttnn.transformer.scaled_dot_product_attention(
            q_lat,
            latent,
            latent,
            attn_mask=mask,
            is_causal=mask is None,
            scale=self.scale,
            program_config=pc,
            compute_kernel_config=ctx.hifi4,
            memory_config=DRAM,
        )
        ttnn.deallocate(q_lat)
        ttnn.deallocate(latent)
        if sparse:
            ttnn.deallocate(mask)
        o = ttnn.matmul(o, self.w_uv, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, t, self.h * self.dv))
        y = ttnn.matmul(o, self.w_o, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        length = info.start + info.n_valid
        new_state = MLAState(
            length=length,
            latent=_rows(latent_rm, 0, length),
            pooled=pooled,
            k_hist=k_hist,
            gate_hist=gate_hist,
        )
        return ctx.all_reduce(y), new_state

    # ---------------------------------------------------------------------------------------------------------
    # traced decode: fixed max_seq caches written in place, every position-dependent input a device tensor. Two
    # forms (``info.sparse``, one trace each): below ``sparse_from`` the indexer keeps every token, so the step is
    # dense MLA bounded by ``cur_pos`` (SDPA decode); from there on the indexer's pool selection masks it.
    def decode_cache(self, state: MLAState, max_seq: int) -> MLADecodeCache:
        """Fixed-size caches holding the ``state.length`` cached tokens (zero rows after them)."""
        ctx = self.ctx
        assert state.length < max_seq and max_seq % (self.kpool * 32) == 0  # pool columns tile-aligned

        def fixed(rows, width, n=max_seq):
            x = ctx.zeros_rm(n, width) if rows is None else _pad_rows_to(ctx, rows, n)
            return to_tile(x, ttnn.bfloat16)

        # step constants, made here: before any trace exists
        if ("zmask", max_seq) not in self._consts:
            self._consts["zmask", max_seq] = ctx.upload(torch.zeros(1, 1, self.h, max_seq), ttnn.bfloat16)
        if ("ones", max_seq // self.kpool) not in self._consts:
            self._consts["ones", max_seq // self.kpool] = ctx.upload(
                torch.ones(1, 1, max_seq // self.kpool, 32), ttnn.bfloat16
            )
        if "z32" not in self._consts:
            self._consts["z32"] = ctx.upload(torch.zeros(1, 1, 32, self.ctx_hidden), ttnn.bfloat16)
        return MLADecodeCache(
            latent=fixed(state.latent, self.kv_lora),
            k=fixed(state.k_hist, self.d_idx),
            gate=fixed(state.gate_hist, self.d_idx),
            pooled=fixed(None, self.d_idx, max_seq // self.kpool),
        )

    def seed_pooled(self, cache: MLADecodeCache) -> None:
        """Pool every complete group of the key / gate caches into ``cache.pooled`` (eager, once, before the first
        sparse step; the sparse steps then update the step's own pool)."""
        as_rm = lambda b: to_rm(ttnn.typecast(b, ttnn.float32), ttnn.float32)
        n = cache.k.shape[-2] // self.kpool
        pooled = self._pool(as_rm(cache.k), as_rm(cache.gate), n)
        ttnn.copy(to_tile(pooled, ttnn.bfloat16), cache.pooled)

    def _write_row(self, buf: ttnn.Tensor, rows: ttnn.Tensor, idx: ttnn.Tensor, row: int = 0) -> None:
        """buf[idx] = rows[row] in place (``rows``: TILE [1, 1, r, w])."""
        w = rows.shape[-1]
        r = ttnn.slice(rows, (0, 0, row, 0), (1, 1, row + 1, w))
        if r.dtype != buf.dtype:
            r = ttnn.typecast(r, buf.dtype)
        r = ttnn.to_memory_config(r, self.row_shard(w))
        ttnn.experimental.paged_update_cache(buf, r, update_idxs_tensor=idx)

    def _pool_step(self, cache: MLADecodeCache, info) -> None:
        """Recompute the pool holding ``pos`` from its (up to) ``kpool`` rows and write it into ``cache.pooled``
        (a pool still incomplete is masked by ``pool_valid`` and rewritten by the step that completes it)."""
        ctx = self.ctx
        if DSA_DECODE_COMPACT:  # block-major one-hot [1, B, 32, 128] @ the cache as [1, B, 128, 128], blocks summed

            def mov(b):
                blocks = ttnn.reshape(b, (1, b.shape[-2] // GATHER_BLOCK, GATHER_BLOCK, b.shape[-1]))
                o = ttnn.matmul(
                    info.gather, blocks, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM
                )
                return ttnn.sum(o, dim=1, keepdim=True)  # [1, 1, 32, 128] (exact: one nonzero term)

        else:
            mov = lambda b: ttnn.matmul(
                info.gather, b, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM
            )  # [32, 128]: rows 0 .. kpool - 1 the pool's rows (exact: one nonzero term)
        k4, logits = mov(cache.k), ttnn.add(mov(cache.gate), self.ape_rows)
        m = ttnn.max(logits, dim=-2, keepdim=True)
        e = ttnn.exp(ttnn.subtract(logits, m))
        num = ttnn.sum(ttnn.multiply(e, k4), dim=-2, keepdim=True)
        pooled = ttnn.typecast(ttnn.div(num, ttnn.sum(e, dim=-2, keepdim=True)), ttnn.bfloat16)
        self._write_row(cache.pooled, pooled, info.pool_idx)

    def decode_traced(self, x: ttnn.Tensor, cache: MLADecodeCache, info) -> ttnn.Tensor:
        """One decode step (row 0 of ``x`` real) at the position ``info`` was fed: writes that row into the caches and
        attends the cache (dense: causally up to ``pos``; sparse: under the indexer's selection mask). No host values
        enter the graph, so the step is trace-capturable."""
        ctx = self.ctx
        t = x.shape[-2]
        h = self.h
        qk = decode_mm(ctx, x, self.w_qa_kva)
        q_r = ttnn.slice(qk, (0, 0, 0, 0), (1, 1, t, self.q_lora))
        c = ttnn.slice(qk, (0, 0, 0, self.q_lora), (1, 1, t, self.q_lora + self.kv_lora))
        ttnn.deallocate(qk)
        q_r = decode_rms_norm(ctx, q_r, self.qa_norm_rm, self.eps)
        c = decode_rms_norm(ctx, c, self.kva_norm_rm, self.eps)
        self._write_row(cache.latent, c, info.cur_pos)
        k_idx, gate, wts = self._indexer_keys(x, t, decode=True)
        self._write_row(cache.k, k_idx, info.cur_pos)
        self._write_row(cache.gate, gate, info.cur_pos)

        # absorbed query of the token: [1, 1, h, 512] (heads as SDPA decode's query rows)
        q = decode_mm(ctx, q_r, self.w_qb)
        q = ttnn.reshape(ttnn.slice(q, (0, 0, 0, 0), (1, 1, 1, h * self.dqk)), (1, h, 1, self.dqk))
        q_lat = ttnn.matmul(q, self.w_uk_d, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        q_lat = ttnn.reshape(q_lat, (1, 1, h, self.kv_lora))

        if info.sparse:
            self._pool_step(cache, info)
            mask = self._dsa_mask_decode(q_r, cache.pooled, info, wts)  # [1, 1, 1, S]
            mask = ttnn.add(mask, self._consts["zmask", info.kv_pad])  # -> [1, 1, h, S], one row a head
            o = ttnn.transformer.scaled_dot_product_attention_decode(
                q_lat,
                cache.latent,
                cache.latent,
                is_causal=False,
                attn_mask=mask,
                scale=self.scale,
                program_config=self.sdpa_decode_masked_pc,
                compute_kernel_config=ctx.hifi4,
                memory_config=DRAM,
            )
        else:
            o = ttnn.transformer.scaled_dot_product_attention_decode(
                q_lat,
                cache.latent,
                cache.latent,
                is_causal=True,
                cur_pos_tensor=info.cur_pos,
                scale=self.scale,
                program_config=self.sdpa_decode_pc,
                compute_kernel_config=ctx.hifi4,
                memory_config=DRAM,
            )  # [1, 1, h, 512]
        o = ttnn.matmul(
            ttnn.reshape(o, (1, h, 1, self.kv_lora)),
            self.w_uv_d,
            dtype=ttnn.bfloat16,
            compute_kernel_config=ctx.hifi4,
            memory_config=DRAM,
        )  # [1, h, 1, dv]
        o = ttnn.reshape(o, (1, 1, 1, h * self.dv))
        y = (
            decode_mm_ds(ctx, o, self.w_o_ds, self.w_o.shape[-1])
            if self.w_o_ds is not None
            else decode_mm(ctx, o, self.w_o)
        )
        y = ctx.all_reduce(y)  # [1, 1, 1, D]
        return ttnn.add(y, self._consts["z32"])  # [1, 1, 32, D]: every row the token's (the mHC write reads row 0)

    # ---------------------------------------------------------------------------------------------------------
    # speculative verify: n tokens at consecutive positions (rows 0 .. n - 1) written into the same caches, their
    # queries attending together as n x h SDPA-decode query rows, each token's rows under its own (causal or DSA
    # selection) mask; rows past the accepted position are rewritten by a later step before any query reads them
    def spec_cache(self, state: MLAState, max_seq: int, n: int) -> MLADecodeCache:
        cache = self.decode_cache(state, max_seq)
        if ("headsel", n) not in self._consts:
            sel = torch.zeros(n, 1, 1, n * self.h, 1)
            for t in range(n):
                sel[t, 0, 0, t * self.h : (t + 1) * self.h] = 1.0
            self._consts["headsel", n] = [self.ctx.upload(sel[t], ttnn.bfloat16) for t in range(n)]
        return cache

    def decode_verify(self, x: ttnn.Tensor, cache: MLADecodeCache, info) -> ttnn.Tensor:
        ctx = self.ctx
        t, h, n = x.shape[-2], self.h, info.n
        qk = decode_mm(ctx, x, self.w_qa_kva)
        q_r = ttnn.slice(qk, (0, 0, 0, 0), (1, 1, t, self.q_lora))
        c = ttnn.slice(qk, (0, 0, 0, self.q_lora), (1, 1, t, self.q_lora + self.kv_lora))
        ttnn.deallocate(qk)
        q_r = decode_rms_norm(ctx, q_r, self.qa_norm_rm, self.eps)
        c = decode_rms_norm(ctx, c, self.kva_norm_rm, self.eps)
        k_idx, gate, wts = self._indexer_keys(x, t, decode=True)
        for r in range(n):
            ti = info.tok(r)
            self._write_row(cache.latent, c, ti.cur_pos, row=r)
            self._write_row(cache.k, k_idx, ti.cur_pos, row=r)
            self._write_row(cache.gate, gate, ti.cur_pos, row=r)

        q = decode_mm(ctx, q_r, self.w_qb)
        q = ttnn.reshape(ttnn.slice(q, (0, 0, 0, 0), (1, 1, n, h * self.dqk)), (1, n, h, self.dqk))
        q = ttnn.permute(q, (0, 2, 1, 3))  # [1, h, n, dqk]
        q_lat = ttnn.matmul(q, self.w_uk_d, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        q_lat = ttnn.reshape(ttnn.permute(q_lat, (0, 2, 1, 3)), (1, 1, n * h, self.kv_lora))  # token-major rows

        masks = []
        for r in range(n):
            ti = info.tok(r)
            if info.sparse:
                self._pool_step(cache, ti)
                masks.append(self._dsa_mask_decode(q_r, cache.pooled, ti, wts, row=r))
            else:
                masks.append(ti.mask)
        sel = self._consts["headsel", n]
        mask = None
        for r in range(n):
            m = ttnn.multiply(masks[r], sel[r])  # [1, 1, n h, S]: token r's rows
            mask = m if mask is None else ttnn.add(mask, m)
        o = ttnn.transformer.scaled_dot_product_attention_decode(
            q_lat,
            cache.latent,
            cache.latent,
            is_causal=False,
            attn_mask=mask,
            scale=self.scale,
            program_config=self.sdpa_decode_masked_pc,
            compute_kernel_config=ctx.hifi4,
            memory_config=DRAM,
        )  # [1, 1, n h, 512]
        o = ttnn.permute(ttnn.reshape(o, (1, n, h, self.kv_lora)), (0, 2, 1, 3))  # [1, h, n, 512]
        o = ttnn.matmul(o, self.w_uv_d, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, n, h * self.dv))
        y = (
            decode_mm_ds(ctx, o, self.w_o_ds, self.w_o.shape[-1])
            if self.w_o_ds is not None
            else decode_mm(ctx, o, self.w_o)
        )
        return pad_rows32(ctx.all_reduce(y))  # [1, 1, 32, D], rows 0 .. n - 1
