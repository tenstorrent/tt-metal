# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 MLA + DSA decode attention, one layer on one ``1 x tp`` stage (``modeling_glm_moe_dsa.GlmMoeDsaAttention``).

One token per step (row 0 of ``x [1, 1, 32, D]``):

1. ``ttnn.experimental.deepseek.mla.qkv_decode`` (one program): ``[q_a | c | k_rope] = x @ w_qkv_a``; this chip's 16
   heads of ``q = rope(rms(q_a) * (q_a @ w_q_b))`` (``q_a_layernorm``'s weight folded into ``w_q_b``); and the token's
   latent row ``[rms(c) * kv_gamma | rope(k_rope)]`` written into the layer's ROW_MAJOR latent cache at ``pos``.
2. Absorb: ``q_lat = q_nope @ W_uk`` per head (``kv_b_proj``'s key rows), ``q = [q_lat | q_rope]`` (576 wide).
3. DSA select (``fused_lightning_select_kv``): the indexer scores every cached token,
   ``score_t = sum_h w_h relu(q_idx_h . k_idx_t)``, and gathers the top ``index_topk`` (2048) latent rows, ascending.
   ``full`` layers run their own indexer -- ``k_idx = rope(LayerNorm(x @ wk))`` appended to the layer's index-key cache,
   ``q_idx = rope(q_a @ wq_b)``, ``w = x @ weights_proj`` (both HF scales folded into ``weights_proj``); ``shared``
   layers pass their source layer's indexer query, weights and key cache, so the selection is the source's, gathered
   from this layer's own latent cache. Up to ``index_topk`` tokens every token is selected (dense attention).
4. Attention over the selected rows: ``flash_multi_latent_attention_decode`` with K = the 576-wide rows, V = their
   first 512 (the latent), ``scale = qk_head_dim ** -0.5``, bounded at ``min(pos, index_topk - 1)``.
5. Output: ``o = o_lat @ W_uv`` per head (``kv_b_proj``'s value rows), ``o_proj`` row parallel, one all-reduce.

The norms' scales: ``q_idx`` is built from the unnormalized ``q_a`` (``q_a_layernorm``'s weight folded into ``wq_b``),
so it is ``q_idx / rms(q_a)``; a positive per-token scale leaves the indexer's top-k unchanged.

RoPE rotates each interleaved pair in place (``trans_mat``). HF's ``apply_rotary_pos_emb_interleave`` returns the same
values de-interleaved; every consumer here (``q . k``, ``q_idx . k_idx``) sees the same order on both sides, so the
attention output is HF's. The caches hold the in-place order.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch

import ttnn
from models.experimental.glm53.tt.common import DRAM, RM, TL, DecodeLinear, TPContext, WeightLoader

TILE = 32
KV_BLOCK = 64  # rows per page of the latent cache as fused_lightning_select_kv reads it
# Attention over the selected rows: ttnn's flash_multi_latent_attention_decode (fp32 DEST), or with GLM_FLASH_MQA=1
# flash_mqa_decode (DeepSeek V4.1's, ported to Wormhole): ~45-48 us faster per layer, but its bf16 DEST shrinks the
# attention output by ~1-3% vs HF (test_decoder_layer's |delta| ratio bound fails marginally), so it is opt-in.
FLASH_MQA = os.environ.get("GLM_FLASH_MQA", "0") not in ("0", "", "false")
FLASH_MQA_K_CHUNK = 64
FLASH_MQA_S_BLOCKS = 8


def trans_mat() -> torch.Tensor:
    """``x @ R`` maps each pair (x_2p, x_2p+1) to (-x_2p+1, x_2p)."""
    r = torch.zeros(TILE, TILE)
    for p in range(TILE // 2):
        r[2 * p, 2 * p + 1] = 1.0
        r[2 * p + 1, 2 * p] = -1.0
    return r


def rope_angles(cfg, pos: int) -> torch.Tensor:
    """``[rope]`` angles of position ``pos``, each on both of its pair (HF's per-pair ``freqs``)."""
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.qk_rope_head_dim, 2).float() / cfg.qk_rope_head_dim))
    return (pos * inv_freq).repeat_interleave(2)


@dataclass
class DecodeStep:
    """One decode step's position inputs, uploaded once and shared by every layer of the stage."""

    pos: ttnn.Tensor  # [1] int32: the token's cache row
    num_keys: ttnn.Tensor  # [1] int32: pos + 1 (selectable tokens)
    valid: ttnn.Tensor  # [1] uint32: pos + 1
    attend_last: ttnn.Tensor  # [1] int32: min(pos, index_topk - 1), the last selected row
    cos_row: ttnn.Tensor  # [32, rope] bf16 TILE, row 0 the angles (qkv_decode)
    sin_row: ttnn.Tensor
    cos_vec: ttnn.Tensor  # [1, 1, 1, rope] bf16 TILE, broadcast over the indexer's head rows
    sin_vec: ttnn.Tensor
    lengths: ttnn.Tensor  # [1, 1, 1, 2] int32 RM: [pos + 1, 0], flash_mqa_decode's valid rows (clamped to index_topk)

    @classmethod
    def make(cls, ctx: TPContext, cfg, pos: int) -> "DecodeStep":
        ang = rope_angles(cfg, pos)
        cos, sin = ang.cos(), ang.sin()
        row = lambda v: torch.nn.functional.pad(v.reshape(1, 1, 1, -1), (0, 0, 0, TILE - 1))
        i32 = lambda v: ctx.upload(torch.tensor([v], dtype=torch.int32), ttnn.int32, RM)
        return cls(
            pos=i32(pos),
            num_keys=i32(pos + 1),
            valid=ctx.upload(torch.tensor([pos + 1], dtype=torch.int32), ttnn.uint32, RM),
            attend_last=i32(min(pos, cfg.index_topk - 1)),
            cos_row=ctx.upload(row(cos)),
            sin_row=ctx.upload(row(sin)),
            cos_vec=ctx.upload(cos.reshape(1, 1, 1, -1)),
            sin_vec=ctx.upload(sin.reshape(1, 1, 1, -1)),
            lengths=ctx.upload(torch.tensor([[[[pos + 1, 0]]]], dtype=torch.int32), ttnn.int32, RM),
        )

    @staticmethod
    def rope_tables(ctx: TPContext, cfg, max_seq: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """cos / sin of every position, bf16 ROW_MAJOR [max_seq, rope]: the tables ``from_packet`` looks a step up in."""
        ang = torch.stack([rope_angles(cfg, p) for p in range(max_seq)])
        return ctx.upload(ang.cos(), ttnn.bfloat16, RM), ctx.upload(ang.sin(), ttnn.bfloat16, RM)

    @classmethod
    def from_packet(cls, cfg, pkt: ttnn.Tensor, tables: tuple[ttnn.Tensor, ttnn.Tensor]) -> "DecodeStep":
        """The step's inputs generated on device (trace-safe) from its packet, an int32 ROW_MAJOR [1, 1, 1, W] tensor
        holding the position in slot 1 (see ``model.PACKET``), and the RoPE ``tables``."""
        pos_rm = ttnn.slice(pkt, (0, 0, 0, 1), (1, 1, 1, 2), memory_config=DRAM)  # int32 RM [1, 1, 1, 1]
        pos_f = ttnn.typecast(ttnn.to_layout(pos_rm, TL), ttnn.float32)  # exact below 2^24

        def index(x_f: ttnn.Tensor, dtype) -> ttnn.Tensor:  # fp32 TILE [1,1,1,1] -> dtype RM [1] (DRAM)
            return ttnn.reshape(ttnn.to_layout(ttnn.typecast(x_f, dtype), RM, memory_config=DRAM), (1,))

        pos_u = ttnn.reshape(ttnn.typecast(pos_rm, ttnn.uint32), (1, 1))
        rows = []
        for table in tables:
            e = ttnn.reshape(
                ttnn.embedding(pos_u, table, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, cfg.qk_rope_head_dim)
            )
            row = ttnn.to_layout(ttnn.pad(e, [(0, 0), (0, 0), (0, TILE - 1), (0, 0)], 0.0), TL, memory_config=DRAM)
            rows.append((row, ttnn.to_layout(e, TL, memory_config=DRAM)))
        nk = ttnn.add(pos_f, 1.0)
        nk_row = ttnn.reshape(ttnn.to_layout(ttnn.typecast(nk, ttnn.int32), RM, memory_config=DRAM), (1, 1, 1, 1))
        lengths = ttnn.pad(nk_row, [(0, 0), (0, 0), (0, 0), (0, 1)], 0)  # [pos + 1, 0]
        return cls(
            pos=ttnn.reshape(pos_rm, (1,)),
            num_keys=index(nk, ttnn.int32),
            valid=index(nk, ttnn.uint32),
            attend_last=index(ttnn.clamp(pos_f, max=float(cfg.index_topk - 1)), ttnn.int32),
            cos_row=rows[0][0],
            sin_row=rows[1][0],
            cos_vec=rows[0][1],
            sin_vec=rows[1][1],
            lengths=lengths,
        )


class IndexerState:
    """What ``fused_lightning_select_kv`` reads of a ``full`` layer's indexer: its index-key cache (paged like the
    latent caches) and this step's query / head-weight replicas on every core.

    A ``full`` layer owns one and ``update``s it each step. A pipeline stage whose ``shared`` layers reuse a ``full``
    layer on an earlier stage holds a *mirror*: the earlier stage sends this step's ``flat`` row
    ``[k_idx (di) | w (hi) | q_idx (hi * di)]`` (bf16) along with the hidden state, and the mirror ``ingest``s it, so its
    key cache and replicas equal the source's bit for bit. ``export_row`` makes ``update`` build ``flat``.
    """

    def __init__(self, ctx: TPContext, cfg, max_seq: int):
        self.ctx = ctx
        hi, di = self.heads, self.dim = cfg.index_n_heads, cfg.index_head_dim
        self.width = di + hi + hi * di
        self.key_cache = ctx.upload(torch.zeros(max_seq // KV_BLOCK, 1, KV_BLOCK, di))  # TILE
        self.page_table = ctx.upload(
            torch.arange(max_seq // KV_BLOCK, dtype=torch.int32).reshape(1, -1), ttnn.int32, RM
        )
        grid = ctx.device.compute_with_storage_grid_size()
        self.n_cores = grid.x * grid.y
        all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        replica = lambda shape: ttnn.create_sharded_memory_config(
            shape,
            core_grid=all_cores,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.q_replica_mem = replica((hi, di))
        self.w_replica_mem = replica((1, hi))
        self.key_write_mem = ttnn.create_sharded_memory_config(
            (TILE, di),
            core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
        self.q_replica = self.w_replica = None  # this step's
        self.export_row = False
        self.flat: Optional[ttnn.Tensor] = None  # this step's flat row (export_row only), bf16 RM [1,1,1,width] L1

    def update(self, k_row: ttnn.Tensor, w: ttnn.Tensor, q_idx: ttnn.Tensor, step: "DecodeStep") -> None:
        """k_row bf16 TILE [1,1,1,di] (the token's key, appended at ``pos``); w RM [1,1,1,hi]; q_idx RM [1,hi,1,di]."""
        hi, di = self.heads, self.dim
        ttnn.experimental.paged_update_cache(
            self.key_cache,
            ttnn.to_memory_config(k_row, self.key_write_mem),
            update_idxs_tensor=step.pos,
            page_table=self.page_table,
        )
        self.w_replica = ttnn.to_memory_config(ttnn.repeat(w, (self.n_cores, 1, 1, 1)), self.w_replica_mem)
        self.q_replica = ttnn.to_memory_config(ttnn.repeat(q_idx, (self.n_cores, 1, 1, 1)), self.q_replica_mem)
        if self.export_row:
            self.flat = ttnn.concat(
                [ttnn.to_layout(k_row, RM), w, ttnn.reshape(q_idx, (1, 1, 1, hi * di))],
                dim=3,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )

    def ingest(self, flat: ttnn.Tensor, step: "DecodeStep") -> None:
        """A mirror's step: ``flat`` as an earlier stage's ``update`` built it."""
        hi, di = self.heads, self.dim
        k_row = ttnn.to_layout(ttnn.slice(flat, (0, 0, 0, 0), (1, 1, 1, di)), TL)
        w = ttnn.slice(flat, (0, 0, 0, di), (1, 1, 1, di + hi))
        q_idx = ttnn.reshape(ttnn.slice(flat, (0, 0, 0, di + hi), (1, 1, 1, self.width)), (1, hi, 1, di))
        self.update(k_row, w, q_idx, step)


class GLM53MLADecode:
    """One GLM-5.3 attention layer's decode step on a ``1 x tp`` stage (``num_attention_heads / tp`` heads per chip).

    ``src`` is the layer's checkpoint access (:class:`~models.experimental.glm53.tt.weights.LayerSource`).
    ``indexer_source`` is the ``full`` layer whose selection a ``shared`` layer reuses (it must run earlier in the
    same step); ``None`` for a ``full`` layer, which runs its own indexer.
    """

    def __init__(
        self,
        ctx: TPContext,
        cfg,
        src,
        load: WeightLoader,
        *,
        max_seq: int,
        indexer_source: Optional["GLM53MLADecode | IndexerState"] = None,
    ):
        self.ctx, self.cfg = ctx, cfg
        tp = ctx.tp
        H = cfg.num_attention_heads
        assert H % tp == 0
        self.heads = H // tp
        self.ql, self.kvl, self.rope = cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_rope_head_dim
        self.nope, self.vd = cfg.qk_nope_head_dim, cfg.v_head_dim
        self.hd = self.nope + self.rope
        self.scale = self.hd**-0.5
        self.eps = cfg.rms_norm_eps
        self.topk = cfg.index_topk
        assert max_seq % KV_BLOCK == 0 and max_seq >= self.topk
        self.max_seq = max_seq
        a = lambda n: src[f"self_attn.{n}"].float()
        ql, kvl, rope, nope, vd = self.ql, self.kvl, self.rope, self.nope, self.vd

        # ---- qkv_decode weights ----
        self.w_qkv_a = load(
            "attn.w_qkv_a",
            lambda: torch.cat([a("q_a_proj.weight").t(), a("kv_a_proj_with_mqa.weight").t()], 1),
            dtype=ttnn.bfloat8_b,
        )  # [D, q_lora + kv_lora + rope], replicated
        self.w_q_b = load(
            "attn.w_q_b",
            lambda: a("q_a_layernorm.weight")[:, None] * a("q_b_proj.weight").t(),
            dtype=ttnn.bfloat8_b,
            shard_dim=-1,
        )  # [q_lora, H * hd], heads split over the chips
        gamma = torch.zeros(TILE, kvl)
        self.kv_gamma = load(
            "attn.kv_gamma", lambda: gamma.index_copy(0, torch.tensor([0]), a("kv_a_layernorm.weight")[None])
        )
        self.trans = load("attn.trans_mat", trans_mat)

        # ---- absorbed kv_b_proj: per head [k_nope rows (nope) | v rows (vd)] x kv_lora ----
        def kv_b():
            return a("kv_b_proj.weight").reshape(H, nope + vd, kvl)

        self.w_uk = load("attn.w_uk", lambda: kv_b()[:, :nope, :][None], shard_dim=1)  # [1, H, nope, kv_lora]
        self.w_uv = load("attn.w_uv", lambda: kv_b()[:, nope:, :].transpose(1, 2)[None], shard_dim=1)  # [1,H,kvl,vd]
        self.w_o = load("attn.w_o", lambda: a("o_proj.weight").t(), dtype=ttnn.bfloat8_b, shard_dim=0)  # [H*vd, D]
        self.o_mm = DecodeLinear(ctx, self.w_o, ckc=ctx.hifi2, free_src=True)  # bf8 weight: HiFi2 is exact for it

        # ---- caches (replicated: every chip attends the same latent rows) ----
        self.kv_cache = ctx.upload(torch.zeros(1, 1, max_seq, kvl + rope), ttnn.bfloat16, RM)
        self.kv_pool = ttnn.reshape(self.kv_cache, (max_seq // KV_BLOCK, 1, KV_BLOCK, kvl + rope))  # the same pages
        self.page_table = ctx.upload(
            torch.arange(max_seq // KV_BLOCK, dtype=torch.int32).reshape(1, -1), ttnn.int32, RM
        )
        self.selected = ctx.upload(torch.zeros(1, 1, self.topk, kvl + rope), ttnn.bfloat16, RM)

        # ---- DSA indexer ----
        if isinstance(indexer_source, GLM53MLADecode):
            indexer_source = indexer_source.idx_state
        self.indexer_source = indexer_source  # an IndexerState: the source layer's, or a mirror of it
        self.own_indexer = indexer_source is None
        if self.own_indexer:
            hi, di = cfg.index_n_heads, cfg.index_head_dim
            self.idx_heads, self.idx_dim = hi, di
            w_scale = (hi**-0.5) * (di**-0.5)  # HF: weights_proj(x) * n_heads^-0.5, scores * head_dim^-0.5

            self.w_idx_q = load(
                "idx.wq_b",
                lambda: a("q_a_layernorm.weight")[:, None] * a("indexer.wq_b.weight").t(),
                dtype=ttnn.bfloat8_b,
            )  # [q_lora, hi * di]
            self.w_idx_kw = load(
                "idx.wk_weights",
                lambda: torch.cat([a("indexer.wk.weight").t(), a("indexer.weights_proj.weight").t() * w_scale], 1),
            )  # [D, di + hi]
            self.idx_kw_mm = DecodeLinear(ctx, self.w_idx_kw, ckc=ctx.hifi4, free_src=True)
            self.idx_q_mm = DecodeLinear(ctx, self.w_idx_q, ckc=ctx.hifi4, free_src=True)
            self.k_norm_w = load("idx.k_norm_w", lambda: a("indexer.k_norm.weight").reshape(1, 1, 1, -1))
            self.k_norm_b = load("idx.k_norm_b", lambda: a("indexer.k_norm.bias").reshape(1, 1, 1, -1))
            self.trans_idx = load("idx.trans_bd", lambda: torch.block_diag(*[trans_mat()] * (rope // TILE)))
            self.idx_state = IndexerState(ctx, cfg, max_seq)  # key cache + this step's query / weight replicas

        # flash_mqa_decode keeps DEST in bf16 (fp32 accumulation unsupported); HiFi3 removes most of HiFi2's
        # truncation bias in Q @ K^T and P @ V for ~2 us (HiFi4 measures no better).
        self.flash_mqa_ckc = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        grid = ctx.device.compute_with_storage_grid_size()
        self.sdpa_program = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=0, k_chunk_size=32, exp_approx_mode=False
        )

    # ---------------------------------------------------------------------------------------------------------------
    def _rope_cols(self, x: ttnn.Tensor, step: DecodeStep) -> ttnn.Tensor:
        """RoPE on the first ``rope`` columns of every row of ``x [1, 1, R, di]`` TILE (the indexer's layout)."""
        r = ttnn.slice(x, (0, 0, 0, 0), (1, 1, x.shape[-2], self.rope))
        p = ttnn.slice(x, (0, 0, 0, self.rope), (1, 1, x.shape[-2], x.shape[-1]))
        rot = ttnn.matmul(r, self.trans_idx, compute_kernel_config=self.ctx.hifi4, memory_config=DRAM)
        r = ttnn.add(ttnn.multiply(r, step.cos_vec), ttnn.multiply(rot, step.sin_vec))
        return ttnn.concat([r, p], dim=-1)

    def _indexer(self, x: ttnn.Tensor, q_a: ttnn.Tensor, step: DecodeStep):
        """This step's indexer: appends the token's key to the key cache and leaves the query / head-weight replicas
        ``fused_lightning_select_kv`` reads in ``self.q_replica`` / ``self.w_replica``."""
        ctx, hi, di = self.ctx, self.idx_heads, self.idx_dim
        kw = self.idx_kw_mm(x)  # [1,1,32,di+hi]
        k = ttnn.slice(kw, (0, 0, 0, 0), (1, 1, TILE, di))
        k = ttnn.layer_norm(k, epsilon=1e-6, weight=self.k_norm_w, bias=self.k_norm_b, compute_kernel_config=ctx.hifi4)
        k = self._rope_cols(k, step)  # row 0 the token's key
        k_row = ttnn.slice(k, (0, 0, 0, 0), (1, 1, 1, di))  # [1,1,1,di] TILE

        w = ttnn.to_layout(ttnn.slice(kw, (0, 0, 0, di), (1, 1, 1, di + hi)), RM)  # [1,1,1,hi]

        q_a_tile = ttnn.to_layout(q_a, TL)  # [1,1,1(32),q_lora]
        q_idx = self.idx_q_mm(q_a_tile)
        q_idx = ttnn.reshape(ttnn.slice(q_idx, (0, 0, 0, 0), (1, 1, 1, hi * di)), (1, 1, hi, di))  # heads as rows
        q_idx = self._rope_cols(q_idx, step)
        q_idx = ttnn.reshape(ttnn.to_layout(q_idx, RM), (1, hi, 1, di))
        self.idx_state.update(k_row, w, q_idx, step)

    def _select(self, step: DecodeStep) -> ttnn.Tensor:
        """The top-``index_topk`` latent rows of this layer's cache under its indexer source's selection, TILE."""
        s = self.idx_state if self.own_indexer else self.indexer_source
        assert s.q_replica is not None, "the indexer source layer has not run this step"
        ttnn.experimental.deepseek.fused_lightning_select_kv(
            s.q_replica,
            s.key_cache,
            s.w_replica,
            self.kv_pool,
            self.page_table,
            step.pos,
            self.topk,
            valid_length_tensor=step.valid,
            num_keys_tensor=step.num_keys,
            output_tensor=self.selected,
        )
        return ttnn.to_layout(self.selected, TL)  # [1, 1, topk, kv_lora + rope]

    def forward(self, x: ttnn.Tensor, step: DecodeStep, reduce: bool = True) -> ttnn.Tensor:
        """x the normed token: [1, 1, 32, D] bf16 TILE (row 0), or the [1, 1, 1, D] ROW_MAJOR row ``sharded_rmsnorm``
        writes -> attention output [1, 1, 32, D] TILE (row 0), all-reduced (``reduce``) or this chip's partial."""
        ctx, h = self.ctx, self.heads
        if x.layout == RM:
            x_row = x  # qkv_decode's input as is; the indexer (full layers only) takes it as a tile row
            x = ttnn.to_layout(x, TL, memory_config=DRAM) if self.own_indexer else None
        else:
            x_row = ttnn.to_layout(ttnn.slice(x, (0, 0, 0, 0), (1, 1, 1, x.shape[-1])), RM)  # [1,1,1,D]
        q, q_a = ttnn.experimental.deepseek.mla.qkv_decode(
            x_row,
            self.w_qkv_a,
            self.w_q_b,
            self.kv_gamma,
            step.cos_row,
            step.sin_row,
            self.trans,
            self.kv_cache,
            step.pos,
            q_lora_rank=self.ql,
            kv_lora_rank=self.kvl,
            rope_dim=self.rope,
            num_heads=h,
            qk_head_dim=self.hd,
            epsilon=self.eps,
        )
        if self.own_indexer:
            self._indexer(x, q_a, step)
        kv = self._select(step)

        # absorb: q_lat = q_nope @ W_uk per head; q = [q_lat | q_rope]
        q = ttnn.to_layout(ttnn.reshape(q, (1, h, 1, self.hd)), TL)  # [1,h,1(32),hd]
        q_nope = ttnn.slice(q, (0, 0, 0, 0), (1, h, 1, self.nope))
        q_rope = ttnn.slice(q, (0, 0, 0, self.nope), (1, h, 1, self.hd))
        q_lat = ttnn.matmul(q_nope, self.w_uk, compute_kernel_config=ctx.hifi4, memory_config=DRAM)  # [1,h,1,kvl]
        q = ttnn.permute(ttnn.concat([q_lat, q_rope], dim=-1), (0, 2, 1, 3))  # [1,1,h,kvl+rope]

        if FLASH_MQA:
            # ttnn.experimental.deepseek.flash_mqa_decode (DeepSeek V4.1's MQA decode, ported to Wormhole): Q's heads
            # in [8, 32] tiles (no padding of the heads to 16 / 32), the selected rows split over
            # FLASH_MQA_S_BLOCKS cores per 8-head group with a tree merge; V = each row's first kv_lora columns.
            o_lat = ttnn.experimental.deepseek.flash_mqa_decode(
                q,  # [1,1,h,576] TILE: each 8-head group reads its rows of the tiles
                kv,
                step.lengths,
                scale=self.scale,
                k_chunk_size=FLASH_MQA_K_CHUNK,
                num_s_blocks=FLASH_MQA_S_BLOCKS,
                head_dim_v=self.kvl,
                memory_config=DRAM,
                compute_kernel_config=self.flash_mqa_ckc,
            )  # [1,1,h,kvl] TILE
            o_lat = ttnn.permute(o_lat, (0, 2, 1, 3))  # [1,h,1,kvl]
        else:
            o_lat = ttnn.transformer.flash_multi_latent_attention_decode(
                q,
                kv,
                head_dim_v=self.kvl,
                cur_pos_tensor=step.attend_last,
                scale=self.scale,
                program_config=self.sdpa_program,
                compute_kernel_config=ctx.hifi4,
                memory_config=DRAM,
            )  # [1,1,h,kvl]
            o_lat = ttnn.permute(ttnn.slice(o_lat, (0, 0, 0, 0), (1, 1, h, self.kvl)), (0, 2, 1, 3))  # [1,h,1,kvl]
        o = ttnn.matmul(o_lat, self.w_uv, compute_kernel_config=ctx.hifi4, memory_config=DRAM)  # [1,h,1,vd]
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, 1, h * self.vd))  # this chip's heads, row 0
        out = self.o_mm(o)  # partial [1,1,1(32),D]
        return ctx.all_reduce(out) if reduce else out
