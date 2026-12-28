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
from models.experimental.glm53.tt.common import (
    DRAM,
    RM,
    TL,
    DecodeLinear,
    MatmulDecode,
    TPContext,
    MatmulDecodeDram,
    WeightLoader,
    decode_mm,
    row_tile_mem,
)

TILE = 32
KV_BLOCK = 64  # rows per page of the latent cache as fused_lightning_select_kv reads it
# Attention over the selected rows: flash_mqa_decode (DeepSeek V4.1's, ported to Wormhole; the default), ~45 us per
# layer faster than ttnn's flash_multi_latent_attention_decode (fp32 DEST, GLM_FLASH_MQA=0). Its bf16 DEST shrinks the
# attention output by ~1-3% vs HF (HF rel err ~3% vs ~2%); test_decoder_layer's |delta| ratio bound follows this flag.
FLASH_MQA = os.environ.get("GLM_FLASH_MQA", "1") not in ("0", "", "false")
# x @ w_qkv_a column-split over the stage (each chip its 1 / tp of [q_a | c | k_rope], all-gathered) instead of every
# chip reading the whole replicated weight inside qkv_decode; GLM_QKV_SPLIT=0 keeps the replicated form.
QKV_SPLIT = os.environ.get("GLM_QKV_SPLIT", "1") not in ("0", "", "false")
# With the split: qkv_decode also emits q per head as tiles (no tilize / slices before the absorb) and, on a layer
# with its own indexer, the indexer query of this chip's heads and the indexer key (LayerNorm + RoPE, written into the
# key cache) and head weights (copied to every core); GLM_QKV_FUSED=0 keeps those as separate ops.
QKV_FUSED = os.environ.get("GLM_QKV_FUSED", "1") not in ("0", "", "false")
# The fused indexer in qkv_decode gathers its query heads over the fabric itself, straight into the select op's
# per-core replicas (only this chip's heads cross chips: 1-2 KB). GLM_IDX_GATHER=0: all_gather + replicate ops instead.
IDX_GATHER = os.environ.get("GLM_IDX_GATHER", "1") not in ("0", "", "false")
# With the split, qkv_decode also computes this chip's projection columns itself from the RM row and gathers only the
# projection row over the fabric (704 B / 1408 B per chip at TP8 / TP4). GLM_QKV_INOP=0: split matmul + all_gather ops.
QKV_INOP = os.environ.get("GLM_QKV_INOP", "1") not in ("0", "", "false")
# GLM_IDX_SELECT_FUSED=1 instead runs the whole indexer inside fused_lightning_select_kv: the query of all heads on
# every chip from the whole wq_b (nothing gathered, but 4-8x the wq_b DRAM reads: slower), the key, the head weights,
# the score and the selection, in one op.
IDX_SELECT_FUSED = os.environ.get("GLM_IDX_SELECT_FUSED", "0") not in ("0", "", "false")
# its matmul's fidelity (GLM_QKV_SPLIT_FIDELITY: hifi4 / hifi2 / lofi)
QKV_SPLIT_CKC = lambda ctx: getattr(ctx, os.environ.get("GLM_QKV_SPLIT_FIDELITY", "hifi4"))
# kv_b_proj's absorbed key / value halves (W_uk, W_uv) in bfloat8_b: ~10 + 13 us faster per layer than bf16
# (both matmuls read their weight once per step); GLM_ABSORB_BF8=0 keeps bf16.
ABSORB_BF8 = os.environ.get("GLM_ABSORB_BF8", "1") not in ("0", "", "false")
# The attention projection weights' dtype (q_b, W_uk / W_uv, o_proj, the indexer's wq_b): GLM_ATTN_WDT=bf4 (bfloat4_b,
# half the DRAM reads of bf8) / bf8 / bf16; GLM_ATTN_WDT_<QKV_A|Q_B|UK|UV|O|IDX> overrides one weight's. qkv_a stays
# bf8 by default: in bf4 alone it takes the layer's HF rel err from ~2.5% to ~19% (the others: 2.5-3.5% each).
_DTS = {"bf4": ttnn.bfloat4_b, "bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}
W_DT_DEFAULT = os.environ.get("GLM_ATTN_WDT", "bf4")
_W_DT_OWN = {"QKV_A": "bf8"}
W_DT = lambda name: _DTS[os.environ.get(f"GLM_ATTN_WDT_{name}", _W_DT_OWN.get(name, W_DT_DEFAULT))]
# (the fused indexer reads wq_b with q_b's dtype: IDX follows Q_B unless set)
if "GLM_ATTN_WDT_IDX" not in os.environ and "GLM_ATTN_WDT_Q_B" in os.environ:
    os.environ["GLM_ATTN_WDT_IDX"] = os.environ["GLM_ATTN_WDT_Q_B"]
# GLM_ATTN_L1_W=1: o_proj and the grouped W_uv held resident in L1, WIDTH_SHARDED as matmul_decode lays them out
# (MatmulDecode), instead of streamed from DRAM each step (DecodeLinear / decode_mm). The fused qkv_decode op's
# weights (qkv_a, q_b, W_uk, the indexer's wq_b) stay in DRAM. A profiling option: ~9 MB / layer / chip of L1 at TP8.
ATTN_L1_W = os.environ.get("GLM_ATTN_L1_W", "0") not in ("0", "", "false")
FLASH_MQA_K_CHUNK = 64
# GLM_FLASH_MQA_RM_KV=0: the verify step tilizes the selected rows in an op of its own before flash_mqa_decode
FLASH_MQA_RM_KV = os.environ.get("GLM_FLASH_MQA_RM_KV", "1") not in ("0", "", "false")
FLASH_MQA_S_BLOCKS = 8
# The verify step's flash_mqa_decode runs its tokens x S-blocks over the whole grid (at most 32 S-blocks a token), and a
# layer that shares an indexer reads the picked rows straight from its KV cache. GLM53_MQA_PICKS=0: gathers them first.
MQA_PICKS = os.environ.get("GLM53_MQA_PICKS", "1") not in ("0", "", "false")
# the verify step's qkv_decode fetches a shared layer's picked kv rows into L1 for flash_mqa_decode (needs MQA_PICKS)
MQA_AHEAD = os.environ.get("GLM53_MQA_AHEAD", "1") not in ("0", "", "false")
VERIFY_S_BLOCKS = int(os.environ.get("GLM53_VERIFY_S_BLOCKS", "32"))  # per token, where the grid holds them
# The verify step's all-reduce: links, and packets of one 32x32 tile (what a reducer core adds in one operation).
ALL_REDUCE_LINKS = int(os.environ.get("GLM53_ATTN_AR_LINKS", "4"))
ALL_REDUCE_PACKET = 2048
# the verify step's W_uv, o_proj and all-reduce in flash_mqa_decode's program (prefetched weights)
MERGED_OUT = os.environ.get("GLM53_MERGED_OUT", "1") not in ("0", "", "false")
# The verify step's shared layers gather the rows their indexer layer picked (its select leaves the picks in L1, 16 KB a
# core at 2 tokens) instead of scoring and selecting the same keys again. GLM53_REUSE_PICKS=0: every layer selects.
REUSE_PICKS = os.environ.get("GLM53_REUSE_PICKS", "1") not in ("0", "", "false")
# The value up-projection as one wide matmul (flash_mqa path): o_lat [h rows, kv_lora] @ [kv_lora, h * v] (every head's
# W_uv side by side) on 64 cores, then each row keeps its own head's columns and the rows are summed into the [1, h * v]
# row o_proj reads (~19 vs ~40 us for the batched per-head matmul on 8 cores and its permutes / reshape, TP8).
UV_GROUPED = os.environ.get("GLM_UV_GROUPED", "1") not in ("0", "", "false")
# The MLA absorb inside mla.qkv_decode (flash_mqa path): it gathers every head's q_nope on-chip, computes q_lat =
# q_nope_h @ W_uk_h on the whole grid and writes the MQA query [1, 1, h, kv_lora + rope] flash_mqa reads, instead of
# the batched per-head absorb matmul on 8 cores, its concat and its permute.
QKV_ABSORB = os.environ.get("GLM_QKV_ABSORB", "1") not in ("0", "", "false")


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


def idx_rope_row_angles(cfg, tp: int, angles: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """cos / sin [..., hl * di] for RoPE on a row of a chip's hl = index_n_heads / tp indexer heads, from ``angles``
    [..., rope]; None when the stage does not split the indexer by heads (see GLM53MLADecode.idx_q_split)."""
    hi, di, rope = cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim
    if not (QKV_SPLIT and tp > 1 and hi % tp == 0):
        return None
    hl = hi // tp
    lead = angles.shape[:-1]
    ones, zeros = torch.ones(*lead, di - rope), torch.zeros(*lead, di - rope)
    cos = torch.cat([angles.cos(), ones], -1).repeat(*([1] * len(lead)), hl)
    sin = torch.cat([angles.sin(), zeros], -1).repeat(*([1] * len(lead)), hl)
    return cos, sin


class CacheSlots:
    """Several conversations in a stage's caches: ``slots`` equal runs of ``max_seq`` rows, conversation ``s``'s
    position ``p`` at cache row ``s * max_seq + p``. A step names its slot in its packet (``PACKET_SLOT``); positions (RoPE, key
    counts, picks) stay the conversation's own, and only the cache writes' row and the reads' page table move."""

    PACKET_SLOT = 31  # the packet's last int32

    def __init__(self, ctx: TPContext, max_seq: int, slots: int):
        assert slots >= 1 and max_seq % KV_BLOCK == 0 and slots * max_seq < 1 << 24, (slots, max_seq)
        self.max_seq, self.blocks = max_seq, slots * max_seq // KV_BLOCK
        # fp32 (exact below 2^24; bf16 is not past 256 blocks)
        self.iota = ctx.upload(torch.arange(self.blocks, dtype=torch.float32).reshape(1, -1), ttnn.float32, TL)

    def of_packet(self, pkt: ttnn.Tensor, pos_f: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """On device (trace-safe): the packet's slot and the step's position (fp32 TILE [1, 1, 1, 1]) -> ``(row,
        page_table)``: the position's cache row, [1] int32 RM, and the slot's page table, [1, blocks] int32 RM. The
        table is as long as the whole cache's (``qkv_decode`` takes the block size from the two lengths); its entries
        past the slot's own blocks are never read."""
        s = self.PACKET_SLOT
        slot = ttnn.slice(pkt, (0, 0, 0, s), (1, 1, 1, s + 1), memory_config=DRAM)
        slot_f = ttnn.typecast(ttnn.to_layout(slot, TL), ttnn.float32)
        i32 = lambda v: ttnn.to_layout(ttnn.typecast(v, ttnn.int32), RM, memory_config=DRAM)
        row = i32(ttnn.add(ttnn.multiply(slot_f, float(self.max_seq)), pos_f))
        first = ttnn.reshape(ttnn.multiply(slot_f, float(self.max_seq // KV_BLOCK)), (1, 1))
        table = i32(ttnn.clamp(ttnn.add(self.iota, first), max=float(self.blocks - 1)))
        return ttnn.reshape(row, (1,)), table


@dataclass
class DecodeStep:
    """One decode step's position inputs, uploaded once and shared by every layer of the stage."""

    pos: ttnn.Tensor  # [1] int32: the token's position
    num_keys: ttnn.Tensor  # [1] int32: pos + 1 (selectable tokens)
    valid: ttnn.Tensor  # [1] uint32: pos + 1
    attend_last: ttnn.Tensor  # [1] int32: min(pos, index_topk - 1), the last selected row
    cos_row: ttnn.Tensor  # [32, rope] bf16 TILE, row 0 the angles (qkv_decode)
    sin_row: ttnn.Tensor
    cos_vec: ttnn.Tensor  # [1, 1, 1, rope] bf16 TILE, broadcast over the indexer's head rows
    sin_vec: ttnn.Tensor
    lengths: ttnn.Tensor  # [1, 1, 1, 2] int32 RM: [pos + 1, 0], flash_mqa_decode's valid rows (clamped to index_topk)
    # The indexer query's RoPE as a row of this chip's heads (the head-split indexer): [1, 1, 1, hl * di] bf16 TILE, each
    # head's first rope columns the angles, the rest cos 1 / sin 0. None where the stage does not split the indexer.
    idx_cos_row: Optional[ttnn.Tensor] = None
    idx_sin_row: Optional[ttnn.Tensor] = None
    # Several conversations in the caches (CacheSlots): the token's cache row, [1] int32, and its conversation's page
    # table, [1, blocks] int32. None: the row is pos and the layers' own (identity) tables hold.
    row: Optional[ttnn.Tensor] = None
    page_table: Optional[ttnn.Tensor] = None

    @property
    def cache_row(self) -> ttnn.Tensor:
        return self.pos if self.row is None else self.row

    @classmethod
    def make(cls, ctx: TPContext, cfg, pos: int) -> "DecodeStep":
        ang = rope_angles(cfg, pos)
        cos, sin = ang.cos(), ang.sin()
        idx = idx_rope_row_angles(cfg, ctx.tp, ang)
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
            **(
                {}
                if idx is None
                else dict(
                    idx_cos_row=ctx.upload(idx[0].reshape(1, 1, 1, -1)),
                    idx_sin_row=ctx.upload(idx[1].reshape(1, 1, 1, -1)),
                )
            ),
        )

    @staticmethod
    def rope_tables(ctx: TPContext, cfg, max_seq: int) -> tuple:
        """cos / sin of every position, bf16 ROW_MAJOR [max_seq, rope], and (head-split indexer) the indexer query's
        row-form cos / sin [max_seq, hl * di]: the tables ``from_packet`` looks a step up in."""
        ang = torch.stack([rope_angles(cfg, p) for p in range(max_seq)])
        tables = (ctx.upload(ang.cos(), ttnn.bfloat16, RM), ctx.upload(ang.sin(), ttnn.bfloat16, RM))
        idx = idx_rope_row_angles(cfg, ctx.tp, ang)
        if idx is not None:
            tables += (ctx.upload(idx[0], ttnn.bfloat16, RM), ctx.upload(idx[1], ttnn.bfloat16, RM))
        return tables

    @classmethod
    def from_packet(
        cls, cfg, pkt: ttnn.Tensor, tables: tuple[ttnn.Tensor, ttnn.Tensor], slots: Optional[CacheSlots] = None
    ) -> "DecodeStep":
        """The step's inputs generated on device (trace-safe) from its packet, an int32 ROW_MAJOR [1, 1, 1, W] tensor
        holding the position in slot 1 (see ``model.PACKET``), and the RoPE ``tables``; with ``slots``, in the
        conversation slot the packet names."""
        pos_rm = ttnn.slice(pkt, (0, 0, 0, 1), (1, 1, 1, 2), memory_config=DRAM)  # int32 RM [1, 1, 1, 1]
        pos_f = ttnn.typecast(ttnn.to_layout(pos_rm, TL), ttnn.float32)  # exact below 2^24

        def index(x_f: ttnn.Tensor, dtype) -> ttnn.Tensor:  # fp32 TILE [1,1,1,1] -> dtype RM [1] (DRAM)
            return ttnn.reshape(ttnn.to_layout(ttnn.typecast(x_f, dtype), RM, memory_config=DRAM), (1,))

        pos_u = ttnn.reshape(ttnn.typecast(pos_rm, ttnn.uint32), (1, 1))
        rows = []
        for table in tables[:2]:
            e = ttnn.reshape(
                ttnn.embedding(pos_u, table, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, cfg.qk_rope_head_dim)
            )
            row = ttnn.to_layout(ttnn.pad(e, [(0, 0), (0, 0), (0, TILE - 1), (0, 0)], 0.0), TL, memory_config=DRAM)
            rows.append((row, ttnn.to_layout(e, TL, memory_config=DRAM)))
        nk = ttnn.add(pos_f, 1.0)
        nk_row = ttnn.reshape(ttnn.to_layout(ttnn.typecast(nk, ttnn.int32), RM, memory_config=DRAM), (1, 1, 1, 1))
        lengths = ttnn.pad(nk_row, [(0, 0), (0, 0), (0, 0), (0, 1)], 0)  # [pos + 1, 0]
        idx_rows = []
        for table in tables[2:]:  # the head-split indexer's row-form cos / sin: [1, 1, 1, hl * di] TILE
            e = ttnn.reshape(ttnn.embedding(pos_u, table, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, table.shape[-1]))
            idx_rows.append(ttnn.to_layout(e, TL, memory_config=DRAM))
        row, page_table = (None, None) if slots is None else slots.of_packet(pkt, pos_f)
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
            idx_cos_row=idx_rows[0] if idx_rows else None,
            idx_sin_row=idx_rows[1] if idx_rows else None,
            row=row,
            page_table=page_table,
        )


VERIFY_TOKENS = 2  # an MTP verify step: the bonus token and the draft


@dataclass
class VerifyStep:
    """A speculative verify step's position inputs: ``VERIFY_TOKENS`` consecutive tokens at ``pos .. pos + T - 1``
    (the bonus token and the MTP draft), each attending its own causal prefix (``GLM53MLADecode.forward_verify``)."""

    pos: ttnn.Tensor  # [1] int32: the first token's position
    cur_pos: ttnn.Tensor  # [T] int32: pos + t, each row's last selectable key
    num_keys: ttnn.Tensor  # [T] int32: pos + t + 1
    valid: ttnn.Tensor  # [1] uint32: pos + T, the last row's selectable keys
    cos_rows: ttnn.Tensor  # [32, rope] bf16 TILE, row t = position pos + t's angles (qkv_decode)
    sin_rows: ttnn.Tensor
    lengths: ttnn.Tensor  # [1, 1, 1, 2T] int32 RM: [pos + t + 1, 0] per token (flash_mqa token rows, clamped there)
    tokens: int = VERIFY_TOKENS
    row: Optional[ttnn.Tensor] = None  # as DecodeStep's: the first token's cache row (token t's at row + t)
    page_table: Optional[ttnn.Tensor] = None

    @property
    def cache_row(self) -> ttnn.Tensor:
        return self.pos if self.row is None else self.row

    @classmethod
    def make(cls, ctx: TPContext, cfg, pos: int, tokens: int = VERIFY_TOKENS) -> "VerifyStep":
        ang = torch.stack([rope_angles(cfg, pos + t) for t in range(tokens)])  # [T, rope]
        rows = lambda v: torch.nn.functional.pad(v, (0, 0, 0, TILE - tokens))
        i32 = lambda v: ctx.upload(torch.tensor(v, dtype=torch.int32), ttnn.int32, RM)
        return cls(
            pos=i32([pos]),
            cur_pos=i32([pos + t for t in range(tokens)]),
            num_keys=i32([pos + t + 1 for t in range(tokens)]),
            valid=ctx.upload(torch.tensor([pos + tokens], dtype=torch.int32), ttnn.uint32, RM),
            cos_rows=ctx.upload(rows(ang.cos())),
            sin_rows=ctx.upload(rows(ang.sin())),
            lengths=ctx.upload(
                torch.tensor([[[[v for t in range(tokens) for v in (pos + t + 1, 0)]]]], dtype=torch.int32),
                ttnn.int32,
                RM,
            ),
            tokens=tokens,
        )

    @classmethod
    def from_packet(
        cls,
        cfg,
        pkt: ttnn.Tensor,
        tables: tuple,
        tokens: int = VERIFY_TOKENS,
        slots: Optional[CacheSlots] = None,
    ) -> "VerifyStep":
        """``make``'s inputs generated on device (trace-safe) from the step's packet (the first token's position in
        slot 1, as ``DecodeStep.from_packet``) and ``DecodeStep.rope_tables``; with ``slots``, in the conversation slot
        the packet names."""
        pos_rm = ttnn.slice(pkt, (0, 0, 0, 1), (1, 1, 1, 2), memory_config=DRAM)  # int32 RM [1, 1, 1, 1]
        pos_f = ttnn.typecast(ttnn.to_layout(pos_rm, TL), ttnn.float32)  # exact below 2^24

        def scalar(k: int, dtype) -> ttnn.Tensor:  # pos + k as dtype RM [1, 1, 1, 1] (DRAM)
            v = pos_f if k == 0 else ttnn.add(pos_f, float(k))
            return ttnn.to_layout(ttnn.typecast(v, dtype), RM, memory_config=DRAM)

        def vector(ks, dtype) -> ttnn.Tensor:  # [pos + k for k in ks] as dtype RM [len(ks)]
            parts = [scalar(k, dtype) for k in ks]
            v = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=3, memory_config=DRAM)
            return ttnn.reshape(v, (len(ks),))

        cur_pos = vector(range(tokens), ttnn.int32)
        idx = ttnn.reshape(ttnn.typecast(cur_pos, ttnn.uint32), (1, tokens))
        rows = []
        for table in tables[:2]:  # row t = position pos + t's angles, padded to one [32, rope] tile
            e = ttnn.reshape(
                ttnn.embedding(idx, table, layout=RM, dtype=ttnn.bfloat16), (1, 1, tokens, cfg.qk_rope_head_dim)
            )
            rows.append(
                ttnn.to_layout(ttnn.pad(e, [(0, 0), (0, 0), (0, TILE - tokens), (0, 0)], 0.0), TL, memory_config=DRAM)
            )
        nk = [scalar(t + 1, ttnn.int32) for t in range(tokens)]  # [1, 1, 1, 1] each
        lengths = ttnn.concat(
            [ttnn.pad(n, [(0, 0), (0, 0), (0, 0), (0, 1)], 0) for n in nk], dim=3, memory_config=DRAM
        )  # [pos + t + 1, 0] per token
        row, page_table = (None, None) if slots is None else slots.of_packet(pkt, pos_f)
        return cls(
            pos=ttnn.reshape(pos_rm, (1,)),
            cur_pos=cur_pos,
            num_keys=vector(range(1, tokens + 1), ttnn.int32),
            valid=ttnn.reshape(scalar(tokens, ttnn.uint32), (1,)),
            cos_rows=rows[0],
            sin_rows=rows[1],
            lengths=lengths,
            tokens=tokens,
            row=row,
            page_table=page_table,
        )


def token_tile(t: int) -> ttnn.Tile:
    """The verify step's activation tile: one [T, 32] tile row holds all T tokens."""
    return ttnn.Tile([t, TILE])


class IndexerState:
    """What ``fused_lightning_select_kv`` reads of a ``full`` layer's indexer: its index-key cache (paged like the
    latent caches) and this step's query / head-weight replicas on every core.

    A ``full`` layer owns one and ``update``s it each step. A pipeline stage whose ``shared`` layers reuse a ``full``
    layer on an earlier stage holds a *mirror*: the earlier stage sends this step's ``flat`` row
    ``[k_idx (di) | w (hi) | q_idx (hi * di)]`` (bf16) along with the hidden state, and the mirror ``ingest``s it, so its
    key cache and replicas equal the source's bit for bit. ``export_row`` makes ``update`` build ``flat``.
    """

    def __init__(self, ctx: TPContext, cfg, max_seq: int, slots: int = 1):
        """``slots`` conversations of ``max_seq`` rows each (:class:`CacheSlots`)."""
        self.ctx = ctx
        blocks = slots * max_seq // KV_BLOCK
        hi, di = self.heads, self.dim = cfg.index_n_heads, cfg.index_head_dim
        self.width = di + hi + hi * di
        self.key_cache = ctx.upload(torch.zeros(blocks, 1, KV_BLOCK, di))  # TILE
        # the key write's: the identity, as the step gives it the cache row (the select reads through the slot's table)
        self.page_table = ctx.upload(torch.arange(blocks, dtype=torch.int32).reshape(1, -1), ttnn.int32, RM)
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
        self.all_cores = all_cores
        # the gathered query row, width-sharded for all_gather_for_matmul (16 cores x hi * di / 16)
        self.q_row_mem = ttnn.create_sharded_memory_config(
            (1, hi * di // 16),
            core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))}),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.w_replica_mem = replica((1, hi))
        self.key_write_mem = ttnn.create_sharded_memory_config(
            (TILE, di),
            core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
        # the fused path's head-weight replicas: qkv_decode writes each core's shard in place
        self.w_buf = ttnn.from_torch(
            torch.zeros(self.n_cores, 1, 1, hi),
            dtype=ttnn.bfloat16,
            layout=RM,
            device=ctx.device,
            memory_config=self.w_replica_mem,
            mesh_mapper=ctx.replicate(),
        )
        # the fused indexer-select's query replicas: the op writes every core's shard in place
        self.q_buf = ttnn.from_torch(
            torch.zeros(self.n_cores, hi, 1, di),
            dtype=ttnn.bfloat16,
            layout=RM,
            device=ctx.device,
            memory_config=self.q_replica_mem,
            mesh_mapper=ctx.replicate(),
        )
        self.q_replica = self.w_replica = None  # this step's
        # the verify step's (T tokens, the select op's Sq = T rows): [cores, 1, T, hi] / [cores, T * hi, 1, di],
        # written in place by the fused qkv_decode (see verify_buffers)
        self.w_buf_v = self.q_buf_v = None
        self.picks_v = None  # and the keys its select picked, [cores, 1, T, 4 + topk] uint32 (REUSE_PICKS)
        self.topk = cfg.index_topk
        self.export_row = False
        self.flat: Optional[ttnn.Tensor] = None  # this step's flat row (export_row only), bf16 RM [1,1,1,width] L1

    def verify_buffers(self, tokens: int) -> None:
        """The verify step's head-weight / query replicas (T rows each) and picks: one set per stage (``ctx``), which every
        indexer layer writes in turn. They are only read by the layer itself and the shared layers up to the next
        indexer layer (``claim_verify`` / ``check_verify``), and a set per layer (16 KB x T on every core) fills L1."""
        if self.w_buf_v is not None:
            return
        hi, di = self.heads, self.dim
        shared = self.ctx.__dict__.setdefault("verify_replicas", {})
        if tokens in shared:
            self.w_buf_v, self.q_buf_v, self.picks_v = shared[tokens]
            return

        def replica(shape, dtype=ttnn.bfloat16):
            mem = ttnn.create_sharded_memory_config(
                (shape[1] * shape[2], shape[3]),
                core_grid=self.all_cores,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            return ttnn.from_torch(
                torch.zeros(shape),
                dtype=dtype,
                layout=RM,
                device=self.ctx.device,
                memory_config=mem,
                mesh_mapper=self.ctx.replicate(),
            )

        self.w_buf_v = replica((self.n_cores, 1, tokens, hi))
        self.q_buf_v = replica((self.n_cores, tokens * hi, 1, di))
        if REUSE_PICKS:
            self.picks_v = replica((self.n_cores, 1, tokens, 4 + self.topk), ttnn.uint32)
        shared[tokens] = (self.w_buf_v, self.q_buf_v, self.picks_v)

    def claim_verify(self) -> None:
        """This state's layer is about to write the stage's verify replicas."""
        self.ctx.verify_replicas_owner = self

    def check_verify(self) -> None:
        """The stage's verify replicas still hold this state's step."""
        assert self.ctx.verify_replicas_owner is self, "another indexer layer overwrote the verify replicas"

    def update(self, k_row: ttnn.Tensor, w: ttnn.Tensor, q_idx: ttnn.Tensor, step: "DecodeStep") -> None:
        """k_row bf16 TILE [1,1,1,di] (the token's key, appended at ``pos``); w RM [1,1,1,hi]; q_idx RM [1,hi,1,di]."""
        hi, di = self.heads, self.dim
        ttnn.experimental.paged_update_cache(
            self.key_cache,
            ttnn.to_memory_config(k_row, self.key_write_mem),
            update_idxs_tensor=step.cache_row,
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

    def update_fused(self, q_idx: ttnn.Tensor) -> None:
        """The fused path: qkv_decode appended the key and filled ``w_buf``; q_idx the gathered query row
        [1, 1, 1, hi * di] RM DRAM -> one all_gather_for_matmul replica per core, viewed as [cores, hi, 1, di]."""
        hi, di = self.heads, self.dim
        self.w_replica = self.w_buf
        q = ttnn.to_memory_config(q_idx, self.q_row_mem)
        rep = ttnn.experimental.deepseek.all_gather_for_matmul(q, self.all_cores)
        ttnn.deallocate(q)
        self.q_replica = ttnn.experimental.view(rep, [self.n_cores, hi, 1, di])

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
    ``verify`` also builds the speculative verify step (``forward_verify``: the bonus token and the MTP draft in one
    pass, every activation in [2, 32] tiles); it keeps W_uv and o_proj as DRAM slabs for matmul_decode as well.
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
        verify: "bool | int" = False,
        slots: int = 1,
    ):
        """``slots``: the conversations the caches hold, ``max_seq`` rows each (:class:`CacheSlots`)."""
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
        self.n_qkv = ql + kvl + rope
        self.qkv_split = QKV_SPLIT and tp > 1
        qkv_a = lambda: torch.cat([a("q_a_proj.weight").t(), a("kv_a_proj_with_mqa.weight").t()], 1)
        # A layer with its own indexer also takes its key / head-weight projection x @ [wk | weights_proj] from the
        # split matmul: its columns follow [q_a | c | k_rope] (same input x, no extra pass over it).
        hi, di = cfg.index_n_heads, cfg.index_head_dim
        self.fold_kw = self.qkv_split and indexer_source is None
        w_scale = (hi**-0.5) * (di**-0.5)  # HF: weights_proj(x) * n_heads^-0.5, scores * head_dim^-0.5
        idx_kw = lambda: torch.cat([a("indexer.wk.weight").t(), a("indexer.weights_proj.weight").t() * w_scale], 1)
        if self.qkv_split:
            # each chip's [D, per] column slice, per = the columns / tp rounded up to whole tiles (zero columns after)
            cols = self.n_qkv + (di + hi if self.fold_kw else 0)
            self.qkv_per = -(-cols // (tp * TILE)) * TILE

            def qkv_a_split():
                w = torch.cat([qkv_a(), idx_kw()], 1) if self.fold_kw else qkv_a()
                return torch.cat([w, torch.zeros(w.shape[0], self.qkv_per * tp - cols)], 1)

            name = "attn.w_qkv_a_split_kw" if self.fold_kw else "attn.w_qkv_a_split"
            w_split = load(name, qkv_a_split, dtype=W_DT("QKV_A"), shard_dim=-1)
            # the projection inside qkv_decode reads the interleaved slice; the matmul op (kept for a mirror's export
            # step, which needs the gathered tiles) its DRAM-sharded copy
            self.qkv_inop = QKV_INOP and QKV_FUSED and not (indexer_source is None and IDX_SELECT_FUSED)
            self.w_qkv_a_split = w_split if self.qkv_inop else None
            self.qkv_a_mm = DecodeLinear(ctx, w_split, ckc=QKV_SPLIT_CKC(ctx), free_src=not self.qkv_inop)
            self.w_qkv_a = None
        else:
            self.qkv_inop = False
            self.w_qkv_a = load("attn.w_qkv_a", qkv_a, dtype=W_DT("QKV_A"))  # [D, q_lora + kv_lora + rope], replicated
        self.w_q_b = load(
            "attn.w_q_b",
            lambda: a("q_a_layernorm.weight")[:, None] * a("q_b_proj.weight").t(),
            dtype=W_DT("Q_B"),
            shard_dim=-1,
        )  # [q_lora, H * hd], heads split over the chips
        # [32, kv_lora], every row the weight: qkv_decode reads row t for token t (row 0 for one token)
        self.kv_gamma = load("attn.kv_gamma32", lambda: a("kv_a_layernorm.weight")[None].expand(TILE, kvl).contiguous())
        self.trans = load("attn.trans_mat", trans_mat)

        # ---- absorbed kv_b_proj: per head [k_nope rows (nope) | v rows (vd)] x kv_lora ----
        def kv_b():
            return a("kv_b_proj.weight").reshape(H, nope + vd, kvl)

        uk_dt, sfx = (W_DT("UK"), "_bf8") if ABSORB_BF8 else (ttnn.bfloat16, "")
        self.q_tiled = self.qkv_split and QKV_FUSED
        self.qkv_absorb = self.q_tiled and QKV_ABSORB and FLASH_MQA
        if self.qkv_absorb:
            self.w_uk_cat = load(
                f"attn.w_uk_cat{sfx}",
                lambda: kv_b()[:, :nope, :].permute(1, 0, 2).reshape(1, 1, nope, H * kvl),
                dtype=uk_dt,
                shard_dim=3,
            )  # [1, 1, nope, h * kvl] per chip: its heads' W_uk side by side, qkv_decode's absorb weight
        else:
            self.w_uk = load(
                f"attn.w_uk{sfx}", lambda: kv_b()[:, :nope, :][None], dtype=uk_dt, shard_dim=1
            )  # [1,H,nope,kvl]
        self.uv_grouped = UV_GROUPED and FLASH_MQA
        if self.uv_grouped:
            self.w_uv_cat = load(
                "attn.w_uv_cat_bf8",
                lambda: kv_b()[:, nope:, :].permute(2, 0, 1).reshape(1, 1, kvl, H * vd),
                dtype=W_DT("UV"),
                shard_dim=3,
            )  # [1, 1, kv_lora, h * vd] per chip: its heads' W_uv side by side
            h = self.heads
            keep = torch.zeros(1, 1, TILE, h * vd)  # the whole tile row: rows past h keep nothing
            for r in range(h):
                keep[0, 0, r, r * vd : (r + 1) * vd] = 1
            self.uv_keep = ctx.upload(keep)  # row r keeps head r's columns
            self.uv_l1 = MatmulDecode(ctx, self.w_uv_cat, resident=True) if ATTN_L1_W else None
        else:
            self.w_uv = load(
                f"attn.w_uv{sfx}", lambda: kv_b()[:, nope:, :].transpose(1, 2)[None], dtype=uk_dt, shard_dim=1
            )  # [1, H, kv_lora, vd]
        # the absorb on an 8 x 8 grid (bf8: 23 vs 35 us on the default grid; the value matmul is fastest on its default)
        self.absorb_grid = ttnn.CoreGrid(y=8, x=8) if ABSORB_BF8 else None
        self.w_o = load("attn.w_o", lambda: a("o_proj.weight").t(), dtype=W_DT("O"), shard_dim=0)  # [H*vd, D]
        # HiFi2 is exact for a bf8 weight, LoFi for a bf4 one (GLM_ATTN_O_FIDELITY overrides)
        o_fid = os.environ.get("GLM_ATTN_O_FIDELITY", "lofi" if self.w_o.dtype == ttnn.bfloat4_b else "hifi2")
        # the verify step's o_proj: matmul_decode on the [2, 32]-tile row, W_o as DRAM slabs (a copy: built before
        # DecodeLinear frees the interleaved weight)
        self.verify = verify
        self.prefetched = False  # init_prefetch: the verify step's projections come from L1, filled before it
        self.l1_qkv_a = self.l1_q_b = self.l1_uk = self.l1_uv = self.l1_o = None
        self.o_v = MatmulDecodeDram(ctx, self.w_o) if verify else None
        if ATTN_L1_W:
            self.o_mm = MatmulDecode(ctx, self.w_o, resident=True)
            ttnn.deallocate(self.w_o)  # the L1 copy is all the step reads
        else:
            self.o_mm = DecodeLinear(ctx, self.w_o, ckc=getattr(ctx, o_fid), free_src=True)

        # ---- caches (replicated: every chip attends the same latent rows) ----
        rows = slots * max_seq
        self.kv_cache = ctx.upload(torch.zeros(1, 1, rows, kvl + rope), ttnn.bfloat16, RM)
        self.kv_pool = ttnn.reshape(self.kv_cache, (rows // KV_BLOCK, 1, KV_BLOCK, kvl + rope))  # the same pages
        self.page_table = ctx.upload(torch.arange(rows // KV_BLOCK, dtype=torch.int32).reshape(1, -1), ttnn.int32, RM)
        self.selected = ctx.upload(torch.zeros(1, 1, self.topk, kvl + rope), ttnn.bfloat16, RM)

        # ---- DSA indexer ----
        if isinstance(indexer_source, GLM53MLADecode):
            indexer_source = indexer_source.idx_state
        self.indexer_source = indexer_source  # an IndexerState: the source layer's, or a mirror of it
        self.own_indexer = indexer_source is None
        if self.own_indexer:
            self.idx_heads, self.idx_dim = hi, di
            # The indexer query q_a @ wq_b: split by heads over the stage (hi / tp heads per chip, all-gathered after
            # their RoPE) when the stage splits the qkv projection; else every chip computes all hi heads.
            self.idx_q_split = self.qkv_split and hi % tp == 0
            idx_q = lambda: a("q_a_layernorm.weight")[:, None] * a("indexer.wq_b.weight").t()  # [q_lora, hi * di]
            if self.idx_q_split:
                self.w_idx_q = load("idx.wq_b", idx_q, dtype=W_DT("IDX"), shard_dim=-1)  # this chip's heads
            else:
                self.w_idx_q = load("idx.wq_b", idx_q, dtype=W_DT("IDX"))
            if not self.fold_kw:
                self.w_idx_kw = load("idx.wk_weights", idx_kw)  # [D, di + hi]
                self.idx_kw_mm = DecodeLinear(ctx, self.w_idx_kw, ckc=ctx.hifi4, free_src=True)
            # the indexer inside the select op: every chip computes all hi query heads from the whole wq_b
            self.idx_select_fused = self.fold_kw and IDX_SELECT_FUSED
            if self.idx_select_fused:
                self.w_idx_q_full = load("idx.wq_b_full", idx_q, dtype=W_DT("IDX"))  # [q_lora, hi * di]
            # the fused path reads w_idx_q itself (the DecodeLinear copy serves the unfused fallback)
            fuse_idx = self.fold_kw and self.idx_q_split and QKV_FUSED
            self.idx_q_mm = DecodeLinear(ctx, self.w_idx_q, ckc=ctx.hifi4, free_src=not fuse_idx)
            self.k_norm_w = load("idx.k_norm_w", lambda: a("indexer.k_norm.weight").reshape(1, 1, 1, -1))
            self.k_norm_b = load("idx.k_norm_b", lambda: a("indexer.k_norm.bias").reshape(1, 1, 1, -1))
            self.trans_idx = load("idx.trans_bd", lambda: torch.block_diag(*[trans_mat()] * (rope // TILE)))
            if self.idx_q_split:
                hl = hi // tp

                def rot_rows():  # per head: the rope pairs' rotation on its first rope columns, zero on the rest
                    head = torch.zeros(di, di)
                    head[:rope, :rope] = torch.block_diag(*[trans_mat()] * (rope // TILE))
                    return torch.block_diag(*[head] * hl)

                self.idx_rot_rows = load(f"idx.rot_rows{hl}", rot_rows)  # [hl * di, hl * di]
            self.idx_state = IndexerState(ctx, cfg, max_seq, slots)  # key cache + this step's query / weight replicas
            if fuse_idx or self.idx_select_fused:
                self.k_norm_wb = load(
                    "idx.k_norm_wb32",
                    lambda: torch.cat([a("indexer.k_norm.weight"), a("indexer.k_norm.bias")])[None]
                    .expand(TILE, 2 * di)
                    .contiguous(),
                )  # [32, 2 * di], every row [weight | bias] (row t serves token t of a verify step)
        # qkv_decode's per-head q outputs (zero padding rows, written in place each step)
        if self.qkv_absorb:
            self.q_mqa_buf = ctx.upload(torch.zeros(1, 1, self.heads, kvl + rope))  # the MQA query, padding rows 0
        elif self.q_tiled:
            self.q_nope_buf = ctx.upload(torch.zeros(1, self.heads, 1, nope))
            self.q_rope_buf = ctx.upload(torch.zeros(1, self.heads, 1, rope))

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
        # verify: False, True (VERIFY_TOKENS rows a step) or the step's token count
        self.verify_tokens = 0 if not verify else VERIFY_TOKENS if verify is True else int(verify)
        if verify:
            self._init_verify(self.verify_tokens)

    def _init_verify(self, tokens: int = VERIFY_TOKENS) -> None:
        """The verify step's weights and buffers (see forward_verify)."""
        ctx = self.ctx
        assert self.qkv_inop and self.qkv_absorb and self.uv_grouped, (
            "the verify step runs the default decode path: in-op qkv projection (GLM_QKV_INOP), in-op absorb "
            "(GLM_QKV_ABSORB), flash_mqa (GLM_FLASH_MQA) and the grouped W_uv (GLM_UV_GROUPED)"
        )
        assert tokens * self.heads <= 2 * TILE, "the MQA query holds every token's heads in at most two tile rows"
        if self.own_indexer:
            assert (
                self.idx_q_split and IDX_GATHER and not self.idx_select_fused
            ), "the verify step's own indexer is the fused qkv_decode one with its fabric query gather"
            self.idx_state.verify_buffers(tokens)
        else:  # the source's (a mirror's are filled by nothing yet: the verify step runs on one stage)
            self.indexer_source.verify_buffers(tokens)
        # the MQA query, row t * heads + h = token t's head h (padding rows 0): on one L1 core (read in one go), one
        # buffer for the stage's layers, as it lives from qkv_decode to flash_mqa_decode only
        queries = ctx.__dict__.setdefault("mqa_queries", {})
        shape = (1, 1, tokens * self.heads, self.kvl + self.rope)
        if shape not in queries:
            mem = ttnn.create_sharded_memory_config(
                (-(-shape[2] // TILE) * TILE, shape[3]),
                core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 4), ttnn.CoreCoord(0, 4))}),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            queries[shape] = ttnn.to_memory_config(ctx.upload(torch.zeros(shape)), mem)
        self.q_mqa_v = queries[shape]
        # token t's selected rows at [t * topk, (t + 1) * topk)
        self.selected_v = ctx.upload(torch.zeros(1, 1, tokens * self.topk, self.kvl + self.rope), ttnn.bfloat16, RM)
        # W_uv per head: o_lat [1, h, T, kv_lora] @ W_uv_h -> [1, h, T, vd] (block diagonal over the heads)
        self.uv_v = MatmulDecodeDram(ctx, self.w_uv_cat, batch=self.heads)

    def init_prefetch(self) -> None:
        """The verify step reads its projections from L1 slots (one set per stage, shared by its layers) that the MoE
        server's request of the layer before fills from DRAM while the MoE runs (``ServedMoE.prefetch``): that layer
        must run right before this one in every step. The qkv weights get a second DRAM copy, one shard per core."""
        from models.experimental.glm53.tt.decode import qkv_core_sharded as cs

        assert self.verify and not self.prefetched, "the prefetch serves the verify step's weights, once"
        ctx, idx = self.ctx, self.w_idx_q if self.own_indexer else None
        slots = ctx.__dict__.setdefault("attn_weight_slots", {})
        src, dst, orders = [], [], []

        def add(name, w, order, make):
            key = (name, tuple(w.shape), w.dtype)
            if key not in slots:
                slots[key] = make()
            src.append(w)
            dst.append(slots[key])
            orders.append(list(order or []))
            return slots[key]

        def add_qkv(name, arranged, dtype):
            parts, shard_w = arranged
            w, order = cs.prefetch_source(ctx, parts, shard_w, dtype)
            return add(name, w, order, lambda: cs.prefetch_slot(ctx, parts[0].shape[-2], shard_w, dtype))

        self.l1_qkv_a = add_qkv("qkv_a", cs.arrange_w_qkv_a_split(ctx, self.w_qkv_a_split), self.w_qkv_a_split.dtype)
        self.l1_q_b = add_qkv("q_b", cs.arrange_w_q_b(ctx, self.w_q_b, idx), self.w_q_b.dtype)
        self.l1_uk = add_qkv("uk", cs.arrange_w_uk(ctx, self.w_uk_cat), self.w_uk_cat.dtype)
        self.l1_uv = add("uv", self.uv_v.w, self.uv_v.order, self.uv_v.slot)
        self.l1_o = add("o", self.o_v.w, self.o_v.order, self.o_v.slot)
        self.prefetch_args = dict(prefetch_src=src, prefetch_dst=dst, prefetch_order=orders)
        self.prefetched = True

    # ---------------------------------------------------------------------------------------------------------------
    def input_mem(self) -> Optional[ttnn.MemoryConfig]:
        """Where the input norm should write the normed token as TILE for the split qkv matmul: its own 16-core row
        grid as one tile row (``row_tile_mem``; sharded_rmsnorm writes only onto its input's grid), which the matmul
        reshards L1 -> L1 into its activation spec -- no tilize. None: pass the ROW_MAJOR row."""
        return row_tile_mem(self.ctx, self.cfg.hidden_size) if self.qkv_split and not self.qkv_inop else None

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
        if self.fold_kw:  # [k | weights] from the split qkv projection's gathered tiles
            g, n = self._qkv_tiles, self.n_qkv
            k = ttnn.slice(g, (0, 0, 0, n), (1, 1, TILE, n + di), memory_config=DRAM)  # [1,1,32,di] TILE
            w = ttnn.to_layout(ttnn.slice(g, (0, 0, 0, n + di), (1, 1, 1, n + di + hi)), RM, memory_config=DRAM)
        else:
            kw = self.idx_kw_mm(x)  # [1,1,32,di+hi]
            k = ttnn.slice(kw, (0, 0, 0, 0), (1, 1, TILE, di))
            w = ttnn.to_layout(ttnn.slice(kw, (0, 0, 0, di), (1, 1, 1, di + hi)), RM)  # [1,1,1,hi]
        k = ttnn.layer_norm(k, epsilon=1e-6, weight=self.k_norm_w, bias=self.k_norm_b, compute_kernel_config=ctx.hifi4)
        k = self._rope_cols(k, step)  # row 0 the token's key
        k_row = ttnn.slice(k, (0, 0, 0, 0), (1, 1, 1, di))  # [1,1,1,di] TILE

        if self.qkv_split:
            q_a_tile = ttnn.slice(self._qkv_tiles, (0, 0, 0, 0), (1, 1, TILE, self.ql), memory_config=DRAM)
        else:
            q_a_tile = ttnn.to_layout(q_a, TL)  # [1,1,1(32),q_lora]
        q_idx = self.idx_q_mm(q_a_tile)  # [1,1,32,hl * di], row 0
        if self.idx_q_split:
            # RoPE on the row (each head's first rope columns), then every chip's heads gathered in head order
            hl = hi // ctx.tp
            cos_row, sin_row = step.idx_cos_row, step.idx_sin_row
            assert cos_row is not None, "the head-split indexer needs DecodeStep's idx_cos_row / idx_sin_row"
            assert cos_row.shape[-1] == hl * di
            rot = ttnn.matmul(q_idx, self.idx_rot_rows, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
            q_idx = ttnn.add(ttnn.multiply(q_idx, cos_row), ttnn.multiply(rot, sin_row))
            q_idx = ttnn.to_layout(ttnn.slice(q_idx, (0, 0, 0, 0), (1, 1, 1, hl * di)), RM, memory_config=DRAM)
            q_idx = ttnn.all_gather(
                q_idx, dim=3, cluster_axis=ctx.axis, topology=ttnn.Topology.Linear, memory_config=DRAM
            )  # [1,1,1,hi * di]
        else:
            q_idx = ttnn.reshape(ttnn.slice(q_idx, (0, 0, 0, 0), (1, 1, 1, hi * di)), (1, 1, hi, di))  # heads as rows
            q_idx = self._rope_cols(q_idx, step)
            q_idx = ttnn.to_layout(q_idx, RM)
        q_idx = ttnn.reshape(q_idx, (1, hi, 1, di))
        self.idx_state.update(k_row, w, q_idx, step)

    def _read_table(self, step) -> ttnn.Tensor:
        """The page table a step's cache reads go through: its conversation's, or the identity."""
        return self.page_table if step.page_table is None else step.page_table

    def _select(self, step: DecodeStep, fused_indexer: bool = False) -> ttnn.Tensor:
        """The top-``index_topk`` latent rows of this layer's cache under its indexer source's selection, TILE.
        ``fused_indexer``: the op first runs this layer's indexer itself from the gathered projection row (the query
        of all heads and the head weights into its replicas, the key into the key cache)."""
        s = self.idx_state if self.own_indexer else self.indexer_source
        extra = {}
        if fused_indexer:
            s.q_replica, s.w_replica = s.q_buf, s.w_buf  # written by the op, read by the shared layers after it
            extra = dict(
                indexer_qkv_row=self._qkv_tiles,
                indexer_wq_b=self.w_idx_q_full,
                indexer_k_norm=self.k_norm_wb,
                indexer_cos=step.cos_row,
                indexer_sin=step.sin_row,
                indexer_trans=self.trans,
                indexer_q_lora_rank=self.ql,
                indexer_key_col=self.n_qkv,
                indexer_rope_dim=self.rope,
                indexer_q_eps=self.eps,
                indexer_k_eps=1e-6,
            )
        assert s.q_replica is not None, "the indexer source layer has not run this step"
        ttnn.experimental.deepseek.fused_lightning_select_kv(
            s.q_replica,
            s.key_cache,
            s.w_replica,
            self.kv_pool,
            self._read_table(step),
            step.pos,
            self.topk,
            valid_length_tensor=step.valid,
            num_keys_tensor=step.num_keys,
            output_tensor=self.selected,
            **extra,
        )
        return ttnn.to_layout(self.selected, TL)  # [1, 1, topk, kv_lora + rope]

    def forward(self, x: ttnn.Tensor, step: DecodeStep, reduce: bool = True) -> ttnn.Tensor:
        """x the normed token: [1, 1, 32, D] bf16 TILE (row 0), or the [1, 1, 1, D] ROW_MAJOR row ``sharded_rmsnorm``
        writes -> attention output [1, 1, 32, D] TILE (row 0), all-reduced (``reduce``) or this chip's partial."""
        ctx, h = self.ctx, self.heads
        if x.layout == TL and x.memory_config().is_sharded():
            assert self.qkv_split, "a sharded TILE input is the split qkv matmul's activation (see input_mem)"
            x_row = None  # the split path reads only the gathered projection row
        elif x.layout == RM:
            x_row = x  # qkv_decode's input as is; the indexer (full layers only) takes it as a tile row
            # (in-op projection: only a mirror-export step, below, needs the tiles)
            need_tiles = (self.own_indexer or self.qkv_split) and not self.qkv_inop
            x = ttnn.to_layout(x, TL, memory_config=DRAM) if need_tiles else None
        else:
            x_row = ttnn.to_layout(ttnn.slice(x, (0, 0, 0, 0), (1, 1, 1, x.shape[-1])), RM)  # [1,1,1,D]
        export = self.own_indexer and self.idx_state.export_row
        # the projection and its row gather inside qkv_decode (not when this step's indexer row is exported to a
        # mirror: that reads the gathered tiles)
        inop = self.qkv_inop and x_row is not None and not export
        extra = {}
        if inop:
            qkv_in, w_in = x_row, self.w_qkv_a_split
            self._qkv_tiles = None
            extra.update(qkv_a_split=True, cluster_axis=ctx.axis)
        elif self.qkv_split:
            if x is None or not x.memory_config().is_sharded():  # the in-op layer's export step: its activation spec
                xt = ttnn.to_layout(x_row, TL, memory_config=DRAM) if x is None else x
                x = ttnn.to_memory_config(xt, row_tile_mem(ctx, self.cfg.hidden_size))
            # this chip's [q_a | c | k_rope (| k | weights)] columns, gathered on every chip as tiles (row 0 the token:
            # x's padding rows are zero), which qkv_decode and the indexer read without a layout change
            row = ttnn.all_gather(
                self.qkv_a_mm(x), dim=3, cluster_axis=ctx.axis, topology=ttnn.Topology.Linear, memory_config=DRAM
            )  # [1,1,32,per * tp] TILE
            self._qkv_tiles = row
            qkv_in, w_in = row, row
        else:
            qkv_in, w_in = x_row, self.w_qkv_a
        # the indexer inside the select op, or fused into qkv_decode (neither when this step's indexer row is exported
        # to a mirror)
        sel_fused = self.own_indexer and self.idx_select_fused and not export
        fused_idx = (
            self.own_indexer and self.q_tiled and self.idx_q_split and QKV_FUSED and not sel_fused and not export
        )
        if self.q_tiled:
            if self.qkv_absorb:
                extra.update(q_heads_tiled=True, q_nope_out=self.q_mqa_buf, w_uk=self.w_uk_cat)
            else:
                extra.update(q_heads_tiled=True, q_nope_out=self.q_nope_buf, q_rope_out=self.q_rope_buf)
        if fused_idx:
            s = self.idx_state
            extra.update(
                idx_wq_b=self.w_idx_q,
                idx_q_heads=self.idx_heads // ctx.tp,
                idx_head_dim=self.idx_dim,
                idx_k_norm=self.k_norm_wb,
                idx_key_cache=s.key_cache,
                idx_page_table=s.page_table,
                idx_w_out=s.w_buf,
                idx_w_heads=self.idx_heads,
                idx_k_eps=1e-6,
            )
            if IDX_GATHER:
                extra.update(idx_q_replica=s.q_buf, cluster_axis=ctx.axis)
        outs = ttnn.experimental.deepseek.mla.qkv_decode(
            qkv_in,
            w_in,
            self.w_q_b,
            self.kv_gamma,
            step.cos_row,
            step.sin_row,
            self.trans,
            self.kv_cache,
            step.cache_row,
            q_lora_rank=self.ql,
            kv_lora_rank=self.kvl,
            rope_dim=self.rope,
            num_heads=h,
            qk_head_dim=self.hd,
            epsilon=self.eps,
            precomputed_qkv_a=self.qkv_split and not inop,
            **extra,
        )
        q, q_a = outs[0], outs[1]
        if self.qkv_split:
            q_a = None  # the op leaves q_a unwritten: the indexer slices it from self._qkv_tiles
        if self.own_indexer and fused_idx and IDX_GATHER:
            s = self.idx_state  # every chip's query heads are in every core's replica; key and weights in place
            s.q_replica, s.w_replica = s.q_buf, s.w_buf
        elif self.own_indexer and fused_idx:
            # this chip's indexer heads (RoPE'd) gathered in head order; the key and head weights are already in place
            q_idx = ttnn.all_gather(
                outs[-1], dim=3, cluster_axis=ctx.axis, topology=ttnn.Topology.Linear, memory_config=DRAM
            )  # [1,1,1,hi * di]
            self.idx_state.update_fused(q_idx)
        elif self.own_indexer and not sel_fused:
            self._indexer(x, q_a, step)
        kv = self._select(step, fused_indexer=sel_fused)

        # absorb: q_lat = q_nope @ W_uk per head; q = [q_lat | q_rope]
        if self.qkv_absorb:
            q = outs[0]  # [1,1,h,kvl+rope] TILE, written by qkv_decode
        else:
            q = self._absorb(outs, q, h)
        return self._attend(q, kv, step, reduce)

    def _mqa_rows(self, s, t: int, s_blocks: int) -> Optional[ttnn.Tensor]:
        """The stage's L1 buffer for the rows a shared layer attends: on flash_mqa_decode's cores, whole rows of cores,
        below the first (which runs qkv_decode's fabric gather) where value_proj_decode's grid (all but the last row)
        leaves room. None past two tokens or where those do not fit."""
        ctx = self.ctx
        grid = ctx.device.compute_with_storage_grid_size()
        cores = t * (self.heads // 8) * s_blocks
        rows = cores // grid.x
        if t > 2 or cores % grid.x or rows >= grid.y:
            return None
        first = 1 if rows + 1 < grid.y else 0
        buffers = ctx.__dict__.setdefault("mqa_kv_rows", {})
        if (t, s_blocks) not in buffers:
            chunks = -(-self.topk // FLASH_MQA_K_CHUNK // s_blocks)
            shard = (chunks * FLASH_MQA_K_CHUNK, self.kvl + self.rope)
            mem = ttnn.create_sharded_memory_config(
                shard,
                core_grid=ttnn.CoreRangeSet(
                    {ttnn.CoreRange(ttnn.CoreCoord(0, first), ttnn.CoreCoord(grid.x - 1, first + rows - 1))}
                ),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            buffers[t, s_blocks] = ttnn.from_torch(
                torch.zeros(1, 1, cores * shard[0], shard[1], dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=TL,  # qkv_decode tilizes them as they land
                device=ctx.device,
                memory_config=mem,
                mesh_mapper=ctx.replicate(),
            )
        return buffers[t, s_blocks]

    def forward_verify(self, x: ttnn.Tensor, step: VerifyStep, reduce: bool = True) -> ttnn.Tensor:
        """A speculative verify step: T = ``step.tokens`` consecutive tokens (the bonus token and the MTP draft at
        ``pos``, ``pos + 1``) in one pass, as T single-token steps would give, every activation in one ``[T, 32]``
        tile row:

        1. ``qkv_decode(num_tokens=T)``: both tokens' projection, norms, RoPE (row t at ``pos + t``), latent rows and
           index keys written at ``pos + t``, the MQA query ``[1, 1, T * h, 576]`` (row t * h + j: token t's head j),
           the indexer's head weights / query of both tokens into the select op's ``Sq = T`` replicas.
        2. ``fused_lightning_select_kv`` with Sq = T: row t's top-k over keys ``<= pos + t`` into rows
           ``[t * topk, (t + 1) * topk)``. A shared layer gathers its source's picks there (``gather_picked_kv_rows``).
        3. ``flash_mqa_decode`` token rows (``num_rows = T``, S = T): each token over its own selected rows ->
           ``[1, h, T, kv_lora]`` in [T, 32] tiles.
        4. W_uv per head (batched matmul_decode) -> ``[1, h, T, vd]``, the ``[1, 1, T, h * vd]`` row (the same tiles),
           o_proj (matmul_decode), all-reduce.

        x: ``[1, 1, T, D]`` bf16 TILE in ``[T, 32]`` tiles (DRAM). Returns ``[1, 1, T, D]`` in ``[T, 32]`` tiles,
        all-reduced (``reduce``) or this chip's partial."""
        assert self.verify, "built without verify=True"
        ctx, h, t = self.ctx, self.heads, step.tokens
        assert tuple(x.shape)[-2:] == (t, self.cfg.hidden_size) and x.get_tile().tile_shape[0] == t
        extra = {}
        s = self.idx_state if self.own_indexer else self.indexer_source
        if self.own_indexer:
            s.claim_verify()
            extra = dict(
                idx_wq_b=self.w_idx_q,
                idx_q_heads=self.idx_heads // ctx.tp,
                idx_head_dim=self.idx_dim,
                idx_k_norm=self.k_norm_wb,
                idx_key_cache=s.key_cache,
                idx_page_table=s.page_table,
                idx_w_out=s.w_buf_v,
                idx_w_heads=self.idx_heads,
                idx_k_eps=1e-6,
                idx_q_replica=s.q_buf_v,
            )
        from_cache = MQA_PICKS and s.picks_v is not None and not self.own_indexer
        s_blocks = VERIFY_S_BLOCKS
        while s_blocks * t * (h // 8) > s.n_cores:
            s_blocks //= 2
        kv_rows = self._mqa_rows(s, t, s_blocks) if from_cache and MQA_AHEAD else None
        if kv_rows is not None:
            s.check_verify()
            extra.update(
                mqa_picks=s.picks_v, mqa_page_table=self._read_table(step), mqa_rows=kv_rows, mqa_s_blocks=s_blocks
            )
        ttnn.experimental.deepseek.mla.qkv_decode(
            x,
            self.l1_qkv_a if self.prefetched else self.w_qkv_a_split,
            self.l1_q_b if self.prefetched else self.w_q_b,
            self.kv_gamma,
            step.cos_rows,
            step.sin_rows,
            self.trans,
            self.kv_cache,
            step.cache_row,
            q_lora_rank=self.ql,
            kv_lora_rank=self.kvl,
            rope_dim=self.rope,
            num_heads=h,
            qk_head_dim=self.hd,
            epsilon=self.eps,
            qkv_a_split=True,
            cluster_axis=ctx.axis,
            q_heads_tiled=True,
            q_nope_out=self.q_mqa_v,
            w_uk=self.l1_uk if self.prefetched else self.w_uk_cat,
            num_tokens=t,
            **extra,
        )
        assert s.q_buf_v is not None, "the indexer source layer has not been built for verify"
        s.check_verify()
        if from_cache:
            pass  # flash_mqa_decode reads the picked rows itself
        elif s.picks_v is not None and not self.own_indexer:
            ttnn.experimental.deepseek.gather_picked_kv_rows(
                s.picks_v, self.kv_pool, self._read_table(step), self.selected_v, output_row_stride=self.topk
            )
        else:
            ttnn.experimental.deepseek.fused_lightning_select_kv(
                s.q_buf_v,
                s.key_cache,
                s.w_buf_v,
                self.kv_pool,
                self._read_table(step),
                step.cur_pos,
                self.topk,
                valid_length_tensor=step.valid,
                num_keys_tensor=step.num_keys,
                output_tensor=self.selected_v,
                output_row_stride=self.topk,
                picks_output=s.picks_v,
            )
        # [1, 1, T * topk, kv_lora + rope]: the select's ROW_MAJOR rows, which flash_mqa_decode tilizes as it reads them
        if from_cache:
            kv = self.kv_pool
        else:
            kv = self.selected_v if FLASH_MQA_RM_KV else ttnn.to_layout(self.selected_v, TL)
        merged = MERGED_OUT and self.prefetched and reduce and ctx.tp > 1 and t == 2 and h == 8
        if merged:
            out_kw = dict(
                w_uv=self.l1_uv,
                w_o=self.l1_o,
                cluster_axis=ctx.axis,
                num_links=ALL_REDUCE_LINKS,
                max_packet_bytes=ALL_REDUCE_PACKET,
            )
        else:
            out_kw = dict(memory_config=self.uv_v.a_mem(t))
        o_lat = ttnn.experimental.deepseek.flash_mqa_decode(
            self.q_mqa_v,
            kv,
            step.lengths,
            scale=self.scale,
            k_chunk_size=FLASH_MQA_K_CHUNK,
            num_s_blocks=s_blocks,
            head_dim_v=self.kvl,
            num_rows=t,
            **(dict(picks=s.picks_v, page_table=self._read_table(step), kv_rows=kv_rows) if from_cache else {}),
            compute_kernel_config=self.flash_mqa_ckc,
            **out_kw,
        )  # [1, h, T, kv_lora] in [T, 32] tiles, written as W_uv's A: [h * T, kv_lora] WIDTH_SHARDED in L1
        if not FLASH_MQA_RM_KV and not from_cache:
            ttnn.deallocate(kv)
        if merged:
            return o_lat  # already the step's output: all of step 4 ran behind the attention
        # per head o_lat[h] @ W_uv[h], folded to the token-major [T, h * vd] row and multicast to o_proj's cores
        o = self.uv_v(o_lat, output_core_grid=self.o_v.b_grid, w_l1=self.l1_uv)
        ttnn.deallocate(o_lat)
        out = self.o_v(o, w_l1=self.l1_o)  # partial [T, D], WIDTH_SHARDED on o_proj's cores
        ttnn.deallocate(o)
        if not reduce or ctx.tp == 1:
            return out
        # o_proj's [T, 32]-tile shards summed over the stage in place of layout: the same [T, D] WIDTH_SHARDED
        return ttnn.experimental.deepseek.width_sharded_all_reduce(
            out,
            cluster_axis=ctx.axis,
            num_links=ALL_REDUCE_LINKS,  # a ring where the fabric wraps along the axis
            max_packet_bytes=ALL_REDUCE_PACKET,
        )

    def _absorb(self, outs, q, h: int) -> ttnn.Tensor:
        ctx = self.ctx
        if self.q_tiled:
            q_nope, q_rope = outs[0], outs[2]  # [1,h,1(32),nope] / [1,h,1(32),rope] TILE
        else:
            q = ttnn.to_layout(ttnn.reshape(q, (1, h, 1, self.hd)), TL)  # [1,h,1(32),hd]
            q_nope = ttnn.slice(q, (0, 0, 0, 0), (1, h, 1, self.nope))
            q_rope = ttnn.slice(q, (0, 0, 0, self.nope), (1, h, 1, self.hd))
        q_lat = ttnn.matmul(
            q_nope,
            self.w_uk,
            compute_kernel_config=ctx.hifi4,
            memory_config=DRAM,
            **({"core_grid": self.absorb_grid} if self.absorb_grid else {}),
        )  # [1,h,1,kvl]
        return ttnn.permute(ttnn.concat([q_lat, q_rope], dim=-1), (0, 2, 1, 3))  # [1,1,h,kvl+rope]

    def _attend(self, q: ttnn.Tensor, kv: ttnn.Tensor, step: DecodeStep, reduce: bool) -> ttnn.Tensor:
        ctx, h = self.ctx, self.heads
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
            if self.uv_grouped:
                # every row against every head's W_uv; row r keeps head r's columns and the rows sum to the [1, h * vd]
                # row. Over the whole tile row (a view: its rows past h, which flash_mqa never writes, hold anything)
                # with where, not a multiply, so they drop out even as NaN, and the sum needs no padding fill.
                if self.uv_l1 is not None:
                    p = self.uv_l1(o_lat)  # [1,1,h,h*vd]
                else:
                    p = decode_mm(ctx, o_lat, self.w_uv_cat, ckc=ctx.hifi4)  # [1,1,h,h*vd]
                p = ttnn.reshape(p, ttnn.Shape([1, 1, TILE, p.shape[-1]]))
                o = ttnn.sum(ttnn.where(self.uv_keep, p, 0.0), dim=2, keepdim=True)  # [1,1,1,h*vd]
                out = self.o_mm(o)  # partial [1,1,1(32),D]
                return ctx.all_reduce(out) if reduce else out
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
