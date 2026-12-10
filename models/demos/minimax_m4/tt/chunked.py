# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 chunked prefill (milestone 3, step 1): one layer run chunk by chunk into persistent per-slot caches.

Layout (the DSA serving path's, see reports/03_runner_plan.md):
  * block-cyclic SP: chip c of a chunk starting at `start` holds positions start + c*cl + r (cl = C / sp), so over
    chunks it owns global blocks c, c+sp, ...;
  * latent cache  [users*layers, 1, max_seq/sp, 256]  fp8_e4m3 (or bf16) ROW_MAJOR, channel order [V192 | rope64];
  * key cache     [users*layers, 1, max_seq/(sp*4), 128] bfp8 TILE, the 4:1 pooled index keys (chunk_local cl/4);
  * both written per chip with update_padded_kv_cache, user-major slot = user * layers + layer.
Per chunk: indexed RoPE at absolute positions -> pooled keys written, key prefix gathered (slot slice + all_gather:
chip-major block-cyclic order) -> block scores (max over 16 heads, max over each block's 4 pooled keys) in physical
order, permuted to natural order -> causal/forced mask -> top-128 blocks -> natural token ids -> latent written,
latent prefix gathered -> sparse_sdpa with block-cyclic decoding -> O-proj + residual.

BRINGUP limits: chunk-aligned starts only (start % C == 0); the mask and the block->token expansion are built on the
host per chunk; the prefix gathers use slice + all_gather (high_bw_all_gather does not gather at TP1 on the LoudBox).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn
from models.demos.common.prefill.adapter import KvCaches
from m4ref.model import rope_cos_sin
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache

from .attention import FORCED, SENTINEL, M4PrefillAttention
from .layer import M4PrefillLayer


@dataclass
class M4Caches(KvCaches):
    """Engine-owned per-stage caches (one slot per (user, layer))."""

    latent: ttnn.Tensor
    keys: ttnn.Tensor
    num_users: int
    num_layers: int
    max_seq_len: int

    @property
    def latent_format(self):
        return (ttnn.transformer.SparseKVFormat.FP8_E4M3 if self.latent.dtype == ttnn.fp8_e4m3
                else ttnn.transformer.SparseKVFormat.BF16)


def allocate_m4_caches(mesh_device, cfg, *, num_users: int, num_layers: int, max_seq_len: int,
                       latent_dtype=ttnn.fp8_e4m3, sp_axis: int = 0) -> M4Caches:
    shape = tuple(mesh_device.shape)
    latent = init_kvpe_cache(cfg.head_dim, mesh_device, max_seq_len, shape, sp_axis, num_layers, num_users=num_users,
                             dtype=latent_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, tp_axis=1 - sp_axis,
                             bank_aligned=True)
    keys = init_kvpe_cache(cfg.idx_dim, mesh_device, max_seq_len // cfg.pool_ratio, shape, sp_axis, num_layers,
                           num_users=num_users, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, tp_axis=1 - sp_axis,
                           bank_aligned=True)
    return M4Caches(latent, keys, num_users, num_layers, max_seq_len)


class M4ChunkedAttention(M4PrefillAttention):
    def chunk_positions(self, start: int, chunk: int) -> torch.Tensor:
        """[sp, cl] absolute positions of each chip's rows (chunk-aligned start)."""
        cl = chunk // self.sp
        assert start % chunk == 0, "BRINGUP: chunk-aligned starts only"
        return start + torch.arange(self.sp)[:, None] * cl + torch.arange(cl)[None, :]

    def chunk_tables(self, pos: torch.Tensor):
        c, (sp, cl) = self.cfg, pos.shape
        flat = pos.reshape(-1)
        cs = lambda a, n: torch.cat((a, a), -1).reshape(sp, 1, n, -1)  # noqa: E731  split-half: same freq twice
        cos, sin = rope_cos_sin(c, c.rotary_dim, flat)
        icos, isin = rope_cos_sin(c, c.idx_rotary_dim, flat)
        acos, asin = rope_cos_sin(c, c.idx_rotary_dim, pos[:, :: c.pool_ratio].reshape(-1))
        ga = cl // c.pool_ratio
        return {
            "cos": self._shard_rows(cs(cos, cl)), "sin": self._shard_rows(cs(sin, cl)),
            "icos": self._shard_rows(cs(icos, cl)), "isin": self._shard_rows(cs(isin, cl)),
            "acos": self._shard_rows(cs(acos, ga)), "asin": self._shard_rows(cs(asin, ga)),
        }

    def chunk_mask(self, pos: torch.Tensor, nb: int):
        """Additive block mask in natural block order for each chip's rows (as score_mask, absolute positions)."""
        c, (sp, cl) = self.cfg, pos.shape
        p = pos.reshape(-1)
        cur = p // c.block
        b = torch.arange(nb)
        m = torch.full((p.shape[0], nb), -math.inf)
        m[(b[None] >= 1) & (b[None] < cur[:, None])] = 0.0
        m[:, 0] = FORCED
        m[torch.arange(p.shape[0]), cur] = FORCED
        return self._shard_rows(m.reshape(sp, 1, cl, nb))

    def _slot_prefix(self, cache, slot: int, rows_per_chip: int):
        """This slot's first rows_per_chip rows on every chip, gathered: [1,1,sp*rows,W] chip-major block-cyclic."""
        w = cache.shape[-1]
        part = ttnn.slice(cache, [slot, 0, 0, 0], [slot + 1, 1, rows_per_chip, w])
        return ttnn.all_gather(part, dim=2, cluster_axis=self.sp_axis, num_links=self.num_links,
                               topology=ttnn.Topology.Linear)

    def forward_chunk(self, x, src, caches: M4Caches, *, user: int, layer_slot: int, start: int, end: int):
        """x, src [1,1,cl,H] per chip (block-cyclic rows of the chunk [start, start + C)); end = start + real tokens.
        Writes this chunk's latent rows and pooled keys into slot (user, layer_slot) and returns the pre-FFN rows
        and the host block ids [C, 128] (natural order) for checks."""
        c, sp = self.cfg, self.sp
        cl = x.shape[2]
        C = cl * sp
        pos = self.chunk_positions(start, C)
        tab = self.chunk_tables(pos)
        nslab = start // C + 1
        populated = nslab * C
        L = caches.num_layers

        # --- indexer: write this chunk's pooled keys, gather the slot's key prefix, score, select.
        keys, _ = self.pooled_keys(x, tab)  # [1,1,cl/4,128] bf16
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            caches.keys, ttnn.typecast(keys, ttnn.bfloat8_b), slot_idx=user, layer_idx=layer_slot, num_layers=L,
            kv_actual_global=start // c.pool_ratio, cluster_axis=self.sp_axis,
            valid_global=-(-end // c.pool_ratio), tp_axis=1 - self.sp_axis,
        )
        kp = self._slot_prefix(caches.keys, user * L + layer_slot, nslab * cl // c.pool_ratio)  # [1,1,G,128]
        g = kp.shape[2]
        q = ttnn.linear(src, self.wq_idx, dtype=ttnn.bfloat16)  # [1,1,cl,2048]
        q = ttnn.permute(ttnn.reshape(q, (1, cl, c.idx_heads, c.idx_dim)), (0, 2, 1, 3))  # [1,16,cl,128]
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=self.eps), self.idx_q_gain)
        q = self._rope_lead(q, tab["icos"], tab["isin"])
        scores = ttnn.matmul(ttnn.reshape(q, (1, 1, c.idx_heads * cl, c.idx_dim)), kp, transpose_b=True)
        scores = ttnn.max(ttnn.reshape(scores, (1, c.idx_heads, cl, g)), dim=1, keepdim=True)  # [1,1,cl,G] physical
        scores = ttnn.multiply(scores, c.idx_dim**-0.5)
        rm = ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT)
        kpb = c.block // c.pool_ratio
        blocks = ttnn.slice(rm, [0, 0, 0, 0], [1, 1, cl, g], [1, 1, 1, kpb])
        for i in range(1, kpb):
            blocks = ttnn.maximum(blocks, ttnn.slice(rm, [0, 0, 0, i], [1, 1, cl, g], [1, 1, 1, kpb]))
        nb = g // kpb  # = populated / 16
        bpc = cl // c.block  # blocks per chip per slab
        # physical order [chip][slab][block] -> natural [slab][chip][block]
        blocks = ttnn.reshape(blocks, (cl, sp, nslab, bpc))
        blocks = ttnn.reshape(ttnn.permute(blocks, (0, 2, 1, 3)), (1, 1, cl, nb))
        blocks = ttnn.add(ttnn.to_layout(blocks, ttnn.TILE_LAYOUT), self.chunk_mask(pos, nb))
        block_ids = ttnn.experimental.topk_large_indices(ttnn.to_layout(blocks, ttnn.ROW_MAJOR_LAYOUT),
                                                         k=c.topk_blocks)
        tok_ids, host_block_ids = self._expand_chunk(block_ids, pos)

        # --- attention: write this chunk's latent rows, gather the slot's latent prefix, sparse attention.
        xn = ttnn.rms_norm(x, epsilon=self.eps)
        qa = ttnn.linear(xn, self.wq, dtype=ttnn.bfloat16)
        qa = ttnn.permute(ttnn.reshape(qa, (1, cl, c.n_heads, c.head_dim)), (0, 2, 1, 3))  # [1,128,cl,256]
        qa = ttnn.rms_norm(qa, weight=self.q_gain, epsilon=self.eps)
        qa = self._rope(qa, tab["cos"], tab["sin"], self.rot, c.rotary_dim)
        kv = ttnn.linear(xn, self.wkv, dtype=ttnn.bfloat16)  # [1,1,cl,256]
        kv = ttnn.rms_norm(kv, weight=self.kv_gain, epsilon=self.eps)
        kv = ttnn.to_layout(self._rope(kv, tab["cos"], tab["sin"], self.rot, c.rotary_dim), ttnn.ROW_MAJOR_LAYOUT)
        if caches.latent.dtype != ttnn.bfloat16:
            kv = ttnn.typecast(kv, caches.latent.dtype)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            caches.latent, kv, slot_idx=user, layer_idx=layer_slot, num_layers=L, kv_actual_global=start,
            cluster_axis=self.sp_axis, valid_global=end, tp_axis=1 - self.sp_axis,
        )
        kv_prefix = self._slot_prefix(caches.latent, user * L + layer_slot, nslab * cl)  # [1,1,populated,256]
        out = ttnn.transformer.sparse_sdpa(
            ttnn.to_layout(qa, ttnn.ROW_MAJOR_LAYOUT), kv_prefix, tok_ids, v_dim=c.v_head_dim,
            kv_format=caches.latent_format, scale=c.head_dim**-0.5, k_chunk_size=128,
            block_cyclic_sp_axis=self.sp_axis, block_cyclic_chunk_local=cl, block_cyclic_cache_tp_sharded=True,
        )  # [1,128,cl,192]
        out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        out = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (1, 1, cl, c.n_heads * c.v_head_dim))
        pre_ffn = ttnn.add(ttnn.linear(out, self.wo, dtype=ttnn.bfloat16), x)
        return {"pre_ffn": pre_ffn, "block_ids": host_block_ids}

    def _expand_chunk(self, block_ids, pos: torch.Tensor):
        """BRINGUP (host): natural block ids -> natural token ids (causal: tok <= p), sentinels to the tail."""
        c, (sp, cl) = self.cfg, pos.shape
        ids = ttnn.to_torch(block_ids, mesh_composer=ttnn.ConcatMesh2dToTensor(
            self.mesh, self.mesh.shape, dims=(0, 1) if self.sp_axis == 0 else (1, 0))).to(torch.int64) & 0xFFFFFFFF
        ids = ids.reshape(sp * cl, c.topk_blocks)
        valid = ids != SENTINEL
        tok = ids[..., None] * c.block + torch.arange(c.block)
        ok = valid[..., None] & (tok <= pos.reshape(-1)[:, None, None])
        tok = torch.where(ok, tok, torch.full_like(tok, SENTINEL)).reshape(sp * cl, -1).sort(dim=-1).values
        dev = self._shard_rows(tok.reshape(sp, 1, cl, -1).to(torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT)
        return dev, ids


class M4ChunkedLayer(M4PrefillLayer):
    """M4PrefillLayer with chunked attention; the FFN is chunk-local (EP sized for seq_len_per_chip = C / sp)."""

    def __init__(self, mesh_device, cfg, weights, layer, *, seq_len_per_chip, **kw):
        super().__init__(mesh_device, cfg, weights, layer, seq_len_per_chip=seq_len_per_chip, **kw)
        a = self.attn
        a.__class__ = M4ChunkedAttention  # same weights and state; adds the chunked forward

    def forward_chunk(self, x, src, caches: M4Caches, *, user: int, layer_slot: int, start: int, end: int):
        a = self.attn.forward_chunk(x, src, caches, user=user, layer_slot=layer_slot, start=start, end=end)
        h = a["pre_ffn"]
        n = ttnn.multiply(ttnn.rms_norm(h, epsilon=self.cfg.eps), self.ffn_gain)
        a["out"] = ttnn.add(self.ffn(n), h)
        return a
