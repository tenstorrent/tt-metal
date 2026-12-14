# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill attention + indexer on an SP ring (milestone-2 bring-up version).

Stage layout: the stage's 8 chips form an (SP, 1) ring mesh. Tokens are sequence-sharded along mesh axis 0,
and every weight is replicated (SP8 x TP1). With 1 KV head, the only attention collectives are all-gathers
of the new latent rows (256/token) and pooled index keys (128 per 4 tokens).

Per chip, for its t contiguous tokens at global positions [p0, p0 + t):
  attention: rms(x) -> Q [128,256], latent [256] -> per-head rms*gain -> YaRN on the rope columns
             -> sparse_sdpa over the all-gathered latent, with per-token index lists (V = leading 192 columns)
             -> O-proj + residual = pre-FFN row
  indexer:   raw x @ Wk -> 4:1 learned-softmax pool -> gemma norm -> YaRN at the group's first position
             -> all-gather.  Query from the lookahead source (layer-2's pre-FFN, or x for layers 0/1)
             -> per-head gemma norm -> YaRN -> scores: max over heads, then max over the 4 keys of each
             16-token block -> + causal/forced mask -> topk_large_indices(128).
Bring-up simplifications, all marked BRINGUP:
  - block ids -> token ids (x16 + offset, causal tail) are expanded on host;
  - the latent stays bf16 (decode-exact E4M3 truncation lands with the KV hand-off);
  - the 4:1 pooling runs as small matmuls, not a dedicated op.
Channel order: the latent and Q heads are [V192 | rope64 interleaved pairs]; index keys/queries are rope-pairs
leading (decode's order; see weights.py).
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights
from models.demos.minimax_m4.reference.m4ref.fold import fold_rows
from models.demos.minimax_m4.reference.m4ref.model import rope_cos_sin

from .weights import index_perm, latent_perm

SENTINEL = 0xFFFFFFFF
FORCED = 1.0e30


def _rotate_pairs_matrix(rot: int) -> torch.Tensor:
    """R such that x @ R = [-x1, x0, -x3, x2, ...] (adjacent rope pairs)."""
    r = torch.zeros(rot, rot)
    i = torch.arange(0, rot, 2)
    r[i + 1, i] = -1.0
    r[i, i + 1] = 1.0
    return r


def rope_rows(a: torch.Tensor) -> torch.Tensor:
    """cos/sin [..., rot/2] -> [..., rot] in the device's adjacent-pair rope order (each frequency twice, in place)."""
    return a.repeat_interleave(2, -1)


def attention_host_weights(c, aw: dict, iw: dict) -> dict:
    """The bf16 [K, N] matrices the attention / indexer projections are converted from (bfloat8_b), in decode's
    column order and with decode's folds (shared m4ref.fold): Q / KV carry the attention-norm gain (fp32 multiply,
    one RNE to bf16), O and the indexer Q / K are unfolded. The bfp8 groups run along N, so equal inputs here mean
    bit-identical device weights on both sides (the contract test checks this function against m4ref.fold)."""
    perm = latent_perm(c.head_dim, c.rotary_dim)
    q = aw["q"].reshape(c.n_heads, c.head_dim, c.hidden)[:, perm].reshape(-1, c.hidden)
    kv = aw["kv"][perm]
    gain = aw["input_gain"]
    d, ip = c.idx_dim, index_perm(c.idx_dim, c.idx_rotary_dim)  # keys and queries in decode's channel order
    wq_idx = iw["query"].reshape(c.idx_heads, d, c.hidden)[:, ip].reshape(-1, c.hidden)
    return {
        "wq": fold_rows(q.T, gain),
        "wkv": fold_rows(kv.T, gain),
        "wo": aw["o"].T.contiguous().bfloat16(),
        "wk_idx": iw["key"][ip].T.contiguous().bfloat16(),
        "wq_idx": wq_idx.T.contiguous().bfloat16(),
    }


class M4PrefillAttention:
    def __init__(
        self,
        mesh_device,
        cfg: M4Config,
        weights: SyntheticM4Weights,
        layer: int,
        *,
        weight_dtype=ttnn.bfloat8_b,
        indexer_dtype=ttnn.bfloat8_b,
        sp_axis: int = 0,
        topology=ttnn.Topology.Ring,
        num_links: int = 1,
    ):
        self.mesh, self.cfg, self.layer = mesh_device, cfg, layer
        self.sp_axis, self.topology, self.num_links = sp_axis, topology, num_links
        self.sp = mesh_device.shape[sp_axis]
        assert mesh_device.shape[1 - sp_axis] == 1, "SPxTP1: the stage is an (SP, 1) ring"
        c = cfg
        rep = ttnn.ReplicateTensorToMesh(mesh_device)

        def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(
                t.contiguous(),
                device=mesh_device,
                dtype=dtype,
                layout=layout,
                mesh_mapper=rep,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        aw = weights.attention(layer)
        perm = latent_perm(c.head_dim, c.rotary_dim)
        hw = attention_host_weights(c, aw, weights.indexer(layer))
        self.wq = up(hw["wq"], weight_dtype)  # [H, 128*256]
        self.wkv = up(hw["wkv"], weight_dtype)  # [H, 256]
        self.wo = up(hw["wo"], weight_dtype)  # [128*192, H]
        self.q_gain = up(aw["q_gain"][perm].reshape(1, 1, -1, 32), layout=ttnn.ROW_MAJOR_LAYOUT)
        self.kv_gain = up(aw["kv_gain"][perm].reshape(1, 1, -1, 32), layout=ttnn.ROW_MAJOR_LAYOUT)
        self.rot = up(_rotate_pairs_matrix(c.rotary_dim))

        iw = weights.indexer(layer)
        r, d = c.pool_ratio, c.idx_dim
        ip = index_perm(d, c.idx_rotary_dim)  # keys and queries in decode's channel order; q.k unchanged
        self.wk_idx = up(hw["wk_idx"], indexer_dtype)  # [H, 128], raw residual input (no norm)
        self.wq_idx = up(hw["wq_idx"], indexer_dtype)  # [H, 16*128]
        self.pool_q = up((iw["pool_query"].float()[ip] * d**-0.5)[:, None], ttnn.float32)  # [128, 1]
        self.idx_k_gain = up((1 + iw["k_norm"].float()[ip]).reshape(1, 1, -1, 32), layout=ttnn.ROW_MAJOR_LAYOUT)
        self.idx_q_gain = up((1 + iw["q_norm"].float())[:, ip].reshape(1, c.idx_heads, 1, d))  # q_norm [16, 128]
        self.idx_rot = up(_rotate_pairs_matrix(c.idx_rotary_dim))
        self.eps = c.eps

    # ------------------------------------------------------------------ helpers
    def _shard_rows(self, t: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        """[sp, ...] host tensor -> one slice per SP device."""
        dims = (0, None) if self.sp_axis == 0 else (None, 0)
        return ttnn.from_torch(
            t.contiguous(),
            device=self.mesh,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, self.mesh.shape, dims=dims),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _rope(self, x, cos, sin, rot_mat, rot: int):
        """YaRN on the trailing `rot` columns (adjacent pairs): x*cos + (x@R)*sin."""
        width = x.shape[-1]
        start = [0] * (len(x.shape) - 1)
        end = list(x.shape)[:-1]
        x_pass = ttnn.slice(x, start + [0], end + [width - rot])
        x_rot = ttnn.slice(x, start + [width - rot], end + [width])
        rotated = ttnn.add(ttnn.multiply(x_rot, cos), ttnn.multiply(ttnn.matmul(x_rot, rot_mat), sin))
        return ttnn.concat([x_pass, rotated], dim=-1)

    def _gather(self, t, dim):
        return ttnn.all_gather(t, dim=dim, cluster_axis=self.sp_axis, num_links=self.num_links, topology=self.topology)

    def tables(self, total_tokens: int):
        """Per-device cos/sin for this chip's tokens and for its pooled-key anchors."""
        c, sp = self.cfg, self.sp
        t = total_tokens // sp
        pos = torch.arange(total_tokens)
        cos, sin = rope_cos_sin(c, c.rotary_dim, pos)  # [T, 32]
        cs = lambda a: rope_rows(a).reshape(sp, 1, t, -1)  # noqa: E731
        icos, isin = rope_cos_sin(c, c.idx_rotary_dim, pos)
        acos, asin = rope_cos_sin(c, c.idx_rotary_dim, pos[:: c.pool_ratio])  # group anchors = first position
        ga = lambda a: rope_rows(a).reshape(sp, 1, t // c.pool_ratio, -1)  # noqa: E731
        return {
            "cos": self._shard_rows(cs(cos)),
            "sin": self._shard_rows(cs(sin)),
            "icos": self._shard_rows(cs(icos)),
            "isin": self._shard_rows(cs(isin)),
            "acos": self._shard_rows(ga(acos)),
            "asin": self._shard_rows(ga(asin)),
        }

    def score_mask(self, total_tokens: int):
        """Additive mask on block scores: 0 historical-visible, +FORCED for block 0 and the current block,
        -inf otherwise (future, unwritten). Matches m4ref.select_blocks."""
        c, sp = self.cfg, self.sp
        nb = total_tokens // c.block
        cur = torch.arange(total_tokens) // c.block
        b = torch.arange(nb)
        m = torch.full((total_tokens, nb), -math.inf)
        m[(b[None] >= 1) & (b[None] < cur[:, None])] = 0.0
        m[:, 0] = FORCED
        m[torch.arange(total_tokens), cur] = FORCED
        return self._shard_rows(m.reshape(sp, 1, total_tokens // sp, nb))

    # ------------------------------------------------------------------ indexer
    def index_keys(self, x, tab):
        """x [1,1,t,H] (this chip) -> pooled, normed, roped keys gathered over SP [1,1,T/4,128] and raw keys."""
        keys, raw = self.pooled_keys(x, tab)
        return self._gather(keys, dim=2), raw

    def pooled_keys(self, x, tab):
        """x [1,1,t,H] (this chip) -> this chip's pooled, normed, roped keys [1,1,t/4,128] and raw keys."""
        c = self.cfg
        t = x.shape[2]
        raw = ttnn.linear(x, self.wk_idx, dtype=ttnn.float32)  # [1,1,t,128]
        g4 = ttnn.reshape(
            ttnn.to_layout(raw, ttnn.ROW_MAJOR_LAYOUT), (1, 1, t // c.pool_ratio, c.pool_ratio * c.idx_dim)
        )
        g4 = ttnn.to_layout(g4, ttnn.TILE_LAYOUT)
        d, gr = c.idx_dim, t // c.pool_ratio
        # Learned-query softmax over the 4 keys of each group, as width-1 columns (no width-4 tile padding).
        k = [ttnn.slice(g4, [0, 0, 0, i * d], [1, 1, gr, (i + 1) * d]) for i in range(c.pool_ratio)]
        logits = [ttnn.matmul(ki, self.pool_q) for ki in k]  # 4 x [1,1,G,1]
        m = logits[0]
        for li in logits[1:]:
            m = ttnn.maximum(m, li)
        e = [ttnn.exp(ttnn.subtract(li, m)) for li in logits]
        denom = e[0]
        for ei in e[1:]:
            denom = ttnn.add(denom, ei)
        pooled = None
        for ki, ei in zip(k, e):
            term = ttnn.multiply(ki, ttnn.divide(ei, denom))
            pooled = term if pooled is None else ttnn.add(pooled, term)
        pooled = ttnn.typecast(pooled, ttnn.bfloat16)  # [1,1,G,128]
        normed = ttnn.rms_norm(pooled, weight=self.idx_k_gain, epsilon=self.eps)
        keys = self._rope_lead(normed, tab["acos"], tab["asin"])
        return keys, raw

    def _rope_lead(self, x, cos, sin):
        """Index heads: rope = the LEADING idx_rotary_dim columns, adjacent pairs (index_perm)."""
        c = self.cfg
        rot = c.idx_rotary_dim
        start = [0] * (len(x.shape) - 1)
        end = list(x.shape)[:-1]
        x_rot = ttnn.slice(x, start + [0], end + [rot])
        x_pass = ttnn.slice(x, start + [rot], end + [x.shape[-1]])
        rotated = ttnn.add(ttnn.multiply(x_rot, cos), ttnn.multiply(ttnn.matmul(x_rot, self.idx_rot), sin))
        return ttnn.concat([rotated, x_pass], dim=-1)

    def index_select(self, src, keys, tab, mask):
        """src [1,1,t,H] query source -> block ids [1,1,t,128] uint32 (descending score, sentinel tail)."""
        c = self.cfg
        t = src.shape[2]
        q = ttnn.linear(src, self.wq_idx, dtype=ttnn.bfloat16)  # [1,1,t,2048]
        q = ttnn.permute(ttnn.reshape(q, (1, t, c.idx_heads, c.idx_dim)), (0, 2, 1, 3))  # [1,16,t,128]
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=self.eps), self.idx_q_gain)
        q = self._rope_lead(q, tab["icos"], tab["isin"])
        g = keys.shape[2]
        q2 = ttnn.reshape(q, (1, 1, c.idx_heads * t, c.idx_dim))
        scores = ttnn.matmul(q2, keys, transpose_b=True)  # [1,1,16t,G]
        scores = ttnn.reshape(scores, (1, c.idx_heads, t, g))
        scores = ttnn.max(scores, dim=1, keepdim=True)  # max over heads -> [1,1,t,G]
        scores = ttnn.multiply(scores, c.idx_dim**-0.5)
        # Max over the 4 pooled keys of each 16-token block: strided column slices (row-major), elementwise max.
        rm = ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT)
        kpb = c.block // c.pool_ratio
        cols = [ttnn.slice(rm, [0, 0, 0, i], [1, 1, t, g], [1, 1, 1, kpb]) for i in range(kpb)]
        blocks = cols[0]
        for col in cols[1:]:
            blocks = ttnn.maximum(blocks, col)  # [1,1,t,nb]
        blocks = ttnn.add(ttnn.to_layout(blocks, ttnn.TILE_LAYOUT), mask)
        blocks = ttnn.to_layout(blocks, ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.experimental.topk_large_indices(blocks, k=c.topk_blocks), blocks

    def expand_tokens(self, block_ids, total_tokens: int):
        """BRINGUP (host): block ids -> token ids, future tokens -> sentinel, sentinels to the tail."""
        c, sp = self.cfg, self.sp
        ids = (
            ttnn.to_torch(
                block_ids,
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    self.mesh, self.mesh.shape, dims=(0, 1) if self.sp_axis == 0 else (1, 0)
                ),
            ).to(torch.int64)
            & 0xFFFFFFFF
        )
        ids = ids.reshape(total_tokens, c.topk_blocks)
        valid = ids != SENTINEL
        tok = ids[..., None] * c.block + torch.arange(c.block)
        pos = torch.arange(total_tokens)[:, None, None]
        ok = valid[..., None] & (tok <= pos)
        tok = torch.where(ok, tok, torch.full_like(tok, SENTINEL)).reshape(total_tokens, -1)
        tok = tok.sort(dim=-1).values  # sentinel (max uint32) sorts last
        host_ids = ids.reshape(total_tokens, -1)
        # int64 0xFFFFFFFF -> int32 wraps to the same bits; ttnn reads them as uint32 (as test_sparse_sdpa does).
        dev = self._shard_rows(
            tok.reshape(sp, 1, total_tokens // sp, -1).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        return dev, host_ids

    # ------------------------------------------------------------------ forward
    def __call__(self, x, src, total_tokens: int, tab=None, mask=None):
        """x, src: [1,1,t,H] bf16 per chip (sequence shard). Single chunk from position 0 (BRINGUP).
        Returns pre-FFN [1,1,t,H], latent [1,1,T,256] (gathered), keys [1,1,T/4,128], raw keys, block ids (host)."""
        c = self.cfg
        t = x.shape[2]
        tab = tab or self.tables(total_tokens)
        mask = mask if mask is not None else self.score_mask(total_tokens)

        keys, raw = self.index_keys(x, tab)
        block_ids, block_scores = self.index_select(src, keys, tab, mask)
        tok_ids, host_block_ids = self.expand_tokens(block_ids, total_tokens)

        xn = ttnn.rms_norm(x, epsilon=self.eps)
        q = ttnn.linear(xn, self.wq, dtype=ttnn.bfloat16)  # [1,1,t,128*256]
        q = ttnn.permute(ttnn.reshape(q, (1, t, c.n_heads, c.head_dim)), (0, 2, 1, 3))  # [1,128,t,256]
        q = ttnn.rms_norm(q, weight=self.q_gain, epsilon=self.eps)
        q = self._rope(q, tab["cos"], tab["sin"], self.rot, c.rotary_dim)
        kv = ttnn.linear(xn, self.wkv, dtype=ttnn.bfloat16)  # [1,1,t,256]
        kv = ttnn.rms_norm(kv, weight=self.kv_gain, epsilon=self.eps)
        kv = self._rope(kv, tab["cos"], tab["sin"], self.rot, c.rotary_dim)
        kv_all = self._gather(kv, dim=2)  # [1,1,T,256]

        out = ttnn.transformer.sparse_sdpa(
            ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT),
            ttnn.to_layout(kv_all, ttnn.ROW_MAJOR_LAYOUT),
            tok_ids,
            v_dim=c.v_head_dim,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=c.head_dim**-0.5,
            k_chunk_size=128,
        )  # [1,128,t,192] row-major
        out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        out = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (1, 1, t, c.n_heads * c.v_head_dim))
        pre_ffn = ttnn.add(ttnn.linear(out, self.wo, dtype=ttnn.bfloat16), x)
        return {
            "pre_ffn": pre_ffn,
            "latent": kv_all,
            "keys": keys,
            "raw_keys": raw,
            "block_ids": host_block_ids,
            "block_scores": block_scores,
        }
