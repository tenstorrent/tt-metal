# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse-attention indexer for the Qwen3.8-Flash-Next full-attention layers (prefill).

Reference: HF Qwen4ExpTextQSAIndexer. Each query keeps the budget // compress_ratio highest-scoring complete
key blocks it can see (blocks of compress_ratio tokens, aligned at position 0) plus its partial tail block.
At or below the budget every visible token is kept, so forward_prefill returns None and attention stays
plain causal, bit-identical to the dense path.

Prefill: the blocks are the same for every query (0..3, 4..7, ...), so the pooled block keys are computed
once and all [T, T / ratio] block scores come from one matmul (HF loops over the queries).

Layout: the indexer is small (2560 -> 640 projection), so its weights are replicated and every device
computes the mask of its own row's sequence; no CCL.

forward_prefill(x, cos, sin): x [1, 1, T, H] TILE -> additive mask [1, 1, T, T] (0 kept, -inf dropped) or None.

RoPE: the queries use the attention's tables (passed in), the pooled block keys and the decode queries are rotated
with the same tables (IndexerConfig.rope, the model's RopeTables), YaRN scaling included. Only head_dim / 2 of the
dims are rotated, so a RoPE change alters which blocks are selected, not just a constant factor.

Decode (after reset_state): forward_prefill also fills a cache of the raw token keys and of the pooled block keys;
forward_decode(x) then takes one new token, pools a block when the token completes it, scores the cached blocks and
returns one mask row over the cache positions (or None below the budget).
"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.rope import RopeTables

# The block scores decide the selection: keep them as exact as the matmul allows.
COMPUTE_HIFI4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)
# Dropped positions in the decode mask. SDPA decode returns zeros when a run of its 128-position k-chunks is all
# -inf (e.g. past the position when the cache is longer than the sequence, or long dropped spans), so the decode
# mask uses the most negative finite bf16, like the upstream sdpa_decode tests (finfo.min); exp still gives 0.
DECODE_MASKED = float(torch.finfo(torch.bfloat16).min)
# Block-key RoPE tables kept on device between prefills (one per prefill length / offset).
ROPE_CACHE_SIZE = 4


@dataclass(frozen=True)
class IndexerConfig:
    hidden: int
    n_heads: int  # query heads (4)
    head_dim: int  # 128
    budget: int  # tokens kept per query above the budget (2048)
    compress_ratio: int  # tokens per key block (4)
    rope: RopeTables  # the attention's tables (plain or YaRN), rotating the leading rope.dim (64) dims of each head
    eps: float

    @property
    def block_topk(self):
        return self.budget // self.compress_ratio

    @property
    def rope_dim(self):
        return self.rope.dim

    @classmethod
    def from_args(cls, args):
        text = args.hf_config.get_text_config()
        assert text.indexer_kv_heads == 1, "HF QSA requires a single indexer key head"
        return cls(
            hidden=args.dim,
            n_heads=text.indexer_n_heads,
            head_dim=text.indexer_head_dim,
            budget=text.indexer_budget,
            compress_ratio=text.indexer_compress_ratio,
            rope=args.rope_tables,
            eps=text.rms_norm_eps,
        )


class Qwen38QSAIndexer:
    def __init__(self, mesh, cfg: IndexerConfig, sd, cache_dir=None):
        """sd: one layer's indexer weights with HF names relative to `self_attn.indexer.`
        (index_qk_proj.weight [(n_heads + 1) * head_dim, H], q_layernorm.weight, k_layernorm.weight).
        cache_dir: device-weight cache directory, None to always convert from sd."""
        self.mesh = mesh
        self.cfg = cfg
        cache_dir = None if cache_dir is None else Path(cache_dir)

        def put(t, name):
            return ttnn.as_tensor(
                t.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                cache_file_name=None if cache_dir is None else str(cache_dir / name),
            )

        self.w_qk = put(sd["index_qk_proj.weight"].T, "index_qk_proj.weight.T")  # [H, (n_heads + 1) * head_dim]
        # Zero-centred RMSNorm: x * (1 + w).
        self.q_norm = put(sd["q_layernorm.weight"].float().add(1.0).reshape(1, 1, 1, -1), "q_layernorm.weight.plus1")
        self.k_norm = put(sd["k_layernorm.weight"].float().add(1.0).reshape(1, 1, 1, -1), "k_layernorm.weight.plus1")
        self._rope = OrderedDict()  # (start, stop, step) -> (cos, sin), see _rope_at
        self._masks = {}  # T -> (complete-block bias, complete-block 0/1, tail 0/1), see _host_masks
        # Decode state (reset_state): raw token keys [1, 1, S, head_dim] and pooled block keys
        # [1, 1, S / ratio, head_dim] of the sequence so far, and the next position. The caches are indexed from 0;
        # cache index i is at RoPE position rope_offset + i (see forward_prefill).
        self._key_cache = self._block_cache = None
        self._pos = 0
        self._rope_offset = 0

    def reset_state(self, max_seq_len):
        """New sequence with decode: allocate the key caches for up to max_seq_len tokens. Without it the indexer
        is prefill-only (no caches are kept)."""
        c = self.cfg
        align = c.compress_ratio * ttnn.TILE_SIZE
        S = -(-max_seq_len // align) * align

        def zeros(rows):
            return ttnn.from_torch(
                torch.zeros(1, 1, rows, c.head_dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

        self._key_cache = zeros(S)
        self._block_cache = zeros(S // c.compress_ratio)
        self._max_seq_len = max_seq_len  # the sequence limit; the caches are rounded up to whole tiles of blocks
        self._pos = 0
        self._rope_offset = 0

    def _rope_at(self, positions: range, cache=True):
        """Replicated (cos, sin) [1, 1, len(positions), rope_dim] at the given cache positions (shifted by the
        sequence's rope_offset). cache=True keeps the last ROPE_CACHE_SIZE of them for later calls (prefill, a few
        lengths); decode passes False, as every step has a new position, and frees them."""
        positions = range(positions.start + self._rope_offset, positions.stop + self._rope_offset, positions.step)
        key = (positions.start, positions.stop, positions.step)
        if cache and key in self._rope:
            self._rope.move_to_end(key)
            return self._rope[key]
        rope = self.cfg.rope.rows(self.mesh, torch.arange(positions.start, positions.stop, positions.step))
        if cache:
            self._rope[key] = rope
            if len(self._rope) > ROPE_CACHE_SIZE:
                for t in self._rope.popitem(last=False)[1]:
                    ttnn.deallocate(t)
        return rope

    def _norm(self, x, weight):
        normed = ttnn.rms_norm(x, epsilon=self.cfg.eps)
        out = ttnn.multiply(normed, weight)
        ttnn.deallocate(normed)
        return out

    def _project(self, x):
        """x [1, 1, T, H] -> queries [1, n_heads, T, head_dim], token keys [1, 1, T, head_dim] (both un-normed)."""
        c = self.cfg
        T = x.shape[-2]
        qk = ttnn.linear(x, self.w_qk, compute_kernel_config=COMPUTE_HIFI4)  # [1, 1, T, (n_heads + 1) * head_dim]
        # Columns [h * head_dim, (h + 1) * head_dim): query heads 0..n_heads-1, then the single key head.
        heads = [
            ttnn.slice(qk, (0, 0, 0, h * c.head_dim), (1, 1, T, (h + 1) * c.head_dim)) for h in range(c.n_heads + 1)
        ]
        ttnn.deallocate(qk)
        q = ttnn.concat(heads[:-1], dim=1)
        for h in heads[:-1]:
            ttnn.deallocate(h)
        return q, heads[-1]

    def _queries(self, q, cos, sin):
        """HF lines: q_layernorm, then RoPE at the query positions 0..T-1. The caller keeps ownership of q."""
        normed = self._norm(q, self.q_norm)
        out = apply_partial_rope_prefill(normed, cos, sin, self.cfg.n_heads, self.cfg.rope_dim)
        ttnn.deallocate(normed)
        return out

    def _block_keys(self, k, start=0, cache_rope=True):
        """HF lines: mean of each block's token keys, k_layernorm, then RoPE at the block's first position.
        k [1, 1, T, head_dim] (the tokens from position `start`) -> [1, 1, T / ratio, head_dim]."""
        c = self.cfg
        T = k.shape[-2]
        n_blocks = T // c.compress_ratio
        # A row-major reshape puts each block's keys side by side: row b = tokens ratio*b .. ratio*b + ratio-1.
        k_rm = ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT)
        side_by_side = ttnn.to_layout(
            ttnn.reshape(k_rm, (1, 1, n_blocks, c.compress_ratio * c.head_dim)), ttnn.TILE_LAYOUT
        )
        ttnn.deallocate(k_rm)
        parts = [
            ttnn.slice(side_by_side, (0, 0, 0, i * c.head_dim), (1, 1, n_blocks, (i + 1) * c.head_dim))
            for i in range(c.compress_ratio)
        ]
        ttnn.deallocate(side_by_side)
        summed = ttnn.add(parts[0], parts[1])
        for p in parts[2:]:
            partial = summed
            summed = ttnn.add(partial, p)
            ttnn.deallocate(partial)
        for p in parts:
            ttnn.deallocate(p)
        pooled = ttnn.multiply(summed, 1.0 / c.compress_ratio)
        ttnn.deallocate(summed)

        normed = self._norm(pooled, self.k_norm)
        ttnn.deallocate(pooled)
        cos, sin = self._rope_at(range(start, start + T, c.compress_ratio), cache=cache_rope)
        out = apply_partial_rope_prefill(normed, cos, sin, 1, c.rope_dim)
        ttnn.deallocate(normed)
        if not cache_rope:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        return out

    def _block_scores(self, q, block_k):
        """HF lines: relu(q . block_k) summed over the query heads, / sqrt(head_dim).
        q [1, n_heads, T, head_dim], block_k [1, 1, T / ratio, head_dim] -> fp32 [1, 1, T, T / ratio]."""
        c = self.cfg
        T = q.shape[-2]
        n_blocks = block_k.shape[-2]
        q = ttnn.reshape(q, (1, 1, c.n_heads * T, c.head_dim))  # heads stacked along the rows (T is tile aligned)
        s = ttnn.matmul(q, block_k, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=COMPUTE_HIFI4)
        s = ttnn.relu(s)
        s = ttnn.reshape(s, (1, c.n_heads, T, n_blocks))
        s = ttnn.sum(s, dim=1, keepdim=True)
        return ttnn.multiply(s, c.head_dim**-0.5)

    def _host_masks(self, T):
        """Position-only masks for a causal prefill of T tokens, built once per T:
        - complete[t, b]: block b (tokens ratio*b .. ratio*b + ratio-1) is complete and visible to query t,
        - tail[t, j]: token j is in query t's partial tail block (after its last complete block, j <= t)."""
        if T not in self._masks:
            r = self.cfg.compress_ratio
            t = torch.arange(T)[:, None]
            complete = r * torch.arange(T // r)[None] + (r - 1) <= t  # [T, T / r]
            j = torch.arange(T)[None]
            tail = (j >= (t + 1) // r * r) & (j <= t)  # [T, T]

            def put(m, dtype=ttnn.bfloat16):
                return ttnn.from_torch(
                    m[None, None],
                    dtype=dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )

            bias = torch.zeros(T, T // r).masked_fill(~complete, float("-inf"))
            self._masks[T] = (put(bias, ttnn.float32), put(complete.float()), put(tail.float()))
        return self._masks[T]

    def _select_blocks(self, scores, bias, complete):
        """HF line: scores.topk(block_topk) over the query's complete blocks.
        scores fp32 [1, 1, T, T / ratio] -> 0/1 [1, 1, T, T / ratio], 1 = block kept."""
        scores = ttnn.typecast(ttnn.add(scores, bias), ttnn.bfloat16)  # unseen / incomplete blocks -> -inf
        _, idx = ttnn.topk(scores, k=self.cfg.block_topk, dim=-1)  # [1, 1, T, block_topk]
        ones = ttnn.ones_like(idx, dtype=ttnn.bfloat16)
        kept = ttnn.scatter(ttnn.zeros_like(scores), -1, idx, ones)
        # A query with fewer complete blocks than block_topk also "picks" -inf blocks: drop them.
        return ttnn.multiply(kept, complete)

    def _token_mask(self, kept_blocks, tail):
        """HF lines: kept blocks -> their tokens, plus the tail, as an additive attention mask.
        kept_blocks 0/1 [1, 1, T, T / ratio], tail 0/1 [1, 1, T, T] -> [1, 1, T, T] (0 kept, -inf dropped)."""
        kept = ttnn.repeat_interleave(kept_blocks, self.cfg.compress_ratio, dim=-1)  # block b -> its tokens
        kept = ttnn.add(kept, tail)  # disjoint: the tail starts after the last complete block
        return ttnn.where(kept, 0.0, float("-inf"))

    def forward_prefill(self, x, cos, sin, valid_len=None, rope_offset=0):
        """x [1, 1, T, H] TILE, cos/sin [1, 1, T, rope_dim] (the attention's prefill tables)
        -> additive mask [1, 1, T, T], or None when no query sees more than block_topk complete blocks.
        After reset_state it also fills the key caches for decode, below the budget too.
        valid_len: the first valid_len tokens are real, the rest right padding. Queries never see later tokens, so
        the real rows of the mask are unchanged; decode continues at valid_len and overwrites the padding's cached
        keys before pooling any block that contains them.
        rope_offset: RoPE position of the first token (cos / sin must be the rows from there), as HF with position ids
        offset .. offset + T - 1 and no earlier tokens; decode continues from it. Tests use it to check RoPE at
        positions far beyond T; the caches stay indexed from 0. Must be a multiple of compress_ratio, so that the
        blocks are the same as HF's."""
        c = self.cfg
        T = x.shape[-2]
        sparse = T // c.compress_ratio > c.block_topk
        assert rope_offset % c.compress_ratio == 0, f"rope_offset {rope_offset} is not a multiple of the block size"
        if self._key_cache is not None:
            assert T <= self._max_seq_len, f"prefill of {T} tokens exceeds max_seq_len {self._max_seq_len}"
        assert valid_len is None or 0 < valid_len <= T, f"valid_len {valid_len} for a prefill of {T} tokens"
        self._pos = T if valid_len is None else valid_len
        self._rope_offset = rope_offset
        if not sparse and self._key_cache is None:
            return None  # every visible token is kept: plain causal attention

        # The blocks must fill whole tiles: pad T up to a multiple of ratio * TILE_SIZE. Queries never see later
        # tokens, so the padding changes no real query's selection; it is sliced off the mask at the end.
        align = c.compress_ratio * ttnn.TILE_SIZE
        T_pad = -(-T // align) * align
        if T_pad != T:
            x, cos, sin = (ttnn.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0)), value=0.0) for t in (x, cos, sin))
        mask = self._forward_aligned(x, cos, sin, sparse)
        if mask is None or T_pad == T:
            return mask
        return ttnn.slice(mask, (0, 0, 0, 0), (1, 1, T, T))

    def _forward_aligned(self, x, cos, sin, sparse):
        T = x.shape[-2]
        q_raw, k = self._project(x)
        block_k = self._block_keys(k)
        if self._key_cache is not None:
            # Padding rows past the real tokens are overwritten by decode before any query sees them.
            assert T <= self._key_cache.shape[-2], f"prefill of {T} tokens exceeds the reset_state length"
            ttnn.fill_cache(self._key_cache, k, 0)
            ttnn.fill_cache(self._block_cache, block_k, 0)
        ttnn.deallocate(k)
        if not sparse:
            ttnn.deallocate(q_raw)
            ttnn.deallocate(block_k)
            return None
        q = self._queries(q_raw, cos, sin)
        ttnn.deallocate(q_raw)
        scores = self._block_scores(q, block_k)
        ttnn.deallocate(q)
        ttnn.deallocate(block_k)

        bias, complete, tail = self._host_masks(T)
        kept_blocks = self._select_blocks(scores, bias, complete)
        ttnn.deallocate(scores)
        return self._token_mask(kept_blocks, tail)

    def forward_decode(self, x, pos=None):
        """One new token per call, at the next position p (after forward_prefill or earlier decode steps).
        x [1, 1, 1, H] TILE -> additive mask row [1, 1, 1, S] over the key-cache positions (S from reset_state:
        0 for the tokens p may see, DECODE_MASKED otherwise), or None while p sees at most block_topk complete blocks.
        pos: the caller's position for this token (e.g. the one it writes the attention KV cache at); it must equal p,
        so that the selection and the KV cache never refer to different positions.

        HF keeps every raw token key and re-pools all blocks at each step; here the pooled block keys are cached,
        and a block is pooled once, when its last token arrives."""
        c = self.cfg
        r = c.compress_ratio
        p = self._pos
        assert self._key_cache is not None, "forward_decode needs reset_state"
        assert pos is None or pos == p, f"decode position {pos} does not match the indexer's position {p}"
        S = self._key_cache.shape[-2]  # cache capacity, >= max_seq_len
        assert p < self._max_seq_len, f"position {p} exceeds max_seq_len {self._max_seq_len}"

        q_raw, k = self._project(x)
        ttnn.update_cache(self._key_cache, k, p, compute_kernel_config=COMPUTE_HIFI4)
        ttnn.deallocate(k)
        if (p + 1) % r == 0:  # p completes block p // r: pool its keys once
            keys = ttnn.slice(self._key_cache, (0, 0, p + 1 - r, 0), (1, 1, p + 1, c.head_dim))
            block = self._block_keys(keys, start=p + 1 - r, cache_rope=False)
            ttnn.deallocate(keys)
            ttnn.update_cache(self._block_cache, block, p // r, compute_kernel_config=COMPUTE_HIFI4)
            ttnn.deallocate(block)
        self._pos = p + 1

        n_blocks = (p + 1) // r  # complete blocks p sees
        if n_blocks <= c.block_topk:
            ttnn.deallocate(q_raw)
            return None
        cos, sin = self._rope_at(range(p, p + 1), cache=False)
        q = self._queries(q_raw, cos, sin)
        ttnn.deallocate(q_raw)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        width = -(-n_blocks // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        blocks = ttnn.slice(self._block_cache, (0, 0, 0, 0), (1, 1, width, c.head_dim))
        scores = self._block_scores(q, blocks)  # [1, 1, 1, width]
        ttnn.deallocate(q)
        if width < self._block_cache.shape[-2]:  # a full-size slice may alias the cache itself: keep it then
            ttnn.deallocate(blocks)

        # Host rows for this position: blocks past n_blocks (cache padding / not complete yet) are not candidates,
        # and the tail p // r * r .. p is always kept.
        complete = torch.arange(width) < n_blocks
        bias = torch.zeros(width).masked_fill(~complete, float("-inf"))
        j = torch.arange(S)
        tail = (j >= n_blocks * r) & (j <= p)

        def put(row, dtype=ttnn.bfloat16):
            return ttnn.from_torch(
                row.view(1, 1, 1, -1),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

        kept_blocks = self._select_blocks(scores, put(bias, ttnn.float32), put(complete.float()))
        ttnn.deallocate(scores)
        kept = ttnn.repeat_interleave(kept_blocks, r, dim=-1)  # [1, 1, 1, width * r]
        if width * r < S:
            kept = ttnn.pad(kept, ((0, 0), (0, 0), (0, 0), (0, S - width * r)), value=0.0)
        kept = ttnn.add(kept, put(tail.float()))
        return ttnn.where(kept, 0.0, DECODE_MASKED)
