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
"""
from dataclasses import dataclass

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill, rot_mats_prefill
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC

# The block scores decide the selection: keep them as exact as the matmul allows.
COMPUTE_HIFI4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)


@dataclass(frozen=True)
class IndexerConfig:
    hidden: int
    n_heads: int  # query heads (4)
    head_dim: int  # 128
    budget: int  # tokens kept per query above the budget (2048)
    compress_ratio: int  # tokens per key block (4)
    rope_dim: int  # rotated leading dims of each head, same tables as the attention (64)
    rope_theta: float
    eps: float

    @property
    def block_topk(self):
        return self.budget // self.compress_ratio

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
            rope_dim=args.rope_head_dim,
            rope_theta=args.rope_theta,
            eps=text.rms_norm_eps,
        )


class Qwen38QSAIndexer:
    def __init__(self, mesh, cfg: IndexerConfig, sd):
        """sd: one layer's indexer weights with HF names relative to `self_attn.indexer.`
        (index_qk_proj.weight [(n_heads + 1) * head_dim, H], q_layernorm.weight, k_layernorm.weight)."""
        self.mesh = mesh
        self.cfg = cfg

        def put(t):
            return ttnn.as_tensor(
                t.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        self.w_qk = put(sd["index_qk_proj.weight"].T)  # [H, (n_heads + 1) * head_dim]
        # Zero-centred RMSNorm: x * (1 + w).
        self.q_norm = put(sd["q_layernorm.weight"].float().add(1.0).reshape(1, 1, 1, -1))
        self.k_norm = put(sd["k_layernorm.weight"].float().add(1.0).reshape(1, 1, 1, -1))
        self._block_rope = {}  # T -> (cos, sin) at the block start positions 0, ratio, 2 * ratio, ...
        self._masks = {}  # T -> (complete-block bias, complete-block 0/1, tail 0/1), see _host_masks

    def _norm(self, x, weight):
        return ttnn.multiply(ttnn.rms_norm(x, epsilon=self.cfg.eps), weight)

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
        """HF lines: q_layernorm, then RoPE at the query positions 0..T-1."""
        q = self._norm(q, self.q_norm)
        return apply_partial_rope_prefill(q, cos, sin, self.cfg.n_heads, self.cfg.rope_dim)

    def _block_keys(self, k):
        """HF lines: mean of each block's token keys, k_layernorm, then RoPE at the block's first position.
        k [1, 1, T, head_dim] -> [1, 1, T / ratio, head_dim]."""
        c = self.cfg
        T = k.shape[-2]
        n_blocks = T // c.compress_ratio
        # A row-major reshape puts each block's keys side by side: row b = tokens ratio*b .. ratio*b + ratio-1.
        k = ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT)
        k = ttnn.reshape(k, (1, 1, n_blocks, c.compress_ratio * c.head_dim))
        k = ttnn.to_layout(k, ttnn.TILE_LAYOUT)
        parts = [
            ttnn.slice(k, (0, 0, 0, i * c.head_dim), (1, 1, n_blocks, (i + 1) * c.head_dim))
            for i in range(c.compress_ratio)
        ]
        ttnn.deallocate(k)
        pooled = parts[0]
        for p in parts[1:]:
            pooled = ttnn.add(pooled, p)
        pooled = ttnn.multiply(pooled, 1.0 / c.compress_ratio)

        pooled = self._norm(pooled, self.k_norm)
        if T not in self._block_rope:
            starts = torch.arange(0, T, c.compress_ratio).view(1, -1)
            self._block_rope[T] = rot_mats_prefill(self.mesh, c.rope_dim, n_blocks, c.rope_theta, position_ids=starts)
        cos, sin = self._block_rope[T]
        return apply_partial_rope_prefill(pooled, cos, sin, 1, c.rope_dim)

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

    def forward_prefill(self, x, cos, sin):
        """x [1, 1, T, H] TILE, cos/sin [1, 1, T, rope_dim] (the attention's prefill tables)
        -> additive mask [1, 1, T, T], or None when no query sees more than block_topk complete blocks."""
        c = self.cfg
        T = x.shape[-2]
        if T // c.compress_ratio <= c.block_topk:
            return None  # every visible token is kept: plain causal attention

        # The blocks must fill whole tiles: pad T up to a multiple of ratio * TILE_SIZE. Queries never see later
        # tokens, so the padding changes no real query's selection; it is sliced off the mask at the end.
        align = c.compress_ratio * ttnn.TILE_SIZE
        T_pad = -(-T // align) * align
        if T_pad != T:
            x, cos, sin = (ttnn.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0)), value=0.0) for t in (x, cos, sin))
            mask = self._forward_aligned(x, cos, sin)
            return ttnn.slice(mask, (0, 0, 0, 0), (1, 1, T, T))
        return self._forward_aligned(x, cos, sin)

    def _forward_aligned(self, x, cos, sin):
        T = x.shape[-2]
        q, k = self._project(x)
        q = self._queries(q, cos, sin)
        block_k = self._block_keys(k)
        scores = self._block_scores(q, block_k)
        ttnn.deallocate(q)
        ttnn.deallocate(block_k)

        bias, complete, tail = self._host_masks(T)
        kept_blocks = self._select_blocks(scores, bias, complete)
        ttnn.deallocate(scores)
        return self._token_mask(kept_blocks, tail)
