# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse-attention indexer for the Qwen3.8-Flash-Next full-attention layers.

Reference: HF Qwen4ExpTextQSAIndexer. Each query keeps the budget // compress_ratio highest-scoring complete
key blocks it can see (blocks of compress_ratio tokens, aligned at position 0) plus its partial tail block.
At or below the budget every visible token is kept.

Prefill: the blocks are the same for every query (0..3, 4..7, ...), so the pooled block keys are computed
once and the block scores of a group of queries against every block come from one matmul (HF loops over the queries).
The groups keep the scores bounded (SCORE_BYTES) however long the sequence is. A chunked prefill passes each chunk's
start: the chunk's blocks go into the key caches and its queries score every block cached so far.

Layout: the indexer is small (2560 -> 640 projection), so its weights are replicated and every device
computes the selection of its own row's sequence; no CCL.

Output: the selection as token indices for sparse attention (ttnn.transformer.sparse_sdpa): uint32 ROW_MAJOR
[1, 1, S, index_width], one row per query, the kept cache positions in any order, then SENTINEL up to the row's end
(sparse_sdpa needs the sentinels to be a contiguous tail).
- A query that sees at most block_topk complete blocks keeps every token: 0 .. t (dense rows, built once).
- Otherwise: the block_topk best blocks (ttnn.experimental.topk_large_indices over the block scores, all of them
  valid since the query sees more complete blocks), expanded to their tokens, then the tail t // ratio * ratio .. t.

RoPE: the queries use the attention's tables (passed in), the pooled block keys and the decode queries are rotated
with the same tables (IndexerConfig.rope, the model's RopeTables), YaRN scaling included. Only head_dim / 2 of the
dims are rotated, so a RoPE change alters which blocks are selected, not just a constant factor.

Decode (after reset_state): forward_prefill also fills a cache of the raw token keys and of the pooled block keys;
forward_decode(x) then takes one new token, pools a block when the token completes it, scores the cached blocks and
returns one mask row over the cache positions (or None below the budget).
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.matmul_configs import call_program_config
from models.demos.qwen38_flash_next.tt.rope import RopeTables

# The block scores decide the selection: keep them as exact as the matmul allows.
COMPUTE_HIFI4 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)
# A masked slot of an index row (sparse_sdpa).
SENTINEL = 0xFFFFFFFF
# sparse_sdpa's key chunk: index rows are padded to a multiple of it.
INDEX_CHUNK = 128
# Block-key RoPE tables kept on device between prefills (one per prefill length / offset).
ROPE_CACHE_SIZE = 4
# Upper bound of one group's fp32 prefill block scores (all heads): long sequences score the queries in groups of rows.
SCORE_BYTES = 512 << 20
# Prefill tail rows kept on device, shared by the layers of a model (IndexerConfig.tails): the current chunk's, plus a
# few prefill lengths for repeated prefills.
SHARED_TAILS = 4


@dataclass(frozen=True)
class IndexerConfig:
    hidden: int
    n_heads: int  # query heads (4)
    head_dim: int  # 128
    budget: int  # tokens kept per query above the budget (2048)
    compress_ratio: int  # tokens per key block (4)
    rope: RopeTables  # the attention's tables (plain or YaRN), rotating the leading rope.dim (64) dims of each head
    eps: float
    # The q/k projection on its tuned decode config (QWEN38_DECODE_MATMUL_CONFIGS, tt/matmul_configs.py "qsa_qk").
    decode_matmul_configs: bool = False
    # The decode / verify index rows' block scores as two width-split matmuls, relu fused, the head sum a matmul with
    # head_sum_rows (QWEN38_QSA_FAST_SCORES, tt/run_config.py; SlotQSAIndexer._fast_block_scores), instead of one
    # matmul, relu, reshape and a head sum over a transposed copy (_block_scores).
    fast_scores: bool = True
    # Prefill tail rows on device, (t0, t1, ratio, width) -> uint32 [1, 1, t1 - t0, width]. They depend on the positions
    # only, so the layers of a model share them (from_args takes one store per ModelArgs): every attention layer
    # prefills the same chunk, and one upload serves all of them.
    tails: OrderedDict = field(default_factory=OrderedDict, compare=False, repr=False)

    @property
    def block_topk(self):
        return self.budget // self.compress_ratio

    @property
    def rope_dim(self):
        return self.rope.dim

    @property
    def dense_rows(self):
        """Queries 0 .. dense_rows - 1 see at most block_topk complete blocks: they keep every token."""
        return self.budget + self.compress_ratio - 1

    @property
    def index_width(self):
        """Index slots per query: the budget plus a partial tail block, in whole sparse_sdpa chunks (2176)."""
        return -(-self.dense_rows // INDEX_CHUNK) * INDEX_CHUNK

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
            decode_matmul_configs=getattr(args, "decode_matmul_configs", False),
            fast_scores=getattr(args, "qsa_fast_scores", True),
            tails=args.qsa_tail_rows,
        )


def causal_rows(t0, t1, width):
    """Index rows of the queries t0 .. t1 - 1 that keep every token: 0 .. t, then SENTINEL. int64 [t1 - t0, width]."""
    t = torch.arange(t0, t1)[:, None]
    j = torch.arange(width)[None]
    assert t1 <= width, f"query {t1 - 1} keeps more than {width} tokens"
    return torch.where(j <= t, j, SENTINEL)


def tail_rows(t0, t1, ratio, width):
    """The partial tail block of the queries t0 .. t1 - 1 (t // ratio * ratio .. t, up to ratio - 1 tokens), then
    SENTINEL. int64 [t1 - t0, width]."""
    t = torch.arange(t0, t1)[:, None]
    tok = (t + 1) // ratio * ratio + torch.arange(width)[None]
    return torch.where(tok <= t, tok, SENTINEL)


def group_rows(n_heads, n_blocks):
    """Queries per score group: the most whose fp32 scores over all heads ([n_heads * rows, n_blocks]) fit in
    SCORE_BYTES, in whole tiles (at least one)."""
    rows = SCORE_BYTES // (4 * n_heads * n_blocks) // ttnn.TILE_SIZE * ttnn.TILE_SIZE
    return max(ttnn.TILE_SIZE, rows)


def score_groups(start, first, end, padded, rows):
    """Query groups of a sparse prefill chunk (the chunk's queries start .. end - 1, padded to `padded` rows from start;
    the sparse ones first .. end - 1), at most `rows` (a multiple of the tile height) queries each.
    -> [(a, b, lo, hi)]: q rows a .. b - 1 of the chunk (tile aligned) are scored, of which the queries lo .. hi - 1
    (absolute positions, rows lo - start - a .. hi - start - a of the scores) are kept; together the groups keep every
    sparse query once, in order."""
    tile = ttnn.TILE_SIZE
    assert rows % tile == 0 and padded % tile == 0, f"rows {rows}, padded {padded}"
    groups = []
    for a in range((first - start) // tile * tile, end - start, rows):
        b = min(a + rows, padded)
        groups.append((a, b, max(start + a, first), min(start + b, end)))
    return groups


def head_sum_rows(n_rows, n_heads, width=ttnn.TILE_SIZE):
    """The head sum of stacked scores as a matrix: fp32 [n_rows, width], row i is 1 at columns i * n_heads .. (i + 1) *
    n_heads - 1 (the stacked rows of query i's heads, QUERY-MAJOR: [1, n_heads, n_rows, D] transposed to [1, n_rows,
    n_heads, D], then reshaped to [1, 1, n_rows * n_heads, D]) and 0 elsewhere, including the zero padding rows. Exact
    in bf16. Query-major, so each query's heads are contiguous and aligned at a multiple of n_heads, the pattern a
    single query (a decode step) has at columns 0 .. n_heads - 1: the FPU sums the inner dimension of a tile face in a
    position-dependent order, and a head-major stack (h * n + i) interleaves the queries, which summed a verify row's
    heads in another grouping than the decode's (selection differences, Galaxy 2026-11-29)."""
    assert n_heads * n_rows <= width, f"{n_heads} heads x {n_rows} rows exceed {width} columns"
    rows = torch.zeros(n_rows, width)
    for i in range(n_rows):
        rows[i, i * n_heads : (i + 1) * n_heads] = 1.0
    return rows


def kept_tokens(indices, n_keys):
    """Index rows (int, SENTINEL = masked) [S, width] -> bool [S, n_keys], True = the query attends to that position."""
    indices = torch.as_tensor(indices).to(torch.int64) & 0xFFFFFFFF
    valid = indices != SENTINEL
    kept = torch.zeros(indices.shape[0], n_keys, dtype=torch.bool)
    rows = torch.arange(indices.shape[0])[:, None].expand_as(indices)
    kept[rows[valid], indices[valid]] = True
    return kept


class Qwen38QSAIndexer:
    def __init__(self, mesh, cfg: IndexerConfig, sd, cache_dir=None):
        """sd: one layer's indexer weights with HF names relative to `self_attn.indexer.`
        (index_qk_proj.weight [(n_heads + 1) * head_dim, H], q_layernorm.weight, k_layernorm.weight).
        cache_dir: device-weight cache directory, None to always convert from sd."""
        self.mesh = mesh
        self.cfg = cfg
        self.grid = mesh.compute_with_storage_grid_size()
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
        self._dense = None  # index rows of the dense queries (causal_rows), uploaded once
        self._last_tokens = None  # last token of every block, fp32 [1, 1, 1, n], see _block_last_tokens
        # Decode state (reset_state): raw token keys [1, 1, S, head_dim] and pooled block keys
        # [1, 1, S / ratio, head_dim] of the sequence so far, and the next position. The caches are indexed from 0;
        # cache index i is at RoPE position rope_offset + i (see forward_prefill).
        self._key_cache = self._block_cache = None
        self._pos = 0
        self._rope_offset = 0

    def reset_state(self, max_seq_len):
        """New sequence with decode: key caches for up to max_seq_len tokens. Without it the indexer is prefill-only
        (no caches are kept). The caches are allocated on device once per size and kept across sequences: a query
        only reads cache rows its own sequence has written (prefill writes before scoring, decode reads up to its
        position), so rows left from an earlier sequence are never seen."""
        c = self.cfg
        align = c.compress_ratio * ttnn.TILE_SIZE
        S = -(-max_seq_len // align) * align

        def zeros(rows):
            return ttnn.zeros(
                (1, 1, rows, c.head_dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        if self._key_cache is None or self._key_cache.shape[-2] != S:
            for cache in (self._key_cache, self._block_cache):
                if cache is not None:
                    ttnn.deallocate(cache)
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
        # allow explicitly prepared RoPE tensors during trace
        # capture, including the non-caching block-key path.
        trace_rope = getattr(self, "_prepared_trace_rope", {})
        if key in trace_rope:
            return trace_rope[key]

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
        # None outside decode (more than one tile row)
        program_config = call_program_config(c.decode_matmul_configs, "qsa_qk", x, self.w_qk, self.grid)
        qk = ttnn.linear(
            x, self.w_qk, program_config=program_config, compute_kernel_config=COMPUTE_HIFI4
        )  # [1, 1, T, (n_heads + 1) * head_dim]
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

    def _block_keys(self, k, start=0, cache_rope=True, rope=None):
        """HF lines: mean of each block's token keys, k_layernorm, then RoPE at the block's first position.
        k [1, 1, T, head_dim] (the tokens from position `start`) -> [1, 1, T / ratio, head_dim].
        rope: (cos, sin) at those block positions, the caller's (row-split step inputs; not freed here)."""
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
        if rope is not None:
            out = apply_partial_rope_prefill(normed, *rope, 1, c.rope_dim)
            ttnn.deallocate(normed)
            return out
        cos, sin = self._rope_at(range(start, start + T, c.compress_ratio), cache=cache_rope)
        out = apply_partial_rope_prefill(normed, cos, sin, 1, c.rope_dim)
        ttnn.deallocate(normed)
        if not cache_rope:
            positions = range(
                start + self._rope_offset,
                start + T + self._rope_offset,
                c.compress_ratio,
            )
            key = (positions.start, positions.stop, positions.step)
            borrowed = key in getattr(self, "_prepared_trace_rope", {})
            if not borrowed:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)
        return out

    def _block_scores(self, q, block_k, per_head=False):
        """HF lines: relu(q . block_k) summed over the query heads, / sqrt(head_dim).
        q [1, n_heads, T, head_dim], block_k [1, 1, T / ratio, head_dim] -> fp32 [1, 1, T, T / ratio].

        per_head (prefill): one matmul per head, added up, instead of a sum over the head dim of the stacked scores:
        that sum needs a scratch buffer several times the scores (3.5 GiB per chip at 1M tokens, out of DRAM)."""
        c = self.cfg
        T = q.shape[-2]
        n_blocks = block_k.shape[-2]
        if per_head:
            acc = None
            for h in range(c.n_heads):
                # With one head the slice covers all of q and returns q itself: free only a real slice.
                q_h = q if c.n_heads == 1 else ttnn.slice(q, (0, h, 0, 0), (1, h + 1, T, c.head_dim))
                s = ttnn.matmul(q_h, block_k, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=COMPUTE_HIFI4)
                if q_h is not q:
                    ttnn.deallocate(q_h)
                s_relu = ttnn.relu(s)
                ttnn.deallocate(s)
                if acc is None:
                    acc = s_relu
                else:
                    total = ttnn.add(acc, s_relu)
                    ttnn.deallocate(acc)
                    ttnn.deallocate(s_relu)
                    acc = total
            out = ttnn.multiply(acc, c.head_dim**-0.5)
            ttnn.deallocate(acc)
            return out
        q = ttnn.reshape(q, (1, 1, c.n_heads * T, c.head_dim))  # heads stacked along the rows (T is tile aligned)
        s = ttnn.matmul(q, block_k, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=COMPUTE_HIFI4)
        s = ttnn.relu(s)
        s = ttnn.reshape(s, (1, c.n_heads, T, n_blocks))
        s = ttnn.sum(s, dim=1, keepdim=True)
        return ttnn.multiply(s, c.head_dim**-0.5)

    def _put_indices(self, rows):
        """Host index rows int64 [n, width] -> replicated uint32 ROW_MAJOR [1, 1, n, width] (SENTINEL wraps to -1
        in int32, the same bits)."""
        return ttnn.from_torch(
            rows.to(torch.int32)[None, None],
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _dense_indices(self, t0, t1):
        """Index rows of the dense queries t0 .. t1 - 1 (t1 <= dense_rows): [1, 1, t1 - t0, index_width]."""
        c = self.cfg
        if self._dense is None:
            self._dense = self._put_indices(causal_rows(0, c.dense_rows, c.index_width))
        if (t0, t1) == (0, c.dense_rows):  # a full-size slice would alias the cached rows, which callers free
            return ttnn.clone(self._dense, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.slice(self._dense, (0, 0, t0, 0), (1, 1, t1, c.index_width))

    def _block_tokens(self, scores, valid_length=None):
        """HF line: scores.topk(block_topk), then each kept block's tokens. scores fp32 [1, 1, R, n_blocks], -inf on
        the blocks a query may not pick; every row has more than block_topk candidates.
        -> uint32 ROW_MAJOR [1, 1, R, budget]: block b's tokens are ratio * b + o, o = 0 .. ratio - 1."""
        c = self.cfg
        shift = c.compress_ratio.bit_length() - 1
        assert 1 << shift == c.compress_ratio, f"compress_ratio {c.compress_ratio} is not a power of two"
        bf = ttnn.typecast(scores, ttnn.bfloat16)
        rm = ttnn.to_layout(bf, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(bf)
        kwargs = {} if valid_length is None else {"valid_length": valid_length}
        out = ttnn.experimental.topk_large_indices(
            rm,
            k=c.block_topk,
            expand_ratio=c.compress_ratio,
            **kwargs,
        )
        ttnn.deallocate(rm)
        return out

    def _sparse_indices(self, block_tokens, tails):
        """Block tokens [1, 1, R, budget] + tail rows [1, 1, R, index_width - budget] -> [1, 1, R, index_width]."""
        out = ttnn.concat([block_tokens, tails], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(block_tokens)
        return out

    def forward_prefill(
        self,
        x,
        cos,
        sin,
        valid_len=None,
        start=0,
        rope_offset=0,
        runtime_key_positions=None,
        runtime_block_positions=None,
    ):
        """x [1, 1, T, H] TILE: the tokens at positions start .. start + T - 1; cos/sin [1, 1, T, rope_dim] (the
        attention's prefill tables at those positions) -> index rows uint32 [1, 1, T, index_width] (module docstring).
        After reset_state it also fills the key caches for decode.
        valid_len: the first valid_len of the T tokens are real, the rest right padding (the sequence's last chunk).
        Queries never see later tokens, so the real rows are unchanged; decode continues at start + valid_len and
        overwrites the padding's cached keys before pooling any block that contains them.
        start: chunked prefill. A chunk at start > 0 continues the sequence in the key caches (the previous chunk
        ended at start), so its queries also see the earlier blocks; start must be a multiple of
        compress_ratio * TILE_SIZE (128), the caches' tile offset.
        rope_offset: RoPE position of the first token of the sequence (start 0 only; cos / sin must be the rows from
        there), as HF with position ids offset .. offset + T - 1 and no earlier tokens; decode continues from it. Tests
        use it to check RoPE at positions far beyond T; the caches stay indexed from 0. Must be a multiple of
        compress_ratio, so that the blocks are the same as HF's."""
        c = self.cfg
        T = x.shape[-2]
        end = start + T
        sparse = end // c.compress_ratio > c.block_topk
        align = c.compress_ratio * ttnn.TILE_SIZE
        assert rope_offset % c.compress_ratio == 0, f"rope_offset {rope_offset} is not a multiple of the block size"
        if start:
            assert self._key_cache is not None, "a prefill chunk at start > 0 needs reset_state (the key caches)"
            assert start % align == 0, f"chunk start {start} is not a multiple of {align}"
            assert start == self._pos, f"chunk start {start} does not continue the sequence at {self._pos}"
            assert rope_offset == 0, "rope_offset is set by the sequence's first chunk"
        else:
            self._rope_offset = rope_offset
        if self._key_cache is not None:
            assert end <= self._max_seq_len, f"prefill to {end} tokens exceeds max_seq_len {self._max_seq_len}"
        assert valid_len is None or 0 < valid_len <= T, f"valid_len {valid_len} for a prefill of {T} tokens"
        self._pos = end if valid_len is None else start + valid_len
        if not sparse and self._key_cache is None:
            return self._dense_indices(0, T)  # every query keeps every token

        # The blocks must fill whole tiles: pad T up to a multiple of ratio * TILE_SIZE. Queries never see later
        # tokens, so the padding changes no real query's selection; only the real queries get index rows.
        T_pad = -(-T // align) * align
        if T_pad != T:
            x, cos, sin = (ttnn.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0)), value=0.0) for t in (x, cos, sin))
        return self._forward_aligned(
            x,
            cos,
            sin,
            start,
            T,
            sparse,
            runtime_key_positions=runtime_key_positions,
            runtime_block_positions=runtime_block_positions,
        )

    def _forward_aligned(self, x, cos, sin, start, T, sparse, runtime_key_positions=None, runtime_block_positions=None):
        """x / cos / sin padded to T_pad rows; T real queries from position start -> index rows
        [1, 1, T, index_width]."""
        c = self.cfg
        T_pad = x.shape[-2]
        end = start + T
        q_raw, k = self._project(x)
        block_k = self._block_keys(k, start=start, cache_rope=start == 0)
        if self._block_cache is not None:
            self._write_prefill_caches(
                k,
                block_k,
                start,
                end,
                runtime_key_positions=runtime_key_positions,
                runtime_block_positions=runtime_block_positions,
            )
        ttnn.deallocate(k)
        if not sparse:
            ttnn.deallocate(q_raw)
            ttnn.deallocate(block_k)
            return self._dense_indices(start, end)
        q = self._queries(q_raw, cos, sin)
        ttnn.deallocate(q_raw)
        # Candidate blocks: every block up to the chunk's end (earlier chunks' from the cache).
        n_blocks = self._prefill_blocks(start, T_pad)
        if start:
            ttnn.deallocate(block_k)
            block_k = ttnn.slice(self._block_cache, (0, 0, 0, 0), (1, 1, n_blocks, c.head_dim))

        # The sparse queries max(start, D) .. end - 1 pick among the blocks they see complete.
        D = c.dense_rows
        first = max(start, D)
        tokens = self._sparse_block_tokens(q, block_k, start, first, end)
        ttnn.deallocate(q)
        if start == 0 or n_blocks < self._block_cache.shape[-2]:  # a full-size slice may alias the cache: keep it
            ttnn.deallocate(block_k)
        sparse_rows = self._sparse_indices(tokens, self._prefill_tails(first, end))
        if first == start:
            return sparse_rows
        dense_rows = self._dense_indices(start, D)
        out = ttnn.concat([dense_rows, sparse_rows], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(dense_rows)
        ttnn.deallocate(sparse_rows)
        return out

    def prepare_runtime_cache_writes(self):
        if getattr(self, "_runtime_key_slot", None) is not None:
            return

        def allocate():
            return ttnn.zeros(
                (1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self._runtime_key_slot = allocate()
        self._runtime_block_slot = allocate()

    def _write_prefill_caches(self, k, block_k, start, end, runtime_key_positions=None, runtime_block_positions=None):
        """A prefill chunk's token keys k [1, 1, T_pad, head_dim] and pooled block keys into the decode caches, from
        position start. Padding rows past the real tokens are overwritten by the next chunk or decode before any
        query sees them."""
        assert end <= self._key_cache.shape[-2], f"prefill to {end} tokens exceeds the reset_state length"
        if runtime_key_positions is None and runtime_block_positions is None:
            ttnn.fill_cache(self._key_cache, k, 0, update_idx=start)
            ttnn.fill_cache(
                self._block_cache,
                block_k,
                0,
                update_idx=start // self.cfg.compress_ratio,
            )
            return

        if runtime_key_positions is None or runtime_block_positions is None:
            raise ValueError("Both runtime indexer positions are required")

        if getattr(self, "_runtime_key_slot", None) is None:
            raise RuntimeError("Prepare runtime cache-write slots before capture")

        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self._key_cache,
            k,
            self._runtime_key_slot,
            runtime_key_positions,
            0,
            1,
            0,
            direct_offset=True,
        )
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self._block_cache,
            block_k,
            self._runtime_block_slot,
            runtime_block_positions,
            0,
            1,
            0,
            direct_offset=True,
        )

    def _prefill_blocks(self, start, padded):
        """Candidate blocks a sparse prefill chunk of `padded` rows from `start` scores: every block up to its end."""
        return (start + padded) // self.cfg.compress_ratio

    def _prefill_query_positions(self, lo, hi, *, start=None, end=None):
        """Return query positions and whether the tensor is borrowed."""
        return self._put_float(torch.arange(lo, hi), (1, 1, -1, 1)), False

    def _sparse_block_tokens(self, q, block_k, start, first, end):
        """Block selection of the queries first .. end - 1. q [1, n_heads, T_pad, head_dim] the chunk's queries (from
        position start), block_k [1, 1, n_blocks, head_dim] every block up to the chunk's end
        -> uint32 ROW_MAJOR [1, 1, end - first, budget].

        Block b (tokens ratio*b .. ratio*b + ratio-1) is a candidate for query t iff ratio*b + ratio-1 <= t, built on
        device from two iotas. The scores take the queries in groups of rows, so that the fp32 scores of a group
        ([n_heads * rows, n_blocks]) stay below SCORE_BYTES however long the sequence is."""
        c = self.cfg
        n_blocks = block_k.shape[-2]
        rows = group_rows(c.n_heads, n_blocks)
        last_token = self._block_last_tokens(n_blocks)
        parts = []
        for a, b, lo, hi in score_groups(start, first, end, q.shape[-2], rows):
            # A slice over a whole tensor may return that tensor itself: slice (and free) only a part.
            whole_q = (a, b) == (0, q.shape[-2])
            q_rows = q if whole_q else ttnn.slice(q, (0, 0, a, 0), (1, c.n_heads, b, c.head_dim))
            scores = self._block_scores(q_rows, block_k, per_head=True)  # [1, 1, b - a, n_blocks]
            if not whole_q:
                ttnn.deallocate(q_rows)
            if (lo - start - a, hi - start - a) == (0, b - a):
                kept = scores
            else:
                kept = ttnn.slice(scores, (0, 0, lo - start - a, 0), (1, 1, hi - start - a, n_blocks))
                ttnn.deallocate(scores)
            query, borrowed = self._prefill_query_positions(lo, hi, start=start, end=end)
            unseen = ttnn.gt(last_token, query)
            if not borrowed:
                ttnn.deallocate(query)
            candidates = ttnn.where(unseen, float("-inf"), kept)
            ttnn.deallocate(unseen)
            ttnn.deallocate(kept)
            parts.append(self._block_tokens(candidates))
            ttnn.deallocate(candidates)
        if last_token is not self._last_tokens:
            ttnn.deallocate(last_token)
        if len(parts) == 1:
            return parts[0]
        out = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for p in parts:
            ttnn.deallocate(p)
        return out

    def _block_last_tokens(self, n_blocks):
        """Last token of blocks 0 .. n_blocks - 1 (ratio * b + ratio - 1), fp32 [1, 1, 1, n_blocks]. The positions do
        not depend on the sequence: they are uploaded once, for every block the key caches can hold (or the longest
        prefill so far without them), and sliced per call; the caller frees a slice, never the table itself."""
        c = self.cfg
        held = 0 if self._last_tokens is None else self._last_tokens.shape[-1]
        if n_blocks > held:
            if self._last_tokens is not None:
                ttnn.deallocate(self._last_tokens)
            size = n_blocks if self._block_cache is None else max(n_blocks, self._block_cache.shape[-2])
            last = c.compress_ratio * torch.arange(size) + c.compress_ratio - 1
            self._last_tokens = self._put_float(last, (1, 1, 1, -1))
            held = size
        if n_blocks == held:
            return self._last_tokens
        return ttnn.slice(self._last_tokens, (0, 0, 0, 0), (1, 1, 1, n_blocks))

    def _put_float(self, values, shape):
        """Small fp32 TILE constant (positions are exact in fp32 below 2^24)."""
        return ttnn.from_torch(
            values.float().reshape(shape),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _prefill_tails(self, t0, t1):
        """Tail index rows of the sparse prefill queries t0 .. t1 - 1, from the store the model's layers share
        (IndexerConfig.tails). The store owns them: callers never free them."""
        c = self.cfg
        width = c.index_width - c.budget
        key = (t0, t1, c.compress_ratio, width)
        store = c.tails
        if key in store:
            store.move_to_end(key)
            return store[key]
        store[key] = self._put_indices(tail_rows(t0, t1, c.compress_ratio, width))
        while len(store) > SHARED_TAILS:
            ttnn.deallocate(store.popitem(last=False)[1])
        return store[key]

    # ---- Row-split prefill (one prompt on all mesh rows, tt/row_split.py) ----

    def forward_prefill_split(self, x, cos, sin, step):
        """One step of a row-split prefill. x [1, 1, C, H]: on mesh row r the step's tokens of row r, at positions
        step.start + r * C ..; cos / sin [1, 1, C, rope_dim] at those positions (per row) -> index rows uint32
        [1, 1, C, index_width] of row r's queries (module docstring), over the whole sequence so far.

        The step's token keys are gathered from all rows and written to every row's key caches (so every row holds the
        whole sequence's caches, as after a copied prefill); each row then scores its own queries. The plan keeps a step
        entirely below the budget (dense rows) or entirely at/above it (sparse rows, every query sees at least
        block_topk complete blocks)."""
        c = self.cfg
        T = x.shape[-2]
        S0, end = step.start, step.plan.end
        assert T == step.chunk, f"indexer split prefill of {T} tokens, step chunk {step.chunk}"
        assert self._block_cache is not None, "row-split prefill needs reset_state (the caches)"
        if not step.capturing:  # a capture runs after the prompt: the host position is already past it
            self.split_advance(step)
        dense = end <= c.budget
        assert dense or S0 >= c.budget, f"step [{S0}, {end}) straddles the QSA budget {c.budget}"

        q_raw, k = self._project(x)
        k_all = step.mesh_split.gather_rows(k, dim=2)  # [1, 1, rows * C, head_dim], positions S0 .. end - 1
        ttnn.deallocate(k)
        block_k = self._block_keys(k_all, start=S0, cache_rope=False, rope=self._split_block_rope(step))
        self._split_write_caches(k_all, block_k, step)
        ttnn.deallocate(k_all)
        ttnn.deallocate(block_k)

        if dense:
            ttnn.deallocate(q_raw)
            rows = step.input(
                ("qsa_dense_rows", c.index_width),
                self._split_dense_rows,
                ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            return ttnn.clone(rows, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # the caller frees its index rows
        q = self._queries(q_raw, cos, sin)
        ttnn.deallocate(q_raw)
        n_blocks = self._prefill_blocks(S0, end - S0)  # sparse steps start at the budget or later (S0 > 0)
        block_k = ttnn.slice(self._block_cache, (0, 0, 0, 0), (1, 1, n_blocks, c.head_dim))
        tokens = self._split_block_tokens(q, block_k, step)
        ttnn.deallocate(q)
        if n_blocks < self._block_cache.shape[-2]:  # a full-size slice may alias the cache: keep it
            ttnn.deallocate(block_k)
        width = c.index_width - c.budget
        tails = step.input(
            ("qsa_tails", c.compress_ratio, width),
            lambda s: self._split_tail_rows(s, width),
            ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        # Frees tokens, not the tails (a step input; the base method: SlotQSAIndexer's also frees the tails).
        return Qwen38QSAIndexer._sparse_indices(self, tokens, tails)

    def split_shape(self, plan):
        """Warm key (Qwen38FlashNextModel.ensure_warm) of the indexer in a row-split step of this plan
        (row_split.SplitStepPlan): dense, or sparse over _prefill_blocks columns."""
        if plan.end <= self.cfg.budget:
            return ("qsa_split_dense",)
        return ("qsa_split_sparse", self._prefill_blocks(plan.start, plan.end - plan.start))

    def _split_write_caches(self, k_all, block_k, step):
        """The step's token keys k_all [1, 1, rows * C, head_dim] (positions step.start ..) and pooled block keys into
        the decode caches (the same on every chip)."""
        end = step.plan.end
        assert self._key_cache is not None, "row-split prefill needs reset_state (the key caches)"
        assert end <= self._key_cache.shape[-2], f"prefill to {end} tokens exceeds the key caches"
        ttnn.fill_cache(self._key_cache, k_all, 0, update_idx=step.start)
        ttnn.fill_cache(self._block_cache, block_k, 0, update_idx=step.start // self.cfg.compress_ratio)

    def split_advance(self, step):
        """The host side of a row-split step (no device work): a new prompt starts at position 0 (rope_offset 0), and
        the indexer's running position moves to the step's end (the prompt length after the last step). A trace replay
        of the step runs only this (split_trace.py)."""
        if step.is_first:
            assert step.start == 0
            self._rope_offset = 0
            self._pos = 0  # a new prompt (one user per chip keeps no running position of its own)
        assert step.start == self._pos, f"step start {step.start} does not continue the sequence at {self._pos}"
        self._pos = step.n if step.is_last else step.plan.end

    def _split_block_rope(self, step):
        """Block-key RoPE (cos, sin) of the step's blocks (every ratio-th position from step.start, the same on every
        row): a step input, as the rows' RoPE (the indexer's sequence starts at 0, rope_offset 0)."""
        c = self.cfg
        assert self._rope_offset == 0, "row-split prefill starts its sequence at 0"

        def table(s, i):
            t = c.rope.host(torch.arange(s.start, s.plan.end, c.compress_ratio))[i]
            return t.reshape(1, 1, t.shape[0], t.shape[-1]).expand(s.rows, 1, t.shape[0], t.shape[-1]).contiguous()

        return tuple(step.input(("qsa_block_rope", i), lambda s, i=i: table(s, i), ttnn.bfloat16) for i in (0, 1))

    def _split_dense_rows(self, step):
        """Host index rows [rows, 1, chunk, index_width] of each row's dense queries (a step input)."""
        c = self.cfg
        host = torch.stack(
            [
                causal_rows(step.plan.row_start(r), step.plan.row_start(r) + step.chunk, c.index_width)
                for r in range(step.rows)
            ]
        )
        return host.to(torch.int32)[:, None]

    def _split_tail_rows(self, step, width):
        """Host tail index rows [rows, 1, chunk, width] of each row's sparse queries (a step input)."""
        c = self.cfg
        host = torch.stack(
            [
                tail_rows(step.plan.row_start(r), step.plan.row_start(r) + step.chunk, c.compress_ratio, width)
                for r in range(step.rows)
            ]
        )
        return host.to(torch.int32)[:, None]

    def _split_block_tokens(self, q, block_k, step):
        """Block selection of every query of row r's chunk (all sparse). As _sparse_block_tokens, with the query
        positions per mesh row. q [1, n_heads, C, head_dim] -> uint32 ROW_MAJOR [1, 1, C, budget]."""
        c = self.cfg
        T = q.shape[-2]
        n_blocks = block_k.shape[-2]
        rows = group_rows(c.n_heads, n_blocks)
        last_token = self._block_last_tokens(n_blocks)
        positions = step.positions()  # [mesh rows, C]
        parts = []
        for a in range(0, T, rows):
            b = min(a + rows, T)
            whole_q = (a, b) == (0, T)
            q_rows = q if whole_q else ttnn.slice(q, (0, 0, a, 0), (1, c.n_heads, b, c.head_dim))
            scores = self._block_scores(q_rows, block_k, per_head=True)  # [1, 1, b - a, n_blocks]
            if not whole_q:
                ttnn.deallocate(q_rows)
            query = step.input(
                ("qsa_query", a, b),
                lambda s, a=a, b=b: s.positions()[:, a:b].float().reshape(s.rows, 1, b - a, 1),
                ttnn.float32,
            )
            unseen = ttnn.gt(last_token, query)
            candidates = ttnn.where(unseen, float("-inf"), scores)
            ttnn.deallocate(unseen)
            ttnn.deallocate(scores)
            parts.append(self._block_tokens(candidates))
            ttnn.deallocate(candidates)
        if last_token is not self._last_tokens:
            ttnn.deallocate(last_token)
        if len(parts) == 1:
            return parts[0]
        out = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for p in parts:
            ttnn.deallocate(p)
        return out

    def forward_decode(self, x, pos=None):
        """One new token per call, at the next position p (after forward_prefill or earlier decode steps).
        x [1, 1, 1, H] TILE -> index row uint32 [1, 1, 1, index_width] over the key-cache positions (module docstring).
        pos: the caller's position for this token (e.g. the one it writes the attention KV cache at); it must equal p,
        so that the selection and the KV cache never refer to different positions.

        HF keeps every raw token key and re-pools all blocks at each step; here the pooled block keys are cached,
        and a block is pooled once, when its last token arrives."""
        c = self.cfg
        r = c.compress_ratio
        p = self._pos
        assert self._key_cache is not None, "forward_decode needs reset_state"
        assert pos is None or pos == p, f"decode position {pos} does not match the indexer's position {p}"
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
            return self._dense_indices(p, p + 1)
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

        # Blocks past n_blocks (cache padding / not complete yet) are not candidates: valid_length leaves them out.
        block_tokens = self._block_tokens(scores, valid_length=n_blocks)
        ttnn.deallocate(scores)
        tail = self._put_indices(tail_rows(p, p + 1, r, c.index_width - c.budget))
        out = self._sparse_indices(block_tokens, tail)
        ttnn.deallocate(tail)
        return out
