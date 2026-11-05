# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated attention + QSA of Qwen3.8-Flash-Next with one user per chip (tt/slots.py).

Chip (r, c) runs the whole attention block (24 query heads, both KV heads) for user c of mesh row r: the weights are
replicated over the row's columns (the qwen36 TPAttention code with the mesh's TP set to 1), every chip takes its
user's segment of the row's residual (mesh_partition over the columns) and the outputs are gathered back over the
row. Each chip owns its user's KV caches (fp8 by default, one [V | K] row cache per KV head) and QSA block cache.

Prefill: the new users go through their prompts chunk by chunk together, so a chunk has the same positions on every
chip; the chips whose user has no prompt left at the chunk (or is not new) skip every cache write. Decode: every chip
at its own position; cache rows are written at per-chip positions, cos / sin are per chip, and the QSA selection of
each chip uses its own visible blocks.

QSA decode keeps no raw token keys: the pooled key of the block in progress is accumulated per chip (the sum of its
keys so far, fp32) and written to the block cache when the block completes. A prefill leaves the sum of the prompt's
trailing partial block.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode, apply_partial_rope_prefill
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention
from models.demos.blackhole.qwen36.utils.substate import substate
from models.demos.qwen38_flash_next.tt.qsa_indexer import (
    COMPUTE_HIFI4,
    SENTINEL,
    IndexerConfig,
    Qwen38QSAIndexer,
    causal_rows,
    tail_rows,
)
from models.demos.qwen38_flash_next.tt.slots import SKIP, per_chip, per_chip_indices, per_chip_positions
from models.demos.qwen38_flash_next.tt.sparse_kv_cache import SparseKVCache


@dataclass
class PrefillChunk:
    """One prefill chunk of the new users: positions start .. start + length - 1 on every chip, the same for the
    whole model (built once per chunk, shared by the layers, freed after it)."""

    start: int
    length: int
    valid: torch.Tensor  # int [rows, cols]: how many of the chunk's tokens are the chip's prompt (0: no writes)
    ends: torch.Tensor  # bool [rows, cols]: the chip's prompt ends inside this chunk (after `valid` tokens)
    rows: object = None  # uint32 per chip: KV row position (start, or SKIP)
    blocks: object = None  # uint32 per chip: block cache row (start / ratio, or SKIP)
    tail: object = None  # bf16 [1, 1, 1, T_pad] per chip: 1 on the prompt's trailing partial block (ending chips)
    keep: object = None  # fp32 [1, 1, 1, 1] per chip: 0 where the prompt ends in this chunk, else 1

    @classmethod
    def build(cls, mesh, start, length, valid, ends, ratio):
        """valid / ends as above; ratio: the QSA block size."""
        valid = torch.as_tensor(valid)
        ends = torch.as_tensor(ends, dtype=torch.bool)
        assert not (ends & (valid == 0)).any(), "a prompt ends in a chunk it has no tokens in"
        writes = valid > 0
        chunk = cls(start, length, valid, ends)
        skip = torch.tensor(SKIP)
        chunk.rows = per_chip_positions(mesh, torch.where(writes, torch.tensor(start), skip))
        chunk.blocks = per_chip_positions(mesh, torch.where(writes, torch.tensor(start // ratio), skip))
        padded = -(-length // (ratio * ttnn.TILE_SIZE)) * ratio * ttnn.TILE_SIZE
        tail = torch.zeros(*valid.shape, 1, padded)
        for r, c in ends.nonzero().tolist():
            e = int(valid[r, c])
            tail[r, c, 0, e // ratio * ratio : e] = 1.0
        chunk.tail = per_chip(mesh, tail, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)  # [1, 1, 1, padded] per chip
        chunk.keep = per_chip(mesh, (~ends).float()[:, :, None, None], ttnn.float32, layout=ttnn.TILE_LAYOUT)
        return chunk

    def free(self):
        for t in (self.rows, self.blocks, self.tail, self.keep):
            if t is not None:
                ttnn.deallocate(t)


class SlotQSAIndexer(Qwen38QSAIndexer):
    """The QSA indexer of one attention layer with one user per chip. Keeps only the pooled block cache and the
    per-chip sum of the block in progress (no raw token keys); positions come from the caller (tt/slots.py)."""

    def reset_state(self, max_seq_len):
        super().reset_state(max_seq_len)
        ttnn.deallocate(self._key_cache)  # decode pools from the running block sum instead
        self._key_cache = None
        self._acc = ttnn.zeros(
            (1, 1, 1, self.cfg.head_dim),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._chunk = None

    # -------------------------------------------------------------------------------------------- prefill
    def prefill(self, x, cos, sin, chunk: PrefillChunk):
        """x [1, 1, T, H] (each chip its user's chunk), cos / sin at the chunk's positions -> index rows
        uint32 [1, 1, T, index_width] (the same positions on every chip; rows past a chip's prompt are unused)."""
        c = self.cfg
        T = x.shape[-2]
        end = chunk.start + T
        assert self._block_cache is not None, "SlotQSAIndexer.prefill needs reset_state"
        assert chunk.start % (c.compress_ratio * ttnn.TILE_SIZE) == 0, f"chunk start {chunk.start}"
        sparse = end // c.compress_ratio > c.block_topk
        align = c.compress_ratio * ttnn.TILE_SIZE
        T_pad = -(-T // align) * align
        if T_pad != T:
            x, cos, sin = (ttnn.pad(t, ((0, 0), (0, 0), (0, T_pad - T), (0, 0)), value=0.0) for t in (x, cos, sin))
        self._chunk = chunk
        try:
            return self._forward_aligned(x, cos, sin, chunk.start, T, sparse)
        finally:
            self._chunk = None

    def _write_prefill_caches(self, k, block_k, start, end):
        """Block keys at start / ratio on the chips that take part in the chunk; the prompt's trailing partial block
        into the running sum of the chips whose prompt ends here (the others keep theirs)."""
        chunk = self._chunk
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self._block_cache, block_k, self._zero_slot(), chunk.blocks, 0, 1, 0, direct_offset=True
        )
        tail = ttnn.matmul(chunk.tail, k, dtype=ttnn.float32, compute_kernel_config=COMPUTE_HIFI4)  # [1, 1, 1, D]
        kept = ttnn.multiply(self._acc, chunk.keep)
        ttnn.deallocate(self._acc)
        self._acc = ttnn.add(kept, tail)
        ttnn.deallocate(kept)
        ttnn.deallocate(tail)

    def _zero_slot(self):
        if getattr(self, "_slot", None) is None:
            self._slot = ttnn.zeros(
                (1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._slot

    # -------------------------------------------------------------------------------------------- decode
    def decode(self, x, positions, active):
        """One token per chip. x [1, 1, 1, H] (the chip's user's token), positions int [rows, cols] (each chip's
        position; anything for inactive chips), active bool [rows, cols] -> index rows uint32 [1, 1, 1, width]
        over each chip's own cache positions. Inactive chips write nothing and get a valid one-token row."""
        c = self.cfg
        r = c.compress_ratio
        p = torch.where(active, torch.as_tensor(positions), torch.zeros_like(torch.as_tensor(positions)))
        q_raw, k = self._project(x)

        # Running block sum: a token at a block start (p % ratio == 0) starts a new sum.
        keep = per_chip(self.mesh, (p % r != 0).float()[:, :, None, None], ttnn.float32, layout=ttnn.TILE_LAYOUT)
        k32 = ttnn.typecast(k, ttnn.float32)
        ttnn.deallocate(k)
        kept = ttnn.multiply(self._acc, keep)
        ttnn.deallocate(keep)
        acc = ttnn.add(kept, k32)
        ttnn.deallocate(kept)
        ttnn.deallocate(k32)
        completes = active & ((p + 1) % r == 0)
        if completes.any():
            self._store_block(acc, p, completes)
        # Inactive chips keep their sum (a paused user's block in progress must survive).
        hold = per_chip(self.mesh, active.float()[:, :, None, None], ttnn.float32, layout=ttnn.TILE_LAYOUT)
        self._acc = ttnn.add(ttnn.multiply(acc, hold), ttnn.multiply(self._acc, ttnn.rsub(hold, 1.0)))
        ttnn.deallocate(hold)
        ttnn.deallocate(acc)

        n = (p + 1) // r  # complete blocks each chip sees
        width = c.index_width
        dense = torch.stack(
            [
                torch.stack([causal_rows(*self._dense_span(int(p[i, j])), width)[0] for j in range(p.shape[1])])
                for i in range(p.shape[0])
            ]
        )  # [rows, cols, width]; only used where n <= block_topk
        if not (active & (n > c.block_topk)).any():
            ttnn.deallocate(q_raw)
            return per_chip(self.mesh, dense.to(torch.int32)[:, :, None], ttnn.uint32)

        cos, sin = self._chip_rope(p)
        q = self._queries(q_raw, cos, sin)
        ttnn.deallocate(q_raw)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        n_max = int(n[active].max())
        blocks_w = -(-n_max // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        blocks = ttnn.slice(self._block_cache, (0, 0, 0, 0), (1, 1, blocks_w, c.head_dim))
        scores = self._block_scores(q, blocks)  # [1, 1, 1, blocks_w]
        ttnn.deallocate(q)
        if blocks_w < self._block_cache.shape[-2]:
            ttnn.deallocate(blocks)
        last_token = self._block_last_tokens(blocks_w)
        query = per_chip(self.mesh, p.float()[:, :, None, None], ttnn.float32, layout=ttnn.TILE_LAYOUT)
        unseen = ttnn.gt(last_token, query)
        ttnn.deallocate(query)
        if last_token is not self._last_tokens:
            ttnn.deallocate(last_token)
        candidates = ttnn.where(unseen, float("-inf"), scores)
        ttnn.deallocate(unseen)
        ttnn.deallocate(scores)
        tokens = self._block_tokens_keep_sentinels(candidates)  # [1, 1, 1, budget]
        ttnn.deallocate(candidates)
        tails = torch.stack(
            [
                torch.stack(
                    [tail_rows(int(p[i, j]), int(p[i, j]) + 1, r, width - c.budget)[0] for j in range(p.shape[1])]
                )
                for i in range(p.shape[0])
            ]
        )
        tail = per_chip(self.mesh, tails.to(torch.int32)[:, :, None], ttnn.uint32)
        sparse_row = self._sparse_indices(tokens, tail)
        ttnn.deallocate(tail)

        # Per chip: the sparse row where it sees more than block_topk blocks, its dense row otherwise.
        use_sparse = (active & (n > c.block_topk))[:, :, None, None].expand(-1, -1, 1, width)
        ones = torch.full(use_sparse.shape, SENTINEL, dtype=torch.int64)
        mask = torch.where(use_sparse, ones, torch.zeros_like(ones)).to(torch.int32)
        inv = torch.where(use_sparse, torch.zeros_like(ones), ones).to(torch.int32)
        out = self._select_rows(sparse_row, dense.to(torch.int32)[:, :, None], mask, inv)
        ttnn.deallocate(sparse_row)
        return out

    def _dense_span(self, p):
        """causal_rows' (t0, t1) of a decode row at position p: its own row while p keeps every token, else any valid
        row (that chip takes its sparse row)."""
        return (p, p + 1) if p < self.cfg.dense_rows else (0, 1)

    def _store_block(self, acc, p, completes):
        """Pooled key of the completed blocks (sum / ratio, k_layernorm, RoPE at the block start) into the block
        cache at block p // ratio, on the completing chips only (paged_update_cache, -1 skips)."""
        c = self.cfg
        r = c.compress_ratio
        pooled = ttnn.typecast(ttnn.multiply(acc, 1.0 / r), ttnn.bfloat16)
        normed = self._norm(pooled, self.k_norm)
        ttnn.deallocate(pooled)
        cos, sin = self._chip_rope(p + 1 - r)
        block = apply_partial_rope_prefill(normed, cos, sin, 1, c.rope_dim)  # [1, 1, 1, D]
        for t in (normed, cos, sin):
            ttnn.deallocate(t)
        index = per_chip_indices(self.mesh, torch.where(completes, (p // r), torch.full_like(p, -1)))
        row = ttnn.to_memory_config(block, self._row_shard())
        ttnn.deallocate(block)
        ttnn.experimental.paged_update_cache(self._block_cache, row, update_idxs_tensor=index)
        ttnn.deallocate(row)
        ttnn.deallocate(index)

    def _row_shard(self):
        """One block key [1, 1, 1, head_dim] as paged_update_cache wants it: height-sharded on one core."""
        return ttnn.create_sharded_memory_config(
            shape=(ttnn.TILE_SIZE, self.cfg.head_dim),
            core_grid=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def _chip_rope(self, positions):
        """(cos, sin) [1, 1, 1, rope_dim] per chip at its own position (int [rows, cols], clamped at 0)."""
        p = torch.as_tensor(positions).clamp(min=0) + self._rope_offset
        cos, sin = self.cfg.rope.host(p.flatten())
        shape = (*p.shape, 1, cos.shape[-1])
        return (per_chip(self.mesh, t.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for t in (cos, sin))

    def _block_tokens_keep_sentinels(self, scores):
        """As _block_tokens, for rows that may have fewer candidates than block_topk: topk_large_indices returns
        SENTINEL for their missing blocks, and those stay SENTINEL in all ratio slots (a valid block id is below
        2^31, so its top bit marks the sentinels)."""
        c = self.cfg
        shift = c.compress_ratio.bit_length() - 1
        bf = ttnn.typecast(scores, ttnn.bfloat16)
        rm = ttnn.to_layout(bf, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(bf)
        blocks = ttnn.experimental.topk_large_indices(rm, k=c.block_topk)
        ttnn.deallocate(rm)
        blocks_t = ttnn.to_layout(blocks, ttnn.TILE_LAYOUT)
        ttnn.deallocate(blocks)
        hi = ttnn.bitwise_right_shift(blocks_t, 31)
        fill = ttnn.bitwise_or(hi, ttnn.bitwise_left_shift(hi, 1))  # ratio - 1 (= 3) on sentinel blocks
        ttnn.deallocate(hi)
        first = ttnn.bitwise_or(ttnn.bitwise_left_shift(blocks_t, shift), fill)
        ttnn.deallocate(blocks_t)
        ttnn.deallocate(fill)
        parts = [first] + [ttnn.bitwise_or(first, o) for o in range(1, c.compress_ratio)]
        tokens = ttnn.concat(parts, dim=-1)
        for part in parts:
            ttnn.deallocate(part)
        out = ttnn.to_layout(tokens, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tokens)
        return out

    def _select_rows(self, sparse_row, dense, mask, inv):
        """(sparse & mask) | (dense & inv) per chip, uint32 ROW_MAJOR [1, 1, 1, width]."""
        sparse_t = ttnn.to_layout(sparse_row, ttnn.TILE_LAYOUT)
        dense_t = per_chip(self.mesh, dense, ttnn.uint32, layout=ttnn.TILE_LAYOUT)
        mask_t = per_chip(self.mesh, mask, ttnn.uint32, layout=ttnn.TILE_LAYOUT)
        inv_t = per_chip(self.mesh, inv, ttnn.uint32, layout=ttnn.TILE_LAYOUT)
        a = ttnn.bitwise_and(sparse_t, mask_t)
        b = ttnn.bitwise_and(dense_t, inv_t)
        out_t = ttnn.bitwise_or(a, b)
        for t in (sparse_t, dense_t, mask_t, inv_t, a, b):
            ttnn.deallocate(t)
        out = ttnn.to_layout(out_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out_t)
        return out


class _FullHeads:
    """The model args as TPAttention sees them when one chip runs every head: TP 1, one user per chip."""

    def __init__(self, args):
        self._args = args

    # The TP-tuned program configs and sharded weight layouts are for the per-device head slice: off.
    OFF = ("proj_1d_decode", "attn_qkv_fused_weight_memcfg", "attn_qg_weight_memcfg", "attn_wo_weight_memcfg")

    def __getattr__(self, name):
        if name == "n_local_heads":
            return self._args.n_heads
        if name == "n_local_kv_heads":
            return self._args.n_kv_heads
        if name == "tp":
            return 1
        if name == "max_batch_size":
            return 1
        if name in self.OFF:
            return None
        return getattr(self._args, name)


def load_attention_weights_full(mesh, sd, args, cache_dir=None):
    """One attention layer's weights, whole on every chip (the TPAttention names: wqkv = q_proj with q / gate
    interleaved per head, wk, wv, wo; zero-centred q / k norms as 1 + w)."""
    cache_dir = None if cache_dir is None else Path(cache_dir)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def put(name, w):
        return ttnn.as_tensor(
            w.to(torch.bfloat16).T.contiguous(),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            cache_file_name=None if cache_dir is None else str(cache_dir / f"{name}.full"),
        )

    return {
        "wqkv": put("wqkv", sd["q_proj.weight"]),
        "wk": put("wk", sd["k_proj.weight"]),
        "wv": put("wv", sd["v_proj.weight"]),
        "wo": put("wo", sd["o_proj.weight"]),
        "q_norm": tpc.replicate(sd["q_norm.weight"].to(torch.float32) + 1.0, mesh, None),
        "k_norm": tpc.replicate(sd["k_norm.weight"].to(torch.float32) + 1.0, mesh, None),
    }


class Qwen38SlotAttention(TPAttention):
    def __init__(self, mesh, args, sd, tt_ccl, cache_dir=None, indexer_cfg=None, kv_dtype=ttnn.fp8_e4m3):
        """sd: one layer's self_attn weights (HF names relative to `self_attn.`). cache_dir: weight cache directory
        (the indexer's in its indexer/ subdirectory). kv_dtype: the KV cache rows (fp8_e4m3 or bfloat16)."""
        full = _FullHeads(args)
        super().__init__(mesh, full, load_attention_weights_full(mesh, sd, args, cache_dir), tt_ccl)
        assert not self._dram_sharded and not self._fused_qkv, "one chip per user uses the plain projections"
        assert self.NH % self.NKV == 0, f"{self.NH} query heads over {self.NKV} KV heads"
        # A prefill pass writes whole 128-token chunks (the last one padded): they must end inside the caches, whose
        # per-chip write (update_padded_kv_cache with a device-side position) the host cannot bound-check.
        assert args.max_seq_len % 128 == 0, f"max_seq_len {args.max_seq_len} must be a multiple of 128"
        self.model_args = args
        self.group = self.NH // self.NKV
        self.kv_dtype = kv_dtype
        indexer_sd = sd.sub("indexer.") if hasattr(sd, "sub") else substate(sd, "indexer")
        self.indexer = SlotQSAIndexer(
            mesh,
            indexer_cfg or IndexerConfig.from_args(args),
            indexer_sd,
            cache_dir=None if cache_dir is None else Path(cache_dir) / "indexer",
        )
        self.kv_caches = None

    def reset_state(self):
        """Allocate the per-chip caches (kept across users: a query reads only rows its user wrote)."""
        if self.kv_caches is None:
            self.kv_caches = [
                SparseKVCache(self.mesh, self.model_args.max_seq_len, self.HD, dtype=self.kv_dtype)
                for _ in range(self.NKV)
            ]
            self.indexer.reset_state(self.model_args.max_seq_len)

    def set_rope_offset(self, offset):
        """Tests: the users' RoPE positions start at offset (callers pass cos / sin from there) while the caches stay
        indexed from 0, as HF with offset position ids and no earlier tokens. A multiple of the QSA block size."""
        assert offset % self.indexer.cfg.compress_ratio == 0, f"rope offset {offset}"
        self.reset_state()  # first: the indexer's reset_state clears the offset
        self.indexer._rope_offset = offset

    def _own_segment(self, x):
        """Row residual [1, 1, cols * N, dim] (replicated over the row) -> this chip's user's [1, 1, N, dim]. A TILE
        tensor splits only at whole tiles, so a segment of fewer rows (decode: one token per user) is cut row-major."""
        axis = self.model_args.tp_axis
        if (x.shape[-2] // self.mesh.shape[axis]) % ttnn.TILE_SIZE == 0:
            return ttnn.mesh_partition(x, dim=2, cluster_axis=axis)
        rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        part = ttnn.mesh_partition(rm, dim=2, cluster_axis=axis)
        ttnn.deallocate(rm)
        out = ttnn.to_layout(part, ttnn.TILE_LAYOUT)
        ttnn.deallocate(part)
        return out

    def _gather_row(self, y):
        """Each chip's [1, 1, N, dim] -> the row's [1, 1, cols * N, dim] in user order, on every chip of the row."""
        return ttnn.all_gather(y, dim=2, cluster_axis=self.model_args.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def forward_prefill_slots(self, x_row, cos, sin, chunk: PrefillChunk):
        """A prefill chunk of the new users. x_row [1, 1, cols * N, dim], cos / sin [1, 1, N, rope_dim] at the
        chunk's positions -> [1, 1, cols * N, dim]."""
        self.reset_state()
        tw, NH, NKV = self.tw, self.NH, self.NKV
        x = self._own_segment(x_row)
        N = x.shape[-2]
        indices = self.indexer.prefill(x, cos, sin, chunk)
        qg, kp, vp = self._qkv(x)
        ttnn.deallocate(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, N)
        L1 = ttnn.L1_MEMORY_CONFIG
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_prefill(q, cos, sin, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos, sin, NKV, self.rope_dim)
        for g, cache in enumerate(self.kv_caches):
            k_g = ttnn.slice(k, (0, g, 0, 0), (1, g + 1, N, self.HD))
            v_g = ttnn.slice(v, (0, g, 0, 0), (1, g + 1, N, self.HD))
            cache.write_at(k_g, v_g, chunk.rows)
            ttnn.deallocate(k_g)
            ttnn.deallocate(v_g)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        attn = self._attend_groups(q, indices)
        ttnn.deallocate(q)
        ttnn.deallocate(indices)
        attn = self._concat_heads(attn)
        gated = ttnn.multiply(attn, ttnn.sigmoid(gate_flat, memory_config=L1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        y = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        out = self._gather_row(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(y)
        return out

    def forward_decode_slots(self, x_row, cos, sin, rows, positions, active):
        """One token per chip. x_row [1, 1, cols, dim]; cos / sin [1, 1, 1, rope_dim] per chip (apply_partial_rope
        decode layout); rows: uint32 per chip, the KV row to write (SKIP: inactive); positions / active: the host
        view (tt/slots.py) -> [1, 1, cols, dim]."""
        self.reset_state()
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        L1 = ttnn.L1_MEMORY_CONFIG
        x = self._own_segment(x_row)  # [1, 1, 1, dim]
        indices = self.indexer.decode(x, positions, active)
        qg, kp, vp = self._qkv(x)
        ttnn.deallocate(x)
        q, gate, k, v = self._make_heads_decode(qg, kp, vp, 1)  # q [1, 1, NH, HD], k / v [1, 1, NKV, HD]
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_decode(q, cos, sin, NH, 1, self.rope_dim)
        k = apply_partial_rope_decode(k, cos, sin, NKV, 1, self.rope_dim)
        for g, cache in enumerate(self.kv_caches):
            k_g = ttnn.slice(k, (0, 0, g, 0), (1, 1, g + 1, HD))
            v_g = ttnn.slice(v, (0, 0, g, 0), (1, 1, g + 1, HD))
            cache.write_at(k_g, v_g, rows)
            ttnn.deallocate(k_g)
            ttnn.deallocate(v_g)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        q_heads = ttnn.transpose(q, 1, 2)  # [1, NH, 1, HD]
        ttnn.deallocate(q)
        attn = self._attend_groups(q_heads, indices)
        ttnn.deallocate(q_heads)
        ttnn.deallocate(indices)
        attn_out = ttnn.to_memory_config(ttnn.transpose(attn, 1, 2), L1)  # [1, 1, NH, HD]
        ttnn.deallocate(attn)
        gated = ttnn.multiply(attn_out, ttnn.sigmoid(gate, memory_config=L1), memory_config=L1)
        ttnn.deallocate(attn_out)
        ttnn.deallocate(gate)
        flat = self._concat_heads_decode(gated, 1)
        y = self._wo_proj(flat, tw["wo"])
        ttnn.deallocate(flat)
        y = ttnn.reshape(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG), (1, 1, 1, y.shape[-1]))
        out = self._gather_row(y)
        ttnn.deallocate(y)
        return out

    def _attend_groups(self, q, indices):
        """q [1, NH, S, HD]: query heads g * group .. (g + 1) * group - 1 attend over KV head g's cache rows."""
        S = q.shape[2]
        outs = []
        for g, cache in enumerate(self.kv_caches):
            q_g = ttnn.slice(q, (0, g * self.group, 0, 0), (1, (g + 1) * self.group, S, self.HD))
            outs.append(cache.attend(q_g, indices, self.scale))
            ttnn.deallocate(q_g)
        out = ttnn.concat(outs, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for o in outs:
            ttnn.deallocate(o)
        return out
