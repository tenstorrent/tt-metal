# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated full attention of Qwen3.8-Flash-Next with QSA sparse attention, on Blackhole Galaxy.

Reference: HF Qwen4ExpTextAttention. Same block as the Qwen3.6 one (qwen36 TPAttention: 2D TP, gated output,
partial RoPE, replicated KV heads), plus the QSA indexer (tt/qsa_indexer.py): every query attends only to the tokens
the indexer selected (all of them up to the budget), gathered from the KV cache by index (tt/sparse_kv_cache.py,
ttnn.transformer.sparse_sdpa) in prefill and decode alike. The cost per query is bounded by the budget, not by the
sequence length.

Kept separate from qwen36 so that Qwen3.8-only changes never touch the validated Qwen3.6 model: the class inherits
TPAttention for the weights, projections and head layouts, and owns its KV cache, prefill and decode.

Simulator: under TT_METAL_SIMULATOR the attention is computed from plain ops instead (the index rows turned into a
dense mask on the host, then matmul, mask, softmax, matmul, all without packer L1 accumulation, which ttsim does not
model): the same math at simulator lengths. Hardware always runs sparse_sdpa.

Op-count reductions over TPAttention's block (Task 50) are switchable through AttentionOpts, all on by default.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode, apply_partial_rope_prefill
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention, load_attention_weights_tp
from models.demos.blackhole.qwen36.utils.substate import substate
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig, Qwen38QSAIndexer, kept_tokens
from models.demos.qwen38_flash_next.tt.sparse_kv_cache import SparseKVCache

# Simulator-only attention: no packer L1 accumulation (ttsim aborts on it), exact softmax.
COMPUTE_NO_L1_ACC = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)


@dataclass(frozen=True)
class AttentionOpts:
    """Op-count reductions over TPAttention's block (Task 50), each switchable so its effect can be measured.
    norm_weight_in_rms_norm: the q/k norm weight inside ttnn.rms_norm instead of a separate multiply.
    sigmoid_in_gate_multiply: sigmoid(gate) fused into the output-gate multiply as its b-input activation.
    full_head_rope: one full-width rotary op per tensor instead of the partial RoPE's slice / rotate / concat: the
        q/k head dims are permuted at load time (full_head_rope_permutation) and the tables cover the whole head
        (full_head_tables). The QSA indexer keeps the partial tables."""

    norm_weight_in_rms_norm: bool = True
    sigmoid_in_gate_multiply: bool = True
    full_head_rope: bool = True


def full_head_rope_permutation(head_dim, rope_dim):
    """[head_dim] int64: the original head-dim index at each permuted position. HF's partial RoPE rotates the first
    rope_dim dims with rotate-half pairs (i, i + rope_dim / 2); a full-width rotate-half pairs (p, p + head_dim / 2).
    The rotary dims move to [0, rope_dim / 2) and [head_dim / 2, head_dim / 2 + rope_dim / 2), the pass-through dims
    fill the rest in order, and the full-width tables (full_head_tables) have cos 1 / sin 0 there. Applied to q and k
    alike (and their norm weights), so q . k, and with it the attention, is unchanged; v is not permuted."""
    half, rope_half = head_dim // 2, rope_dim // 2
    rotary_lo, rotary_hi = list(range(rope_half)), list(range(rope_half, rope_dim))
    passthrough = list(range(rope_dim, head_dim))
    lo_pass = half - rope_half  # pass-through dims before the upper rotary block
    return torch.tensor(rotary_lo + passthrough[:lo_pass] + rotary_hi + passthrough[lo_pass:])


def full_head_table_host(table, head_dim, fill):
    """Host reference of full_head_tables: a partial cos or sin table [..., rope_dim] (tt/rope.py: the two halves
    equal, YaRN's attention scaling already applied) -> [..., head_dim] in the permuted layout, `fill` (1 for cos,
    0 for sin) on the pass-through dims, which must not be scaled."""
    rope_half, half = table.shape[-1] // 2, head_dim // 2
    pad = torch.full((*table.shape[:-1], half - rope_half), fill, dtype=table.dtype)
    return torch.cat([table[..., :rope_half], pad, table[..., rope_half:], pad], dim=-1)


def _full_head_table(mesh, table, head_dim, fill):
    """full_head_table_host on device: table [1, 1, N, rope_dim] TILE -> [1, 1, N, head_dim].
    Device ops only (the pass-through block is made from the table, not uploaded): the model builds these tables inside
    traced prefill and decode steps, where a host write is not allowed."""
    rope_dim = table.shape[-1]
    rope_half, half, n = rope_dim // 2, head_dim // 2, table.shape[-2]
    pad_width = half - rope_half
    assert pad_width % rope_half == 0, f"pass-through width {pad_width} is not a multiple of {rope_half}"
    lo = ttnn.slice(table, (0, 0, 0, 0), (1, 1, n, rope_half))
    hi = ttnn.slice(table, (0, 0, 0, rope_half), (1, 1, n, rope_dim))
    zeros = ttnn.multiply(lo, 0.0)  # the table is finite: exact zeros
    pad = ttnn.repeat(zeros, (1, 1, 1, pad_width // rope_half))
    ttnn.deallocate(zeros)
    if fill != 0.0:
        filled = ttnn.add(pad, fill)
        ttnn.deallocate(pad)
        pad = filled
    out = ttnn.concat([lo, pad, hi, pad], dim=-1)
    for t in (lo, hi, pad):
        ttnn.deallocate(t)
    return out


def full_head_tables(mesh, cos, sin, head_dim, decode_heads=None):
    """Full-head RoPE tables (AttentionOpts.full_head_rope) from tt/rope.py's partial ones, on device, so they match
    cos / sin position for position (chunked prefill, rope_offset, decode).
    Prefill: cos / sin [1, 1, S, rope_dim] -> [1, 1, S, head_dim].
    Decode (one user per mesh row): cos / sin [1, 1, 1, rope_dim] -> [1, 1, decode_heads, head_dim], every row the
    same: rotary_embedding_hf's prefill mode with the heads in the sequence dim (q has decode_heads rows, k fewer;
    the op reads the rows it needs). The caller keeps ownership of cos / sin."""
    out = []
    for table, fill in ((cos, 1.0), (sin, 0.0)):
        if decode_heads is not None:
            assert table.shape[1] == 1, f"full-head decode tables: one user per mesh row, got {tuple(table.shape)}"
            table = ttnn.reshape(table, (1, 1, 1, table.shape[-1]))
        full = _full_head_table(mesh, table, head_dim, fill)
        if decode_heads is not None:
            rows = ttnn.repeat(full, (1, 1, decode_heads, 1))
            ttnn.deallocate(full)
            full = rows
        out.append(full)
    return tuple(out)


def _permute_qk_head_dims(sd, n_kv_heads, head_dim, perm):
    """q/k projection rows and q/k norm weights with the head dims permuted (full_head_rope_permutation). q_proj rows
    are [q (head_dim) | gate (head_dim)] per head: only the q rows move."""
    q = sd["q_proj.weight"]
    n_heads = q.shape[0] // (2 * head_dim)
    q = q.reshape(n_heads, 2, head_dim, -1).clone()
    q[:, 0] = q[:, 0, perm]
    k = sd["k_proj.weight"].reshape(n_kv_heads, head_dim, -1)[:, perm]
    return {
        "q_proj.weight": q.reshape(n_heads * 2 * head_dim, -1),
        "k_proj.weight": k.reshape(n_kv_heads * head_dim, -1),
        "q_norm.weight": sd["q_norm.weight"][perm],
        "k_norm.weight": sd["k_norm.weight"][perm],
    }


def _norm_gamma(mesh, weight):
    """HF zero-centred q/k norm weight [HD] -> ttnn.rms_norm weight 1 + w, ROW_MAJOR [1, 1, HD / 32, 32], replicated."""
    gamma = (weight.to(torch.float32) + 1.0).reshape(1, 1, -1, ttnn.TILE_SIZE).to(torch.bfloat16)
    return ttnn.from_torch(
        gamma,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


class AttentionOpsMixin:
    """AttentionOpts items 1 and 2 for an attention block, shared by Qwen38Attention and the one-user-per-chip
    Qwen38SlotAttention. Needs self.opts, self.tw (q_norm / k_norm as 1 + w) and, with norm_weight_in_rms_norm,
    self.q_gamma / self.k_gamma (init_norm_weights)."""

    def init_norm_weights(self, mesh, q_norm, k_norm):
        """The q / k norm weights as ttnn.rms_norm weights (AttentionOpts.norm_weight_in_rms_norm)."""
        if self.opts.norm_weight_in_rms_norm:
            self.q_gamma = _norm_gamma(mesh, q_norm)
            self.k_gamma = _norm_gamma(mesh, k_norm)

    def _qk_norm(self, q, k):
        """Per-head RMSNorm of q and k with the zero-centred HF weights (1 + w)."""
        L1 = ttnn.L1_MEMORY_CONFIG
        if self.opts.norm_weight_in_rms_norm:
            q_normed = ttnn.rms_norm(q, epsilon=1e-6, weight=self.q_gamma, memory_config=L1)
            k_normed = ttnn.rms_norm(k, epsilon=1e-6, weight=self.k_gamma, memory_config=L1)
            return q_normed, k_normed
        q_normed = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), self.tw["q_norm"], memory_config=L1)
        k_normed = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), self.tw["k_norm"], memory_config=L1)
        return q_normed, k_normed

    def _gated(self, attn, gate, memory_config):
        """attn * sigmoid(gate), the attention output gate."""
        if self.opts.sigmoid_in_gate_multiply:
            return ttnn.multiply(
                attn, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=memory_config
            )
        return ttnn.multiply(attn, ttnn.sigmoid(gate, memory_config=ttnn.L1_MEMORY_CONFIG), memory_config=memory_config)


class Qwen38Attention(AttentionOpsMixin, TPAttention):
    def __init__(self, mesh, args, sd, tt_ccl, cache_dir=None, indexer_cfg=None, opts=AttentionOpts()):
        """sd: one layer's self_attn weights with HF names relative to `self_attn.` (q_proj, k_proj, v_proj,
        o_proj, q_norm, k_norm and indexer.*); a lazy checkpoint view stays lazy.
        cache_dir: device-weight cache directory of the attention weights (as for load_attention_weights_tp); the
        indexer's go to its indexer/ subdirectory.
        indexer_cfg: QSA indexer config; defaults to the model's (IndexerConfig.from_args).
        opts: op-count reductions (AttentionOpts), all on by default."""
        attn_sd, attn_cache_dir = sd, cache_dir
        if opts.full_head_rope:
            perm = full_head_rope_permutation(args.head_dim, args.rope_head_dim)
            attn_sd = {**dict(sd), **_permute_qk_head_dims(sd, args.n_kv_heads, args.head_dim, perm)}
            # Permuted q/k weights: their own cache files, never the unpermuted ones.
            attn_cache_dir = None if cache_dir is None else Path(cache_dir) / "full_head_rope"
        super().__init__(mesh, args, load_attention_weights_tp(mesh, attn_sd, args, cache_dir=attn_cache_dir), tt_ccl)
        # The indexer reads the full hidden state; the fused all-gather in-projection would hand forward_prefill
        # a K-sharded x.
        assert not self._fuse_agmm, "QSA needs the replicated attention input (fused AG in-projection is on)"
        assert self.NKV == 1, f"the sparse KV cache holds one KV head per device, got {self.NKV}"
        # The indexer's caches are whole 128-position tiles of blocks.
        assert args.max_seq_len % 128 == 0, f"max_seq_len {args.max_seq_len} must be a multiple of 128 (QSA)"
        indexer_sd = sd.sub("indexer.") if hasattr(sd, "sub") else substate(sd, "indexer")
        self.indexer = Qwen38QSAIndexer(
            mesh,
            indexer_cfg or IndexerConfig.from_args(args),
            indexer_sd,
            cache_dir=None if cache_dir is None else Path(cache_dir) / "indexer",
        )
        self.kv_cache = None  # SparseKVCache, see reset_state
        self.opts = opts
        self.init_norm_weights(mesh, attn_sd["q_norm.weight"], attn_sd["k_norm.weight"])

    def _rope(self, q, k, cos_tt, sin_tt, cos_full, sin_full, memory_config, decode_batch=None):
        """RoPE of q and k: the full-head rotary op per tensor (AttentionOpts.full_head_rope; tables from cos_full /
        sin_full, or built here from cos / sin when not given) or the partial RoPE. Prefill: q / k [1, heads, S, HD];
        decode (decode_batch = B = 1): [1, B, heads, HD], the heads in the sequence dim of the full-head op.
        The full-head op consumes q and k (as the partial RoPE helpers leave them, their caller keeps them)."""
        if not self.opts.full_head_rope:
            if decode_batch is None:
                q_roped = apply_partial_rope_prefill(q, cos_tt, sin_tt, self.NH, self.rope_dim)
                k_roped = apply_partial_rope_prefill(k, cos_tt, sin_tt, self.NKV, self.rope_dim)
            else:
                q_roped = apply_partial_rope_decode(q, cos_tt, sin_tt, self.NH, decode_batch, self.rope_dim)
                k_roped = apply_partial_rope_decode(k, cos_tt, sin_tt, self.NKV, decode_batch, self.rope_dim)
            return q_roped, k_roped
        owned = cos_full is None
        if owned:
            heads = None if decode_batch is None else self.NH
            cos_full, sin_full = full_head_tables(self.mesh, cos_tt, sin_tt, self.HD, decode_heads=heads)
        roped = []
        for t in (q, k):
            roped.append(
                ttnn.experimental.rotary_embedding_hf(
                    t, cos_full, sin_full, is_decode_mode=False, memory_config=memory_config
                )
            )
            ttnn.deallocate(t)
        if owned:
            ttnn.deallocate(cos_full)
            ttnn.deallocate(sin_full)
        return roped

    def reset_state(self):
        """New sequence: reset the indexer's key caches. The KV cache is allocated once and kept: a query's index row
        names only positions written before it (the prompt rows in prefill, every earlier row in decode), so rows left
        from an earlier sequence are never read."""
        if self.kv_cache is None:
            self.kv_cache = SparseKVCache(self.mesh, self.args.max_seq_len, self.HD)
        self.indexer.reset_state(self.args.max_seq_len)

    def forward_prefill(
        self,
        x,
        cos_tt,
        sin_tt,
        valid_len=None,
        start=0,
        rope_offset=0,
        runtime_kv_positions=None,
        runtime_indexer_key_positions=None,
        runtime_indexer_block_positions=None,
        cos_full=None,
        sin_full=None,
    ):
        """Prefill with QSA of the tokens at positions start .. start + S - 1. x [1,1,S,dim] replicated on the row;
        cos/sin [1,1,S,rope_dim] at those positions. start 0 begins a new sequence; a later chunk (start a multiple
        of 128, where the previous chunk ended) also attends to the earlier rows of the KV cache.
        valid_len: the first valid_len of the S tokens are real, the rest right padding (the sequence's last chunk;
        causal, so the real outputs do not see it); decode continues at start + valid_len, overwriting the padding's
        KV cache rows before it attends to them.
        rope_offset: RoPE position of the first token, when cos / sin start there (Qwen38QSAIndexer.forward_prefill);
        the caches stay indexed from 0, and decode passes cur_pos and pos as cache indices.
        cos_full / sin_full: full_head_tables(cos, sin) (AttentionOpts.full_head_rope); built here when not given (the
        model builds them once per step for all layers)."""
        tw = self.tw
        S = x.shape[-2]
        if self.kv_cache is None:
            self.reset_state()
        indices = self.indexer.forward_prefill(
            x,
            cos_tt,
            sin_tt,
            valid_len,
            start=start,
            rope_offset=rope_offset,
            runtime_key_positions=runtime_indexer_key_positions,
            runtime_block_positions=runtime_indexer_block_positions,
        )

        qg, kp, vp = self._qkv(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, S)
        q, k = self._qk_norm(q, k)
        q, k = self._rope(q, k, cos_tt, sin_tt, cos_full, sin_full, ttnn.L1_MEMORY_CONFIG)

        if runtime_kv_positions is None:
            self.kv_cache.write(k, v, start)
        else:
            self.kv_cache.write_prefill_at(k, v, runtime_kv_positions)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        attn = self._attend(q, indices, start + S)
        ttnn.deallocate(q)
        ttnn.deallocate(indices)

        attn = self._concat_heads(attn)
        gated = self._gated(attn, gate_flat, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)

    def forward_prefill_split(self, x, cos_tt, sin_tt, step, cos_full=None, sin_full=None):
        """One step of a row-split prefill (tt/row_split.py). x [1, 1, C, dim]: on mesh row r the step's tokens of row
        r; cos / sin [1, 1, C, rope_dim] at their positions (per row) -> [1, 1, C, dim] like forward_prefill. The
        step's K / V of all rows are written to every row's KV cache before any row attends, so each row's queries see
        the whole sequence up to themselves. cos_full / sin_full: as for forward_prefill (with full_head_rope the q / k
        weights are permuted at load, so the split must take the same RoPE)."""
        tw = self.tw
        S = x.shape[-2]
        if self.kv_cache is None:
            self.reset_state()
        indices = self.indexer.forward_prefill_split(x, cos_tt, sin_tt, step)

        qg, kp, vp = self._qkv(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, S)
        q, k = self._qk_norm(q, k)
        q, k = self._rope(q, k, cos_tt, sin_tt, cos_full, sin_full, ttnn.L1_MEMORY_CONFIG)

        gathered = []
        for t in (k, v):  # [1, 1, C, HD] (one KV head) -> [1, 1, rows * C, HD], positions step.start .. end - 1
            gathered.append(step.mesh_split.gather_rows(t, dim=2))  # output in DRAM
            ttnn.deallocate(t)
        k_all, v_all = gathered
        self.kv_cache.write(k_all, v_all, step.start)  # positions step.start .. step.plan.end - 1
        ttnn.deallocate(k_all)
        ttnn.deallocate(v_all)
        attn = self._attend(q, indices, step.plan.end)
        ttnn.deallocate(q)
        ttnn.deallocate(indices)

        attn = self._concat_heads(attn)
        gated = self._gated(attn, gate_flat, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)

    def forward_decode(self, x, cur_pos_tt, cos_tt, sin_tt, page_table=None, pos=None, cos_full=None, sin_full=None):
        """One decode step with QSA. x [1,1,B,dim] replicated on the row; cos / sin as for
        TPAttention.forward_decode. One user per mesh row (B = 1): the indexer keeps one sequence.
        The cache row is written at the indexer's position (host side); cur_pos_tt is not read.
        pos: the host value of cur_pos_tt, checked against the indexer's own count.
        cos_full / sin_full: full_head_tables(cos, sin, decode_heads=n_local_heads), as for forward_prefill."""
        assert page_table is None and not self.use_paged, "QSA decode supports the internal KV cache only"
        assert self.B == 1, "QSA decode keeps one sequence per mesh row (max_batch_size=1)"
        tw, B = self.tw, self.B
        L1 = ttnn.L1_MEMORY_CONFIG
        if self.kv_cache is None:
            self.reset_state()
        indices = self.indexer.forward_decode(x, pos)  # [1, 1, 1, width]
        pos = self.indexer._pos - 1  # this token's position

        qg, kp, vp = self._qkv(x)
        q, gate, k, v = self._make_heads_decode(qg, kp, vp, B)
        q, k = self._qk_norm(q, k)
        q, k = self._rope(q, k, cos_tt, sin_tt, cos_full, sin_full, ttnn.DRAM_MEMORY_CONFIG, decode_batch=B)

        self.kv_cache.write(k, v, pos)  # k / v [1, 1, 1, HD]: one user, one KV head
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        q_heads = ttnn.transpose(q, 1, 2)  # [1, NH, 1, HD]: the heads of this token
        ttnn.deallocate(q)
        attn = self._attend(q_heads, indices, pos + 1)
        ttnn.deallocate(q_heads)
        ttnn.deallocate(indices)
        attn_out = ttnn.to_memory_config(ttnn.transpose(attn, 1, 2), L1)  # [1, B, NH, HD], as SDPA decode
        ttnn.deallocate(attn)

        gated = self._gated(attn_out, gate, L1)
        ttnn.deallocate(attn_out)
        ttnn.deallocate(gate)
        gated_flat = self._concat_heads_decode(gated, B)  # consumes + deallocates gated
        wo_partial = self._wo_proj(gated_flat, tw["wo"])
        ttnn.deallocate(gated_flat)
        wo_partial = ttnn.reshape(wo_partial, (1, 1, B, wo_partial.shape[-1]))
        return tpc.tp_all_reduce(wo_partial, self.mesh, self.tt_ccl, self.args)

    def _attend(self, q, indices, n_keys):
        """Attention of q [1, NH, S, HD] over the cache positions in its index rows [1, 1, S, width] (all below
        n_keys) -> [1, NH, S, HD] TILE."""
        if not ON_SIMULATOR:
            return self.kv_cache.attend(q, indices, self.scale)
        return self._attend_from_ops(q, indices, n_keys)

    def _attend_from_ops(self, q, indices, n_keys):
        """Simulator stand-in for the sparse attention: the index rows as a dense additive mask over the first n_keys
        cache positions, then softmax(q k^T * scale + mask) v from plain ops. Each mesh row has its own sequence, so
        the mask is built per row and uploaded back to that row."""
        rows, cols = self.mesh.shape
        per_row = ttnn.to_torch(
            indices, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=(rows, cols), dims=(0, 1))
        )  # [rows, cols, S, width]
        kept = torch.stack([kept_tokens(per_row[r, 0], n_keys) for r in range(rows)])  # [rows, S, n_keys]
        masks = torch.zeros(kept.shape).masked_fill(~kept, float("-inf"))
        mask = ttnn.from_torch(
            masks[:, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(rows, cols), dims=(0, None)),
        )
        k, v = self.kv_cache.keys_values(n_keys)  # [1, 1, n_keys, HD]
        k_rep = ttnn.repeat_interleave(k, self.NH, dim=1)  # GQA: every query head uses the device's KV head
        v_rep = ttnn.repeat_interleave(v, self.NH, dim=1)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        out = self._masked_softmax_attention(q, k_rep, v_rep, mask)
        for t in (k_rep, v_rep, mask):
            ttnn.deallocate(t)
        return out

    def _masked_softmax_attention(self, q, k, v, mask):
        """softmax(q k^T * scale + mask) v from plain ops without L1 accumulation; every intermediate (each the size
        of the full attention matrix) is freed after its last use. The caller keeps ownership of q, k, v and mask."""
        raw = ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=COMPUTE_NO_L1_ACC)
        scaled = ttnn.multiply(raw, self.scale)
        ttnn.deallocate(raw)
        scores = ttnn.add(scaled, mask)
        ttnn.deallocate(scaled)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=COMPUTE_NO_L1_ACC)
        ttnn.deallocate(scores)
        out = ttnn.matmul(probs, v, compute_kernel_config=COMPUTE_NO_L1_ACC, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(probs)
        return out
