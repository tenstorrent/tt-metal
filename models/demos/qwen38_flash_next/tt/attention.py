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
"""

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


class Qwen38Attention(TPAttention):
    def __init__(self, mesh, args, sd, tt_ccl, cache_dir=None, indexer_cfg=None):
        """sd: one layer's self_attn weights with HF names relative to `self_attn.` (q_proj, k_proj, v_proj,
        o_proj, q_norm, k_norm and indexer.*); a lazy checkpoint view stays lazy.
        cache_dir: device-weight cache directory of the attention weights (as for load_attention_weights_tp); the
        indexer's go to its indexer/ subdirectory.
        indexer_cfg: QSA indexer config; defaults to the model's (IndexerConfig.from_args)."""
        super().__init__(mesh, args, load_attention_weights_tp(mesh, sd, args, cache_dir=cache_dir), tt_ccl)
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
    ):
        """Prefill with QSA of the tokens at positions start .. start + S - 1. x [1,1,S,dim] replicated on the row;
        cos/sin [1,1,S,rope_dim] at those positions. start 0 begins a new sequence; a later chunk (start a multiple
        of 128, where the previous chunk ended) also attends to the earlier rows of the KV cache.
        valid_len: the first valid_len of the S tokens are real, the rest right padding (the sequence's last chunk;
        causal, so the real outputs do not see it); decode continues at start + valid_len, overwriting the padding's
        KV cache rows before it attends to them.
        rope_offset: RoPE position of the first token, when cos / sin start there (Qwen38QSAIndexer.forward_prefill);
        the caches stay indexed from 0, and decode passes cur_pos and pos as cache indices."""
        tw, NH, NKV = self.tw, self.NH, self.NKV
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
        L1 = ttnn.L1_MEMORY_CONFIG
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_prefill(q, cos_tt, sin_tt, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos_tt, sin_tt, NKV, self.rope_dim)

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
        gated = ttnn.multiply(attn, ttnn.sigmoid(gate_flat, memory_config=L1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)

    def forward_prefill_split(self, x, cos_tt, sin_tt, step):
        """One step of a row-split prefill (tt/row_split.py). x [1, 1, C, dim]: on mesh row r the step's tokens of row
        r; cos / sin [1, 1, C, rope_dim] at their positions (per row) -> [1, 1, C, dim] like forward_prefill. The
        step's K / V of all rows are written to every row's KV cache before any row attends, so each row's queries see
        the whole sequence up to themselves."""
        tw, NH, NKV = self.tw, self.NH, self.NKV
        S = x.shape[-2]
        if self.kv_cache is None:
            self.reset_state()
        indices = self.indexer.forward_prefill_split(x, cos_tt, sin_tt, step)

        qg, kp, vp = self._qkv(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, S)
        L1 = ttnn.L1_MEMORY_CONFIG
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_prefill(q, cos_tt, sin_tt, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos_tt, sin_tt, NKV, self.rope_dim)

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
        gated = ttnn.multiply(attn, ttnn.sigmoid(gate_flat, memory_config=L1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)

    def forward_decode(self, x, cur_pos_tt, cos_tt, sin_tt, page_table=None, pos=None):
        """One decode step with QSA. x [1,1,B,dim] replicated on the row; cos / sin as for
        TPAttention.forward_decode. One user per mesh row (B = 1): the indexer keeps one sequence.
        The cache row is written at the indexer's position (host side); cur_pos_tt is not read.
        pos: the host value of cur_pos_tt, checked against the indexer's own count."""
        assert page_table is None and not self.use_paged, "QSA decode supports the internal KV cache only"
        assert self.B == 1, "QSA decode keeps one sequence per mesh row (max_batch_size=1)"
        tw, B, NH, NKV = self.tw, self.B, self.NH, self.NKV
        L1 = ttnn.L1_MEMORY_CONFIG
        if self.kv_cache is None:
            self.reset_state()
        indices = self.indexer.forward_decode(x, pos)  # [1, 1, 1, width]
        pos = self.indexer._pos - 1  # this token's position

        qg, kp, vp = self._qkv(x)
        q, gate, k, v = self._make_heads_decode(qg, kp, vp, B)
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_decode(q, cos_tt, sin_tt, NH, B, self.rope_dim)
        k = apply_partial_rope_decode(k, cos_tt, sin_tt, NKV, B, self.rope_dim)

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

        gated = ttnn.multiply(attn_out, ttnn.sigmoid(gate, memory_config=L1), memory_config=L1)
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
