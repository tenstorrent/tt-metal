# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated full attention of Qwen3.8-Flash-Next with QSA sparse attention (prefill), on Blackhole Galaxy.

Reference: HF Qwen4ExpTextAttention. Same block as the Qwen3.6 one (qwen36 TPAttention: 2D TP, gated output,
partial RoPE, replicated KV heads), plus the QSA indexer (tt/qsa_indexer.py): above its budget the indexer's
mask replaces the causal one, so each query attends only to the tokens it selected.

Kept separate from qwen36 so that Qwen3.8-only changes never touch the validated Qwen3.6 model: the class
inherits TPAttention (weights, decode, KV caches) and overrides only forward_prefill.

Simulator: the SDPA kernel uses packer L1 accumulation in its softmax whatever the compute config, which ttsim
does not model (Disable_pack_zero_flags). Under TT_METAL_SIMULATOR the attention is therefore computed from plain
ops instead (matmul, mask, softmax, matmul, all without L1 accumulation): the same math, so the rest of the block
and the mask can be validated on the simulator. Hardware always runs SDPA.
"""

from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode, apply_partial_rope_prefill
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention, load_attention_weights_tp
from models.demos.blackhole.qwen36.utils.substate import substate
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig, Qwen38QSAIndexer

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
        # SDPA decode with the indexer's mask needs the mask as wide as the KV cache and a multiple of its k-chunk;
        # the indexer's caches are whole 128-position tiles of blocks.
        assert args.max_seq_len % 128 == 0, f"max_seq_len {args.max_seq_len} must be a multiple of 128 (QSA decode)"
        indexer_sd = sd.sub("indexer.") if hasattr(sd, "sub") else substate(sd, "indexer")
        self.indexer = Qwen38QSAIndexer(
            mesh,
            indexer_cfg or IndexerConfig.from_args(args),
            indexer_sd,
            cache_dir=None if cache_dir is None else Path(cache_dir) / "indexer",
        )
        self._causal_masks = {}  # S -> additive causal mask, simulator path only
        self._head_zeros = None  # [1, 1, NH, 1] zeros, see _per_head

    def forward_prefill(self, x, cos_tt, sin_tt, valid_len=None, rope_offset=0):
        """Prefill with QSA. x [1,1,S,dim] replicated on the row; cos/sin [1,1,S,rope_dim].
        Same as TPAttention.forward_prefill, except for the mask: the indexer's above the budget, causal below.
        valid_len: the first valid_len tokens are real, the rest right padding (causal, so the real outputs do not
        see it); decode continues at valid_len, overwriting the padding's KV cache rows before it attends to them.
        rope_offset: RoPE position of the first token, when cos / sin start there (Qwen38QSAIndexer.forward_prefill);
        the KV caches stay indexed from 0, and decode passes cur_pos and pos as cache indices."""
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        S = x.shape[-2]
        mask = self.indexer.forward_prefill(
            x, cos_tt, sin_tt, valid_len, rope_offset=rope_offset
        )  # None at or below the budget

        qg, kp, vp = self._qkv(x)
        q, gate_flat, k, v = self._make_heads(qg, kp, vp, S)
        L1 = ttnn.L1_MEMORY_CONFIG
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_prefill(q, cos_tt, sin_tt, NH, self.rope_dim)
        k = apply_partial_rope_prefill(k, cos_tt, sin_tt, NKV, self.rope_dim)

        # Fill per-head KV cache for decode (stateful path only)
        if self.k_caches is not None:
            # Don't deallocate slices — for NKV==1 they alias k/v used by the attention
            for h in range(NKV):
                ttnn.fill_cache(self.k_caches[h], ttnn.slice(k, (0, h, 0, 0), (1, h + 1, S, HD)), 0)
                ttnn.fill_cache(self.v_caches[h], ttnn.slice(v, (0, h, 0, 0), (1, h + 1, S, HD)), 0)

        attn = self._attention_from_ops(q, k, v, mask) if ON_SIMULATOR else self._sdpa(q, k, v, mask)
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        if mask is not None:
            ttnn.deallocate(mask)

        attn = self._concat_heads(attn)
        gated = ttnn.multiply(attn, ttnn.sigmoid(gate_flat, memory_config=L1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)
        ttnn.deallocate(gate_flat)
        partial = self._wo_proj(gated, tw["wo"])
        ttnn.deallocate(gated)
        return tpc.tp_all_reduce(partial, self.mesh, self.tt_ccl, self.args)

    def reset_state(self):
        """New sequence: clear the KV caches and the indexer's key caches."""
        super().reset_state()
        self.indexer.reset_state(self.args.max_seq_len)

    def forward_decode(self, x, cur_pos_tt, cos_tt, sin_tt, page_table=None, pos=None):
        """One decode step with QSA. x [1,1,B,dim] replicated on the row; cur_pos_tt / cos / sin as for
        TPAttention.forward_decode. Same as TPAttention's internal-cache decode path, except for the mask: the
        indexer's mask row above the budget, causal below. One user per mesh row (B = 1): the indexer keeps one
        sequence.
        pos: the host value of cur_pos_tt. The indexer counts positions itself; pass pos so that it checks they
        agree (reading cur_pos_tt back from the device would add a sync to every step)."""
        assert page_table is None and not self.use_paged, "QSA decode supports the internal KV caches only"
        assert self.B == 1, "QSA decode keeps one sequence per mesh row (max_batch_size=1)"
        tw, B, NH, NKV, HD = self.tw, self.B, self.NH, self.NKV, self.HD
        L1 = ttnn.L1_MEMORY_CONFIG
        if self.k_caches is None:
            self.reset_state()
        mask = self.indexer.forward_decode(x, pos)  # mask row [1,1,1,S] or None at or below the budget
        pos = self.indexer._pos - 1  # this token's position

        qg, kp, vp = self._qkv(x)
        q, gate, k, v = self._make_heads_decode(qg, kp, vp, B)
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6, memory_config=L1), tw["q_norm"], memory_config=L1)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6, memory_config=L1), tw["k_norm"], memory_config=L1)
        q = apply_partial_rope_decode(q, cos_tt, sin_tt, NH, B, self.rope_dim)
        k = apply_partial_rope_decode(k, cos_tt, sin_tt, NKV, B, self.rope_dim)

        # Internal per-head KV caches; pad NKV head dim to 32 for tile-aligned update
        for h in range(NKV):
            k_h = ttnn.pad(ttnn.slice(k, (0, 0, h, 0), (1, B, h + 1, HD)), [1, B, 32, HD], [0, 0, 0, 0], 0.0)
            v_h = ttnn.pad(ttnn.slice(v, (0, 0, h, 0), (1, B, h + 1, HD)), [1, B, 32, HD], [0, 0, 0, 0], 0.0)
            k_sh = ttnn.to_memory_config(k_h, self.args.kv_update_shard_cfg)
            v_sh = ttnn.to_memory_config(v_h, self.args.kv_update_shard_cfg)
            ttnn.deallocate(k_h)
            ttnn.deallocate(v_h)
            ttnn.experimental.paged_update_cache(self.k_caches[h], k_sh, update_idxs_tensor=cur_pos_tt)
            ttnn.experimental.paged_update_cache(self.v_caches[h], v_sh, update_idxs_tensor=cur_pos_tt)
            ttnn.deallocate(k_sh)
            ttnn.deallocate(v_sh)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        if NKV == 1:
            k_full, v_full = self.k_caches[0], self.v_caches[0]
        else:
            k_full = ttnn.concat(self.k_caches, dim=1)
            v_full = ttnn.concat(self.v_caches, dim=1)

        if not ON_SIMULATOR:
            attn_out = self._sdpa_decode(q, k_full, v_full, cur_pos_tt, mask)
        else:  # ttsim cannot run the SDPA kernel (Disable_pack_zero_flags): the same math from plain ops
            attn_out = self._attention_decode_from_ops(q, k_full, v_full, mask, pos)
        ttnn.deallocate(q)
        if mask is not None:
            ttnn.deallocate(mask)
        if NKV > 1:  # temporary concatenated copies; with one KV head k_full / v_full are the caches themselves
            ttnn.deallocate(k_full)
            ttnn.deallocate(v_full)

        gated = ttnn.multiply(attn_out, ttnn.sigmoid(gate, memory_config=L1), memory_config=L1)
        ttnn.deallocate(attn_out)
        ttnn.deallocate(gate)
        gated_flat = self._concat_heads_decode(gated, B)  # consumes + deallocates gated
        wo_partial = self._wo_proj(gated_flat, tw["wo"])
        ttnn.deallocate(gated_flat)
        wo_partial = ttnn.reshape(wo_partial, (1, 1, B, wo_partial.shape[-1]))
        return tpc.tp_all_reduce(wo_partial, self.mesh, self.tt_ccl, self.args)

    def _sdpa_decode(self, q, k, v, cur_pos_tt, mask):
        """SDPA decode over the full KV cache (TPAttention's non-paged config); the QSA mask row, repeated per
        query head, replaces the causal cur_pos bound when given."""
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(8, 8), exp_approx_mode=False, q_chunk_size=0, k_chunk_size=128
        )
        if mask is None:
            return ttnn.transformer.scaled_dot_product_attention_decode(
                q, k, v, cur_pos_tensor=cur_pos_tt, scale=self.scale, program_config=cfg
            )
        per_head = self._per_head(mask)  # [1, 1, NH, S]
        out = ttnn.transformer.scaled_dot_product_attention_decode(
            q, k, v, is_causal=False, attn_mask=per_head, scale=self.scale, program_config=cfg
        )
        ttnn.deallocate(per_head)
        return out

    def _per_head(self, mask):
        """Decode mask row [1, 1, 1, S] -> [1, 1, NH, S], one row per query head (SDPA decode wants the mask's head
        count to equal Q's). A broadcast add streams tile by tile; ttnn.repeat over the head dim goes row-major with
        buffers as wide as S, which does not fit in L1 at S = 1M."""
        if self._head_zeros is None:
            self._head_zeros = ttnn.from_torch(
                torch.zeros(1, 1, self.NH, 1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return ttnn.add(mask, self._head_zeros, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _attention_decode_from_ops(self, q, k, v, mask, pos):
        """Simulator stand-in for SDPA decode: softmax(q k^T * scale + mask) v over the full KV cache, from plain ops
        without L1 accumulation. q [1, 1, NH, HD] (one user), k / v [1, 1, S, HD] -> [1, 1, NH, HD] (as SDPA decode).
        mask: the QSA row [1, 1, 1, S], or None for causal (positions <= pos)."""
        assert self.NKV == 1, "simulator decode path: one KV head per device"
        S = k.shape[-2]
        causal_row = None
        if mask is None:
            row = torch.zeros(1, 1, 1, S).masked_fill(torch.arange(S) > pos, float("-inf"))
            mask = causal_row = ttnn.from_torch(
                row,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        per_head = self._per_head(mask)  # [1, 1, NH, S]
        out = self._masked_softmax_attention(q, k, v, per_head)  # [1, 1, NH, HD]
        ttnn.deallocate(per_head)
        if causal_row is not None:  # built here; a QSA mask belongs to the caller
            ttnn.deallocate(causal_row)
        return out

    def _sdpa(self, q, k, v, mask):
        """Flash attention (TPAttention's program config); the QSA mask replaces is_causal when given."""
        S = q.shape[-2]
        ch = min(128 if S >= 2048 else 64, max(32, -(-S // 32) * 32))
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(8, 8), exp_approx_mode=False, q_chunk_size=ch, k_chunk_size=ch
        )
        return ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=mask is None,
            attn_mask=mask,
            scale=self.scale,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=cfg,
        )

    def _attention_from_ops(self, q, k, v, mask):
        """Simulator stand-in for SDPA: softmax(q k^T * scale + mask) v from plain ops, no L1 accumulation.
        q [1, NH, S, HD], k / v [1, NKV, S, HD] -> [1, NH, S, HD] (as SDPA)."""
        S = q.shape[-2]
        grouped = self.NH != self.NKV  # GQA: every query head uses its group's KV head
        k_rep = ttnn.repeat_interleave(k, self.NH // self.NKV, dim=1) if grouped else k
        v_rep = ttnn.repeat_interleave(v, self.NH // self.NKV, dim=1) if grouped else v
        if mask is None:
            mask = self._causal_mask(S)  # cached, not freed here
        out = self._masked_softmax_attention(q, k_rep, v_rep, mask)
        if grouped:  # the repeated copies; k / v belong to the caller
            ttnn.deallocate(k_rep)
            ttnn.deallocate(v_rep)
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

    def _causal_mask(self, S):
        if S not in self._causal_masks:
            m = torch.full((S, S), float("-inf")).triu(1)[None, None]
            self._causal_masks[S] = ttnn.from_torch(
                m,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return self._causal_masks[S]
