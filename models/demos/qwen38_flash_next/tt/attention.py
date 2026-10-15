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
import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill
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
        cache_dir: device-weight cache directory of the attention weights (as for load_attention_weights_tp).
        indexer_cfg: QSA indexer config; defaults to the model's (IndexerConfig.from_args)."""
        super().__init__(mesh, args, load_attention_weights_tp(mesh, sd, args, cache_dir=cache_dir), tt_ccl)
        # The indexer reads the full hidden state; the fused all-gather in-projection would hand forward_prefill
        # a K-sharded x.
        assert not self._fuse_agmm, "QSA needs the replicated attention input (fused AG in-projection is on)"
        indexer_sd = sd.sub("indexer.") if hasattr(sd, "sub") else substate(sd, "indexer")
        self.indexer = Qwen38QSAIndexer(mesh, indexer_cfg or IndexerConfig.from_args(args), indexer_sd)
        self._causal_masks = {}  # S -> additive causal mask, simulator path only

    def forward_prefill(self, x, cos_tt, sin_tt):
        """Prefill with QSA. x [1,1,S,dim] replicated on the row; cos/sin [1,1,S,rope_dim].
        Same as TPAttention.forward_prefill, except for the mask: the indexer's above the budget, causal below."""
        tw, NH, NKV, HD = self.tw, self.NH, self.NKV, self.HD
        S = x.shape[-2]
        mask = self.indexer.forward_prefill(x, cos_tt, sin_tt)  # None at or below the budget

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

    def _sdpa(self, q, k, v, mask):
        """Flash attention (TPAttention's program config); the QSA mask replaces is_causal when given."""
        # TODO: validate on Galaxy hardware. Only the simulator path (_attention_from_ops) has run so far; SDPA
        # with an attn_mask, and S > 2048 here (TPAttention notes L1 pressure above 2048), are untested.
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
        if self.NH != self.NKV:  # GQA: every query head uses its group's KV head
            k = ttnn.repeat_interleave(k, self.NH // self.NKV, dim=1)
            v = ttnn.repeat_interleave(v, self.NH // self.NKV, dim=1)
        if mask is None:
            mask = self._causal_mask(S)
        scores = ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=COMPUTE_NO_L1_ACC)
        scores = ttnn.add(ttnn.multiply(scores, self.scale), mask)
        probs = ttnn.softmax(scores, dim=-1, compute_kernel_config=COMPUTE_NO_L1_ACC)
        ttnn.deallocate(scores)
        return ttnn.matmul(probs, v, compute_kernel_config=COMPUTE_NO_L1_ACC, memory_config=ttnn.DRAM_MEMORY_CONFIG)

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
