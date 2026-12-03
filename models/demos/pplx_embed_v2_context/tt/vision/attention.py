# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision attention (HF `Qwen3_5VisionAttention`), block-diagonal over images.

  q, k, v = split(qkv(x))                      12 heads x 64, qkv with bias
  q, k = rotate-half 2D RoPE (fp32, full head_dim; cos/sin from VisionRotaryEmbedding)
  o_i = softmax(q_i k_i^T / 8) v_i             full attention within image i, none across images
  out = proj(o) (with bias)

Exact-softmax attention from matmuls (the scheme of the text stack's `_attention_matmul`): per
image and query block, fp32 scores q k^T, a -1e9 bias on the image's padded key rows, exp(s - rowmax),
then one fp32-accumulating matmul against [v | 1] gives the softmax numerator and denominator.
No [N, N] cross-image mask is materialized; each image only reads its own rows.

Operand precision (VisionPrecisionConfig.attn_precision; the qkv projection has its own
qkv_precision, default bf16x3 = full fp32 operands):
  "bf16"   q, k, v and the softmax weights e rounded to bf16.
  "fp32"   fp32 operands (ttnn.matmul truncates them to ~10 bits, biased toward zero).
  "bf16x3" q, k, v, e each split into 2 bf16 parts (round-to-nearest); scores q_0 k_0 + q_0 k_1 + q_1 k_0;
           [num | den] = e_0 [v_0 | 1] + e_1 [v_0 | 1], num += e_0 v_1.
  "bf16x6" (default) as bf16x3 but q, k in 3 parts and the 6 score products with i + j <= 2
           (block 0 has logits up to 4.8e5, which need fp32-level scores).

Contract
  forward(x, cos, sin, inputs, out_dtype=None)
  x      : [1, 1, N, 768] TILE float32 or bfloat16 (norm1 output), packed layout of VisionInputs.
  cos/sin: [1, 1, N, 64] TILE float32.
  inputs : VisionInputs (segments, key_bias).
  output : [1, 1, N, 768] TILE `out_dtype` (default: residual dtype). Padded rows are don't-care.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.chunking import concat_many
from models.demos.pplx_embed_v2_context.tt.config import TILE
from models.demos.pplx_embed_v2_context.tt.rope import apply_rotary
from models.demos.pplx_embed_v2_context.tt.vision.config import VisionConfig, VisionPrecisionConfig
from models.demos.pplx_embed_v2_context.tt.vision.linear import Linear, add_into, split_bf16


@dataclass
class VisionAttentionConfig:
    qkv: Linear
    proj: Linear
    num_heads: int
    head_dim: int
    max_patches: int  # largest per-image padded patch count (sizes the [v | 1] ones block)
    precision: VisionPrecisionConfig


class VisionAttention(LightweightModule):
    def __init__(self, config: VisionAttentionConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: VisionConfig,
        device,
        precision: VisionPrecisionConfig,
        max_patches: int,
        cache_dir=None,
        prefix: str = "",
    ) -> "VisionAttention":
        """state: the block's `attn.` substate (qkv / proj). HF qkv rows are [q heads | k heads | v heads],
        each head 64 contiguous rows: the layout nlp_create_qkv_heads expects."""
        return cls(
            VisionAttentionConfig(
                qkv=Linear.from_state_dict(
                    state, "qkv", device, precision, cache_dir, prefix, mode=precision.qkv_precision
                ),
                proj=Linear.from_state_dict(state, "proj", device, precision, cache_dir, prefix),
                num_heads=cfg.num_heads,
                head_dim=cfg.head_dim,
                max_patches=max_patches,
                precision=precision,
            )
        )

    @property
    def _operand_dtype(self):
        return ttnn.float32 if self.config.precision.attn_precision == "fp32" else ttnn.bfloat16

    def load_device_weights(self) -> None:
        if not self._loaded:
            c = self.config
            c.qkv.load_device_weights()
            c.proj.load_device_weights()
            self.ones_col = ttnn.from_torch(
                torch.ones(1, c.num_heads, c.max_patches, TILE),
                dtype=self._operand_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=c.qkv.weight.device(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._loaded = True

    def _parts(self, t: ttnn.Tensor, score_operand: bool = False) -> list[ttnn.Tensor]:
        """fp32 t -> matmul operand parts per attn_precision (bf16x6: 3 parts for q / k, else 2);
        deallocates t."""
        mode = self.config.precision.attn_precision
        if mode == "fp32":
            return [t]
        n = 1 if mode == "bf16" else (3 if mode == "bf16x6" and score_operand else 2)
        parts = split_bf16(t, n)
        ttnn.deallocate(t)
        return parts

    def forward(self, x, cos, sin, inputs, out_dtype=None) -> ttnn.Tensor:
        self.load_device_weights()
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        qkv = c.qkv(x)  # fp32 [1, 1, N, 3 * 768]
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=c.num_heads, num_kv_heads=c.num_heads, transpose_k_heads=False, memory_config=dram
        )  # [1, 12, N, 64] each, fp32
        ttnn.deallocate(qkv)
        # RoPE in fp32 like HF (apply_rotary_pos_emb_vision upcasts); scale 1/8 (exact) folded into q
        qr = apply_rotary(q, cos, sin, c.head_dim)
        ttnn.deallocate(q)
        qs = ttnn.multiply(qr, c.head_dim**-0.5, memory_config=dram)
        ttnn.deallocate(qr)
        kr = apply_rotary(k, cos, sin, c.head_dim)
        ttnn.deallocate(k)
        q_parts, k_parts, v_parts = self._parts(qs, True), self._parts(kr, True), self._parts(v)
        attn = self._attention_matmul(q_parts, k_parts, v_parts, inputs)
        for t in (*q_parts, *k_parts, *v_parts):
            ttnn.deallocate(t)
        o = ttnn.experimental.nlp_concat_heads(attn, memory_config=dram)  # [1, 1, N, 768]
        ttnn.deallocate(attn)
        if o.dtype != p.activation_dtype:
            o32 = o
            o = ttnn.typecast(o32, p.activation_dtype)
            ttnn.deallocate(o32)
        out = c.proj(o, out_dtype=out_dtype or p.residual_dtype)
        ttnn.deallocate(o)
        return out

    def _attention_matmul(self, q_parts, k_parts, v_parts, inputs) -> ttnn.Tensor:
        """Per image (segment) and query block of Qc rows:
          s = sum_{i + j < n_parts} q_i k_j^T (fp32) [+ key_bias]; e = exp(s - rowmax(s));
          [num | den] = sum_i e_i @ [v_0 | 1] (+ e_0 @ v_1 into num); o = num / den
        q/k/v parts [1, H, N, 64] (q pre-scaled by 1/8) -> [1, H, N, 64] (bf16 for "bf16", else fp32).
        Qc keeps one fp32 score block under attn_score_budget_bytes. Host loop of device ops only."""
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        nh, d = c.num_heads, c.head_dim
        out_dtype = ttnn.bfloat16 if p.attn_precision == "bf16" else ttnn.float32
        outs = []
        single = len(inputs.segments) == 1

        def rows(t, r0, r1):
            return t if single and r0 == 0 and r1 == t.shape[-2] else ttnn.slice(t, (0, 0, r0, 0), (1, nh, r1, d))

        def mm(a, b, transpose_b=False):
            return ttnn.matmul(
                a, b, transpose_b=transpose_b, dtype=ttnn.float32, compute_kernel_config=p.ckc, memory_config=dram
            )

        def free(t, owner):
            if t is not owner:
                ttnn.deallocate(t)

        for seg, bias in zip(inputs.segments, inputs.key_bias):
            r0, sp = seg.offset, seg.s_pad
            kbs = [rows(t, r0, r0 + sp) for t in k_parts]
            vbs = [rows(t, r0, r0 + sp) for t in v_parts]
            full_ones = sp == self.ones_col.shape[-2]
            ones = self.ones_col if full_ones else ttnn.slice(self.ones_col, (0, 0, 0, 0), (1, nh, sp, TILE))
            v_aug = ttnn.concat([vbs[0], ones], dim=-1, memory_config=dram)  # [1, H, sp, 64 + 32]
            free(ones, self.ones_col)
            free(vbs[0], v_parts[0])
            qc_max = max(TILE, (p.attn_score_budget_bytes // (4 * nh * sp)) // TILE * TILE)
            for q0 in range(0, sp, qc_max):
                q1 = min(q0 + qc_max, sp)
                q_blks = [rows(t, r0 + q0, r0 + q1) for t in q_parts]
                sc = None
                for i, q_blk in enumerate(q_blks):
                    for j, kb in enumerate(kbs):
                        if i + j >= len(q_blks):  # products below the parts' combined precision
                            continue
                        part = mm(q_blk, kb, transpose_b=True)
                        sc = part if sc is None else add_into(sc, part)
                for q_blk, src in zip(q_blks, q_parts):
                    free(q_blk, src)
                if bias is not None:
                    sc_b = ttnn.add(sc, bias, memory_config=dram)  # bias is an input: not freed
                    ttnn.deallocate(sc)
                    sc = sc_b
                m = ttnn.max(sc, dim=-1, keepdim=True, memory_config=dram)
                e = ttnn.subtract(sc, m, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP)], memory_config=dram)
                ttnn.deallocate(sc)
                ttnn.deallocate(m)
                e_parts = self._parts(e)  # frees e
                nd = None
                for ep in e_parts:
                    part = mm(ep, v_aug)
                    nd = part if nd is None else add_into(nd, part)
                n_rows = q1 - q0
                num = ttnn.slice(nd, (0, 0, 0, 0), (1, nh, n_rows, d))
                den = ttnn.slice(nd, (0, 0, 0, d), (1, nh, n_rows, d + 1))
                ttnn.deallocate(nd)
                if len(vbs) > 1:
                    num = add_into(num, mm(e_parts[0], vbs[1]))
                for ep in e_parts:
                    ttnn.deallocate(ep)
                inv = ttnn.reciprocal(den, memory_config=dram)
                ttnn.deallocate(den)
                outs.append(ttnn.multiply(num, inv, memory_config=dram, dtype=out_dtype))
                ttnn.deallocate(num)
                ttnn.deallocate(inv)
            ttnn.deallocate(v_aug)
            for kb, src in zip(kbs, k_parts):
                free(kb, src)
            for vb, src in zip(vbs[1:], v_parts[1:]):
                free(vb, src)
        return concat_many(outs, dim=2)
