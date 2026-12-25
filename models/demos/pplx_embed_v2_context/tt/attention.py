# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gated full attention, bidirectional (HF `Qwen3_5Attention` with config.is_causal=False).

  q, gate = split_per_head(q_proj(x))         8 heads x 256, gate is the 2nd half of each head's 512
  q = q_norm(q); k = k_norm(k_proj(x))        zero-centered RMSNorm over head_dim
  q, k = partial rotate-half RoPE (64 of 256 channels, interleaved MRoPE cos/sin)
  o = softmax(q k^T / sqrt(256)) v            GQA 8:2, NON-causal, key padding excluded
  out = o_proj(o * sigmoid(gate))

Padding / batching: every text module works on the packed layout [1, 1, N, hidden] with
N = B * S_pad (row b*S_pad + t = token t of sequence b). Each valid token sees exactly the valid
tokens of its own sequence (HF's bidirectional mask with key padding); padded rows' outputs are
don't-care. No dense [S, S] mask is ever materialized. Two implementations (PrecisionConfig.attention_impl):
  "matmul" (default): per sequence and query block, fp32 scores from a matmul, a -1e9 key-padding
      bias row (TextInputs.key_bias), exp(s - rowmax), and one fp32-accumulating matmul against
      [v | 1] that yields the softmax numerator and denominator (`_attention_matmul`). Precise at
      262144 keys; DRAM per step bounded by attn_score_budget_bytes.
  "sdpa": ONE windowed SDPA over the packed sequence, `cu_window_seqlens` = [0, L_0, S_pad,
      S_pad + L_1, 2*S_pad, ...] (block diagonal). Its bf16 running statistics lose precision as the
      number of key chunks grows (rel 1.26e-1 at 262144 keys on random inputs).

Contract
  forward(x, cos, sin, cu_window_seqlens, out_dtype=None, inputs=None)
  x     : [1, 1, N, hidden] TILE bfloat16 (input_layernorm output).
  cos/sin: [1, 1, N, rotary_dim] TILE bfloat16 (RotaryEmbedding.forward).
  cu_window_seqlens: ttnn uint32 [W] ROW_MAJOR on device, as above (at most 1024 entries; "sdpa").
  inputs: TextInputs (batch_size, s_pad, seq_lens, key_bias; "matmul").
  output: [1, 1, N, hidden] TILE, `out_dtype` (default: residual dtype).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.chunking import concat_many
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig, round_up
from models.demos.pplx_embed_v2_context.tt import gqa_attention as gqa
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.rope import apply_rotary
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require

import os as _os

# below gate_fuse_rpc rows/core (batch 8 at ISL 512: SDPA -> gate linear -> multiply -> o, 3 programs) keep the gate
# chain's intermediates (SDPA output, gate, gated) in L1 interleaved when each is <= GATE_L1_KB per core, instead of a
# ~27 MB DRAM round trip. 0 = off (DRAM).
# Batch 8 at ISL 512: 13.729 -> 13.590 ms, bit-exact; of the ISL 512 batches only batch 8 fits the 80 KB.
GATE_L1_KB = int(_os.environ.get("PPLX_ATTN_GATE_L1_KB", "80"))
# GATE_BF: run that chain's multiply (attn * sigmoid(gate)) as tt/gate_mul.py mode 1 (block-float SFPU sigmoid, the B16 fused
# path's gated_proj sigmoid) instead of ttnn.multiply with an accurate sigmoid on b (SFPU bound: 73 us at 8x512 with its
# inputs in L1). Block-float gated dtype only.
GATE_BF = _os.environ.get("PPLX_ATTN_GATE_BF", "0") == "1"  # Slower: M=4096 144 us vs 89 (stock)
# GATE_SIG: on that chain, fuse the sigmoid into the gate matmul's epilogue ("linear": ttnn.linear 2D helper, "minepi":
# minimal_matmul fused activation), so the multiply is a plain FPU multiply of L1 operands. "" = sigmoid in the multiply.
GATE_SIG = _os.environ.get("PPLX_ATTN_GATE_SIG", "")
# q chunk of the batched SDPA core at S_pad <= 512 (one K chunk). q128 at 8x512 = 256 units on 120 cores = 3
# waves for 2.13 of work (45 of 118 us idle at B8).
SDPA_Q512 = int(_os.environ.get("PPLX_ATTN_SDPA_Q512", "128"))  # Not better: q64/q32 = noise, q256 clashes in L1
# below gate_fuse_rpc rows/core, gate projection + attn * sigmoid(gate) as ONE 2D generic_op
# (tt/gated_proj.py gate_mul_2d: weight slices resident per grid row, x rows multicast down grid columns, block-float
# sigmoid on the PACK thread = the B16 gated_proj math) instead of ttnn.linear (50 us) + ttnn.multiply (73 us) at B8.
# At 4096 rows with L1 tensors: 97.6 us against 153.5 us for the two ops; batch 8 at ISL 512: 13.359 -> 13.035 ms.
# PPLX_ATTN_GATE2D=0 turns it off.
GATE2D = _os.environ.get("PPLX_ATTN_GATE2D", "1") == "1"
# the fused qkv + norm/RoPE also where the 1D qkv_nr's resident rows do not fit (32768+ rows: 1024x32, 2048x16,
# 2048x32 document batches, which otherwise run qkv linear -> bfp8 qkv in DRAM -> qk_norm_rope) via the 2D kernel (no resident rows), when the
# bias-channel route is not taken.
# Document batches: 1024x32 247,217 -> 252,210 tok/s, 2048x16 231,991 -> 235,761,
# 2048x32 219,570 -> 224,405. PPLX_ATTN_QKV2D_BIG=0 turns it off.
QKV2D_BIG = _os.environ.get("PPLX_ATTN_QKV2D_BIG", "1") == "1"
SDPA_XA = int(_os.environ.get("PPLX_ATTN_SDPA_XA", "1"))  # approx exp in the batched LoFi SDPA
O_BF8 = int(_os.environ.get("PPLX_ATTN_O_BF8", "1"))  # o-proj output (residual delta) in bfp8
O_F32 = int(
    _os.environ.get("PPLX_ATTN_O_F32", "0")
)  # 0 = ttnn.linear o projection with bf16 DST (+ packer L1 acc): B8 10.864 -> 10.846
O_LIN = int(_os.environ.get("PPLX_ATTN_O_LIN", "1"))  # o projection via ttnn.linear 2D mcast
O_COL = _os.environ.get("PPLX_ATTN_O_COL", "0") == "1"  # experiment: o projection via tt/mm_col.py


# SDPA static CBs vs live L1 buffers. On worker grids smaller than 12x10
# the core-local residual / n / d tensors take more L1 per bank (rows split over fewer cores) and SDPA's
# ~1.1 MB of static CBs at q128/k512 clash with them.
# _sdpa_cb_bytes mirrors the CB list of ttnn's sdpa_program_factory (q, k/v x 2 slots, mask x 2, scalars, qk_im,
# out_im A/B, max/sum A/B, exp_max_diff, out); _sdpa_fit halves k_chunk, then q_chunk, until the estimate (+ margin)
# fits below the lowest live L1 buffer. The full 12x10 grid keeps the default chunks (they fit).
SDPA_FIT = _os.environ.get("PPLX_ATTN_SDPA_FIT", "1") == "1"
SDPA_FIT_MARGIN = 0  # the estimate matched the TT_THROW CB end exactly
SDPA_FIT_DBG = _os.environ.get("PPLX_ATTN_SDPA_FIT_DBG", "0") == "1"
_TSZ = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


def _sdpa_cb_bytes(qc, kc, dh_t, vdh_t, q_dt, k_dt, v_dt, mask_dt, out_dt, fp32acc):
    sq, sk = qc // 32, kc // 32
    t = _TSZ.get
    f32 = 4096 if fp32acc else 2048
    b = sq * dh_t * 2 * t(q_dt, 2048) + sk * dh_t * 2 * t(k_dt, 2048) + sk * vdh_t * 2 * t(v_dt, 2048)
    if mask_dt is not None:
        b += sq * sk * 2 * t(mask_dt, 2048)
    b += 3 * 2048  # identity scale, col identity, recip scratch
    b += sq * sk * f32 + 2 * sq * vdh_t * 2048 + 4 * sq * f32 + sq * 2048 + sq * vdh_t * t(out_dt, 2048)
    return b


def _l1_free_bottom(device) -> int | None:
    from models.demos.pplx_embed_v2_context.tt import attn_l1

    return attn_l1.free_bottom(device)


# SDPA_GRID (1 = on): the batched SDPA at S_pad <= 512 on a sub-grid. Isolated SDPA at ISL 512
# (us, bfp8 q/k/v, LoFi): B8 12x10 q128 126 | 8x8 q128 113 | 8x8 q256 109;
# B16 258.5 | 230 | 226 (12x6 q128 224); B32 388 | 391 | 381 (12x8 q128 367). Fewer cores with whole rounds of work
# beat 120 cores (3 uneven rounds at B8 run ~42 us per round vs ~28 on 64 cores). <= 512 q128 work units (B * NQ *
# S_pad / 128): 8x8 and q256; more: full width x 8 rows, q128. Capped by the real grid; SDPA_FIT may shrink the chunks.
SDPA_GRID = int(_os.environ.get("PPLX_ATTN_SDPA_GRID", "1"))
# SDPA_L1G (1 = on): with K / V L1-resident (qkv_nr.OUT_L1_KB: batch 8 at ISL 512 on the full grid) and <= 256 q128
# units, the batched SDPA runs on full width x 8 rows instead of 8x8 (whole forward, batch 8 at ISL 512:
# base 10.962 | q/k/v L1 10.960 | 12x8 alone 10.959 | q/k/v L1 + 12x8 10.849 ms, bit-identical). Off with DRAM K / V:
# 3 rounds on 96 cores then re-read K / V from DRAM.
SDPA_L1G = int(_os.environ.get("PPLX_ATTN_SDPA_L1G", "1"))
# experiment: "GXxGY" overrides the batched SDPA grid at <= 512 q128 units (capped by the real grid); "" = SDPA_GRID
SDPA_GXY = _os.environ.get("PPLX_ATTN_SDPA_GXY", "")
# SDPA_STACK (q chunk; 0 = off): see the batched SDPA call (isolated, q/k/v L1:
# 12x8 q128 unstacked 98.1 us -> stacked q96 92.3).
SDPA_STACK = int(_os.environ.get("PPLX_ATTN_SDPA_STACK", "96"))  # whole forward at B8: 10.848 -> 10.810
SDPA_QC = int(_os.environ.get("PPLX_ATTN_SDPA_QC", "0"))  # experiment: force the batched SDPA q chunk (0 = auto)


def _sdpa_grid(g, batch, nq, s_pad, kv_l1=False):
    """(grid, q_chunk preference) of the batched SDPA (None, None = full grid, caller's chunk)."""
    if not SDPA_GRID or s_pad > 512:
        return None, None
    units = batch * nq * (s_pad // 128) if s_pad % 128 == 0 else None
    if units is None:
        return None, None
    if units <= 512 and SDPA_GXY:
        gx_, gy_ = (int(t) for t in SDPA_GXY.split("x"))
        return ttnn.CoreCoord(min(gx_, g.x), min(gy_, g.y)), None
    if units <= 256 and kv_l1 and SDPA_L1G:
        return ttnn.CoreCoord(g.x, min(8, g.y)), None
    if units <= 512:
        return ttnn.CoreCoord(min(8, g.x), min(8, g.y)), (256 if s_pad % 256 == 0 else None)
    return ttnn.CoreCoord(g.x, min(8, g.y)), None


def _sdpa_fit(device, q, k, v, mask, qc, kc, s_pad, out_dt, fp32acc, out_l1_bytes=0):
    """(qc, kc) whose SDPA static CBs fit the free L1 (see SDPA_FIT); unchanged when they already fit."""
    if not SDPA_FIT:
        return qc, kc
    free = _l1_free_bottom(device)
    if free is None:
        return qc, kc
    free -= out_l1_bytes + SDPA_FIT_MARGIN
    dh_t, vdh_t = q.shape[-1] // 32, v.shape[-1] // 32
    mdt = mask.dtype if mask is not None else None

    def need(a, b):
        return _sdpa_cb_bytes(a, b, dh_t, vdh_t, q.dtype, k.dtype, v.dtype, mdt, out_dt, fp32acc)

    q0, k0 = qc, kc
    while need(qc, kc) > free:
        if qc > 128 and s_pad % (qc // 2) == 0:  # q256 -> q128 first (k256 is slow: B8 157 vs 126 us)
            qc //= 2
        elif kc > 128 and (kc // 2) % 32 == 0 and s_pad % (kc // 2) == 0:
            kc //= 2
        elif qc > 32 and (qc // 2) % 32 == 0 and s_pad % (qc // 2) == 0:
            qc //= 2
        else:
            break
    if SDPA_FIT_DBG:
        print(
            f"[sdpa_fit] s_pad {s_pad} free {free + out_l1_bytes + SDPA_FIT_MARGIN} out_l1 {out_l1_bytes} "
            f"q/k {q0}/{k0} need {need(q0, k0)} -> {qc}/{kc} need {need(qc, kc)}",
            flush=True,
        )
    return qc, kc


def _gate_l1(device, m: int, n: int, dtype):
    if GATE_L1_KB <= 0:
        return None
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    return ttnn.L1_MEMORY_CONFIG if m * n * bpe / (g.x * g.y) <= GATE_L1_KB * 1024 else None


# the matmul attention (precise twin) batches all rows per query block instead of a host
# loop over rows. Off by default; tt/precise.py turns it on for the precise twin.
ATTN_MM_BATCHED = _os.environ.get("PPLX_ATTN_MM_BATCHED", "0") == "1"
SDPA_HP = [False]  # see _sdpa_ckc_b (PPLX_HP_SDPA=0 in tt/model.py disables)


def split_q_gate(q_proj_weight: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """HF q_proj rows are [head0: q(256) gate(256), head1: ...]; return (q rows, gate rows)."""
    w = q_proj_weight.reshape(num_heads, 2, head_dim, -1)
    return (
        w[:, 0].reshape(num_heads * head_dim, -1).contiguous(),
        w[:, 1].reshape(num_heads * head_dim, -1).contiguous(),
    )


@dataclass
class AttentionConfig:
    w_qkv: LazyWeight  # [hidden, (nq + 2 nkv) * head_dim]  q | k | v
    w_gate: LazyWeight  # [hidden, nq * head_dim]
    w_o: LazyWeight  # [nq * head_dim, hidden]
    q_norm: RMSNorm
    k_norm: RMSNorm
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    max_positions: int  # longest sequence (row) the matmul attention path is sized for
    hidden_size: int
    precision: PrecisionConfig


class GatedAttention(LightweightModule):
    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self._loaded = False

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: TextConfig,
        device,
        precision: PrecisionConfig,
        cache_dir=None,
        prefix="",
    ) -> "GatedAttention":
        """state: the layer's `self_attn.` substate."""
        import os

        # env PPLX_ATTN_BASE=1: original GatedAttention path even when attention_impl == "fast" (for experiments only)
        if precision.attention_impl == "fast" and os.environ.get("PPLX_ATTN_BASE", "0") != "1":
            return FastGatedAttention.from_state_dict_fast(
                state, cfg, device, precision, FastAttentionOptions.from_env(), cache_dir, prefix
            )
        dt = precision.weight_dtype
        q_w, g_w = split_q_gate(require(state, "q_proj.weight", prefix), cfg.num_attention_heads, cfg.head_dim)
        qkv_w = torch.cat([q_w, require(state, "k_proj.weight", prefix), require(state, "v_proj.weight", prefix)], 0)

        def norm(name):
            return RMSNorm.from_weight(
                require(state, f"{name}.weight", prefix),
                eps=cfg.rms_norm_eps,
                zero_centered=True,
                device=device,
                precision=precision,
                cache_dir=cache_dir,
                name=f"{prefix}{name}",
            )

        return cls(
            AttentionConfig(
                w_qkv=linear_weight(qkv_w, device, dt, cache_dir, f"{prefix}qkv"),
                w_gate=linear_weight(g_w, device, dt, cache_dir, f"{prefix}gate"),
                w_o=linear_weight(require(state, "o_proj.weight", prefix), device, dt, cache_dir, f"{prefix}o_proj"),
                q_norm=norm("q_norm"),
                k_norm=norm("k_norm"),
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                rotary_dim=cfg.rotary_dim,
                max_positions=cfg.max_position_embeddings,
                hidden_size=cfg.hidden_size,
                precision=precision,
            )
        )

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.w_qkv = self.config.w_qkv.get_device_weight()
            self.w_gate = self.config.w_gate.get_device_weight()
            self.w_o = self.config.w_o.get_device_weight()
            self.config.q_norm.load_device_weights()
            self.config.k_norm.load_device_weights()
            if self.config.precision.attention_impl == "matmul":
                # ones column block appended to V so one matmul yields the softmax numerator and denominator
                c = self.config
                self.ones_col = ttnn.from_torch(
                    torch.ones(1, c.num_kv_heads, c.max_positions, TILE),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.w_o.device(),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            self._loaded = True

    def forward(
        self,
        x: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        cu_window_seqlens: ttnn.Tensor,
        out_dtype: ttnn.DataType | None = None,
        inputs=None,
    ) -> ttnn.Tensor:
        """inputs: the TextInputs of the call (batch_size, s_pad, seq_lens, key_bias); required by
        attention_impl 'matmul', unused by 'sdpa' (which reads cu_window_seqlens)."""
        self.load_device_weights()
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        narrowed = cos.shape[-1] != c.rotary_dim
        if narrowed:  # head_dim-wide permuted tables (RotaryEmbedding wide_head_dim) -> partial tables
            from models.demos.pplx_embed_v2_context.tt.rope import narrow_cos_sin

            cos, sin = narrow_cos_sin(cos, sin, c.rotary_dim)

        # q/k/v are bfloat16: the SDPA kernel accepts only bf16/bfp8/bfp4 inputs.
        qkv = ttnn.linear(x, self.w_qkv, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.bfloat16)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=c.num_heads, num_kv_heads=c.num_kv_heads, transpose_k_heads=False, memory_config=dram
        )  # q [1, nq, N, D], k/v [1, nkv, N, D]
        ttnn.deallocate(qkv)

        qn = c.q_norm(q)
        ttnn.deallocate(q)
        kn = c.k_norm(k)
        ttnn.deallocate(k)
        q = apply_rotary(qn, cos, sin, c.rotary_dim)
        ttnn.deallocate(qn)
        k = apply_rotary(kn, cos, sin, c.rotary_dim)
        ttnn.deallocate(kn)
        if narrowed:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)

        if p.attention_impl == "matmul":
            if inputs is None:
                raise ValueError("attention_impl='matmul' needs the TextInputs (row lengths, key bias)")
            attn = self._attention_matmul(q, k, v, inputs)
        elif p.attention_impl == "sdpa":
            attn = self._attention_sdpa(q, k, v, cu_window_seqlens)
        else:
            raise ValueError(f"unknown attention_impl {p.attention_impl}")
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        o = ttnn.experimental.nlp_concat_heads(attn, memory_config=dram)  # [1, 1, N, nq * D]
        ttnn.deallocate(attn)

        gate = ttnn.linear(x, self.w_gate, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=ttnn.float32)
        gate_s = ttnn.sigmoid(gate, memory_config=dram)
        ttnn.deallocate(gate)
        gated = ttnn.multiply(o, gate_s, memory_config=dram, dtype=p.activation_dtype)
        ttnn.deallocate(o)
        ttnn.deallocate(gate_s)

        out = ttnn.linear(
            gated, self.w_o, compute_kernel_config=p.matmul_ckc, memory_config=dram, dtype=out_dtype or p.residual_dtype
        )
        ttnn.deallocate(gated)
        return out

    def _attention_matmul(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, inputs) -> ttnn.Tensor:
        """Exact-softmax attention from matmuls, fp32 scores and fp32 normalization, per query block.

        For each sequence b and block of Qc queries (the 4 query heads sharing a KV head stacked as rows):
          s   = (q * scale) k^T            fp32 [1, nkv, 4 Qc, S_pad] (scale = 1/16 is exact in bf16)
          s  += key_bias[b]                -1e9 on the key padding of row b (only when b is padded)
          e   = exp(s - rowmax(s))         fp32
          [num | den] = e @ [v | 1]        fp32 accumulation; den is the softmax denominator
          o   = num / den
        Unlike ttnn.softmax (row-sum error up to 3e-2 at 262144 keys) and the SDPA kernel
        (bf16 running statistics), every reduction over keys is an fp32-accumulating matmul or an exact
        max. Qc is chosen so a score block stays under attn_score_budget_bytes. Host loop of device ops.
        q [1, nq, N, D], k/v [1, nkv, N, D] bf16 -> [1, nq, N, D] bf16.
        """
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        nq, nkv, d = c.num_heads, c.num_kv_heads, c.head_dim
        grp = nq // nkv
        s_pad = inputs.s_pad
        scale = d**-0.5
        qs = ttnn.multiply(q, scale, memory_config=dram)  # exact: scale is a power of two for d = 256
        if ATTN_MM_BATCHED and inputs.batch_size > 1:
            return self._attention_matmul_batched(qs, k, v, inputs)
        qc_max = max(32, (p.attn_score_budget_bytes // (4 * nq * s_pad)) // 32 * 32)
        outs = []
        for b in range(inputs.batch_size):
            r0 = b * s_pad
            if inputs.batch_size == 1:
                kb, vb = k, v
            else:
                kb = ttnn.slice(k, (0, 0, r0, 0), (1, nkv, r0 + s_pad, d))
                vb = ttnn.slice(v, (0, 0, r0, 0), (1, nkv, r0 + s_pad, d))
            # (a full-extent ttnn.slice may return its input, so slices of persistent tensors are only
            # taken, and deallocated, when they are proper sub-ranges)
            full_ones = s_pad == self.ones_col.shape[-2]
            ones = self.ones_col if full_ones else ttnn.slice(self.ones_col, (0, 0, 0, 0), (1, nkv, s_pad, TILE))
            v_aug = ttnn.concat([vb, ones], dim=-1, memory_config=dram)  # [1, nkv, S_pad, D + 32]
            if not full_ones:
                ttnn.deallocate(ones)
            if vb is not v:
                ttnn.deallocate(vb)
            bias = None
            if inputs.key_bias is not None and inputs.seq_lens[b] < s_pad:
                bias = (
                    inputs.key_bias
                    if inputs.batch_size == 1
                    else ttnn.slice(inputs.key_bias, (b, 0, 0, 0), (b + 1, 1, 1, s_pad))
                )
            for q0 in range(0, s_pad, qc_max):
                q1 = min(q0 + qc_max, s_pad)
                whole = inputs.batch_size == 1 and q1 - q0 == s_pad
                qb = qs if whole else ttnn.slice(qs, (0, 0, r0 + q0, 0), (1, nq, r0 + q1, d))
                qg = ttnn.reshape(qb, (1, nkv, grp * (q1 - q0), d))
                sc = ttnn.matmul(
                    qg, kb, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram
                )
                if not whole:
                    ttnn.deallocate(qb)
                if bias is not None:
                    sc_b = ttnn.add(sc, bias, memory_config=dram)
                    ttnn.deallocate(sc)
                    sc = sc_b
                m = ttnn.max(sc, dim=-1, keepdim=True, memory_config=dram)
                # exp fused into the subtract (bit-identical to subtract then exp, one pass fewer)
                e = ttnn.subtract(sc, m, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP)], memory_config=dram)
                ttnn.deallocate(sc)
                ttnn.deallocate(m)
                nd = ttnn.matmul(e, v_aug, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram)
                ttnn.deallocate(e)
                rows = grp * (q1 - q0)
                num = ttnn.slice(nd, (0, 0, 0, 0), (1, nkv, rows, d))
                den = ttnn.slice(nd, (0, 0, 0, d), (1, nkv, rows, d + 1))
                ttnn.deallocate(nd)
                inv = ttnn.reciprocal(den, memory_config=dram)
                ttnn.deallocate(den)
                o = ttnn.multiply(num, inv, memory_config=dram, dtype=ttnn.bfloat16)
                ttnn.deallocate(num)
                ttnn.deallocate(inv)
                outs.append(ttnn.reshape(o, (1, nq, q1 - q0, d)))
            if bias is not None and bias is not inputs.key_bias:
                ttnn.deallocate(bias)
            ttnn.deallocate(v_aug)
            if kb is not k:
                ttnn.deallocate(kb)
        ttnn.deallocate(qs)
        return concat_many(outs, dim=2)

    def _attention_matmul_batched(self, qs: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, inputs) -> ttnn.Tensor:
        """PPLX_ATTN_MM_BATCHED: _attention_matmul with every row of the batch in ONE
        batched matmul per query block ([B, nkv, grp * Qc, S_pad] fp32 scores, key_bias [B, 1, 1, S_pad] broadcast; 0 on
        valid keys) instead of a host loop over rows with per-row k / v / bias slices. Same math per row.
        qs (q * scale) [1, nq, B * S_pad, D], k / v [1, nkv, B * S_pad, D] -> [1, nq, B * S_pad, D] bf16."""
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        nq, nkv, d = c.num_heads, c.num_kv_heads, c.head_dim
        grp = nq // nkv
        bsz, s_pad = inputs.batch_size, inputs.s_pad

        def rows_first(t, h):  # [1, h, B * S, D] -> [B, h, S, D]
            r = ttnn.reshape(t, (h, bsz, s_pad, d))
            out = ttnn.permute(r, (1, 0, 2, 3), memory_config=dram)
            return out

        q4 = rows_first(qs, nq)
        ttnn.deallocate(qs)
        k4 = rows_first(k, nkv)
        v4 = rows_first(v, nkv)
        full_ones = s_pad == self.ones_col.shape[-2]
        ones = self.ones_col if full_ones else ttnn.slice(self.ones_col, (0, 0, 0, 0), (1, nkv, s_pad, TILE))
        ones_b = ttnn.repeat(ones, ttnn.Shape((bsz, 1, 1, 1)))
        if not full_ones:
            ttnn.deallocate(ones)
        v_aug = ttnn.concat([v4, ones_b], dim=-1, memory_config=dram)  # [B, nkv, S_pad, D + 32]
        ttnn.deallocate(v4)
        ttnn.deallocate(ones_b)
        bias = inputs.key_bias  # [B, 1, 1, S_pad] or None (no padded row)
        qc_max = max(32, (p.attn_score_budget_bytes // (4 * nq * s_pad * bsz)) // 32 * 32)
        outs = []
        for q0 in range(0, s_pad, qc_max):
            q1 = min(q0 + qc_max, s_pad)
            qb = q4 if q1 - q0 == s_pad else ttnn.slice(q4, (0, 0, q0, 0), (bsz, nq, q1, d))
            qg = ttnn.reshape(qb, (bsz, nkv, grp * (q1 - q0), d))
            sc = ttnn.matmul(
                qg, k4, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram
            )
            if qb is not q4:
                ttnn.deallocate(qb)
            if bias is not None:
                sc_b = ttnn.add(sc, bias, memory_config=dram)
                ttnn.deallocate(sc)
                sc = sc_b
            m = ttnn.max(sc, dim=-1, keepdim=True, memory_config=dram)
            e = ttnn.subtract(sc, m, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP)], memory_config=dram)
            ttnn.deallocate(sc)
            ttnn.deallocate(m)
            nd = ttnn.matmul(e, v_aug, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram)
            ttnn.deallocate(e)
            rows = grp * (q1 - q0)
            num = ttnn.slice(nd, (0, 0, 0, 0), (bsz, nkv, rows, d))
            den = ttnn.slice(nd, (0, 0, 0, d), (bsz, nkv, rows, d + 1))
            ttnn.deallocate(nd)
            inv = ttnn.reciprocal(den, memory_config=dram)
            ttnn.deallocate(den)
            o = ttnn.multiply(num, inv, memory_config=dram, dtype=ttnn.bfloat16)
            ttnn.deallocate(num)
            ttnn.deallocate(inv)
            outs.append(ttnn.reshape(o, (bsz, nq, q1 - q0, d)))
        ttnn.deallocate(v_aug)
        ttnn.deallocate(k4)
        ttnn.deallocate(q4)
        o4 = concat_many(outs, dim=2)  # [B, nq, S_pad, D]
        o_t = ttnn.permute(o4, (1, 0, 2, 3), memory_config=dram)  # [nq, B, S_pad, D]
        ttnn.deallocate(o4)
        return ttnn.reshape(o_t, (1, nq, bsz * s_pad, d))

    def _attention_sdpa(self, q, k, v, cu_window_seqlens) -> ttnn.Tensor:
        c = self.config
        p = c.precision
        return ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            cu_window_seqlens=cu_window_seqlens,
            scale=c.head_dim**-0.5,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=q.device().compute_with_storage_grid_size(),
                q_chunk_size=p.sdpa_q_chunk,
                k_chunk_size=p.sdpa_k_chunk,
                exp_approx_mode=False,
            ),
            compute_kernel_config=p.sdpa_ckc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


# ================================================================================================
# Fast path: permuted q/k channels + one full-width rotary_embedding_hf per tensor,
# windowed SDPA over the packed rows (block diagonal, cu_window_seqlens), heads concatenated by SDPA,
# sigmoid fused into the gate matmul. Options are strings so scripts can pass them as "k=v".
# ================================================================================================

_FID = {
    "lofi": ttnn.MathFidelity.LoFi,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi4": ttnn.MathFidelity.HiFi4,
}
_FID_NAME = {str(v): k for k, v in _FID.items()}
FAST_MAX_ROW = 8192  # rows (S_pad) above this use the exact matmul core
MASK_CORE_MAX_ROW = 2048  # core='auto' uses the batched (key-mask) core up to this S_pad
_DT = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "f32": ttnn.float32}


@dataclass
class FastAttentionOptions:
    # measured: q128/k256 41.3 ms, q256/k128 31.3, + bfp8 K/V 28.3.
    # The windowed SDPA has no K/V chains: every Q chunk re-reads its document's K/V from DRAM, so bigger Q chunks
    # and block-float K/V cut the dominant traffic. q512 exceeds L1 when a core gets > 1 Q chunk.
    q_chunk: int = 256
    # 0 = by row length: k128 up to 2048-token rows, k256 beyond (wall time: k256 slower at
    # 16x1024 / 8x2048, equal at 32x, -21 % at 1x8192)
    k_chunk: int = 0
    sdpa_fid: str = "hifi2"
    sdpa_f32acc: bool = False
    exp_approx: bool = False
    mm_fid: str | None = None  # None: precision.matmul_fidelity
    wdt: str | None = None  # None: precision.weight_dtype
    # sigmoid gate and gate*attn (o_proj input) in bfp8: layer time -2..3.5 %, token cos min 0.99895
    gate_dt: str = "bfp8"
    gated_dt: str | None = "bfp8"  # None = activation dtype
    kvdt: str = "bfp8"  # dtype of K/V entering SDPA (bfp8 halves the K/V re-reads per Q chunk)
    qdt: str = "bfp8"  # Q bfp8 -> SDPA reads Q and writes its output in bfp8: layer time -2..4 %
    vdt: str | None = None  # V dtype if different from kvdt (fused path only)
    # "auto": 'mask' with q128 and one K chunk (k = S, K/V kept per core, GQA-shared) when B > 1 and
    # S_pad <= 512 with S_pad % 128 == 0, else 'win'.
    core: str = "auto"  # "win": windowed SDPA over packed rows; "mask": batched [B,H,S,D] SDPA + key-padding mask
    mask_dt: str = "bfp4"
    fuse: bool = True  # tt/qk_norm_rope.py: heads + q/k norm + RoPE + K/V cast in one generic_op
    nr_fid: str = "hifi4"  # qk_norm_rope math fidelity
    nr_split: str = "units"  # qk_norm_rope work split, "units" (row x head, balanced) or "rows"
    # qkv projection + qk_norm_rope in ONE generic_op (tt/qkv_nr.py; no qkv round trip through DRAM) when its
    # resident rows fit L1 (plan); epilogue fidelity qkv_fuse_fid. False = qkv _linear + qk_norm_rope.
    qkv_fuse: bool = True
    qkv_fuse_fid: str = "hifi2"
    mask_impl: str = "kernel"  # key mask by tt/key_mask.py generic_op ("kernel") or ttnn.add(zeros, key_bias) ("add")
    # gate projection + attn * sigmoid(gate) in ONE generic_op (tt/gated_proj.py: row-owning matmul, sigmoid*attn
    # on the pack SFPU, gate never in DRAM). "bf16" = bf16 DST, 4-tile panels (32x512: 622 -> 390
    # us/layer, cos vs fp32 0.99991 = stock); "fp32" = fp32 DST, 2-tile panels (500 us); "off" = gate_mm path below.
    # Used at >= gate_fuse_rpc tile rows per core (fewer: the per-panel weight multicast dominates) when it fits L1.
    gate_fuse: str = "bf16"
    # 4 -> 2 (batch 16 at ISL 512 = 256 tile rows takes gated_proj + fused o: 27.77 -> 27.15 ms; B8 at 1
    # row/core is WORSE with it, +0.40 ms: the row-owning weight stream dominates there)
    gate_fuse_rpc: int = 2
    # sigmoid in gated_proj: block-float (Schraudolph exp + approx reciprocal, minimal_matmul's SwiGLU sigmoid for a
    # bfp8 output; 32x512: SFPU is ~50 us of the 383 us critical path; cos vs fp32 0.99989 vs accurate
    # 0.99991 / stock 0.99990) or accurate (_sfpu_sigmoid_)
    gate_fuse_accurate: bool = False
    gate_impl: str = "mul"  # attn * sigmoid(gate) by ttnn.multiply ("mul") or tt/gate_mul.py generic_op ("kernel")
    qkv_dt: str = "bfp8"  # qkv projection output (qk_norm_rope input): layer time -0.3 ms
    # gate projection: "linear" ttnn.linear + fused sigmoid; "minepi" minimal_matmul + sigmoid epilogue;
    # "minmul" minimal_matmul (no epilogue), sigmoid applied to the gate operand inside the multiply
    gate_mm: str = "minmul"  # layer device time 3501 -> 3223 us at 32x512 (minepi 3636)
    mm: str = "helper"  # "helper": tt/mm_config.py explicit configs; "auto": ttnn defaults
    # fold the softmax scale (head_dim**-0.5 = 1/16, a power of two: exact) into the
    # fused q-norm gamma and call SDPA with scale=1.0 on the batched (key-mask) core. ttnn's SDPA otherwise runs
    # ttnn.multiply(mask, 1/scale) over the whole [B,1,S,S] mask in EVERY layer (sdpa.cpp: mask pre-scaling; 6 x 128 us
    # at 8x2048, 6 x 33 us at 32x512). Same math: exp((q/16 . k + mask) - max) = exp((q.k)/16 + mask - max).
    qprescale: bool = True
    # bias channel: on the batched core at S_pad <= pad_max (and a padded batch), key padding rides as a 9th tile
    # per head (q: col 0 = 1, k: col 0 = key bias, v: 0; written by the qkv_nr writer) and the SDPA runs over
    # D + 32 with NO mask; gated_proj skips the pad tile. (Isolated SDPA: 32x512 580 -> 505 us,
    # 16x1024 965 -> 841 (q256/k256), 8x2048 no gain.) 0 = off. pad_qk1024: chunks of the S_pad > 512 bias route.
    pad_max: int = 1024
    pad_qk1024: str = "256/256"
    # gated_proj attn reads on the bias route: by its writer, pad_aw panels ahead (32x512 isolated: pad
    # layout read by the reader 399 us, by the writer 16 deep 344; dense layout reader 341). 0 = reader.
    pad_aw: int = 16
    pad_shared: bool = True  # kb built once per forward (TextModel.forward via shared_key_mask) vs per layer
    # o projection fused into gated_proj (gated rows resident in L1, w_o panels after the gate panels; bf16 DST
    # accumulation over K = 2048: row cos vs fp32 0.99964 vs 0.99982 separate). False = separate o.
    gate_fuse_o: bool = True
    # SDPA fidelity of the batched (mask / bias-channel) core at S_pad <= sdpa_fid_b_max; None = sdpa_fid. The windowed /
    # long-row cores (e.g. one 8192-token document, where accuracy is tightest) keep sdpa_fid. LoFi at every S_pad was faster
    # but lowered bench mean cosine: 512x32 0.99776 -> 0.99747, 1024x16 0.99765 -> 0.99727, 2048x8 0.99767 -> 0.99672
    # -> LoFi only up to 1024.
    sdpa_fid_b: str | None = "lofi"
    sdpa_fid_b_max: int = 1024
    pad_aw_fo: int = 6  # writer attn depth when o is fused, both routes (L1: resident gated rows)
    # below gate_fuse_rpc tile rows per core (B8): "units" = gated_proj with (row, panel) unit ownership (no fused
    # o; tt/gated_proj.py UNITS) + separate o, instead of gate linear + multiply. "off" = the default route
    # (gate_mul_2d, else gate projection and multiply).
    gate_small: str = "off"
    # weight-stream credit senders for gated_proj (tt/gated_proj.py CREDIT); -1 = module default (env PPLX_GATED_CREDIT).
    # qkv_credit must stay -1: qkv_norm_rope takes no `credit` argument
    gate_credit: int = 3  # 3 senders
    qkv_credit: int = -1

    @classmethod
    def from_env(cls) -> "FastAttentionOptions":
        """Defaults, overridden by env PPLX_ATTN_OPTS="key=val:key=val" (for experiments only)."""
        import os

        spec = os.environ.get("PPLX_ATTN_OPTS", "")
        return cls.parse(**dict(kv.split("=", 1) for kv in spec.split(":") if kv))

    @classmethod
    def parse(cls, **kw) -> "FastAttentionOptions":
        o = cls()
        alias = {"q": "q_chunk", "k": "k_chunk", "fid": "sdpa_fid", "f32": "sdpa_f32acc", "approx": "exp_approx"}
        for key, val in kw.items():
            name = alias.get(key, key)
            cur = getattr(o, name)
            if isinstance(cur, bool):
                val = str(val) in ("1", "true", "True")
            elif isinstance(cur, int):
                val = int(val)
            elif val in ("", "none", "None"):
                val = None if name in ("gated_dt", "vdt", "mm_fid", "wdt", "sdpa_fid_b") else val
            setattr(o, name, val)
        return o


class FastGatedAttention(GatedAttention):
    """Same contract as GatedAttention.forward, except cos/sin are the head_dim-wide permuted tables of
    rope.widen_cos_sin (or 64-wide tables, widened here per call)."""

    def __init__(self, config: AttentionConfig, opts: FastAttentionOptions):
        super().__init__(config)
        self.opts = opts

    @classmethod
    def from_state_dict_fast(
        cls, state, cfg: TextConfig, device, precision: PrecisionConfig, opts, cache_dir=None, prefix=""
    ):
        from models.demos.pplx_embed_v2_context.tt.rope import wide_rope_permutation

        dt = _DT[opts.wdt] if opts.wdt else precision.weight_dtype
        d, nq, nkv = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
        perm = wide_rope_permutation(d, cfg.rotary_dim)
        q_w, g_w = split_q_gate(require(state, "q_proj.weight", prefix), nq, d)
        q_w = q_w.reshape(nq, d, -1)[:, perm].reshape(nq * d, -1)
        k_w = require(state, "k_proj.weight", prefix)
        k_w = k_w.reshape(nkv, d, -1)[:, perm].reshape(nkv * d, -1)
        qkv_w = torch.cat([q_w, k_w, require(state, "v_proj.weight", prefix)], 0)

        def norm(name):
            return RMSNorm.from_weight(
                require(state, f"{name}.weight", prefix)[perm],
                eps=cfg.rms_norm_eps,
                zero_centered=True,
                device=device,
                precision=precision,
                cache_dir=cache_dir,
                name=f"{prefix}{name}.wideperm",
            )

        tag = f".{opts.wdt}" if opts.wdt else ""
        obj = cls(
            AttentionConfig(
                w_qkv=linear_weight(qkv_w, device, dt, cache_dir, f"{prefix}qkv.wideperm{tag}"),
                w_gate=linear_weight(g_w, device, dt, cache_dir, f"{prefix}gate{tag}"),
                w_o=linear_weight(
                    require(state, "o_proj.weight", prefix), device, dt, cache_dir, f"{prefix}o_proj{tag}"
                ),
                q_norm=norm("q_norm"),
                k_norm=norm("k_norm"),
                num_heads=nq,
                num_kv_heads=nkv,
                head_dim=d,
                rotary_dim=cfg.rotary_dim,
                max_positions=cfg.max_position_embeddings,
                hidden_size=cfg.hidden_size,
                precision=precision,
            ),
            opts,
        )
        # permuted HF q/k norm weights (for the fused qk_norm_rope gammas) and eps
        obj.qk_norm_w = (require(state, "q_norm.weight", prefix)[perm], require(state, "k_norm.weight", prefix)[perm])
        obj.eps = cfg.rms_norm_eps
        return obj

    def load_device_weights(self) -> None:
        if not self._loaded:
            self.w_qkv = self.config.w_qkv.get_device_weight()
            if self.opts.fuse:
                from models.demos.pplx_embed_v2_context.tt.fused_norm import make_gamma

                dev = self.w_qkv.device()
                self.gamma_q = make_gamma(self.qk_norm_w[0], dev, zero_centered=True)
                # q gamma with the softmax scale folded in (see FastAttentionOptions.qprescale)
                self.gamma_q_scaled = make_gamma(
                    (self.qk_norm_w[0].float() + 1.0) * self.config.head_dim**-0.5, dev, zero_centered=False
                )
                self.gamma_k = make_gamma(self.qk_norm_w[1], dev, zero_centered=True)
            self.w_gate = self.config.w_gate.get_device_weight()
            self.w_o = self.config.w_o.get_device_weight()
            self.config.q_norm.load_device_weights()
            self.config.k_norm.load_device_weights()
            o = self.opts
            p = self.config.precision
            self.mm_fid = _FID[o.mm_fid] if o.mm_fid else p.matmul_fidelity
            self.mm_ckc = ttnn.WormholeComputeKernelConfig(
                math_fidelity=self.mm_fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
            )
            # zeros [1, 1, 2048, 2048] for the batched core's key mask (built per forward by a device add + slice;
            # ttnn.zeros inside the forward writes from host for small S and breaks trace capture)
            self.mask_zeros = ttnn.from_torch(
                torch.zeros(1, 1, MASK_CORE_MAX_ROW, MASK_CORE_MAX_ROW),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.w_o.device(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            # ones column block for the long-row fallback (_attention_matmul)
            self.ones_col = ttnn.from_torch(
                torch.ones(1, self.config.num_kv_heads, self.config.max_positions, TILE),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.w_o.device(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.sdpa_ckc = ttnn.WormholeComputeKernelConfig(
                math_fidelity=_FID[o.sdpa_fid],
                math_approx_mode=o.exp_approx,
                fp32_dest_acc_en=o.sdpa_f32acc,
                packer_l1_acc=False,
            )
            self._loaded = True

    def forward(self, x, cos, sin, cu_window_seqlens, out_dtype=None, inputs=None):
        from models.demos.pplx_embed_v2_context.tt.rope import widen_cos_sin

        self.load_device_weights()
        c = self.config
        p = c.precision
        o = self.opts
        dram = ttnn.DRAM_MEMORY_CONFIG
        own_cs = cos.shape[-1] != c.head_dim
        if own_cs:
            cos, sin = widen_cos_sin(cos, sin, c.head_dim, signed_sin=o.fuse)
        elif not o.fuse:
            raise ValueError("head_dim-wide (signed) cos/sin need FastAttentionOptions.fuse")

        long_rows = inputs is not None and inputs.s_pad > FAST_MAX_ROW
        # softmax scale folded into q (exact, power of two) on the batched core only -> SDPA scale=1.0
        self._q_prescaled = bool(o.fuse and o.qprescale and not long_rows and self._mask_core(inputs))
        if o.fuse and self._qkv_fused_ok(x, cos, long_rows, inputs):
            from models.demos.pplx_embed_v2_context.tt.qkv_nr import qkv_norm_rope

            # bias channel (see FastAttentionOptions.pad_max)
            pad, own_kb = None, None
            if self._pad_route(inputs) and self._gate_plan_ok(x):
                kb = getattr(inputs, "attn_key_mask", None)
                if kb is None or tuple(kb.shape) != (1, 1, x.shape[-2], TILE):
                    kb = own_kb = self._pad_kb(inputs)
                pad = (self._pad_cst(), kb)

            q, k, v = qkv_norm_rope(
                x,
                self.w_qkv,
                cos,
                sin,
                self.gamma_q_scaled if self._q_prescaled else self.gamma_q,
                self.gamma_k,
                num_heads=c.num_heads,
                num_kv_heads=c.num_kv_heads,
                eps=self.eps,
                out_dtype=_DT[o.qdt],
                rows_per_batch=self._rows_per_batch(inputs),
                mm_fid=_FID_NAME[str(self.mm_fid)],
                fidelity=o.qkv_fuse_fid,
                pad=pad,
                # qkv_norm_rope takes no `credit` argument (one weight sender), so qkv_credit stays -1
                **({} if o.qkv_credit < 0 else {"credit": o.qkv_credit}),
            )
            if own_kb is not None:
                ttnn.deallocate(own_kb)
            if own_cs:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)
            return self._core_and_out(x, q, k, v, cu_window_seqlens, inputs, out_dtype, pad_on=pad is not None)
        qkv_dt = _DT[o.qkv_dt] if o.fuse and not long_rows else ttnn.bfloat16
        qkv = self._linear(
            x, self.w_qkv, qkv_dt, mem=placement.mem(x.device(), (x.shape[-2], self.w_qkv.shape[-1]), qkv_dt, "qkv")
        )
        if o.fuse:
            from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import qk_norm_rope

            q, k, v = qk_norm_rope(
                qkv,
                cos,
                sin,
                self.gamma_q_scaled if self._q_prescaled else self.gamma_q,
                self.gamma_k,
                num_heads=c.num_heads,
                num_kv_heads=c.num_kv_heads,
                eps=self.eps,
                # long rows take the exact matmul core, which works on bf16 q/k/v (V is concatenated with a
                # bf16 ones column for the softmax denominator)
                q_dtype=ttnn.bfloat16 if long_rows else _DT[o.qdt],
                k_dtype=ttnn.bfloat16 if long_rows else _DT[o.kvdt],
                v_dtype=ttnn.bfloat16 if long_rows else _DT[o.vdt or o.kvdt],
                rows_per_batch=self._rows_per_batch(inputs),
                fidelity=placement.NR_FID if placement.active() else o.nr_fid,
                split=o.nr_split,
                fma=placement.active() and placement.NR_FMA,
            )
            ttnn.deallocate(qkv)
            if own_cs:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)
            return self._core_and_out(x, q, k, v, cu_window_seqlens, inputs, out_dtype)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=c.num_heads, num_kv_heads=c.num_kv_heads, transpose_k_heads=False, memory_config=dram
        )
        ttnn.deallocate(qkv)
        qn = c.q_norm(q)
        ttnn.deallocate(q)
        q = ttnn.experimental.rotary_embedding_hf(qn, cos, sin, memory_config=dram)
        ttnn.deallocate(qn)
        kn = c.k_norm(k)
        ttnn.deallocate(k)
        k = ttnn.experimental.rotary_embedding_hf(kn, cos, sin, memory_config=dram)
        ttnn.deallocate(kn)
        if own_cs:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        if o.kvdt != "bf16":
            k16, v16 = k, v
            k = ttnn.typecast(k16, _DT[o.kvdt], memory_config=dram)
            v = ttnn.typecast(v16, _DT[o.kvdt], memory_config=dram)
            ttnn.deallocate(k16)
            ttnn.deallocate(v16)
        if o.qdt != "bf16":
            q16 = q
            q = ttnn.typecast(q16, _DT[o.qdt], memory_config=dram)
            ttnn.deallocate(q16)
        return self._core_and_out(x, q, k, v, cu_window_seqlens, inputs, out_dtype)

    def _qkv_fused_ok(self, x, cos, long_rows, inputs=None) -> bool:
        """The fused qkv + qk_norm_rope applies (one output dtype for q/k/v, rows fit the CB budget)."""
        o = self.opts
        if not o.qkv_fuse or long_rows or not (o.qdt == o.kvdt == (o.vdt or o.kvdt)):
            return False
        if getattr(inputs, "few_rows", False):
            # one image: fewer tile rows than cores, where the fused kernels leave most cores idle and the 2D
            # multicast matmul + qk_norm_rope is faster (18.95 -> 18.32 ms per image); at 4 images the fused op wins
            g = x.device().compute_with_storage_grid_size()
            if x.shape[-2] // TILE < g.x * g.y or placement.QKV_UNFUSED:
                return False
        from models.demos.pplx_embed_v2_context.tt import qkv_nr as _qn

        c = self.config
        if (
            _qn.plan(x.device(), x.shape[-2], x.shape[-1], c.head_dim, x.dtype, self.w_qkv.dtype, cos.dtype, _DT[o.qdt])
            is not None
        ):
            return True
        # QKV2D_BIG: the 2D kernel has no resident rows (never with the bias channel, which needs the 1D one)
        return bool(
            QKV2D_BIG
            and _qn.Q2D
            and not (self._pad_route(inputs) and self._gate_plan_ok(x))
            and _qn.plan2d(
                x.device(),
                x.shape[-2],
                x.shape[-1],
                c.head_dim,
                self.w_qkv.shape[-1],
                c.num_heads + 2 * c.num_kv_heads,
                x.dtype,
                self.w_qkv.dtype,
                cos.dtype,
                _DT[o.qdt],
            )
        )

    def _gate_fused_ok(self, x, attn, gdt) -> bool:
        """The fused gate projection + sigmoid gate applies (enough rows per core, matching shapes, fits L1)."""
        o = self.opts
        if o.gate_fuse not in ("bf16", "fp32"):
            return False
        m, n = x.shape[-2], self.w_gate.shape[-1]
        if (
            len(attn.shape) != 4
            or attn.shape[0] != 1
            or attn.shape[1] != 1
            or attn.shape[-2] != m
            or attn.shape[-1] != n
        ):
            return False
        from models.demos.pplx_embed_v2_context.tt.gated_proj import TILE, plan

        g = x.device().compute_with_storage_grid_size()
        if m // TILE < o.gate_fuse_rpc * g.x * g.y:
            return False
        pw = 2 if o.gate_fuse == "fp32" else 4
        return plan(x.device(), m, x.shape[-1], n, x.dtype, self.w_gate.dtype, attn.dtype, gdt, pw) is not None

    def _gate_units_ok(self, x, attn, gdt) -> bool:
        """The (row, panel)-unit gated_proj (no fused o) applies: matching dense attn layout, fits L1."""
        m, n = x.shape[-2], self.w_gate.shape[-1]
        if (
            len(attn.shape) != 4
            or attn.shape[0] != 1
            or attn.shape[1] != 1
            or attn.shape[-2] != m
            or attn.shape[-1] != n
        ):
            return False
        from models.demos.pplx_embed_v2_context.tt.gated_proj import plan

        return (
            plan(x.device(), m, x.shape[-1], n, x.dtype, self.w_gate.dtype, attn.dtype, gdt, 4, units=True) is not None
        )

    def _rows_per_batch(self, inputs):
        """Batched q/k/v layout for core 'mask' (B > 1, rows within the SDPA range)."""
        return inputs.s_pad if self._mask_core(inputs) else None

    @staticmethod
    def _auto_chunks(s_pad: int, batch: int):
        """(q_chunk, k_chunk) of the batched core under core='auto', or None -> windowed core.
        The batched core reads the [B,1,S,S] mask per head and Q chunk; past 16384 packed rows the windowed
        core wins."""
        if batch * s_pad > 16384:
            return None
        if s_pad <= 512 and s_pad % 128 == 0:
            return min(SDPA_Q512, s_pad), s_pad  # one K chunk: each core keeps its KV head's K/V across Q chunks
        if s_pad <= 1024 and s_pad % 256 == 0:
            return 256, 128  # 16x1024 SDPA 1018 us vs 1060 with k256
        if s_pad <= MASK_CORE_MAX_ROW and s_pad % 256 == 0:
            return 256, 256  # GQA K/V chains
        return None

    def _few_rows_chunk(self, inputs):
        """TextInputs.few_rows: q chunk that gives every core at most one Q chunk of the batched core, or None when
        there are more heads than cores."""
        if not getattr(inputs, "few_rows", False) or inputs.s_pad > 2048:
            return None
        g = inputs.position_ids.device().compute_with_storage_grid_size()
        per_head = g.x * g.y // (self.config.num_heads * inputs.batch_size)
        return -(-(inputs.s_pad // TILE) // per_head) * TILE if per_head else None

    def _mask_core(self, inputs) -> bool:
        if inputs is None or inputs.s_pad > FAST_MAX_ROW:
            return False
        if self._few_rows_chunk(inputs) is not None:
            return True
        if inputs.batch_size == 1:
            return False
        if self.opts.core == "auto":
            return self._auto_chunks(inputs.s_pad, inputs.batch_size) is not None
        return self.opts.core == "mask"

    def shared_key_mask(self, inputs):
        """Called once per forward by TextModel.forward: the mask every attention layer would build, or None."""
        if inputs.key_bias is None or not self._mask_core(inputs):
            return None
        if self._pad_route(inputs):
            # the bias-channel key tiles instead of a mask
            return self._pad_kb(inputs) if self.opts.pad_shared else None
        return self._key_mask(inputs)

    def _sdpa_ckc_b(self, s_pad):
        o = self.opts
        # short-span batches (SDPA_HP[0], set per forward by tt/model.py from
        # inputs.hp_down, i.e. a chunk span < 64 tokens) keep SDPA at sdpa_fid (HiFi2): 9-16-word spans mean cosine 0.99587 ->
        # 0.99690, chunks with cosine < 0.995 84 -> 8 of 1213; long-span rows (e.g. ISL 512) keep the LoFi cut.
        if SDPA_HP[0] or not o.sdpa_fid_b or s_pad > o.sdpa_fid_b_max:
            return self.sdpa_ckc
        return ttnn.WormholeComputeKernelConfig(
            math_fidelity=_FID[o.sdpa_fid_b],
            math_approx_mode=o.exp_approx or bool(SDPA_XA),
            fp32_dest_acc_en=o.sdpa_f32acc,
            packer_l1_acc=False,
        )

    def _pad_route(self, inputs) -> bool:
        """True if the bias channel applies (before the per-shape plan checks in forward)."""
        o = self.opts
        if not o.pad_max or inputs is None or inputs.key_bias is None or not (o.fuse and o.qkv_fuse):
            return False
        if inputs.s_pad > o.pad_max or not self._mask_core(inputs) or self._pad_chunks(inputs.s_pad) is None:
            return False
        if not (o.qdt == o.kvdt == (o.vdt or o.kvdt)) or o.gate_fuse not in ("bf16", "fp32"):
            return False
        g = inputs.key_bias.device().compute_with_storage_grid_size()
        return (inputs.batch_size * inputs.s_pad) // TILE >= o.gate_fuse_rpc * g.x * g.y

    def _pad_chunks(self, s_pad):
        if s_pad <= 512:
            return self._auto_chunks(s_pad, 2)
        qc, kc = (int(v) for v in self.opts.pad_qk1024.split("/"))
        return (qc, kc) if s_pad % qc == 0 and s_pad % kc == 0 else None

    def _pad_cst(self):
        """[1, 1, 64, 32] tiles: 0 = ones in col 0 (q pad), 1 = zeros (v pad)."""
        if getattr(self, "pad_cst", None) is None:
            t = torch.zeros(1, 1, 2 * TILE, TILE)
            t[0, 0, :TILE, 0] = 1.0
            self.pad_cst = ttnn.from_torch(
                t,
                dtype=_DT[self.opts.qdt],
                layout=ttnn.TILE_LAYOUT,
                device=self.w_o.device(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self.pad_cst

    def _pad_kb(self, inputs):
        """[1, 1, B * S_pad, 32] (q dtype): row = key position, col 0 = key bias (0 / -1e9), other cols 0."""
        b, s_pad = inputs.batch_size, inputs.s_pad
        t = ttnn.transpose(inputs.key_bias, -2, -1)  # [B, 1, S, 1]
        t2 = ttnn.pad(t, [(0, 0), (0, 0), (0, 0), (0, TILE - 1)], 0.0)
        t3 = ttnn.reshape(t2, (1, 1, b * s_pad, TILE))
        kb = ttnn.typecast(t3, _DT[self.opts.qdt], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # pad / reshape may return views of their input: free only after the typecast has read them
        for tt_ in (t3, t2, t):
            if tt_ is not kb and tt_.is_allocated():
                ttnn.deallocate(tt_)
        return kb

    def _gate_plan_ok(self, x) -> bool:
        from models.demos.pplx_embed_v2_context.tt.gated_proj import plan

        o = self.opts
        gdt = _DT[o.gated_dt] if o.gated_dt else self.config.precision.activation_dtype
        pw = 2 if o.gate_fuse == "fp32" else 4
        m, n = x.shape[-2], self.w_gate.shape[-1]
        return (
            plan(
                x.device(),
                m,
                x.shape[-1],
                n,
                x.dtype,
                self.w_gate.dtype,
                _DT[o.qdt],
                gdt,
                pw,
                na_depth=max(2, min(o.pad_aw, n // TILE // pw)),
            )
            is not None
        )

    def _key_mask(self, inputs):
        """[B, 1, S, S] additive key-padding mask (block float) from TextInputs.key_bias [B, 1, 1, S]."""
        s_pad = inputs.s_pad
        dev = inputs.key_bias.device()
        if self.opts.mask_impl == "kernel" and inputs.key_bias.dtype == ttnn.float32:
            from models.demos.pplx_embed_v2_context.tt.key_mask import key_mask

            return key_mask(inputs.key_bias, s_pad, dtype=_DT[self.opts.mask_dt])
        full = getattr(self, "mask_zeros", None)
        if full is not None and s_pad <= MASK_CORE_MAX_ROW:
            zeros = full if s_pad == MASK_CORE_MAX_ROW else ttnn.slice(full, (0, 0, 0, 0), (1, 1, s_pad, s_pad))
        else:  # core='mask' beyond the constant (experimental option only): host-written zeros, not trace-safe
            zeros = ttnn.zeros((1, 1, s_pad, s_pad), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        mask = ttnn.add(zeros, inputs.key_bias, dtype=_DT[self.opts.mask_dt], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if zeros is not full:
            ttnn.deallocate(zeros)
        return mask

    def _k_chunk(self, inputs) -> int:
        if self.opts.k_chunk:
            return self.opts.k_chunk
        return 256 if inputs is not None and inputs.s_pad > 2048 else 128

    def _core_and_out(self, x, q, k, v, cu_window_seqlens, inputs, out_dtype, pad_on=False):
        c = self.config
        o = self.opts
        dram = ttnn.DRAM_MEMORY_CONFIG
        few = self._few_rows_chunk(inputs) if inputs is not None else None
        if q.shape[0] > 1 or few is not None:  # batched layout (core 'mask')
            shared = getattr(inputs, "attn_key_mask", None)
            if shared is not None and tuple(shared.shape)[-1] != inputs.s_pad:
                shared = None  # the bias-channel kb tensor, not a mask
            if pad_on:
                mask = None
                qc, kc = self._pad_chunks(inputs.s_pad)
            else:
                mask = (
                    shared if shared is not None else (self._key_mask(inputs) if inputs.key_bias is not None else None)
                )
                qc, kc = (
                    (None, None)
                    if few is not None
                    else (
                        self._auto_chunks(inputs.s_pad, inputs.batch_size)
                        if o.core == "auto"
                        else (o.q_chunk, self._k_chunk(inputs))
                    )
                )
            # SDPA output in L1 when the gate chain below runs unfused (GATE_L1_KB)
            m_rows = inputs.batch_size * inputs.s_pad
            g_ = q.device().compute_with_storage_grid_size()
            sdpa_mem = None
            if (
                not pad_on
                and o.gate_small == "off"
                and o.gate_mm == "minmul"
                and o.gate_impl == "mul"
                and m_rows // TILE < o.gate_fuse_rpc * g_.x * g_.y
            ):
                sdpa_mem = _gate_l1(q.device(), m_rows, c.num_heads * c.head_dim, q.dtype)
            ckc_b = self._sdpa_ckc_b(inputs.s_pad)
            kv_l1 = (
                k.memory_config().buffer_type == ttnn.BufferType.L1
                and v.memory_config().buffer_type == ttnn.BufferType.L1
            )
            sgrid, sq = (
                _sdpa_grid(g_, inputs.batch_size, q.shape[1], inputs.s_pad, kv_l1) if qc is not None else (None, None)
            )
            # SDPA_STACK: on the L1G route (no mask) the GQA group's q heads run as ONE head of gq * S rows
            # (rows are independent without a mask): q chunk SDPA_STACK (96) balances 22 chunks per group on 12x8
            nq_, nkv_ = q.shape[1], k.shape[1]
            stack = (
                SDPA_STACK
                and kv_l1
                and SDPA_L1G
                and mask is None
                and qc is not None
                and kc is not None
                and sgrid is not None
                and nq_ % nkv_ == 0
                and nq_ > nkv_
                and inputs.batch_size * nq_ * (inputs.s_pad // 128) <= 256
                and inputs.s_pad % 128 == 0
                and q.shape[-1] == c.head_dim
                and q.shape[-2] == inputs.s_pad
            )
            if stack:
                b0, _, s0, d0 = tuple(q.shape)
                q = ttnn.reshape(q, (b0, nkv_, (nq_ // nkv_) * s0, d0))
                qc = SDPA_STACK
            if sq is not None and qc is not None and qc < sq:
                qc = sq
            if SDPA_QC and qc is not None and sgrid is not None:
                qc = SDPA_QC
            if few is not None:  # the fewest K chunks that fit L1
                qc = round_up(few // TILE, placement.SDPA_Q_MULT) * TILE
                for parts in (1, 2, 3, 4, 6, 8):
                    # rounded up (the op masks the padding): an odd chunk leaves the matmuls 1x3 of the 8 DST tiles
                    kc = round_up(-(-(inputs.s_pad // TILE) // parts), placement.SDPA_K_MULT) * TILE
                    need = _sdpa_cb_bytes(
                        qc,
                        kc,
                        q.shape[-1] // TILE,
                        v.shape[-1] // TILE,
                        q.dtype,
                        k.dtype,
                        v.dtype,
                        mask.dtype if mask is not None else None,
                        q.dtype,
                        bool(getattr(ckc_b, "fp32_dest_acc_en", True)),
                    )
                    if need <= (_l1_free_bottom(q.device()) or 0):
                        break
            elif qc is not None and kc is not None:
                out_l1 = 0
                if sdpa_mem is not None:
                    nb = max(1, g_.x * g_.y)
                    out_l1 = -(-m_rows * c.num_heads * c.head_dim * _TSZ.get(q.dtype, 2048) // (1024 * nb))
                qc, kc = _sdpa_fit(
                    q.device(),
                    q,
                    k,
                    v,
                    mask,
                    qc,
                    kc,
                    inputs.s_pad,
                    q.dtype,
                    bool(getattr(ckc_b, "fp32_dest_acc_en", True)),
                    out_l1,
                )
            lens = getattr(inputs, "seq_lens", None)
            if few is not None and placement.OWN_ATTN and lens and self._q_prescaled and gqa.supported(q, k, v):
                attn = gqa.gqa_attention(
                    q,
                    k,
                    v,
                    list(lens),
                    memory_config=sdpa_mem or dram,
                    l1_free=_l1_free_bottom,
                    score_fid="hifi2" if placement.ATTN_SCORE_HF2 else "lofi",
                    value_fid="hifi2" if placement.ATTN_VALUE_HF2 else "lofi",
                )
                for t in (q, k, v, *((mask,) if mask is not None and mask is not shared else ())):
                    ttnn.deallocate(t)
                return self._gate_out(x, attn, out_dtype)
            if (
                few is not None
                and placement.SDPA_AUTO_MASK
                and mask is not None
                and lens
                and len(set(lens)) == 1
                and -(-lens[0] // TILE) * TILE == inputs.s_pad
            ):
                # equal rows padded within their last tile: K / V of the logical length, whose padding the op masks
                # itself (one partial tile column) instead of adding a dense mask to every score tile
                k, v = (
                    ttnn.reshape(t, ttnn.Shape([*tuple(t.shape)[:2], lens[0], t.shape[-1]]), t.padded_shape)
                    for t in (k, v)
                )
                if mask is not shared:
                    ttnn.deallocate(mask)
                mask = None
            attn = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=False,
                scale=1.0 if getattr(self, "_q_prescaled", False) else c.head_dim ** -0.5,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=sgrid or q.device().compute_with_storage_grid_size(),
                    q_chunk_size=qc,
                    k_chunk_size=kc,
                    exp_approx_mode=o.exp_approx
                    or (bool(SDPA_XA) and ckc_b is not self.sdpa_ckc)
                    or (few is not None and placement.SDPA_XA),
                ),
                compute_kernel_config=ckc_b,
                memory_config=sdpa_mem or dram,
                output_concat_heads=not stack,
            )  # [B, 1, S, nq * D] (stack: [B, nkv, gq * S, D] = head-major [B, nq, S, D])
            if mask is not None and mask is not shared:
                ttnn.deallocate(mask)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            if stack:
                return self._gate_out(x, ttnn.reshape(attn, (b0, nq_, s0, d0)), out_dtype, attn_hm=True)
            b, _, s_rows, w = attn.shape
            return self._gate_out(
                x, ttnn.reshape(attn, (1, 1, b * s_rows, w)), out_dtype, ahd=c.head_dim // TILE if pad_on else 0
            )

        if inputs is not None and inputs.s_pad > FAST_MAX_ROW:
            # long rows: the exact fp32 matmul core (bf16 SDPA statistics drift past ~8k keys)
            core = self._attention_matmul(q, k, v, inputs)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            attn = ttnn.experimental.nlp_concat_heads(core, memory_config=dram)
            ttnn.deallocate(core)
            return self._gate_out(x, attn, out_dtype)

        attn = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            cu_window_seqlens=cu_window_seqlens,
            scale=c.head_dim**-0.5,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=q.device().compute_with_storage_grid_size(),
                q_chunk_size=o.q_chunk,
                k_chunk_size=self._k_chunk(inputs),
                exp_approx_mode=o.exp_approx,
            ),
            compute_kernel_config=self.sdpa_ckc,
            memory_config=dram,
            output_concat_heads=True,
        )  # [1, 1, N, nq * D]
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        return self._gate_out(x, attn, out_dtype)

    def _gate_out(self, x, attn, out_dtype, ahd=0, attn_hm=False):
        c = self.config
        p = c.precision
        o = self.opts
        dram = ttnn.DRAM_MEMORY_CONFIG
        if O_BF8 and out_dtype is None and p.residual_dtype == ttnn.bfloat16:
            # residual delta (o-proj out) in bfp8, gated exactly like the GDN delta
            # (decoder_layer GDN_OUT_BF8: bf16 residual, not batches that use the bf16 down projection, <= MAX_ROWS rows), which
            # the fused add+norm accepts
            from models.demos.pplx_embed_v2_context.tt import decoder_layer as _dl
            from models.demos.pplx_embed_v2_context.tt import mlp as _mlpm

            if _dl.GDN_OUT_BF8 and not _mlpm.DOWN_HP[0] and x.shape[-2] <= _dl.GDN_OUT_BF8_MAX_ROWS:
                out_dtype = ttnn.bfloat8_b
        gdt = _DT[o.gated_dt] if o.gated_dt else p.activation_dtype
        if attn_hm:  # SDPA_STACK: head-major attn [B, NH, S, D] straight into gate2d, else concat heads
            from models.demos.pplx_embed_v2_context.tt.gated_proj import gate_mul_2d
            from models.demos.pplx_embed_v2_context.tt.gated_proj import plan2d as g2plan

            b_, nh_, s_, d_ = tuple(attn.shape)
            m2, n2 = x.shape[-2], self.w_gate.shape[-1]
            if (
                GATE2D
                and gdt in (ttnn.bfloat8_b, ttnn.bfloat4_b)
                and not o.gate_fuse_accurate
                and b_ * s_ == m2
                and nh_ * d_ == n2
                and g2plan(x.device(), m2, x.shape[-1], n2, x.dtype, self.w_gate.dtype, attn.dtype, gdt)
            ):
                gmem = (
                    _gate_l1(x.device(), m2, n2, gdt)
                    if attn.memory_config().buffer_type == ttnn.BufferType.L1
                    else None
                )
                gated = gate_mul_2d(
                    x,
                    self.w_gate,
                    attn,
                    out_dtype=gdt,
                    mm_fid=_FID_NAME[str(self.mm_fid)],
                    memory_config=gmem,
                    attn_hm=True,
                )
                ttnn.deallocate(attn)
                out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
                ttnn.deallocate(gated)
                return out
            cat = ttnn.experimental.nlp_concat_heads(attn, memory_config=attn.memory_config())
            ttnn.deallocate(attn)
            attn = ttnn.reshape(cat, (1, 1, b_ * s_, nh_ * d_))
        if ahd or self._gate_fused_ok(x, attn, gdt):
            from models.demos.pplx_embed_v2_context.tt.gated_proj import gated_proj
            from models.demos.pplx_embed_v2_context.tt.gated_proj import plan as gplan

            odt = out_dtype or p.residual_dtype
            pw = 2 if o.gate_fuse == "fp32" else 4
            n = self.w_gate.shape[-1]
            # writer-side attn reads on both routes when o is fused (32x512 isolated: dense layout
            # reader 586 us -> writer 6 deep 505; pad layout 517)
            aw = min(o.pad_aw_fo, n // TILE // pw)
            if (
                o.gate_fuse_o
                and self.w_o.dtype == self.w_gate.dtype
                and gplan(
                    x.device(),
                    x.shape[-2],
                    x.shape[-1],
                    n,
                    x.dtype,
                    self.w_gate.dtype,
                    attn.dtype,
                    gdt,
                    pw,
                    na_depth=max(2, aw),
                    o_dtype=odt,
                    n2=self.w_o.shape[-1],
                )
                is not None
            ):
                out = gated_proj(
                    x,
                    self.w_gate,
                    attn,
                    out_dtype=gdt,
                    mm_fid=_FID_NAME[str(self.mm_fid)],
                    fp32=o.gate_fuse == "fp32",
                    accurate=o.gate_fuse_accurate
                    or o.gate_fuse == "fp32"
                    or gdt not in (ttnn.bfloat8_b, ttnn.bfloat4_b),
                    attn_head_tiles=ahd,
                    attn_writer=aw,
                    w_o=self.w_o,
                    o_dtype=odt,
                    credit=None if o.gate_credit < 0 else o.gate_credit,
                )
                ttnn.deallocate(attn)
                return out

            gated = gated_proj(
                x,
                self.w_gate,
                attn,
                out_dtype=gdt,
                mm_fid=_FID_NAME[str(self.mm_fid)],
                fp32=o.gate_fuse == "fp32",
                accurate=o.gate_fuse_accurate or o.gate_fuse == "fp32" or gdt not in (ttnn.bfloat8_b, ttnn.bfloat4_b),
                attn_head_tiles=ahd,
                attn_writer=min(o.pad_aw, self.w_gate.shape[-1] // TILE // (2 if o.gate_fuse == "fp32" else 4))
                if ahd
                else 0,
                credit=None if o.gate_credit < 0 else o.gate_credit,
            )
            ttnn.deallocate(attn)
            out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
            ttnn.deallocate(gated)
            return out
        if o.gate_small == "units" and self._gate_units_ok(x, attn, gdt):
            from models.demos.pplx_embed_v2_context.tt.gated_proj import gated_proj

            gated = gated_proj(
                x,
                self.w_gate,
                attn,
                out_dtype=gdt,
                mm_fid=_FID_NAME[str(self.mm_fid)],
                fp32=False,
                accurate=o.gate_fuse_accurate or gdt not in (ttnn.bfloat8_b, ttnn.bfloat4_b),
                units=True,
                credit=None if o.gate_credit < 0 else o.gate_credit,
            )
            ttnn.deallocate(attn)
            out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
            ttnn.deallocate(gated)
            return out
        if GATE2D and not ahd and gdt in (ttnn.bfloat8_b, ttnn.bfloat4_b) and not o.gate_fuse_accurate:
            from models.demos.pplx_embed_v2_context.tt.gated_proj import gate_mul_2d
            from models.demos.pplx_embed_v2_context.tt.gated_proj import plan2d as g2plan

            m2, n2 = x.shape[-2], self.w_gate.shape[-1]
            if (
                len(attn.shape) == 4
                and tuple(attn.shape)[:2] == (1, 1)
                and tuple(attn.shape)[-2:] == (m2, n2)
                and g2plan(x.device(), m2, x.shape[-1], n2, x.dtype, self.w_gate.dtype, attn.dtype, gdt)
            ):
                gmem = (
                    _gate_l1(x.device(), m2, n2, gdt)
                    if attn.memory_config().buffer_type == ttnn.BufferType.L1
                    else None
                )
                gated = gate_mul_2d(
                    x, self.w_gate, attn, out_dtype=gdt, mm_fid=_FID_NAME[str(self.mm_fid)], memory_config=gmem
                )
                ttnn.deallocate(attn)
                out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
                ttnn.deallocate(gated)
                return out
        if o.gate_mm == "linear":
            gate = self._linear(x, self.w_gate, _DT[o.gate_dt], sigmoid=True)
            gated = ttnn.multiply(attn, gate, memory_config=dram, dtype=gdt)
        else:
            from models.demos.pplx_embed_v2_context.tt import mm_config as mc

            sig = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
            presig = False  # GATE_SIG: the gate already carries the sigmoid
            m, kk, n = x.shape[-2], x.shape[-1], self.w_gate.shape[-1]
            # "minmul" gate (no epilogue) on the row-owning matmul at
            # >= 4 rows/core (same out dtype / fidelity; the sigmoid stays in the multiply)
            row_gate = (
                o.gate_mm == "minmul"
                and mc.mm_row.ROW_GATE
                and mc.mm_row.use_row(x.device(), m, kk, n, x.dtype, self.w_gate.dtype, True)
            )
            gcfg = None if row_gate else mc.minimal_block_config(x.device(), m, kk, n)
            if mc.mm_row.SMALLM and not row_gate and gcfg is None and o.gate_mm == "minmul":
                # batch 8 at ISL 512 (M <= 4096) has no tuned minimal blocks: the 2D-mcast linear helper instead of
                # minimal_matmul's default blocks
                gmem0 = _gate_l1(x.device(), m, n, _DT[o.gate_dt])
                if GATE_SIG == "linear":
                    gate = self._linear(x, self.w_gate, _DT[o.gate_dt], sigmoid=True, mem=gmem0)
                elif GATE_SIG == "minepi":
                    gate = ttnn.experimental.minimal_matmul(
                        x,
                        self.w_gate,
                        config=None,
                        fused_activation=sig,
                        compute_kernel_config=self.mm_ckc,
                        memory_config=gmem0 or dram,
                        dtype=_DT[o.gate_dt],
                    )
                else:
                    gate = self._linear(x, self.w_gate, _DT[o.gate_dt], mem=gmem0)
                presig = GATE_SIG in ("linear", "minepi")
            else:
                gate = None
            gate = (
                gate
                if gate is not None
                else mc.mm_row.row_matmul(x, self.w_gate, out_dtype=_DT[o.gate_dt], fidelity=self.mm_fid, fp32_acc=True)
                if row_gate
                else ttnn.experimental.minimal_matmul(
                    x,
                    self.w_gate,
                    config=gcfg,
                    fused_activation=sig if o.gate_mm == "minepi" else None,
                    compute_kernel_config=self.mm_ckc,
                    memory_config=dram,
                    dtype=_DT[o.gate_dt],
                )
            )
            if o.gate_mm == "minepi":
                gated = ttnn.multiply(attn, gate, memory_config=dram, dtype=gdt)
            elif presig:
                gmem = (
                    _gate_l1(x.device(), m, n, gdt) if attn.memory_config().buffer_type == ttnn.BufferType.L1 else None
                )
                gated = ttnn.multiply(attn, gate, memory_config=gmem or dram, dtype=gdt)
            elif o.gate_impl == "kernel":
                from models.demos.pplx_embed_v2_context.tt.gate_mul import gate_mul

                gated = gate_mul(attn, gate, out_dtype=gdt)
            elif GATE_BF and gdt in (ttnn.bfloat8_b, ttnn.bfloat4_b) and tuple(attn.shape) == tuple(gate.shape):
                from models.demos.pplx_embed_v2_context.tt.gate_mul import gate_mul

                gmem = (
                    _gate_l1(x.device(), m, n, gdt) if attn.memory_config().buffer_type == ttnn.BufferType.L1 else None
                )
                gated = gate_mul(attn, gate, out_dtype=gdt, mode=1, memory_config=gmem)
            else:
                gmem = (
                    _gate_l1(x.device(), m, n, gdt) if attn.memory_config().buffer_type == ttnn.BufferType.L1 else None
                )
                gated = ttnn.multiply(
                    attn, gate, memory_config=gmem or dram, dtype=gdt, input_tensor_b_activations=[sig]
                )
        ttnn.deallocate(attn)
        ttnn.deallocate(gate)
        out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
        ttnn.deallocate(gated)
        return out

    def _linear(self, x, w, out_dtype, sigmoid=False, o_delta=False, mem=None):
        """x [1, 1, M, K] @ w [K, N]; 'helper': the explicit 2D-mcast config / minimal_matmul."""
        dram = mem or ttnn.DRAM_MEMORY_CONFIG
        if o_delta:  # the o-proj output (residual delta) in L1 when it fits (mlp.ATTN_O_L1)
            from models.demos.pplx_embed_v2_context.tt import mlp as _mlp

            dram = _mlp.attn_o_l1_config(x.device(), x.shape[-2], w.shape[-1], out_dtype) or dram
        if self.opts.mm != "helper":
            return ttnn.linear(
                x,
                w,
                compute_kernel_config=self.mm_ckc,
                memory_config=dram,
                dtype=out_dtype,
                activation="sigmoid" if sigmoid else None,
            )
        from models.demos.pplx_embed_v2_context.tt import mm_config as mc

        m, k, n = x.shape[-2], x.shape[-1], w.shape[-1]
        # Tuned minimal_matmul blocks (mc.minimal_block_config, measured at bf8 HiFi2):
        # qkv 0.756->0.656, gate 0.510->0.457, o 0.363->0.339 ms at M=16384.
        # Gate (fused sigmoid) stays on ttnn.linear: with the sigmoid epilogue minimal_matmul was slower in the whole forward.
        # Fidelity-aware blocks (at LoFi qkv N=3072 -> ttnn.linear 2D config: bfp8 out 0.458 -> 0.397 ms at
        # M=16384)
        # Row-owning generic_op matmul for K=1024 at >= 4 rows/core
        # Experiment, off by default (O_COL): the o projection through the 2D column-group matmul (tt/mm_col.py)
        if o_delta and O_COL and not sigmoid:
            from models.demos.pplx_embed_v2_context.tt import mm_col as _mc

            if _mc.plan(x.device(), m, k, n, 0, x.dtype, w.dtype, True, False, out_dtype) is not None:
                return _mc.col_matmul(
                    x, w, out_dtype=out_dtype, fidelity=self.mm_fid, fp32_acc=True, memory_config=dram
                )
        if o_delta and O_LIN:  # default: o projection through ttnn.linear's 2D multicast config
            kw = mc.prefill_linear_kwargs(
                x.device(),
                m,
                k,
                n,
                act_dtype=x.dtype,
                w_dtype=w.dtype,
                out_dtype=out_dtype,
                fidelity=self.mm_fid,
                fp32_acc=bool(O_F32),
            )
            kw["compute_kernel_config"] = (
                self.mm_ckc
                if O_F32
                else ttnn.WormholeComputeKernelConfig(
                    math_fidelity=self.mm_fid, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
                )
            )
            kw["memory_config"] = dram
            return ttnn.linear(x, w, **kw)
        if not sigmoid and mc.mm_row.use_row(x.device(), m, k, n, x.dtype, w.dtype, True):
            return mc.mm_row.row_matmul(x, w, out_dtype=out_dtype, fidelity=self.mm_fid, fp32_acc=True)
        cfg = None if sigmoid else mc.minimal_block_config(x.device(), m, k, n, fidelity=self.mm_fid)
        if cfg is not None:
            return ttnn.experimental.minimal_matmul(
                x,
                w,
                config=cfg,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID) if sigmoid else None,
                compute_kernel_config=self.mm_ckc,
                memory_config=dram,
                dtype=out_dtype,
            )
        if not sigmoid and k >= 2 * n:
            return ttnn.experimental.minimal_matmul(
                x, w, compute_kernel_config=self.mm_ckc, memory_config=dram, dtype=out_dtype
            )
        kw = mc.prefill_linear_kwargs(
            x.device(),
            m,
            k,
            n,
            act_dtype=x.dtype,
            w_dtype=w.dtype,
            out_dtype=out_dtype,
            fidelity=self.mm_fid,
            fp32_acc=True,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID) if sigmoid else None,
        )
        kw["compute_kernel_config"] = self.mm_ckc
        if mem is not None:
            kw["memory_config"] = mem
        return ttnn.linear(x, w, **kw)


def make_fast_attention(state, cfg: TextConfig, device, precision: PrecisionConfig | None = None, **kw):
    """Helper for experiments: FastGatedAttention from a layer's self_attn substate with option strings."""
    return FastGatedAttention.from_state_dict_fast(
        state, cfg, device, precision or PrecisionConfig(), FastAttentionOptions.parse(**kw)
    )
