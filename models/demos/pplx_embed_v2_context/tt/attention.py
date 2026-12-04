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
don't-care. No dense [S, S] mask is ever materialized for the windowed core.

Implementation
  * q/k channels are permuted at load time so one full-width rotary op (or the fused kernel) applies the
    partial RoPE; the permuted q/k norm weights and the softmax scale (1/16, a power of two: exact) are
    folded into the norm gammas.
  * qkv projection + head split + q/k RMSNorm + RoPE run in one generic_op (tt/qkv_nr.py: the 2D head x row-block
    program, or the 1D row-owning one with the bias channel), else projection + tt/qk_norm_rope.py.
  * SDPA core: batched [B, H, S, D] SDPA for B > 1 and S_pad <= 2048 (key padding as an extra "bias channel"
    tile per head up to S_pad 1024, else an additive mask); windowed SDPA over the packed rows otherwise
    (`cu_window_seqlens` = [0, L_0, S_pad, S_pad + L_1, 2*S_pad, ...], block diagonal). Rows above
    FAST_MAX_ROW use exact-softmax attention from fp32-accumulating matmuls (`_attention_matmul`), because
    the SDPA kernel keeps bf16 running statistics.
  * gate projection + sigmoid * attn + o projection run in one generic_op (tt/gated_proj.py) when the shape
    fits; below 2 tile rows per core gate projection + sigmoid * attn run as one 2D generic_op (gate_mul_2d) with the
    chain's intermediates in L1 when they fit; else row-owning / minimal matmuls.
  * PrecisionConfig.attention_impl "matmul" (the precise twin, tt/precise.py) selects PreciseGatedAttention
    instead: unfused projections, torch-order q/k channels, exact-softmax attention from fp32 matmuls at every
    row length (all rows of a batch in one batched matmul per query block).

Contract
  forward(x, cos, sin, cu_window_seqlens, out_dtype=None, inputs=None)
  x     : [1, 1, N, hidden] TILE (input_layernorm output).
  cos/sin: [1, 1, N, rotary_dim] or head_dim-wide permuted tables (RotaryEmbedding).
  cu_window_seqlens: ttnn uint32 [W] ROW_MAJOR on device, as above (at most 1024 entries).
  inputs: TextInputs (batch_size, s_pad, seq_lens, key_bias).
  output: [1, 1, N, hidden] TILE, `out_dtype` (default: residual dtype).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt import mm_config as mc
from models.demos.pplx_embed_v2_context.tt.attn_l1 import free_bottom
from models.demos.pplx_embed_v2_context.tt.chunking import concat_many
from models.demos.pplx_embed_v2_context.tt.config import TILE, PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.fused_norm import make_gamma
from models.demos.pplx_embed_v2_context.tt.gated_proj import gate_mul_2d, gated_proj
from models.demos.pplx_embed_v2_context.tt.gated_proj import plan as gated_plan
from models.demos.pplx_embed_v2_context.tt.gated_proj import plan2d as gate2d_plan
from models.demos.pplx_embed_v2_context.tt.key_mask import key_mask
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import qk_norm_rope
from models.demos.pplx_embed_v2_context.tt.qkv_nr import plan as qkv_plan
from models.demos.pplx_embed_v2_context.tt.qkv_nr import plan2d as qkv_plan2d
from models.demos.pplx_embed_v2_context.tt.qkv_nr import qkv_norm_rope
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.rope import (
    apply_rotary,
    narrow_cos_sin,
    wide_rope_permutation,
    widen_cos_sin,
)
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight, require

_FID_NAME = {
    str(ttnn.MathFidelity.LoFi): "lofi",
    str(ttnn.MathFidelity.HiFi2): "hifi2",
    str(ttnn.MathFidelity.HiFi3): "hifi3",
    str(ttnn.MathFidelity.HiFi4): "hifi4",
}
FAST_MAX_ROW = 8192  # rows (S_pad) above this use the exact matmul core
MASK_CORE_MAX_ROW = 2048  # the batched (key-mask) core is used up to this S_pad

Q_CHUNK = 256  # windowed core
QKV_FUSE_FIDELITY = "hifi2"  # epilogue fidelity of the fused qkv + norm + RoPE kernel
GATE_FUSE_MIN_ROWS_PER_CORE = 2  # tile rows per core below which the per-panel weight multicast dominates (B8 is at 1)
GATE_CREDIT = 3  # alternating weight-sender cores of gated_proj (credit protocol)
PAD_MAX_ROW = 1024  # largest S_pad that carries key padding as a bias-channel tile
PAD_CHUNKS = (256, 256)  # (q, k) SDPA chunks of the bias route for S_pad > 512
PAD_ATTN_WRITER_DEPTH = 16  # gated_proj: attn panels read ahead by the writer on the bias route
FUSED_O_ATTN_WRITER_DEPTH = 6  # same, when the o projection is fused
SDPA_LOFI_MAX_ROW = 1024  # the batched core runs LoFi up to this S_pad; windowed / long rows keep HiFi2
GATE_PANEL_WIDTH = 4  # tiles per gate panel (bf16 DST)
ATTN_DT = ttnn.bfloat8_b  # q/k/v into SDPA, gate, gated rows and mask: block float halves the K/V re-reads
MASK_DT = ttnn.bfloat4_b
# Below GATE_FUSE_MIN_ROWS_PER_CORE the gate chain (SDPA output, gate, gated rows) stays in L1 when each is at most
# this many KB per core (B8 at 512 tokens), instead of a DRAM round trip per intermediate.
GATE_L1_KB = 80


def _gate_l1(device, m: int, n: int, dtype):
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(dtype, 1.0625)
    return ttnn.L1_MEMORY_CONFIG if m * n * bpe / (g.x * g.y) <= GATE_L1_KB * 1024 else None


# Short-span batches (tt/model.py sets SDPA_HP[0] per forward from inputs.hp_down) keep the batched SDPA at HiFi2.
SDPA_HP = [False]
# The batched SDPA at S_pad <= SDPA_SUBGRID_MAX_ROW runs on a sub-grid: with at most SDPA_SUBGRID_UNITS q128 work units
# (B * heads * S_pad / 128) on 8x8 cores with q256 chunks, else on full-width x 8 rows. Whole rounds of work on fewer
# cores beat uneven rounds on the full grid.
SDPA_SUBGRID_MAX_ROW = 512
SDPA_SUBGRID_UNITS = 512
_TSZ = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


def _sdpa_grid(g, batch, nq, s_pad):
    """(grid, q_chunk preference) of the batched SDPA; (None, None) = full grid, the caller's chunk."""
    if s_pad > SDPA_SUBGRID_MAX_ROW or s_pad % 128:
        return None, None
    if batch * nq * (s_pad // 128) <= SDPA_SUBGRID_UNITS:
        return ttnn.CoreCoord(min(8, g.x), min(8, g.y)), (256 if s_pad % 256 == 0 else None)
    return ttnn.CoreCoord(g.x, min(8, g.y)), None


def _sdpa_cb_bytes(qc, kc, dh_t, vdh_t, q_dt, k_dt, v_dt, mask_dt, out_dt, fp32acc):
    """Static CB bytes of ttnn's SDPA program (q, k / v x 2 slots, mask x 2, scalars, qk_im, out_im A / B, max / sum
    A / B, exp_max_diff, out)."""
    sq, sk = qc // 32, kc // 32
    t = _TSZ.get
    f32 = 4096 if fp32acc else 2048
    b = sq * dh_t * 2 * t(q_dt, 2048) + sk * dh_t * 2 * t(k_dt, 2048) + sk * vdh_t * 2 * t(v_dt, 2048)
    if mask_dt is not None:
        b += sq * sk * 2 * t(mask_dt, 2048)
    b += 3 * 2048  # identity scale, col identity, recip scratch
    b += sq * sk * f32 + 2 * sq * vdh_t * 2048 + 4 * sq * f32 + sq * 2048 + sq * vdh_t * t(out_dt, 2048)
    return b


def _sdpa_fit(device, q, k, v, mask, qc, kc, s_pad, out_dt, fp32acc, out_l1_bytes=0):
    """(qc, kc) whose SDPA static CBs fit below the lowest live L1 buffer: halves k_chunk, then q_chunk, until they
    fit (q256 goes to q128 first). Unchanged when they already fit (the full 12x10 grid keeps the default chunks)."""
    free = free_bottom(device)
    if free is None:
        return qc, kc
    free -= out_l1_bytes
    dh_t, vdh_t = q.shape[-1] // 32, v.shape[-1] // 32
    mdt = mask.dtype if mask is not None else None

    def need(a, b):
        return _sdpa_cb_bytes(a, b, dh_t, vdh_t, q.dtype, k.dtype, v.dtype, mdt, out_dt, fp32acc)

    while need(qc, kc) > free:
        if qc > 128 and s_pad % (qc // 2) == 0:
            qc //= 2
        elif kc > 128 and (kc // 2) % 32 == 0 and s_pad % (kc // 2) == 0:
            kc //= 2
        elif qc > 32 and (qc // 2) % 32 == 0 and s_pad % (qc // 2) == 0:
            qc //= 2
        else:
            break
    return qc, kc


def split_q_gate(q_proj_weight: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """HF q_proj rows are [head0: q(256) gate(256), head1: ...]; return (q rows, gate rows)."""
    w = q_proj_weight.reshape(num_heads, 2, head_dim, -1)
    return (
        w[:, 0].reshape(num_heads * head_dim, -1).contiguous(),
        w[:, 1].reshape(num_heads * head_dim, -1).contiguous(),
    )


@dataclass
class AttentionConfig:
    w_qkv: LazyWeight  # [hidden, (nq + 2 nkv) * head_dim]  q | k | v, q/k channels permuted
    w_gate: LazyWeight  # [hidden, nq * head_dim]
    w_o: LazyWeight  # [nq * head_dim, hidden]
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    max_positions: int  # longest sequence (row) the matmul attention path is sized for
    hidden_size: int
    precision: PrecisionConfig
    q_norm: RMSNorm | None = None  # PreciseGatedAttention only (the fast path folds the norms into the gammas)
    k_norm: RMSNorm | None = None


class GatedAttention(LightweightModule):
    BATCHED_MATMUL_CORE = False  # _attention_matmul: all rows in one batched matmul per query block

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
        if precision.attention_impl == "matmul":
            return PreciseGatedAttention.from_state_dict_precise(state, cfg, device, precision, cache_dir, prefix)
        if precision.attention_impl != "fast":
            raise ValueError(f"unknown attention_impl {precision.attention_impl}")
        dt = precision.weight_dtype
        d, nq, nkv = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
        perm = wide_rope_permutation(d, cfg.rotary_dim)
        q_w, g_w = split_q_gate(require(state, "q_proj.weight", prefix), nq, d)
        q_w = q_w.reshape(nq, d, -1)[:, perm].reshape(nq * d, -1)
        k_w = require(state, "k_proj.weight", prefix)
        k_w = k_w.reshape(nkv, d, -1)[:, perm].reshape(nkv * d, -1)
        qkv_w = torch.cat([q_w, k_w, require(state, "v_proj.weight", prefix)], 0)

        obj = cls(
            AttentionConfig(
                w_qkv=linear_weight(qkv_w, device, dt, cache_dir, f"{prefix}qkv.wideperm"),
                w_gate=linear_weight(g_w, device, dt, cache_dir, f"{prefix}gate"),
                w_o=linear_weight(require(state, "o_proj.weight", prefix), device, dt, cache_dir, f"{prefix}o_proj"),
                num_heads=nq,
                num_kv_heads=nkv,
                head_dim=d,
                rotary_dim=cfg.rotary_dim,
                max_positions=cfg.max_position_embeddings,
                hidden_size=cfg.hidden_size,
                precision=precision,
            )
        )
        # permuted HF q/k norm weights (for the fused qk_norm_rope gammas) and eps
        obj.qk_norm_w = (require(state, "q_norm.weight", prefix)[perm], require(state, "k_norm.weight", prefix)[perm])
        obj.eps = cfg.rms_norm_eps
        return obj

    def load_device_weights(self) -> None:
        if self._loaded:
            return
        c = self.config
        p = c.precision
        self.w_qkv = c.w_qkv.get_device_weight()
        dev = self.w_qkv.device()
        self.gamma_q = make_gamma(self.qk_norm_w[0], dev, zero_centered=True)
        # q gamma with the softmax scale folded in (SDPA then runs with scale 1.0 on the batched core)
        self.gamma_q_scaled = make_gamma((self.qk_norm_w[0].float() + 1.0) * c.head_dim**-0.5, dev, zero_centered=False)
        self.gamma_k = make_gamma(self.qk_norm_w[1], dev, zero_centered=True)
        self.w_gate = c.w_gate.get_device_weight()
        self.w_o = c.w_o.get_device_weight()
        self.mm_fid = p.matmul_fidelity
        self.mm_ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=self.mm_fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        # zeros [1, 1, 2048, 2048] for the batched core's key mask when the mask kernel is not used (built per
        # forward by a device add + slice; ttnn.zeros inside the forward writes from host and breaks trace capture)
        self.mask_zeros = ttnn.from_torch(
            torch.zeros(1, 1, MASK_CORE_MAX_ROW, MASK_CORE_MAX_ROW),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # ones column block appended to V by the long-row core so one matmul yields numerator and denominator
        self.ones_col = ttnn.from_torch(
            torch.ones(1, c.num_kv_heads, c.max_positions, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.sdpa_ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False
        )
        self.sdpa_ckc_lofi = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=False
        )
        self._loaded = True

    def forward(self, x, cos, sin, cu_window_seqlens, out_dtype=None, inputs=None):
        self.load_device_weights()
        c = self.config
        own_cs = cos.shape[-1] != c.head_dim
        if own_cs:
            cos, sin = widen_cos_sin(cos, sin, c.head_dim, signed_sin=True)

        long_rows = inputs is not None and inputs.s_pad > FAST_MAX_ROW
        # softmax scale folded into q on the batched core only -> SDPA scale=1.0
        self._q_prescaled = bool(not long_rows and self._mask_core(inputs))
        gamma_q = self.gamma_q_scaled if self._q_prescaled else self.gamma_q
        if self._qkv_fused_ok(x, cos, long_rows, inputs):
            # bias channel: key padding as an extra tile per head instead of a mask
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
                gamma_q,
                self.gamma_k,
                num_heads=c.num_heads,
                num_kv_heads=c.num_kv_heads,
                eps=self.eps,
                out_dtype=ATTN_DT,
                rows_per_batch=self._rows_per_batch(inputs),
                mm_fid=_FID_NAME[str(self.mm_fid)],
                fidelity=QKV_FUSE_FIDELITY,
                pad=pad,
            )
            if own_kb is not None:
                ttnn.deallocate(own_kb)
            if own_cs:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)
            return self._core_and_out(x, q, k, v, cu_window_seqlens, inputs, out_dtype, pad_on=pad is not None)
        # long rows take the exact matmul core, which works on bf16 q/k/v (V is concatenated with a bf16 ones
        # column for the softmax denominator)
        qkv = self._linear(x, self.w_qkv, ATTN_DT if not long_rows else ttnn.bfloat16)
        dt = ttnn.bfloat16 if long_rows else ATTN_DT
        q, k, v = qk_norm_rope(
            qkv,
            cos,
            sin,
            gamma_q,
            self.gamma_k,
            num_heads=c.num_heads,
            num_kv_heads=c.num_kv_heads,
            eps=self.eps,
            q_dtype=dt,
            k_dtype=dt,
            v_dtype=dt,
            rows_per_batch=self._rows_per_batch(inputs),
            fidelity="hifi4",
            split="units",
        )
        ttnn.deallocate(qkv)
        if own_cs:
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
        return self._core_and_out(x, q, k, v, cu_window_seqlens, inputs, out_dtype)

    def _qkv_fused_ok(self, x, cos, long_rows, inputs=None) -> bool:
        """The fused qkv + qk_norm_rope kernel applies: the 1D plan fits, or the 2D kernel (no resident rows) fits
        and the bias channel, which needs the 1D kernel, is not taken."""
        if long_rows:
            return False
        c = self.config
        if qkv_plan(x.device(), x.shape[-2], x.shape[-1], c.head_dim, x.dtype, self.w_qkv.dtype, cos.dtype, ATTN_DT) is not None:
            return True
        if self._pad_route(inputs) and self._gate_plan_ok(x):
            return False
        return qkv_plan2d(x.device(), x.shape[-2], x.shape[-1], c.head_dim, self.w_qkv.shape[-1],
                          c.num_heads + 2 * c.num_kv_heads, x.dtype, self.w_qkv.dtype, cos.dtype, ATTN_DT)

    def _gate_fused_ok(self, x, attn) -> bool:
        """The fused gate projection + sigmoid gate applies (enough rows per core, matching shapes, fits L1)."""
        m, n = x.shape[-2], self.w_gate.shape[-1]
        if len(attn.shape) != 4 or attn.shape[0] != 1 or attn.shape[1] != 1 or attn.shape[-2] != m or attn.shape[-1] != n:
            return False
        g = x.device().compute_with_storage_grid_size()
        if m // TILE < GATE_FUSE_MIN_ROWS_PER_CORE * g.x * g.y:
            return False
        return gated_plan(x.device(), m, x.shape[-1], n, x.dtype, self.w_gate.dtype, attn.dtype, ATTN_DT, GATE_PANEL_WIDTH) is not None

    def _rows_per_batch(self, inputs):
        """Batched q/k/v layout for the batched core (B > 1, rows within the SDPA range)."""
        return inputs.s_pad if self._mask_core(inputs) else None

    @staticmethod
    def _auto_chunks(s_pad: int, batch: int):
        """(q_chunk, k_chunk) of the batched core, or None -> windowed core.
        The batched core reads the [B,1,S,S] mask per head and Q chunk; past 16384 packed rows the windowed
        core is faster."""
        if batch * s_pad > 16384:
            return None
        if s_pad <= 512 and s_pad % 128 == 0:
            return 128, s_pad  # one K chunk: each core keeps its KV head's K/V across Q chunks
        if s_pad <= 1024 and s_pad % 256 == 0:
            return 256, 128
        if s_pad <= MASK_CORE_MAX_ROW and s_pad % 256 == 0:
            return 256, 256  # GQA K/V chains
        return None

    def _mask_core(self, inputs) -> bool:
        if inputs is None or inputs.batch_size == 1 or inputs.s_pad > FAST_MAX_ROW:
            return False
        return self._auto_chunks(inputs.s_pad, inputs.batch_size) is not None

    def shared_key_mask(self, inputs):
        """Called once per forward by TextModel.forward: the mask every attention layer would build, or None."""
        if inputs.key_bias is None or not self._mask_core(inputs):
            return None
        if self._pad_route(inputs):
            return self._pad_kb(inputs)  # the bias-channel key tiles instead of a mask
        return self._key_mask(inputs)

    def _sdpa_ckc_b(self, s_pad):
        return self.sdpa_ckc_lofi if s_pad <= SDPA_LOFI_MAX_ROW and not SDPA_HP[0] else self.sdpa_ckc

    def _pad_route(self, inputs) -> bool:
        """The bias channel applies (before the per-shape plan checks in forward)."""
        if inputs is None or inputs.key_bias is None:
            return False
        if inputs.s_pad > PAD_MAX_ROW or not self._mask_core(inputs) or self._pad_chunks(inputs.s_pad) is None:
            return False
        g = inputs.key_bias.device().compute_with_storage_grid_size()
        return (inputs.batch_size * inputs.s_pad) // TILE >= GATE_FUSE_MIN_ROWS_PER_CORE * g.x * g.y

    def _pad_chunks(self, s_pad):
        if s_pad <= 512:
            return self._auto_chunks(s_pad, 2)
        qc, kc = PAD_CHUNKS
        return (qc, kc) if s_pad % qc == 0 and s_pad % kc == 0 else None

    def _pad_cst(self):
        """[1, 1, 64, 32] tiles: 0 = ones in col 0 (q pad), 1 = zeros (v pad)."""
        if getattr(self, "pad_cst", None) is None:
            t = torch.zeros(1, 1, 2 * TILE, TILE)
            t[0, 0, :TILE, 0] = 1.0
            self.pad_cst = ttnn.from_torch(
                t, dtype=ATTN_DT, layout=ttnn.TILE_LAYOUT, device=self.w_o.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        return self.pad_cst

    def _pad_kb(self, inputs):
        """[1, 1, B * S_pad, 32] (q dtype): row = key position, col 0 = key bias (0 / -1e9), other cols 0."""
        b, s_pad = inputs.batch_size, inputs.s_pad
        t = ttnn.transpose(inputs.key_bias, -2, -1)  # [B, 1, S, 1]
        t2 = ttnn.pad(t, [(0, 0), (0, 0), (0, 0), (0, TILE - 1)], 0.0)
        t3 = ttnn.reshape(t2, (1, 1, b * s_pad, TILE))
        kb = ttnn.typecast(t3, ATTN_DT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # pad / reshape may return views of their input: free only after the typecast has read them
        for tt_ in (t3, t2, t):
            if tt_ is not kb and tt_.is_allocated():
                ttnn.deallocate(tt_)
        return kb

    def _gate_plan_ok(self, x) -> bool:
        pw = GATE_PANEL_WIDTH
        m, n = x.shape[-2], self.w_gate.shape[-1]
        return (
            gated_plan(
                x.device(), m, x.shape[-1], n, x.dtype, self.w_gate.dtype, ATTN_DT, ATTN_DT, pw,
                na_depth=max(2, min(PAD_ATTN_WRITER_DEPTH, n // TILE // pw)),
            )
            is not None
        )

    def _key_mask(self, inputs):
        """[B, 1, S, S] additive key-padding mask (block float) from TextInputs.key_bias [B, 1, 1, S]."""
        s_pad = inputs.s_pad
        if inputs.key_bias.dtype == ttnn.float32:
            return key_mask(inputs.key_bias, s_pad, dtype=MASK_DT)
        full = self.mask_zeros
        zeros = full if s_pad == MASK_CORE_MAX_ROW else ttnn.slice(full, (0, 0, 0, 0), (1, 1, s_pad, s_pad))
        mask = ttnn.add(zeros, inputs.key_bias, dtype=MASK_DT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if zeros is not full:
            ttnn.deallocate(zeros)
        return mask

    @staticmethod
    def _k_chunk(inputs) -> int:
        return 256 if inputs is not None and inputs.s_pad > 2048 else 128

    def _core_and_out(self, x, q, k, v, cu_window_seqlens, inputs, out_dtype, pad_on=False):
        c = self.config
        dram = ttnn.DRAM_MEMORY_CONFIG
        if q.shape[0] > 1:  # batched layout
            shared = getattr(inputs, "attn_key_mask", None)
            if shared is not None and tuple(shared.shape)[-1] != inputs.s_pad:
                shared = None  # the bias-channel kb tensor, not a mask
            if pad_on:
                mask = None
                qc, kc = self._pad_chunks(inputs.s_pad)
            else:
                mask = shared if shared is not None else (self._key_mask(inputs) if inputs.key_bias is not None else None)
                qc, kc = self._auto_chunks(inputs.s_pad, inputs.batch_size)
            sdpa_mem = None
            m_rows = inputs.batch_size * inputs.s_pad
            g = q.device().compute_with_storage_grid_size()
            if not pad_on and m_rows // TILE < GATE_FUSE_MIN_ROWS_PER_CORE * g.x * g.y:
                sdpa_mem = _gate_l1(q.device(), m_rows, c.num_heads * c.head_dim, q.dtype)  # unfused gate chain
            ckc_b = self._sdpa_ckc_b(inputs.s_pad)
            sgrid, sq = _sdpa_grid(g, inputs.batch_size, q.shape[1], inputs.s_pad)
            if sq is not None and qc < sq:
                qc = sq
            out_l1 = 0
            if sdpa_mem is not None:
                out_l1 = -(-m_rows * c.num_heads * c.head_dim * _TSZ.get(q.dtype, 2048) // (1024 * max(1, g.x * g.y)))
            qc, kc = _sdpa_fit(q.device(), q, k, v, mask, qc, kc, inputs.s_pad, q.dtype,
                               bool(getattr(ckc_b, "fp32_dest_acc_en", True)), out_l1)
            attn = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=False,
                scale=1.0 if self._q_prescaled else c.head_dim**-0.5,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=sgrid or q.device().compute_with_storage_grid_size(),
                    q_chunk_size=qc,
                    k_chunk_size=kc,
                    exp_approx_mode=False,
                ),
                compute_kernel_config=ckc_b,
                memory_config=sdpa_mem or dram,
                output_concat_heads=True,
            )  # [B, 1, S, nq * D]
            if mask is not None and mask is not shared:
                ttnn.deallocate(mask)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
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
                q_chunk_size=Q_CHUNK,
                k_chunk_size=self._k_chunk(inputs),
                exp_approx_mode=False,
            ),
            compute_kernel_config=self.sdpa_ckc,
            memory_config=dram,
            output_concat_heads=True,
        )  # [1, 1, N, nq * D]
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        return self._gate_out(x, attn, out_dtype)

    def _gate_out(self, x, attn, out_dtype, ahd=0):
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        gdt = ATTN_DT
        if ahd or self._gate_fused_ok(x, attn):
            odt = out_dtype or p.residual_dtype
            pw = GATE_PANEL_WIDTH
            n = self.w_gate.shape[-1]
            # the writer reads attn panels ahead on both routes when o is fused
            aw = min(FUSED_O_ATTN_WRITER_DEPTH, n // TILE // pw)
            if self.w_o.dtype == self.w_gate.dtype and gated_plan(
                x.device(), x.shape[-2], x.shape[-1], n, x.dtype, self.w_gate.dtype, attn.dtype, gdt, pw,
                na_depth=max(2, aw), o_dtype=odt, n2=self.w_o.shape[-1],
            ) is not None:
                out = gated_proj(
                    x, self.w_gate, attn, out_dtype=gdt, mm_fid=_FID_NAME[str(self.mm_fid)], fp32=False,
                    accurate=False, attn_head_tiles=ahd, attn_writer=aw, w_o=self.w_o, o_dtype=odt, credit=GATE_CREDIT,
                )
                ttnn.deallocate(attn)
                return out

            gated = gated_proj(
                x, self.w_gate, attn, out_dtype=gdt, mm_fid=_FID_NAME[str(self.mm_fid)], fp32=False, accurate=False,
                attn_head_tiles=ahd, attn_writer=min(PAD_ATTN_WRITER_DEPTH, self.w_gate.shape[-1] // TILE // pw) if ahd else 0,
                credit=GATE_CREDIT,
            )
            ttnn.deallocate(attn)
            out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
            ttnn.deallocate(gated)
            return out
        m, kk, n = x.shape[-2], x.shape[-1], self.w_gate.shape[-1]
        in_l1 = attn.memory_config().buffer_type == ttnn.BufferType.L1
        if (len(attn.shape) == 4 and tuple(attn.shape)[:2] == (1, 1) and tuple(attn.shape)[-2:] == (m, n)
                and gate2d_plan(x.device(), m, kk, n, x.dtype, self.w_gate.dtype, attn.dtype, gdt)):
            gated = gate_mul_2d(x, self.w_gate, attn, out_dtype=gdt, mm_fid=_FID_NAME[str(self.mm_fid)],
                                memory_config=_gate_l1(x.device(), m, n, gdt) if in_l1 else None)
            ttnn.deallocate(attn)
            out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
            ttnn.deallocate(gated)
            return out
        sig = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
        # gate projection without epilogue; the sigmoid is applied to the gate operand inside the multiply
        if mc.mm_row.use_row(x.device(), m, kk, n, x.dtype, self.w_gate.dtype, True):
            gate = mc.mm_row.row_matmul(x, self.w_gate, out_dtype=ATTN_DT, fidelity=self.mm_fid, fp32_acc=True)
        elif (gcfg := mc.minimal_block_config(x.device(), m, kk, n)) is None:
            # no tuned minimal_matmul blocks: 2D multicast linear
            gate = self._linear(x, self.w_gate, ATTN_DT, mem=_gate_l1(x.device(), m, n, ATTN_DT))
        else:
            gate = ttnn.experimental.minimal_matmul(
                x,
                self.w_gate,
                config=gcfg,
                fused_activation=None,
                compute_kernel_config=self.mm_ckc,
                memory_config=dram,
                dtype=ATTN_DT,
            )
        gmem = _gate_l1(x.device(), m, n, gdt) if in_l1 else None
        gated = ttnn.multiply(attn, gate, memory_config=gmem or dram, dtype=gdt, input_tensor_b_activations=[sig])
        ttnn.deallocate(attn)
        ttnn.deallocate(gate)
        out = self._linear(gated, self.w_o, out_dtype or p.residual_dtype, o_delta=True)
        ttnn.deallocate(gated)
        return out

    def _linear(self, x, w, out_dtype, o_delta=False, mem=None):
        """x [1, 1, M, K] @ w [K, N] with explicit tuned configs: row-owning matmul, minimal_matmul, 2D multicast.
        o_delta: the output is a residual delta, placed in L1 when it fits (mlp.attn_o_l1_config); mem: output
        placement of the minimal_matmul / 2D multicast paths (default DRAM)."""
        dram = mem or ttnn.DRAM_MEMORY_CONFIG
        if o_delta:
            from models.demos.pplx_embed_v2_context.tt import mlp as _mlp

            dram = _mlp.attn_o_l1_config(x.device(), x.shape[-2], w.shape[-1], out_dtype) or dram
        m, k, n = x.shape[-2], x.shape[-1], w.shape[-1]
        if mc.mm_row.use_row(x.device(), m, k, n, x.dtype, w.dtype, True):
            return mc.mm_row.row_matmul(x, w, out_dtype=out_dtype, fidelity=self.mm_fid, fp32_acc=True)
        cfg = mc.minimal_block_config(x.device(), m, k, n, fidelity=self.mm_fid)
        if cfg is not None:
            return ttnn.experimental.minimal_matmul(
                x, w, config=cfg, fused_activation=None, compute_kernel_config=self.mm_ckc, memory_config=dram,
                dtype=out_dtype,
            )
        if k >= 2 * n:
            return ttnn.experimental.minimal_matmul(
                x, w, compute_kernel_config=self.mm_ckc, memory_config=dram, dtype=out_dtype
            )
        kw = mc.prefill_linear_kwargs(
            x.device(), m, k, n, act_dtype=x.dtype, w_dtype=w.dtype, out_dtype=out_dtype,
            fidelity=self.mm_fid, fp32_acc=True, fused_activation=None,
        )
        kw["compute_kernel_config"] = self.mm_ckc
        if mem is not None:
            kw["memory_config"] = mem
        return ttnn.linear(x, w, **kw)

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
        if self.BATCHED_MATMUL_CORE and inputs.batch_size > 1:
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
                q_blk = qs if whole else ttnn.slice(qs, (0, 0, r0 + q0, 0), (1, nq, r0 + q1, d))
                qg = ttnn.reshape(q_blk, (1, nkv, grp * (q1 - q0), d))
                sc = ttnn.matmul(
                    qg, kb, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=p.sdpa_ckc, memory_config=dram
                )
                if not whole:
                    ttnn.deallocate(q_blk)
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
        """_attention_matmul with every row of the batch in one batched matmul per query block ([B, nkv, 4 Qc, S_pad]
        fp32 scores, key_bias [B, 1, 1, S_pad] broadcast, 0 on valid keys) instead of a host loop over rows. Same
        math per row. qs (q * scale) [1, nq, B * S_pad, D], k / v [1, nkv, B * S_pad, D] -> [1, nq, B * S_pad, D]."""
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        nq, nkv, d = c.num_heads, c.num_kv_heads, c.head_dim
        grp = nq // nkv
        bsz, s_pad = inputs.batch_size, inputs.s_pad

        def rows_first(t, h):  # [1, h, B * S, D] -> [B, h, S, D]
            return ttnn.permute(ttnn.reshape(t, (h, bsz, s_pad, d)), (1, 0, 2, 3), memory_config=dram)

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


class PreciseGatedAttention(GatedAttention):
    """Attention of the precise twin: unfused projections in torch channel order, q/k RMSNorm and rotary as separate
    ops, and `_attention_matmul` (exact softmax from fp32-accumulating matmuls, batched over rows) at every row length.

    forward takes the same arguments as GatedAttention.forward; `inputs` (TextInputs) is required."""

    BATCHED_MATMUL_CORE = True

    @classmethod
    def from_state_dict_precise(
        cls, state, cfg: TextConfig, device, precision: PrecisionConfig, cache_dir=None, prefix=""
    ) -> "PreciseGatedAttention":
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
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                rotary_dim=cfg.rotary_dim,
                max_positions=cfg.max_position_embeddings,
                hidden_size=cfg.hidden_size,
                precision=precision,
                q_norm=norm("q_norm"),
                k_norm=norm("k_norm"),
            )
        )

    def load_device_weights(self) -> None:
        if self._loaded:
            return
        c = self.config
        self.w_qkv = c.w_qkv.get_device_weight()
        self.w_gate = c.w_gate.get_device_weight()
        self.w_o = c.w_o.get_device_weight()
        c.q_norm.load_device_weights()
        c.k_norm.load_device_weights()
        # ones column block appended to V so one matmul yields the softmax numerator and denominator
        self.ones_col = ttnn.from_torch(
            torch.ones(1, c.num_kv_heads, c.max_positions, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.w_o.device(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._loaded = True

    def forward(self, x, cos, sin, cu_window_seqlens, out_dtype=None, inputs=None):
        if inputs is None:
            raise ValueError("attention_impl='matmul' needs the TextInputs (row lengths, key bias)")
        self.load_device_weights()
        c = self.config
        p = c.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        narrowed = cos.shape[-1] != c.rotary_dim
        if narrowed:  # head_dim-wide permuted tables (RotaryEmbedding wide_head_dim) -> partial tables
            cos, sin = narrow_cos_sin(cos, sin, c.rotary_dim)

        # q/k/v are bfloat16 like the fast path's long-row core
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

        attn = self._attention_matmul(q, k, v, inputs)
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
