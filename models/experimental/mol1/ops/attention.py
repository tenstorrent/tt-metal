# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Mol-1 AttentionPairBias (Algorithm 24) TTNN op — BF16 SDPA + FP32 composite paths."""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

import ttnn

from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    Mol1OpPrecision,
    fp32_matmul_accurate,
    get_compute_kernel_config,
    get_layernorm_compute_config,
    get_layernorm_program_config,
    get_sdpa_compute_kernel_config,
    get_softmax_compute_config,
    layernorm_to_dtype,
    make_key_padding_bias_mask,
    minimal_matmul_linear,
    multiply_sigmoid_gate,
    round_up_tile,
)


def _to_device_linear_weight(weight: torch.Tensor, device, dtype: ttnn.DataType) -> ttnn.Tensor:
    """Upload PyTorch ``Linear.weight`` ``[out, in]`` transposed to TTNN ``[in, out]`` TILE tensor."""
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    w = weight.detach().to(dtype=torch_dtype).transpose(0, 1).contiguous()
    return ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _to_device_linear_bias(bias: Optional[torch.Tensor], device, dtype: ttnn.DataType) -> Optional[ttnn.Tensor]:
    """Upload PyTorch ``Linear.bias`` ``[out]`` as ``[1, out]`` TILE tensor."""
    if bias is None:
        return None
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    b = bias.detach().to(dtype=torch_dtype).reshape(1, -1).contiguous()
    return ttnn.from_torch(b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _to_device_ln_param(param: Optional[torch.Tensor], device, dtype: ttnn.DataType) -> Optional[ttnn.Tensor]:
    """Upload 1D LayerNorm weight/bias ``[C]`` as ``[1, C]`` TILE tensor."""
    if param is None:
        return None
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    p = param.detach().to(dtype=torch_dtype).reshape(1, -1).contiguous()
    return ttnn.from_torch(p, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _pad_head_out_weight(weight: torch.Tensor, n_heads: int, head_dim: int, head_dim_pad: int) -> torch.Tensor:
    """Zero-pad a ``[H * D, C_in]`` projection weight per head to ``[H * D_pad, C_in]``."""
    if head_dim_pad == head_dim:
        return weight.detach()
    c_in = weight.shape[1]
    w = weight.detach().reshape(n_heads, head_dim, c_in)
    padded = torch.zeros((n_heads, head_dim_pad, c_in), dtype=w.dtype, device=w.device)
    padded[:, :head_dim, :] = w
    return padded.reshape(n_heads * head_dim_pad, c_in)


def _pad_head_out_bias(bias: Optional[torch.Tensor], n_heads: int, head_dim: int, head_dim_pad: int) -> torch.Tensor:
    """Zero-pad a ``[H * D]`` bias (or None -> zeros) per head to ``[H * D_pad]``."""
    if bias is None:
        return torch.zeros((n_heads * head_dim_pad,), dtype=torch.float32)
    b = bias.detach()
    if head_dim_pad == head_dim:
        return b
    b_h = b.reshape(n_heads, head_dim)
    padded = torch.zeros((n_heads, head_dim_pad), dtype=b.dtype, device=b.device)
    padded[:, :head_dim] = b_h
    return padded.reshape(n_heads * head_dim_pad)


def _pad_head_in_weight(weight: torch.Tensor, n_heads: int, head_dim: int, head_dim_pad: int) -> torch.Tensor:
    """Zero-pad a ``[C_out, H * D]`` output-projection weight per head to ``[C_out, H * D_pad]``."""
    if head_dim_pad == head_dim:
        return weight.detach()
    c_out = weight.shape[0]
    w = weight.detach().reshape(c_out, n_heads, head_dim)
    padded = torch.zeros((c_out, n_heads, head_dim_pad), dtype=w.dtype, device=w.device)
    padded[:, :, :head_dim] = w
    return padded.reshape(c_out, n_heads * head_dim_pad)


def _select_sdpa_chunk_size(n_padded: int, max_chunk: int = 256) -> int:
    """Pick the largest tile-aligned chunk size in ``(256, 128, 64, 32)`` <= ``n_padded``."""
    for candidate in (256, 128, 64, 32):
        if candidate <= max_chunk and candidate <= n_padded:
            return candidate
    return TILE_SIZE


class AttentionPairBiasOp:
    """Mol-1 AttentionPairBias (Algorithm 24) for Trunk, ConfidenceHead, and DiffusionTransformer.

    Matches upstream ``mol.model.modules.transformer.AttentionPairBias``:
      - ``has_s=False`` (Trunk & ConfidenceHead, ``c_a=384, H=16, D=24, c_z=320/448``):
        standard ``LayerNorm(a)`` + gated MHA with pair bias.
      - ``has_s=True`` (DiffusionTransformer, ``c_a=768, c_s=384, H=16, D=48``):
        ``AdaptiveLayerNorm(a, s)`` + gated MHA with (optional precomputed) ``pair_bias``
        + ``sigmoid(linear_a_last(s)) * attn_out``.

    Precision paths:
      - **BF16 path**: Static per-head zero-padding at weight-load time
        (``head_dim=24 -> 32``, ``head_dim=48 -> 64``) across ``linear_q`` (weight AND bias!),
        ``linear_k``, ``linear_v``, ``linear_g``, and ``linear_o`` so TTNN FlashAttention-2
        ``scaled_dot_product_attention`` runs natively with tile-aligned ``head_dim_pad``.
        Because padded channels ``[D:D_pad]`` are strictly zero in Q, K, V, and W_o,
        ``Q_pad @ K_pad^T == Q @ K^T`` exactly, and we pass ``scale = 1 / sqrt(head_dim)``
        using the TRUE ``head_dim`` (24 or 48, NOT ``head_dim_pad``)!
      - **FP32 path**: Exact FP32 composite attention (``ttnn.matmul`` HiFi4 + ``pair_bias`` +
        key-axis ``-inf`` padding mask -> FP32 ``ttnn.softmax`` -> ``ttnn.matmul(P, V)``),
        preserving exact ``head_dim`` without SDPA.

    Padding safety:
      - Whenever ``N`` is not 32-aligned or ``n_valid < N_pad``, pads ``a_norm`` and
        ``pair_bias`` to ``N_pad = round_up_tile(N, 32)`` and masks ONLY key columns
        ``[n_valid:N_pad]`` with ``-inf`` before SDPA / FP32 softmax so padded keys get
        zero weight and padded query rows stay finite (no NaNs).
    """

    def __init__(
        self,
        *,
        has_s: bool,
        c_a: int,
        c_s: int,
        c_z: int,
        n_heads: int,
        head_dim: int,
        head_dim_eff: int,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        eps_a: float = 1e-5,
        eps_s: float = 1e-5,
        eps_z: float = 1e-5,
        # Input norm params
        ln_a_weight: Optional[ttnn.Tensor] = None,
        ln_a_bias: Optional[ttnn.Tensor] = None,
        # AdaLN params (when has_s=True)
        adaln_s_weight: Optional[ttnn.Tensor] = None,
        adaln_s_bias: Optional[ttnn.Tensor] = None,
        adaln_w_s: Optional[ttnn.Tensor] = None,
        adaln_b_s: Optional[ttnn.Tensor] = None,
        adaln_w_nobias_s: Optional[ttnn.Tensor] = None,
        # Pair bias projection params
        ln_z_weight: Optional[ttnn.Tensor] = None,
        ln_z_bias: Optional[ttnn.Tensor] = None,
        w_z: ttnn.Tensor,
        # Attention params (statically head-padded in BF16, exact in FP32)
        w_qkv: ttnn.Tensor,
        b_qkv: Optional[ttnn.Tensor],
        w_g: Optional[ttnn.Tensor],
        w_o: ttnn.Tensor,
        # Output AdaLN-Zero gate (when has_s=True)
        w_a_last: Optional[ttnn.Tensor] = None,
        b_a_last: Optional[ttnn.Tensor] = None,
        high_precision: Optional[bool] = None,
        q_already_scaled: bool = False,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        self.has_s = has_s
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.head_dim_eff = head_dim_eff
        self.device = device
        self.dtype = dtype
        self.eps_a = eps_a
        self.eps_s = eps_s
        self.eps_z = eps_z
        # Always scale by TRUE head_dim (e.g. 1/sqrt(24) or 1/sqrt(48)), NEVER head_dim_pad!
        self.scale = 1.0 / math.sqrt(head_dim)
        self.q_already_scaled = bool(q_already_scaled)
        self.op_precision = op_precision

        self.ln_a_weight = ln_a_weight
        self.ln_a_bias = ln_a_bias
        self.adaln_s_weight = adaln_s_weight
        self.adaln_s_bias = adaln_s_bias
        self.adaln_w_s = adaln_w_s
        self.adaln_b_s = adaln_b_s
        self.adaln_w_nobias_s = adaln_w_nobias_s

        self.ln_z_weight = ln_z_weight
        self.ln_z_bias = ln_z_bias
        self.w_z = w_z

        self.w_qkv = w_qkv
        self.b_qkv = b_qkv
        self.w_g = w_g
        self.w_o = w_o

        self.w_a_last = w_a_last
        self.b_a_last = b_a_last

        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.mm_compute_config = get_compute_kernel_config(
            device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        self.sdpa_compute_config = get_sdpa_compute_kernel_config(
            device, dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.sdpa_exp_approx = (
            bool(op_precision.sdpa_exp_approx) if (op_precision is not None and dtype != ttnn.float32) else False
        )
        self.ln_compute_config = get_layernorm_compute_config(device)
        self.ln_program_config = get_layernorm_program_config(dtype)
        self.softmax_compute_config = get_softmax_compute_config(device)
        self._key_mask_cache: dict[tuple[int, int, float], ttnn.Tensor] = {}

    @classmethod
    def from_torch_module(
        cls,
        torch_apb,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> "AttentionPairBiasOp":
        """Build from an upstream ``mol.model.modules.transformer.AttentionPairBias`` module."""
        assert not getattr(torch_apb, "cross_attention_mode", False), (
            "AttentionPairBiasOp currently targets self-attention (cross_attention_mode=False)."
        )
        attn = torch_apb.attention
        n_heads = int(torch_apb.n_heads)
        c_a = int(attn.c_q)
        head_dim = int(attn.c_hidden)
        c_z = int(torch_apb.linear_nobias_z.in_features)
        has_s = bool(torch_apb.has_s)
        c_s = int(torch_apb.linear_a_last.in_features) if has_s else 0

        # Statically zero-pad head_dim to a tile multiple (24->32, 48->64) in BOTH BF16 and FP32.
        # In BF16 this enables SDPA; in FP32 it keeps nlp_create_qkv_heads and nlp_concat_heads
        # 100% in TILE_LAYOUT (eliminating Untilize/Permute/Tilize per block) at identical Q/K/V tile count.
        head_dim_eff = round_up_tile(head_dim, TILE_SIZE)
        q_scale_folded = dtype == ttnn.float32
        scale = 1.0 / math.sqrt(head_dim)

        # Static per-head zero-padding for Q, K, V, G, O (identity no-op when head_dim_eff == head_dim).
        w_q_pad = _pad_head_out_weight(attn.linear_q.weight, n_heads, head_dim, head_dim_eff)
        if q_scale_folded:
            w_q_pad = w_q_pad.to(torch.float32) * scale
        w_k_pad = _pad_head_out_weight(attn.linear_k.weight, n_heads, head_dim, head_dim_eff)
        w_v_pad = _pad_head_out_weight(attn.linear_v.weight, n_heads, head_dim, head_dim_eff)
        w_qkv_torch = torch.cat([w_q_pad, w_k_pad, w_v_pad], dim=0)

        has_qkv_bias = (
            attn.linear_q.bias is not None
            or attn.linear_k.bias is not None
            or attn.linear_v.bias is not None
        )
        if has_qkv_bias:
            b_q_pad = _pad_head_out_bias(attn.linear_q.bias, n_heads, head_dim, head_dim_eff)
            if q_scale_folded:
                b_q_pad = b_q_pad.to(torch.float32) * scale
            b_k_pad = _pad_head_out_bias(attn.linear_k.bias, n_heads, head_dim, head_dim_eff)
            b_v_pad = _pad_head_out_bias(attn.linear_v.bias, n_heads, head_dim, head_dim_eff)
            b_qkv_torch = torch.cat([b_q_pad, b_k_pad, b_v_pad], dim=0)
            b_qkv = _to_device_linear_bias(b_qkv_torch, device, dtype)
        else:
            b_qkv = None

        w_g = None
        if attn.linear_g is not None:
            w_g_pad = _pad_head_out_weight(attn.linear_g.weight, n_heads, head_dim, head_dim_eff)
            w_g = _to_device_linear_weight(w_g_pad, device, dtype)

        w_o_pad = _pad_head_in_weight(attn.linear_o.weight, n_heads, head_dim, head_dim_eff)
        w_o = _to_device_linear_weight(w_o_pad, device, dtype)

        # Input norm (LayerNorm vs AdaptiveLayerNorm).
        if has_s:
            adaln = torch_apb.layernorm_a
            eps_a = float(getattr(adaln.layernorm_a, "eps", 1e-5))
            eps_s = float(getattr(adaln.layernorm_s, "eps", 1e-5))
            ln_a_weight = _to_device_ln_param(adaln.layernorm_a.weight, device, dtype)
            ln_a_bias = _to_device_ln_param(adaln.layernorm_a.bias, device, dtype)
            adaln_s_weight = _to_device_ln_param(adaln.layernorm_s.weight, device, dtype)
            adaln_s_bias = _to_device_ln_param(adaln.layernorm_s.bias, device, dtype)
            adaln_w_s = _to_device_linear_weight(adaln.linear_s.weight, device, dtype)
            adaln_b_s = _to_device_linear_bias(adaln.linear_s.bias, device, dtype)
            adaln_w_nobias_s = _to_device_linear_weight(adaln.linear_nobias_s.weight, device, dtype)
            w_a_last = _to_device_linear_weight(torch_apb.linear_a_last.weight, device, dtype)
            b_a_last = _to_device_linear_bias(torch_apb.linear_a_last.bias, device, dtype)
        else:
            eps_a = float(getattr(torch_apb.layernorm_a, "eps", 1e-5))
            eps_s = 1e-5
            ln_a_weight = _to_device_ln_param(torch_apb.layernorm_a.weight, device, dtype)
            ln_a_bias = _to_device_ln_param(torch_apb.layernorm_a.bias, device, dtype)
            adaln_s_weight = None
            adaln_s_bias = None
            adaln_w_s = None
            adaln_b_s = None
            adaln_w_nobias_s = None
            w_a_last = None
            b_a_last = None

        eps_z = float(getattr(torch_apb.layernorm_z, "eps", 1e-5))
        ln_z_weight = _to_device_ln_param(torch_apb.layernorm_z.weight, device, dtype)
        ln_z_bias = _to_device_ln_param(torch_apb.layernorm_z.bias, device, dtype)
        w_z = _to_device_linear_weight(torch_apb.linear_nobias_z.weight, device, dtype)

        return cls(
            has_s=has_s,
            c_a=c_a,
            c_s=c_s,
            c_z=c_z,
            n_heads=n_heads,
            head_dim=head_dim,
            head_dim_eff=head_dim_eff,
            device=device,
            dtype=dtype,
            eps_a=eps_a,
            eps_s=eps_s,
            eps_z=eps_z,
            ln_a_weight=ln_a_weight,
            ln_a_bias=ln_a_bias,
            adaln_s_weight=adaln_s_weight,
            adaln_s_bias=adaln_s_bias,
            adaln_w_s=adaln_w_s,
            adaln_b_s=adaln_b_s,
            adaln_w_nobias_s=adaln_w_nobias_s,
            ln_z_weight=ln_z_weight,
            ln_z_bias=ln_z_bias,
            w_z=w_z,
            w_qkv=_to_device_linear_weight(w_qkv_torch, device, dtype),
            b_qkv=b_qkv,
            w_g=w_g,
            w_o=w_o,
            w_a_last=w_a_last,
            b_a_last=b_a_last,
            q_already_scaled=q_scale_folded,
        )

    def _get_key_pad_bias(self, n_valid: int, n_padded: int, neg_inf: float) -> ttnn.Tensor:
        key = (n_valid, n_padded, neg_inf)
        mask = self._key_mask_cache.get(key)
        if mask is None:
            mask = make_key_padding_bias_mask(
                n_valid,
                n_padded,
                self.device,
                self.dtype,
                neg_inf=neg_inf,
                shape=(1, 1, 1, n_padded),
            )
            self._key_mask_cache[key] = mask
        return mask

    def _sdpa_program_config(self, n_padded: int) -> ttnn.SDPAProgramConfig:
        grid = self.device.compute_with_storage_grid_size()
        chunk = _select_sdpa_chunk_size(n_padded, max_chunk=256)
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=chunk,
            k_chunk_size=chunk,
            exp_approx_mode=self.sdpa_exp_approx,
        )

    def project_pair_bias(
        self,
        z: ttnn.Tensor,
        *,
        pad_and_mask: bool = False,
        n_valid: Optional[int] = None,
        neg_inf: float = float("-inf"),
    ) -> ttnn.Tensor:
        """Project raw pair tensor ``[N, N, c_z]`` or ``[B, N, N, c_z]`` to ``[B_z, H, N, N]``.

        When ``pad_and_mask=True``, pads spatial dims to ``N_pad = round_up_tile(N, 32)`` and
        applies the key-axis ``-inf`` padding mask once so repeated denoising steps skip both
        ``FillPad`` and 100 MB ``add(pb, key_pad_bias)`` on every block.
        """
        z_norm = layernorm_to_dtype(
            z,
            weight=self.ln_z_weight,
            bias=self.ln_z_bias,
            epsilon=self.eps_z,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )
        bias = minimal_matmul_linear(
            z_norm,
            self.w_z,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(z_norm)

        if len(bias.shape) == 3:
            # [N, N, H] -> [H, N, N] -> [1, H, N, N]
            bias_hnn = ttnn.permute(bias, (2, 0, 1), pad_value=0.0)
            ttnn.deallocate(bias)
            pb = ttnn.unsqueeze(bias_hnn, 0)
        elif len(bias.shape) == 4:
            # [B, N, N, H] -> [B, H, N, N]
            pb = ttnn.permute(bias, (0, 3, 1, 2), pad_value=0.0)
            ttnn.deallocate(bias)
        else:
            raise ValueError(f"project_pair_bias expects 3D or 4D z, got shape {tuple(z.shape)}")

        if pad_and_mask:
            n_in = int(pb.shape[-1])
            effective_valid = n_in if n_valid is None else int(n_valid)
            n_padded = round_up_tile(n_in, TILE_SIZE)
            if n_in < n_padded:
                pb = ttnn.pad(
                    pb,
                    [(0, 0), (0, 0), (0, n_padded - n_in), (0, n_padded - n_in)],
                    0.0,
                )
            if effective_valid < n_padded:
                key_pad_bias = self._get_key_pad_bias(effective_valid, n_padded, neg_inf)
                pb_masked = ttnn.add(pb, key_pad_bias)
                ttnn.deallocate(pb)
                pb = pb_masked
        return pb

    def _apply_input_norm(self, a: ttnn.Tensor, s: Optional[ttnn.Tensor]) -> ttnn.Tensor:
        """Apply LayerNorm (``has_s=False``) or AdaptiveLayerNorm (``has_s=True``)."""
        a_ln = layernorm_to_dtype(
            a,
            weight=self.ln_a_weight,
            bias=self.ln_a_bias,
            epsilon=self.eps_a,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )
        if not self.has_s:
            return a_ln

        assert s is not None, "AttentionPairBiasOp with has_s=True requires single conditioning tensor s."
        s_ln = layernorm_to_dtype(
            s,
            weight=self.adaln_s_weight,
            bias=self.adaln_s_bias,
            epsilon=self.eps_s,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )
        gate_raw = minimal_matmul_linear(
            s_ln,
            self.adaln_w_s,
            bias=self.adaln_b_s,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        shift = minimal_matmul_linear(
            s_ln,
            self.adaln_w_nobias_s,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(s_ln)

        scaled = multiply_sigmoid_gate(a_ln, gate_raw, dtype=self.dtype)
        ttnn.deallocate(gate_raw)
        ttnn.deallocate(a_ln)

        out = ttnn.add(scaled, shift)
        ttnn.deallocate(scaled)
        ttnn.deallocate(shift)
        return out

    def __call__(
        self,
        a: ttnn.Tensor,
        *,
        s: Optional[ttnn.Tensor] = None,
        z: Optional[ttnn.Tensor] = None,
        pair_bias: Optional[ttnn.Tensor] = None,
        n_valid: Optional[int] = None,
        neg_inf: float = float("-inf"),
        pair_bias_already_masked: bool = False,
    ) -> ttnn.Tensor:
        """Run AttentionPairBias on ``a`` (``[N, c_a]`` or ``[B, N, c_a]``).

        Either ``pair_bias`` (precomputed ``[H, N, N]`` or ``[B_pb, H, N, N]``) or ``z``
        (``[N, N, c_z]`` or ``[B_z, N, N, c_z]``) must be provided.
        """
        was_2d = len(a.shape) == 2
        if was_2d:
            a_3d = ttnn.unsqueeze(a, 0)
            s_3d = ttnn.unsqueeze(s, 0) if (s is not None and len(s.shape) == 2) else s
        elif len(a.shape) == 3:
            a_3d = a
            s_3d = ttnn.unsqueeze(s, 0) if (s is not None and len(s.shape) == 2) else s
        else:
            raise ValueError(f"AttentionPairBiasOp expects 2D or 3D a, got shape {tuple(a.shape)}")

        batch = int(a_3d.shape[0])
        n_in = int(a_3d.shape[1])
        effective_valid = n_in if n_valid is None else int(n_valid)
        assert 0 < effective_valid <= n_in, f"Invalid n_valid={effective_valid} for N_in={n_in}"
        n_padded = round_up_tile(n_in, TILE_SIZE)

        # 1. Input LayerNorm / AdaptiveLayerNorm.
        a_norm = self._apply_input_norm(a_3d, s_3d)

        # 2. Pair bias [B_pb, H, N_in, N_in] (precomputed or projected on the fly from z).
        owns_pb = False
        if pair_bias is not None:
            pb = ttnn.unsqueeze(pair_bias, 0) if len(pair_bias.shape) == 3 else pair_bias
        else:
            assert z is not None, "Either pair_bias or z must be provided to AttentionPairBiasOp."
            pb = self.project_pair_bias(z)
            owns_pb = True

        # Pad pair_bias to tile-aligned N_pad x N_pad if needed (skipped when pre-padded & pre-masked).
        # Note: ttnn.pad to tile-aligned padded shape may fill implicit tile padding in-place and
        # return a view aliasing pb's buffer, so we must NOT deallocate pb or flip owns_pb here.
        if not (pair_bias_already_masked and pair_bias is not None and int(pb.shape[-1]) == n_padded):
            if int(pb.shape[-1]) < n_padded:
                pb_n = int(pb.shape[-1])
                pb = ttnn.pad(
                    pb,
                    [(0, 0), (0, 0), (0, n_padded - pb_n), (0, n_padded - pb_n)],
                    0.0,
                )

            # Apply strict -inf key-axis padding mask on padded key columns [n_valid:n_padded].
            if effective_valid < n_padded:
                key_pad_bias = self._get_key_pad_bias(effective_valid, n_padded, neg_inf)
                pb_masked = ttnn.add(pb, key_pad_bias)
                if owns_pb:
                    ttnn.deallocate(pb)
                pb = pb_masked
                owns_pb = True

        # 3. Pad a_norm along sequence dim N_in -> N_pad before QKV projection so
        #    nlp_create_qkv_heads, SDPA / FP32 softmax, and nlp_concat_heads all see S=N_pad.
        if n_in < n_padded:
            a_qkv_in = ttnn.pad(a_norm, [(0, 0), (0, n_padded - n_in), (0, 0)], 0.0)
        else:
            a_qkv_in = a_norm

        h = self.n_heads
        d_eff = self.head_dim_eff
        hd_eff = h * d_eff

        qkv = minimal_matmul_linear(
            a_qkv_in,
            self.w_qkv,
            bias=self.b_qkv,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        # Note: do NOT explicitly deallocate a_qkv_in — ttnn.pad may return a view aliasing a_norm.
        del a_qkv_in

        qkv_4d = ttnn.reshape(qkv, (batch, 1, n_padded, 3 * hd_eff))

        # 4. Multi-head attention (BF16 SDPA vs FP32 exact composite).
        if self.dtype == ttnn.float32:
            q, k_t, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv_4d,
                num_heads=h,
                num_kv_heads=h,
                transpose_k_heads=True,
            )
            ttnn.deallocate(qkv)

            if self.q_already_scaled:
                scores = fp32_matmul_accurate(q, k_t, device=self.device)
                ttnn.deallocate(q)
            else:
                q_scaled = ttnn.multiply(q, self.scale)
                ttnn.deallocate(q)
                scores = fp32_matmul_accurate(q_scaled, k_t, device=self.device)
                ttnn.deallocate(q_scaled)
            ttnn.deallocate(k_t)

            if int(scores.shape[0]) == int(pb.shape[0]):
                ttnn.add_(scores, pb)
                scores_biased = scores
            else:
                scores_biased = ttnn.add(scores, pb)
                ttnn.deallocate(scores)

            fast_sm = os.environ.get("MOL1_FP32_FAST_SOFTMAX", "0").strip() == "1"
            probs = ttnn.softmax_in_place(
                scores_biased,
                numeric_stable=True,
                compute_kernel_config=self.softmax_compute_config,
                fast_and_approximate_mode=fast_sm,
            )

            o_heads = fp32_matmul_accurate(probs, v, device=self.device)
            ttnn.deallocate(probs)
            ttnn.deallocate(v)

            # 5. Concat heads: [B, H, N_pad, D_eff] -> [B, 1, N_pad, H * D_eff]
            o_concat = ttnn.experimental.nlp_concat_heads(o_heads)
            ttnn.deallocate(o_heads)
        else:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv_4d,
                num_heads=h,
                num_kv_heads=h,
                transpose_k_heads=False,
            )
            ttnn.deallocate(qkv)

            sdpa_cfg = self._sdpa_program_config(n_padded)
            o_concat = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=pb,
                is_causal=False,
                scale=1.0 if self.q_already_scaled else self.scale,
                program_config=sdpa_cfg,
                compute_kernel_config=self.sdpa_compute_config,
                output_concat_heads=True,
            )
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            ttnn.deallocate(v)

        if owns_pb:
            ttnn.deallocate(pb)

        if n_in < n_padded:
            o_sliced = ttnn.slice(o_concat, [0, 0, 0, 0], [batch, 1, n_in, hd_eff], pad_value=0.0)
            ttnn.deallocate(o_concat)
            o_concat = o_sliced

        o_flat = ttnn.reshape(o_concat, (batch, n_in, hd_eff))

        # 6. Head gating + output projection.
        if self.w_g is not None:
            g_raw = minimal_matmul_linear(
                a_norm,
                self.w_g,
                device=self.device,
                compute_kernel_config=self.mm_compute_config,
            )
            o_gated = multiply_sigmoid_gate(o_flat, g_raw, dtype=self.dtype)
            ttnn.deallocate(o_concat)
            ttnn.deallocate(g_raw)
            o_flat = o_gated

        ttnn.deallocate(a_norm)

        out = minimal_matmul_linear(
            o_flat,
            self.w_o,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(o_flat)

        # 7. AdaLN-Zero output gating when has_s=True: sigmoid(linear_a_last(s)) * out.
        if self.has_s:
            assert s_3d is not None
            out_gate_raw = minimal_matmul_linear(
                s_3d,
                self.w_a_last,
                bias=self.b_a_last,
                device=self.device,
                compute_kernel_config=self.mm_compute_config,
            )
            out_gated = multiply_sigmoid_gate(out, out_gate_raw, dtype=self.dtype)
            ttnn.deallocate(out)
            ttnn.deallocate(out_gate_raw)
            out = out_gated

        if was_2d:
            return ttnn.squeeze(out, 0)
        return out
