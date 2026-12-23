# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Mol-1 Triangle Multiplication (Out/In) and Triangle Attention (Start/End) TTNN ops."""

from __future__ import annotations

import math
from typing import Optional

import torch

import ttnn

from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    fp32_matmul_accurate,
    get_compute_kernel_config,
    get_layernorm_compute_config,
    get_layernorm_program_config,
    get_softmax_compute_config,
    make_key_padding_bias_mask,
    make_valid_pair_mask_2d,
    minimal_matmul_linear,
    round_up_tile,
)


def _to_device_linear_weight(weight: torch.Tensor, device, dtype: ttnn.DataType) -> ttnn.Tensor:
    """Upload PyTorch ``Linear.weight`` ``[out, in]`` transposed to TTNN ``[in, out]`` TILE tensor."""
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    w = weight.detach().to(dtype=torch_dtype).transpose(0, 1).contiguous()
    return ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _to_device_ln_param(param: Optional[torch.Tensor], device, dtype: ttnn.DataType) -> Optional[ttnn.Tensor]:
    """Upload 1D LayerNorm weight/bias ``[C]`` as ``[1, C]`` TILE tensor (required by ttnn.layer_norm)."""
    if param is None:
        return None
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    p = param.detach().to(dtype=torch_dtype).reshape(1, -1).contiguous()
    return ttnn.from_torch(p, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _select_sdpa_chunk_size(n_padded: int, max_chunk: int = 128) -> int:
    """Pick the largest tile-aligned chunk size in ``(128, 64, 32)`` dividing ``n_padded``."""
    for candidate in (128, 64, 32):
        if candidate <= max_chunk and candidate <= n_padded and n_padded % candidate == 0:
            return candidate
    return TILE_SIZE


class TriangleMultiplicationOp:
    """Mol-1 Triangle Multiplicative Update (Algorithms 11 & 12: Outgoing & Incoming).

    Implements:
      - Fused ``[a, b]`` projection via ONE ``minimal_matmul`` (``[c_z, 2 * c_hidden]``).
      - Fused ``[a_gate, b_gate]`` projection via ONE ``minimal_matmul`` with
        ``fused_activation=ttnn.UnaryOpType.SIGMOID``.
      - Strict padded-token zero-masking BEFORE splitting and contracting over ``k``:
        ``LayerNorm(z)`` adds non-zero affine bias and ``sigmoid(0) = 0.5`` produces non-zero
        values on padded positions ``[n_valid:N_pad]`` (both explicit padding and implicit
        32-tile padding). Zero-masking ``ab = ab * valid_pair_mask`` guarantees those padded
        lanes cannot contaminate ``sum_k a[i, k, c] * b[j, k, c]`` (outgoing) or
        ``sum_k a[k, i, c] * b[k, j, c]`` (incoming).
      - Supports both ``ttnn.bfloat16`` (HiFi2 + fp32_dest_acc_en) and
        ``ttnn.float32`` (HiFi4 + fp32_dest_acc_en).
    """

    def __init__(
        self,
        *,
        c_z: int,
        c_hidden: int,
        outgoing: bool,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        eps: float = 1e-5,
        ln_in_weight: Optional[ttnn.Tensor] = None,
        ln_in_bias: Optional[ttnn.Tensor] = None,
        w_ab_proj: ttnn.Tensor,
        w_ab_gate: ttnn.Tensor,
        ln_out_weight: Optional[ttnn.Tensor] = None,
        ln_out_bias: Optional[ttnn.Tensor] = None,
        w_z: ttnn.Tensor,
        w_g: ttnn.Tensor,
        high_precision: bool = True,
    ) -> None:
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.outgoing = outgoing
        self.device = device
        self.dtype = dtype
        self.eps = eps

        self.ln_in_weight = ln_in_weight
        self.ln_in_bias = ln_in_bias
        self.w_ab_proj = w_ab_proj
        self.w_ab_gate = w_ab_gate
        self.ln_out_weight = ln_out_weight
        self.ln_out_bias = ln_out_bias
        self.w_z = w_z
        self.w_g = w_g

        self.mm_compute_config = get_compute_kernel_config(device, dtype, high_precision=high_precision)
        self.ln_compute_config = get_layernorm_compute_config(device)
        self.ln_program_config = get_layernorm_program_config(dtype)
        self._mask_cache: dict[tuple[int, int], ttnn.Tensor] = {}

    @classmethod
    def from_torch_module(
        cls,
        torch_trimul,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> "TriangleMultiplicationOp":
        """Build from an upstream ``TriangleMultiplicationOutgoing`` or ``Incoming`` module."""
        w_ab_proj_torch = torch.cat(
            [torch_trimul.linear_a_p.weight.detach(), torch_trimul.linear_b_p.weight.detach()],
            dim=0,
        )
        w_ab_gate_torch = torch.cat(
            [torch_trimul.linear_a_g.weight.detach(), torch_trimul.linear_b_g.weight.detach()],
            dim=0,
        )
        eps = float(getattr(torch_trimul.layer_norm_in, "eps", 1e-5))
        return cls(
            c_z=int(torch_trimul.c_z),
            c_hidden=int(torch_trimul.c_hidden),
            outgoing=bool(torch_trimul._outgoing),
            device=device,
            dtype=dtype,
            eps=eps,
            ln_in_weight=_to_device_ln_param(torch_trimul.layer_norm_in.weight, device, dtype),
            ln_in_bias=_to_device_ln_param(torch_trimul.layer_norm_in.bias, device, dtype),
            w_ab_proj=_to_device_linear_weight(w_ab_proj_torch, device, dtype),
            w_ab_gate=_to_device_linear_weight(w_ab_gate_torch, device, dtype),
            ln_out_weight=_to_device_ln_param(torch_trimul.layer_norm_out.weight, device, dtype),
            ln_out_bias=_to_device_ln_param(torch_trimul.layer_norm_out.bias, device, dtype),
            w_z=_to_device_linear_weight(torch_trimul.linear_z.weight, device, dtype),
            w_g=_to_device_linear_weight(torch_trimul.linear_g.weight, device, dtype),
        )

    def _get_valid_pair_mask(
        self,
        n_valid: int,
        n_in: int,
        pair_mask: Optional[ttnn.Tensor],
    ) -> Optional[ttnn.Tensor]:
        """Return a ``[n_in, n_in, 1]`` TILE mask zeroing both explicit and implicit tile padding."""
        needs_pad_mask = (n_valid < n_in) or (n_in % TILE_SIZE != 0)
        pad_mask = None
        if needs_pad_mask:
            key = (n_valid, n_in)
            pad_mask = self._mask_cache.get(key)
            if pad_mask is None:
                pad_mask = make_valid_pair_mask_2d(
                    n_valid,
                    n_in,
                    self.device,
                    self.dtype,
                    trailing_singleton=True,
                )
                self._mask_cache[key] = pad_mask

        if pair_mask is None:
            return pad_mask

        pm = pair_mask
        if len(pm.shape) == 2:
            pm = ttnn.unsqueeze(pm, -1)
        if pad_mask is not None:
            return ttnn.multiply(pm, pad_mask)
        return pm

    def _forward_single(
        self,
        z: ttnn.Tensor,
        *,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        zero_padded_output: bool = False,
        ccl=None,
    ) -> ttnn.Tensor:
        """Run TriMul on a single 3D pair tensor ``[N_in, N_in, c_z]`` (or row-sharded ``[N_pad/P, N_pad, c_z]``)."""
        if ccl is not None:
            return self._forward_single_sharded(
                z,
                ccl=ccl,
                n_valid=n_valid,
                pair_mask=pair_mask,
                zero_padded_output=zero_padded_output,
            )
        n_in = int(z.shape[0])
        assert int(z.shape[1]) == n_in, f"Expected square pair tensor [N, N, C], got {tuple(z.shape)}"
        effective_valid = n_in if n_valid is None else int(n_valid)
        assert 0 < effective_valid <= n_in, f"Invalid n_valid={effective_valid} for N_in={n_in}"

        # 1. Input LayerNorm (HiFi4 + fp32_dest_acc_en, eps=1e-5; Welford in FP32).
        z_norm = ttnn.layer_norm(
            z,
            weight=self.ln_in_weight,
            bias=self.ln_in_bias,
            epsilon=self.eps,
            program_config=self.ln_program_config,
            compute_kernel_config=self.ln_compute_config,
        )

        # 2. Fused [a, b] projection and fused [a_gate, b_gate] sigmoid projection.
        ab_proj = minimal_matmul_linear(
            z_norm,
            self.w_ab_proj,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ab_gate = minimal_matmul_linear(
            z_norm,
            self.w_ab_gate,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
            fused_activation=ttnn.UnaryOpType.SIGMOID,
        )
        ab = ttnn.multiply(ab_proj, ab_gate)
        ttnn.deallocate(ab_proj)
        ttnn.deallocate(ab_gate)

        # 3. Zero-mask ALL padded positions (explicit [n_valid:N_in] AND implicit tile padding
        #    [N_in:ceil(N_in/32)*32]) BEFORE splitting & contracting over k.
        #    Without this, LayerNorm bias and sigmoid(0)=0.5 leave non-zero values in padded
        #    lanes that leak into sum_k a[i,k,c] * b[j,k,c] (outgoing) / a[k,i,c] * b[k,j,c] (incoming).
        valid_mask = self._get_valid_pair_mask(effective_valid, n_in, pair_mask)
        if valid_mask is not None:
            ab_masked = ttnn.multiply(ab, valid_mask)
            ttnn.deallocate(ab)
            ab = ab_masked

        # 4. Split fused [a, b] along channel dim (c_hidden is a multiple of 32).
        a = ttnn.slice(ab, [0, 0, 0], [n_in, n_in, self.c_hidden], pad_value=0.0)
        b = ttnn.slice(ab, [0, 0, self.c_hidden], [n_in, n_in, 2 * self.c_hidden], pad_value=0.0)
        ttnn.deallocate(ab)

        # 5. Triangular contraction across k via batched [c_hidden, N_in, N_in] matmul.
        #    pad_value=0.0 guarantees newly exposed tile padding along both N_in dims stays 0.0.
        if self.outgoing:
            # p[c, i, j] = sum_k a[i, k, c] * b[j, k, c]
            a_perm = ttnn.permute(a, (2, 0, 1), pad_value=0.0)
            b_perm = ttnn.permute(b, (2, 1, 0), pad_value=0.0)
        else:
            # p[c, i, j] = sum_k a[k, i, c] * b[k, j, c]
            a_perm = ttnn.permute(a, (2, 1, 0), pad_value=0.0)
            b_perm = ttnn.permute(b, (2, 0, 1), pad_value=0.0)
        ttnn.deallocate(a)
        ttnn.deallocate(b)

        if self.dtype == ttnn.float32:
            p = fp32_matmul_accurate(a_perm, b_perm, device=self.device)
        else:
            p = ttnn.matmul(a_perm, b_perm, compute_kernel_config=self.mm_compute_config)
        ttnn.deallocate(a_perm)
        ttnn.deallocate(b_perm)

        x = ttnn.permute(p, (1, 2, 0), pad_value=0.0)
        ttnn.deallocate(p)

        # 6. Output LayerNorm -> linear_z -> output gate sigmoid(linear_g(z_norm)).
        x_norm = ttnn.layer_norm(
            x,
            weight=self.ln_out_weight,
            bias=self.ln_out_bias,
            epsilon=self.eps,
            program_config=self.ln_program_config,
            compute_kernel_config=self.ln_compute_config,
        )
        ttnn.deallocate(x)

        x_proj = minimal_matmul_linear(
            x_norm,
            self.w_z,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(x_norm)

        g = minimal_matmul_linear(
            z_norm,
            self.w_g,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
            fused_activation=ttnn.UnaryOpType.SIGMOID,
        )
        ttnn.deallocate(z_norm)

        out = ttnn.multiply(x_proj, g)
        ttnn.deallocate(x_proj)
        ttnn.deallocate(g)

        if zero_padded_output and valid_mask is not None:
            out_masked = ttnn.multiply(out, valid_mask)
            ttnn.deallocate(out)
            out = out_masked

        return out

    def _forward_single_sharded(
        self,
        z: ttnn.Tensor,
        *,
        ccl,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        zero_padded_output: bool = False,
    ) -> ttnn.Tensor:
        """Run 4-chip row-sharded TriMul on local shard ``[N_pad/P, N_pad, c_z]``."""
        shard_rows = int(z.shape[0])
        n_pad = int(z.shape[1])
        assert shard_rows * ccl.num_devices == n_pad, (
            f"Expected row-sharded pair tensor [N_pad/{ccl.num_devices}, N_pad, C], got {tuple(z.shape)}"
        )
        effective_valid = n_pad if n_valid is None else int(n_valid)
        assert 0 < effective_valid <= n_pad, f"Invalid n_valid={effective_valid} for n_pad={n_pad}"

        # 1. Input LayerNorm (100% local on [shard_rows, n_pad, c_z])
        z_norm = ttnn.layer_norm(
            z,
            weight=self.ln_in_weight,
            bias=self.ln_in_bias,
            epsilon=self.eps,
            program_config=self.ln_program_config,
            compute_kernel_config=self.ln_compute_config,
        )

        # 2. Fused [a, b] and [a_gate, b_gate] projections (100% local)
        ab_proj = minimal_matmul_linear(
            z_norm,
            self.w_ab_proj,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ab_gate = minimal_matmul_linear(
            z_norm,
            self.w_ab_gate,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
            fused_activation=ttnn.UnaryOpType.SIGMOID,
        )
        ab = ttnn.multiply(ab_proj, ab_gate)
        ttnn.deallocate(ab_proj)
        ttnn.deallocate(ab_gate)

        # 3. Strict local valid-pair zero-masking BEFORE contraction over k
        owns_mask = False
        valid_mask = None
        if effective_valid < n_pad or n_pad % TILE_SIZE != 0:
            valid_mask = ccl.get_sharded_valid_pair_mask(effective_valid, n_pad, self.dtype)
        if pair_mask is not None:
            pm = pair_mask
            if len(pm.shape) == 2:
                pm = ttnn.unsqueeze(pm, -1)
            if valid_mask is not None:
                valid_mask = ttnn.multiply(pm, valid_mask)
                owns_mask = True
            else:
                valid_mask = pm

        if valid_mask is not None:
            ab_masked = ttnn.multiply(ab, valid_mask)
            ttnn.deallocate(ab)
            ab = ab_masked

        # 4. Split [a, b] locally
        a = ttnn.slice(ab, [0, 0, 0], [shard_rows, n_pad, self.c_hidden], pad_value=0.0)
        b = ttnn.slice(ab, [0, 0, self.c_hidden], [shard_rows, n_pad, 2 * self.c_hidden], pad_value=0.0)
        ttnn.deallocate(ab)

        # 5. Distributed triangular contraction.
        #    - MOL1_TRIMUL_A2A=1: channel-sharded A2A ([C, shard_rows, N] <-> [C/P, N, N]),
        #      4x lower peak DRAM (262-367 MB vs 1.05-1.47 GB) and 25% less CCL volume.
        #    - Default (0): 1-collective AllGather (Out) / ReduceScatter (In).
        import os as _os

        use_trimul_a2a = (
            _os.environ.get("MOL1_TRIMUL_A2A", "1").strip().lower() in ("1", "true", "yes", "on")
            and (self.c_hidden % ccl.num_devices == 0)
        )
        if use_trimul_a2a:
            a_perm = ttnn.permute(a, (2, 0, 1), pad_value=0.0)  # [C, shard_rows, n_pad]
            b_perm = ttnn.permute(b, (2, 0, 1), pad_value=0.0)  # [C, shard_rows, n_pad]
            ttnn.deallocate(a)
            ttnn.deallocate(b)

            a_ch, owns_a_ch = ccl.row_to_channel_shard(a_perm)  # [C/P, n_pad, n_pad]
            ttnn.deallocate(a_perm)
            b_ch, owns_b_ch = ccl.row_to_channel_shard(b_perm)  # [C/P, n_pad, n_pad]
            ttnn.deallocate(b_perm)

            if self.outgoing:
                if self.dtype == ttnn.float32:
                    b_ch_t = ttnn.permute(b_ch, (0, 2, 1), pad_value=0.0)
                    p_ch = fp32_matmul_accurate(a_ch, b_ch_t, device=self.device)
                    ttnn.deallocate(b_ch_t)
                else:
                    p_ch = ttnn.matmul(a_ch, b_ch, transpose_b=True, compute_kernel_config=self.mm_compute_config)
            else:
                if self.dtype == ttnn.float32:
                    a_ch_t = ttnn.permute(a_ch, (0, 2, 1), pad_value=0.0)
                    p_ch = fp32_matmul_accurate(a_ch_t, b_ch, device=self.device)
                    ttnn.deallocate(a_ch_t)
                else:
                    p_ch = ttnn.matmul(a_ch, b_ch, transpose_a=True, compute_kernel_config=self.mm_compute_config)

            if owns_a_ch:
                ttnn.deallocate(a_ch)
            if owns_b_ch:
                ttnn.deallocate(b_ch)

            p, owns_p = ccl.channel_to_row_shard(p_ch)  # [C, shard_rows, n_pad]
            ttnn.deallocate(p_ch)

            x = ttnn.permute(p, (1, 2, 0), pad_value=0.0)  # [shard_rows, n_pad, C]
            if owns_p:
                ttnn.deallocate(p)
        elif self.outgoing:
            # Outgoing: p[c, i_local, j] = sum_k a[i_local, k, c] * b_full[j, k, c]
            a_perm = ttnn.permute(a, (2, 0, 1), pad_value=0.0)  # [C, shard_rows, n_pad]
            b_local_perm = ttnn.permute(b, (2, 1, 0), pad_value=0.0)  # [C, n_pad, shard_rows]
            ttnn.deallocate(a)
            ttnn.deallocate(b)

            b_full_perm, owns_b_full = ccl.all_gather_dim_last(b_local_perm)  # [C, n_pad, n_pad]
            ttnn.deallocate(b_local_perm)

            if self.dtype == ttnn.float32:
                p = fp32_matmul_accurate(a_perm, b_full_perm, device=self.device)
            else:
                p = ttnn.matmul(a_perm, b_full_perm, compute_kernel_config=self.mm_compute_config)
            ttnn.deallocate(a_perm)
            if owns_b_full:
                ttnn.deallocate(b_full_perm)

            x = ttnn.permute(p, (1, 2, 0), pad_value=0.0)  # [shard_rows, n_pad, C]
            ttnn.deallocate(p)
        else:
            # Incoming: p_partial[c, i, j] = sum_{k_local} a[k_local, i, c] * b[k_local, j, c]
            # Reduce-scatter dim 1 of [C, n_pad, n_pad] -> [C, shard_rows, n_pad], then 4x smaller permute!
            a_perm = ttnn.permute(a, (2, 1, 0), pad_value=0.0)  # [C, n_pad, shard_rows]
            b_perm = ttnn.permute(b, (2, 0, 1), pad_value=0.0)  # [C, shard_rows, n_pad]
            ttnn.deallocate(a)
            ttnn.deallocate(b)

            if self.dtype == ttnn.float32:
                p_partial = fp32_matmul_accurate(a_perm, b_perm, device=self.device)
            else:
                p_partial = ttnn.matmul(a_perm, b_perm, compute_kernel_config=self.mm_compute_config)
            ttnn.deallocate(a_perm)
            ttnn.deallocate(b_perm)

            p, owns_p = ccl.reduce_scatter_dim1_3d(p_partial)  # [C, shard_rows, n_pad]
            ttnn.deallocate(p_partial)

            x = ttnn.permute(p, (1, 2, 0), pad_value=0.0)  # [shard_rows, n_pad, C]
            if owns_p:
                ttnn.deallocate(p)

        # 6. Output LayerNorm -> linear_z -> output gate sigmoid(linear_g(z_norm)) (100% local)
        x_norm = ttnn.layer_norm(
            x,
            weight=self.ln_out_weight,
            bias=self.ln_out_bias,
            epsilon=self.eps,
            program_config=self.ln_program_config,
            compute_kernel_config=self.ln_compute_config,
        )
        ttnn.deallocate(x)

        x_proj = minimal_matmul_linear(
            x_norm,
            self.w_z,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(x_norm)

        g = minimal_matmul_linear(
            z_norm,
            self.w_g,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
            fused_activation=ttnn.UnaryOpType.SIGMOID,
        )
        ttnn.deallocate(z_norm)

        out = ttnn.multiply(x_proj, g)
        ttnn.deallocate(x_proj)
        ttnn.deallocate(g)

        if zero_padded_output and valid_mask is not None:
            out_masked = ttnn.multiply(out, valid_mask)
            ttnn.deallocate(out)
            out = out_masked

        if owns_mask and valid_mask is not None:
            ttnn.deallocate(valid_mask)

        return out

    def __call__(
        self,
        z: ttnn.Tensor,
        *,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        zero_padded_output: bool = False,
        ccl=None,
    ) -> ttnn.Tensor:
        """Forward pass for ``z`` of shape ``[N, N, c_z]`` or ``[B, N, N, c_z]`` (or row-sharded)."""
        if len(z.shape) == 3:
            return self._forward_single(
                z,
                n_valid=n_valid,
                pair_mask=pair_mask,
                zero_padded_output=zero_padded_output,
                ccl=ccl,
            )
        if len(z.shape) == 4:
            batch = int(z.shape[0])
            n_in = int(z.shape[1])
            if batch == 1:
                z_3d = ttnn.reshape(z, (n_in, n_in, self.c_z))
                pm_3d = None
                if pair_mask is not None:
                    pm_3d = ttnn.squeeze(pair_mask, 0) if len(pair_mask.shape) >= 3 and int(pair_mask.shape[0]) == 1 else pair_mask
                out_3d = self._forward_single(
                    z_3d,
                    n_valid=n_valid,
                    pair_mask=pm_3d,
                    zero_padded_output=zero_padded_output,
                )
                return ttnn.unsqueeze(out_3d, 0)
            outs = []
            for b_idx in range(batch):
                z_b = ttnn.slice(z, [b_idx, 0, 0, 0], [b_idx + 1, n_in, n_in, self.c_z], pad_value=0.0)
                z_b = ttnn.reshape(z_b, (n_in, n_in, self.c_z))
                pm_b = None
                if pair_mask is not None:
                    if len(pair_mask.shape) == 4:
                        pm_b = ttnn.slice(pair_mask, [b_idx, 0, 0, 0], [b_idx + 1, n_in, n_in, int(pair_mask.shape[-1])], pad_value=0.0)
                        pm_b = ttnn.squeeze(pm_b, 0)
                    elif len(pair_mask.shape) == 3 and int(pair_mask.shape[0]) == batch:
                        pm_b = ttnn.slice(pair_mask, [b_idx, 0, 0], [b_idx + 1, n_in, n_in], pad_value=0.0)
                        pm_b = ttnn.squeeze(pm_b, 0)
                    else:
                        pm_b = pair_mask
                out_b = self._forward_single(
                    z_b,
                    n_valid=n_valid,
                    pair_mask=pm_b,
                    zero_padded_output=zero_padded_output,
                )
                outs.append(ttnn.unsqueeze(out_b, 0))
            return ttnn.concat(outs, dim=0)
        raise ValueError(f"TriangleMultiplicationOp expects 3D or 4D input, got shape {tuple(z.shape)}")


class TriangleAttentionOp:
    """Mol-1 Triangle Attention (Algorithms 13 & 14: Starting & Ending Node).

    Supports:
      - **BF16 path**: ``ttnn.transformer.scaled_dot_product_attention`` with broadcast
        ``attn_mask`` ``[1, H, N_pad, N_pad]`` over batch rows ``B=N`` (or row-chunked
        ``B_chunk`` if ``chunk_size`` is set), ``is_causal=False``, ``exp_approx_mode=False``,
        and ``fp32_dest_acc_en=True`` — avoiding O(N^3) DRAM bias materialization.
      - **FP32 path** (e.g. ``ConfidenceHead`` with ``H=14, D=32``): row-chunked FP32
        composite attention (``ttnn.matmul`` HiFi4 + broadcast ``triangle_bias`` +
        ``ttnn.softmax`` with HiFi4/fp32_dest + FP32 ``ttnn.matmul(P, V)``).
      - **Strict ``-inf`` key-column masking** for non-32-aligned ``N`` or explicit padding
        ``n_valid < N_pad``: masks ONLY key columns ``[n_valid:N_pad]`` with ``neg_inf``
        (never masking all keys on padded query rows so softmax never produces NaN).
    """

    def __init__(
        self,
        *,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        starting: bool,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        eps: float = 1e-5,
        inf: float = 1e9,
        ln_weight: Optional[ttnn.Tensor] = None,
        ln_bias: Optional[ttnn.Tensor] = None,
        w_bias: ttnn.Tensor,
        w_qkv: ttnn.Tensor,
        w_g: Optional[ttnn.Tensor],
        w_o: ttnn.Tensor,
        default_fp32_chunk_size: int = 32,
        high_precision: bool = True,
    ) -> None:
        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.starting = starting
        self.device = device
        self.dtype = dtype
        self.eps = eps
        self.inf = inf
        self.scale = 1.0 / math.sqrt(c_hidden)
        self.default_fp32_chunk_size = default_fp32_chunk_size

        self.ln_weight = ln_weight
        self.ln_bias = ln_bias
        self.w_bias = w_bias
        self.w_qkv = w_qkv
        self.w_g = w_g
        self.w_o = w_o

        self.mm_compute_config = get_compute_kernel_config(device, dtype, high_precision=high_precision)
        self.ln_compute_config = get_layernorm_compute_config(device)
        self.ln_program_config = get_layernorm_program_config(dtype)
        self.softmax_compute_config = get_softmax_compute_config(device)
        self._key_mask_cache: dict[tuple[int, int, float], ttnn.Tensor] = {}

    @classmethod
    def from_torch_module(
        cls,
        torch_triatt,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        *,
        default_fp32_chunk_size: int = 32,
    ) -> "TriangleAttentionOp":
        """Build from an upstream ``TriangleAttention`` (Starting or Ending) module."""
        mha = torch_triatt.mha
        w_qkv_torch = torch.cat(
            [
                mha.linear_q.weight.detach(),
                mha.linear_k.weight.detach(),
                mha.linear_v.weight.detach(),
            ],
            dim=0,
        )
        w_g = (
            _to_device_linear_weight(mha.linear_g.weight, device, dtype)
            if mha.linear_g is not None
            else None
        )
        eps = float(getattr(torch_triatt.layer_norm, "eps", 1e-5))
        return cls(
            c_in=int(torch_triatt.c_in),
            c_hidden=int(torch_triatt.c_hidden),
            no_heads=int(torch_triatt.no_heads),
            starting=bool(torch_triatt.starting),
            device=device,
            dtype=dtype,
            eps=eps,
            inf=float(getattr(torch_triatt, "inf", 1e9)),
            ln_weight=_to_device_ln_param(torch_triatt.layer_norm.weight, device, dtype),
            ln_bias=_to_device_ln_param(torch_triatt.layer_norm.bias, device, dtype),
            w_bias=_to_device_linear_weight(torch_triatt.linear.weight, device, dtype),
            w_qkv=_to_device_linear_weight(w_qkv_torch, device, dtype),
            w_g=w_g,
            w_o=_to_device_linear_weight(mha.linear_o.weight, device, dtype),
            default_fp32_chunk_size=default_fp32_chunk_size,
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
        chunk = _select_sdpa_chunk_size(n_padded, max_chunk=128)
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=chunk,
            k_chunk_size=chunk,
            exp_approx_mode=False,
        )

    def _run_chunk_attention(
        self,
        x_chunk: ttnn.Tensor,
        attn_bias: ttnn.Tensor,
        *,
        n_in: int,
        n_padded: int,
        sdpa_program_config: Optional[ttnn.SDPAProgramConfig],
    ) -> ttnn.Tensor:
        """Compute gated multi-head attention on a row chunk ``[B_chunk, N_in, c_in]``."""
        b_chunk = int(x_chunk.shape[0])
        h = self.no_heads
        d = self.c_hidden
        hd = h * d

        # Pad sequence dim N_in -> N_padded (multiple of 32) once BEFORE QKV projection so
        # Q, K, V, SDPA / FP32 softmax, and nlp_concat_heads all see tile-aligned S=N_padded.
        if n_in < n_padded:
            x_qkv_in = ttnn.pad(x_chunk, [(0, 0), (0, n_padded - n_in), (0, 0)], 0.0)
        else:
            x_qkv_in = x_chunk

        qkv = minimal_matmul_linear(
            x_qkv_in,
            self.w_qkv,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        # Note: do NOT explicitly deallocate x_qkv_in — when n_padded == round_up_tile(n_in, 32),
        # ttnn.pad fills implicit tile padding in-place and returns a view aliasing x_chunk's buffer.
        del x_qkv_in

        qkv_4d = ttnn.reshape(qkv, (b_chunk, 1, n_padded, 3 * hd))

        if self.dtype == ttnn.float32:
            # FP32 composite path (TTNN SDPA does not support FLOAT32).
            q, k_t, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv_4d,
                num_heads=h,
                num_kv_heads=h,
                transpose_k_heads=True,
            )
            ttnn.deallocate(qkv)

            q_scaled = ttnn.multiply(q, self.scale)
            ttnn.deallocate(q)

            scores = fp32_matmul_accurate(q_scaled, k_t, device=self.device)
            ttnn.deallocate(q_scaled)
            ttnn.deallocate(k_t)

            scores_biased = ttnn.add(scores, attn_bias)
            ttnn.deallocate(scores)

            probs = ttnn.softmax(
                scores_biased,
                dim=-1,
                compute_kernel_config=self.softmax_compute_config,
                numeric_stable=True,
                fast_and_approximate_mode=False,
            )
            ttnn.deallocate(scores_biased)

            o_heads = fp32_matmul_accurate(probs, v, device=self.device)
            ttnn.deallocate(probs)
            ttnn.deallocate(v)
        else:
            # BF16 FlashAttention-2 SDPA path with broadcast [1, H, N_pad, N_pad] attn_mask.
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv_4d,
                num_heads=h,
                num_kv_heads=h,
                transpose_k_heads=False,
            )
            ttnn.deallocate(qkv)

            o_heads = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                is_causal=False,
                scale=self.scale,
                program_config=sdpa_program_config,
                compute_kernel_config=self.mm_compute_config,
            )
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            ttnn.deallocate(v)

        # Merge heads: [B_chunk, H, N_pad, D] -> [B_chunk, 1, N_pad, H * D]
        o_concat = ttnn.experimental.nlp_concat_heads(o_heads)
        ttnn.deallocate(o_heads)

        if n_in < n_padded:
            o_sliced = ttnn.slice(o_concat, [0, 0, 0, 0], [b_chunk, 1, n_in, hd], pad_value=0.0)
            ttnn.deallocate(o_concat)
            o_concat = o_sliced

        o_flat = ttnn.reshape(o_concat, (b_chunk, n_in, hd))

        if self.w_g is not None:
            g = minimal_matmul_linear(
                x_chunk,
                self.w_g,
                device=self.device,
                compute_kernel_config=self.mm_compute_config,
                fused_activation=ttnn.UnaryOpType.SIGMOID,
            )
            o_gated = ttnn.multiply(o_flat, g)
            ttnn.deallocate(o_concat)
            ttnn.deallocate(g)
            o_flat = o_gated

        out_chunk = minimal_matmul_linear(
            o_flat,
            self.w_o,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(o_flat)
        return out_chunk

    def _forward_single(
        self,
        x: ttnn.Tensor,
        *,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        chunk_size: Optional[int] = None,
        neg_inf: float = float("-inf"),
        ccl=None,
    ) -> ttnn.Tensor:
        """Run TriangleAttention on a single 3D pair tensor ``[N_in, N_in, c_in]`` (or row-sharded)."""
        if ccl is not None:
            return self._forward_single_sharded(
                x,
                ccl=ccl,
                n_valid=n_valid,
                pair_mask=pair_mask,
                chunk_size=chunk_size,
                neg_inf=neg_inf,
            )
        n_in = int(x.shape[0])
        assert int(x.shape[1]) == n_in, f"Expected square pair tensor [N, N, C], got {tuple(x.shape)}"
        effective_valid = n_in if n_valid is None else int(n_valid)
        assert 0 < effective_valid <= n_in, f"Invalid n_valid={effective_valid} for N_in={n_in}"
        n_padded = round_up_tile(n_in, TILE_SIZE)

        # Ending-node attention transposes axes (0, 1) before LN/MHA and transposes back after.
        x_in = x
        if not self.starting:
            x_in = ttnn.permute(x, (1, 0, 2), pad_value=0.0)

        x_norm = ttnn.layer_norm(
            x_in,
            weight=self.ln_weight,
            bias=self.ln_bias,
            epsilon=self.eps,
            program_config=self.ln_program_config,
            compute_kernel_config=self.ln_compute_config,
        )
        if not self.starting:
            ttnn.deallocate(x_in)

        # Triangle bias: [N_in, N_in, c_in] @ [c_in, H] -> [N_in, N_in, H] -> [1, H, N_in, N_in]
        bias_nh = minimal_matmul_linear(
            x_norm,
            self.w_bias,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        bias_hnn = ttnn.permute(bias_nh, (2, 0, 1), pad_value=0.0)
        ttnn.deallocate(bias_nh)
        triangle_bias = ttnn.unsqueeze(bias_hnn, 0)  # [1, H, N_in, N_in]

        if n_in < n_padded:
            # Note: ttnn.pad to tile-aligned padded shape may fill implicit tile padding in-place
            # and return a view aliasing triangle_bias, so do not deallocate the pre-pad reference.
            triangle_bias = ttnn.pad(
                triangle_bias,
                [(0, 0), (0, 0), (0, n_padded - n_in), (0, n_padded - n_in)],
                0.0,
            )

        # Add key-axis -inf mask for ALL padded key columns [n_valid:n_padded].
        # Masking ONLY key columns ensures padded query rows still see finite valid keys (no NaNs).
        if effective_valid < n_padded:
            key_pad_bias = self._get_key_pad_bias(effective_valid, n_padded, neg_inf)
            tb_masked = ttnn.add(triangle_bias, key_pad_bias)
            ttnn.deallocate(triangle_bias)
            triangle_bias = tb_masked

        # Optional per-(row, key) pair_mask (1.0 = valid, 0.0 = masked).
        mask_bias_4d = None
        if pair_mask is not None:
            pm = pair_mask
            if len(pm.shape) == 3 and int(pm.shape[-1]) == 1:
                pm = ttnn.squeeze(pm, -1)
            if not self.starting:
                pm = ttnn.permute(pm, (1, 0), pad_value=0.0)
            if n_in < n_padded:
                pm = ttnn.pad(pm, [(0, 0), (0, n_padded - n_in)], 0.0)
            # Matches upstream: inf * (mask - 1), shape [N_in, 1, 1, N_pad]
            mask_bias_2d = ttnn.multiply(ttnn.subtract(pm, 1.0), self.inf)
            mask_bias_4d = ttnn.reshape(mask_bias_2d, (n_in, 1, 1, n_padded))

        # Select chunking: FP32 defaults to row-chunked (to bound O(B_chunk * H * N^2) DRAM);
        # BF16 runs full batch B=N_in into FlashAttention-2 SDPA unless chunk_size or general pair_mask is given.
        effective_chunk = chunk_size
        if effective_chunk is None:
            if self.dtype == ttnn.float32:
                effective_chunk = self.default_fp32_chunk_size
            elif mask_bias_4d is not None:
                effective_chunk = 32

        sdpa_cfg = None if self.dtype == ttnn.float32 else self._sdpa_program_config(n_padded)

        if effective_chunk is None or effective_chunk >= n_in:
            attn_bias = triangle_bias
            if mask_bias_4d is not None:
                attn_bias = ttnn.add(triangle_bias, mask_bias_4d)
            out = self._run_chunk_attention(
                x_norm,
                attn_bias,
                n_in=n_in,
                n_padded=n_padded,
                sdpa_program_config=sdpa_cfg,
            )
            if mask_bias_4d is not None:
                ttnn.deallocate(attn_bias)
        else:
            out_chunks = []
            for start in range(0, n_in, effective_chunk):
                end = min(start + effective_chunk, n_in)
                x_chunk = ttnn.slice(x_norm, [start, 0, 0], [end, n_in, self.c_in], pad_value=0.0)
                if mask_bias_4d is not None:
                    mb_chunk = ttnn.slice(
                        mask_bias_4d,
                        [start, 0, 0, 0],
                        [end, 1, 1, n_padded],
                        pad_value=0.0,
                    )
                    attn_bias = ttnn.add(triangle_bias, mb_chunk)
                    ttnn.deallocate(mb_chunk)
                else:
                    attn_bias = triangle_bias

                out_c = self._run_chunk_attention(
                    x_chunk,
                    attn_bias,
                    n_in=n_in,
                    n_padded=n_padded,
                    sdpa_program_config=sdpa_cfg,
                )
                ttnn.deallocate(x_chunk)
                if mask_bias_4d is not None:
                    ttnn.deallocate(attn_bias)
                out_chunks.append(out_c)

            out = out_chunks[0] if len(out_chunks) == 1 else ttnn.concat(out_chunks, dim=0)
            if len(out_chunks) > 1:
                for c in out_chunks:
                    ttnn.deallocate(c)

        ttnn.deallocate(x_norm)
        ttnn.deallocate(triangle_bias)
        if mask_bias_4d is not None:
            ttnn.deallocate(mask_bias_4d)

        if not self.starting:
            out_t = ttnn.permute(out, (1, 0, 2), pad_value=0.0)
            ttnn.deallocate(out)
            out = out_t

        return out

    def _forward_single_sharded(
        self,
        x: ttnn.Tensor,
        *,
        ccl,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        chunk_size: Optional[int] = None,
        neg_inf: float = float("-inf"),
    ) -> ttnn.Tensor:
        """Run 4-chip row-sharded TriangleAttention on local shard ``[N_pad/P, N_pad, c_in]``."""
        assert pair_mask is None, "General per-entry pair_mask is not yet supported in sharded TriangleAttentionOp"
        shard_rows = int(x.shape[0])
        n_pad = int(x.shape[1])
        assert shard_rows * ccl.num_devices == n_pad, (
            f"Expected row-sharded pair tensor [N_pad/{ccl.num_devices}, N_pad, C], got {tuple(x.shape)}"
        )
        assert n_pad % TILE_SIZE == 0, f"Sharded TriangleAttentionOp expects tile-aligned n_pad, got {n_pad}"
        effective_valid = n_pad if n_valid is None else int(n_valid)
        assert 0 < effective_valid <= n_pad, f"Invalid n_valid={effective_valid} for n_pad={n_pad}"

        # Ending-node attention performs distributed transpose [row_shard, col_full, C] -> [col_shard, row_full, C].
        if not self.starting:
            x_in, is_col_major = ccl.transpose_row_to_col(x)
        else:
            x_in = x
            is_col_major = False

        x_norm = ttnn.layer_norm(
            x_in,
            weight=self.ln_weight,
            bias=self.ln_bias,
            epsilon=self.eps,
            program_config=self.ln_program_config,
            compute_kernel_config=self.ln_compute_config,
        )
        if not self.starting:
            ttnn.deallocate(x_in)

        # Compute local triangle bias [shard_rows, n_pad, H], then tiny all-gather -> [n_pad, n_pad, H]
        bias_local = minimal_matmul_linear(
            x_norm,
            self.w_bias,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        bias_full, owns_bias_full = ccl.all_gather_dim0(bias_local, col_major=is_col_major)
        ttnn.deallocate(bias_local)

        bias_hnn = ttnn.permute(bias_full, (2, 0, 1), pad_value=0.0)
        if owns_bias_full:
            ttnn.deallocate(bias_full)
        triangle_bias = ttnn.unsqueeze(bias_hnn, 0)  # [1, H, n_pad, n_pad]

        if effective_valid < n_pad:
            key_pad_bias = ccl.get_key_pad_bias(effective_valid, n_pad, self.dtype, neg_inf)
            tb_masked = ttnn.add(triangle_bias, key_pad_bias)
            ttnn.deallocate(triangle_bias)
            triangle_bias = tb_masked

        effective_chunk = chunk_size
        if effective_chunk is None and self.dtype == ttnn.float32:
            effective_chunk = self.default_fp32_chunk_size

        if effective_chunk is None or effective_chunk >= shard_rows:
            out = self._run_chunk_attention_sharded(
                x_norm,
                triangle_bias,
                n_pad=n_pad,
            )
        else:
            out_chunks = []
            for start in range(0, shard_rows, effective_chunk):
                end = min(start + effective_chunk, shard_rows)
                x_chunk = ttnn.slice(x_norm, [start, 0, 0], [end, n_pad, self.c_in], pad_value=0.0)
                out_c = self._run_chunk_attention_sharded(
                    x_chunk,
                    triangle_bias,
                    n_pad=n_pad,
                )
                ttnn.deallocate(x_chunk)
                out_chunks.append(out_c)
            out = out_chunks[0] if len(out_chunks) == 1 else ttnn.concat(out_chunks, dim=0)
            if len(out_chunks) > 1:
                for c in out_chunks:
                    ttnn.deallocate(c)

        ttnn.deallocate(x_norm)
        ttnn.deallocate(triangle_bias)

        if not self.starting:
            out_t = ccl.transpose_col_to_row(out, is_col_major=is_col_major)
            ttnn.deallocate(out)
            out = out_t

        return out

    def _run_chunk_attention_sharded(
        self,
        x_chunk: ttnn.Tensor,
        attn_bias: ttnn.Tensor,
        *,
        n_pad: int,
    ) -> ttnn.Tensor:
        """Sharded BF16 TriangleAttention core using Streaming SDPA v2 + retain_broadcast_mask + fused concat_heads."""
        if self.dtype == ttnn.float32:
            return self._run_chunk_attention(
                x_chunk,
                attn_bias,
                n_in=n_pad,
                n_padded=n_pad,
                sdpa_program_config=None,
            )

        import os as _os

        b_chunk = int(x_chunk.shape[0])
        h = self.no_heads
        d = self.c_hidden
        hd = h * d

        qkv = minimal_matmul_linear(
            x_chunk,
            self.w_qkv,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        qkv_4d = ttnn.reshape(qkv, (b_chunk, 1, n_pad, 3 * hd))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv_4d,
            num_heads=h,
            num_kv_heads=h,
            transpose_k_heads=False,
        )
        ttnn.deallocate(qkv)

        mode = _os.environ.get("MOL1_SDPA_MODE", "stream_bf16_exp1").strip().lower()
        grid = self.device.compute_with_storage_grid_size()
        if mode == "legacy":
            chunk = 256 if (n_pad >= 256 and n_pad % 256 == 0) else _select_sdpa_chunk_size(n_pad, max_chunk=128)
            sdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=chunk,
                k_chunk_size=chunk,
                exp_approx_mode=False,
            )
            sdpa_cc = self.mm_compute_config
        elif mode in ("stream_bf16", "stream_bf16_exp1"):
            chunk = 256 if n_pad >= 256 else _select_sdpa_chunk_size(n_pad, max_chunk=128)
            sdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=chunk,
                k_chunk_size=chunk,
                exp_approx_mode=(mode == "stream_bf16_exp1"),
                retain_broadcast_mask=True,
            )
            sdpa_cc = ttnn.init_device_compute_kernel_config(
                self.device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                packer_l1_acc=True,
            )
        else:
            # Streaming SDPA v2 with FP32 dest accumulation + L1 broadcast-mask retention.
            chunk = 256 if n_pad >= 256 else _select_sdpa_chunk_size(n_pad, max_chunk=128)
            sdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=chunk,
                k_chunk_size=chunk,
                exp_approx_mode=(mode == "stream_fp32_exp1"),
                streaming_fp32_dest=True,
                retain_broadcast_mask=True,
            )
            sdpa_cc = ttnn.init_device_compute_kernel_config(
                self.device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )

        o_concat = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            is_causal=False,
            scale=self.scale,
            program_config=sdpa_cfg,
            compute_kernel_config=sdpa_cc,
            output_concat_heads=True,
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        o_flat = ttnn.reshape(o_concat, (b_chunk, n_pad, hd))

        if self.w_g is not None:
            g = minimal_matmul_linear(
                x_chunk,
                self.w_g,
                device=self.device,
                compute_kernel_config=self.mm_compute_config,
                fused_activation=ttnn.UnaryOpType.SIGMOID,
            )
            o_gated = ttnn.multiply(o_flat, g)
            ttnn.deallocate(o_concat)
            ttnn.deallocate(g)
            o_flat = o_gated

        out_chunk = minimal_matmul_linear(
            o_flat,
            self.w_o,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(o_flat)
        return out_chunk

    def __call__(
        self,
        x: ttnn.Tensor,
        *,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        chunk_size: Optional[int] = None,
        neg_inf: float = float("-inf"),
        ccl=None,
    ) -> ttnn.Tensor:
        """Forward pass for ``x`` of shape ``[N, N, c_in]`` or ``[B, N, N, c_in]`` (or row-sharded)."""
        if len(x.shape) == 3:
            return self._forward_single(
                x,
                n_valid=n_valid,
                pair_mask=pair_mask,
                chunk_size=chunk_size,
                neg_inf=neg_inf,
                ccl=ccl,
            )
        if len(x.shape) == 4:
            batch = int(x.shape[0])
            n_in = int(x.shape[1])
            if batch == 1:
                x_3d = ttnn.reshape(x, (n_in, n_in, self.c_in))
                pm_3d = None
                if pair_mask is not None:
                    pm_3d = ttnn.squeeze(pair_mask, 0) if len(pair_mask.shape) >= 3 and int(pair_mask.shape[0]) == 1 else pair_mask
                out_3d = self._forward_single(
                    x_3d,
                    n_valid=n_valid,
                    pair_mask=pm_3d,
                    chunk_size=chunk_size,
                    neg_inf=neg_inf,
                )
                return ttnn.unsqueeze(out_3d, 0)
            outs = []
            for b_idx in range(batch):
                x_b = ttnn.slice(x, [b_idx, 0, 0, 0], [b_idx + 1, n_in, n_in, self.c_in], pad_value=0.0)
                x_b = ttnn.reshape(x_b, (n_in, n_in, self.c_in))
                pm_b = None
                if pair_mask is not None:
                    if len(pair_mask.shape) >= 3 and int(pair_mask.shape[0]) == batch:
                        pm_b = ttnn.slice(
                            pair_mask,
                            [b_idx, 0, 0] + ([0] if len(pair_mask.shape) == 4 else []),
                            [b_idx + 1, n_in, n_in] + ([int(pair_mask.shape[-1])] if len(pair_mask.shape) == 4 else []),
                            pad_value=0.0,
                        )
                        pm_b = ttnn.squeeze(pm_b, 0)
                    else:
                        pm_b = pair_mask
                out_b = self._forward_single(
                    x_b,
                    n_valid=n_valid,
                    pair_mask=pm_b,
                    chunk_size=chunk_size,
                    neg_inf=neg_inf,
                )
                outs.append(ttnn.unsqueeze(out_b, 0))
            return ttnn.concat(outs, dim=0)
        raise ValueError(f"TriangleAttentionOp expects 3D or 4D input, got shape {tuple(x.shape)}")
