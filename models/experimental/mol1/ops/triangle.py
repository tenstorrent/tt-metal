# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Mol-1 Triangle Multiplication (Out/In) and Triangle Attention (Start/End) TTNN ops."""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch

import ttnn

from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    Mol1OpPrecision,
    fp32_matmul_accurate,
    get_compute_kernel_config,
    get_layernorm_compute_config,
    get_layernorm_program_config,
    get_minimal_matmul_config,
    get_sdpa_compute_kernel_config,
    get_softmax_compute_config,
    layernorm_to_dtype,
    make_key_padding_bias_mask,
    make_valid_pair_mask_2d,
    minimal_matmul_linear,
    multiply_sigmoid_gate,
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


def _select_sdpa_chunk_size(n_padded: int, max_chunk: int = 256) -> int:
    """Pick the largest tile-aligned SDPA chunk size in ``(256, 128, 64, 32)`` <= ``n_padded``.

    TTNN FlashAttention-2 SDPA does not require ``n_padded`` to be divisible by chunk size
    (only that chunk size is a positive multiple of TILE_SIZE=32). Selecting 256x256 for
    N=245/644/1218 avoids the slow 32x32 fallback on non-power-of-2 padded lengths (672, 1248).
    """
    for candidate in (256, 128, 64, 32):
        if candidate <= max_chunk and candidate <= n_padded:
            return candidate
    return TILE_SIZE


def _fast_permute_cmn_to_mnc(p: ttnn.Tensor, *, deallocate_input: bool = True) -> ttnn.Tensor:
    """Bit-exact 3.1x faster replacement for ``ttnn.permute(p, (1, 2, 0), pad_value=0.0)``.

    Decomposes ``[C, M, N] -> [M, N, C]`` into two fast-path transposes:
      1. ``transpose(0, 1)``: ``[C, M, N] -> [M, C, N]`` (``transpose_hc``, last dim invariant)
      2. ``transpose(1, 2)``: ``[M, C, N] -> [M, N, C]`` (in-tile ``transpose_wh``)
    Avoids TTNN's 4.7x slower generic permute kernel with ``max_diff == 0.0``.
    """
    p_mcn = ttnn.transpose(p, 0, 1, pad_value=0.0)
    if deallocate_input:
        ttnn.deallocate(p)
    x = ttnn.transpose(p_mcn, 1, 2, pad_value=0.0)
    ttnn.deallocate(p_mcn)
    return x


class TriangleMultiplicationOp:
    """Mol-1 Triangle Multiplicative Update (Algorithms 11 & 12: Outgoing & Incoming).

    Implements:
      - BF16 fused 4-way ``[a_p, b_p, a_g, b_g]`` projection via ONE
        ``ttnn.experimental.minimal_matmul_split(..., chunks=4)`` + BinaryNg fused
        ``multiply(proj, gate_raw, input_tensor_b_activations=[SIGMOID])``, eliminating both
        ``minimal_matmul``'s 5.6x slower fused-SIGMOID path and the ``[a, b]`` slice passes.
      - Fast ``permute((2, 0, 1))`` + ``transpose_a/b`` contraction (zero slow ``permute((2, 1, 0))``
        in both 1-chip and 4-chip sharded modes) and bit-exact 2-step ``transpose(0, 1) + transpose(1, 2)``
        output layout conversion (3.1x faster than generic ``permute((1, 2, 0))``).
      - Direct FP32->BF16 Welford ``layer_norm`` when fed an FP32 residual stream.
      - Strict padded-token zero-masking BEFORE contracting over ``k``.
      - Supports both ``ttnn.bfloat16`` (HiFi3 + fp32_dest_acc_en) and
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
        w_ab_all: Optional[ttnn.Tensor] = None,
        w_ab_proj: Optional[ttnn.Tensor] = None,
        w_ab_gate: Optional[ttnn.Tensor] = None,
        ln_out_weight: Optional[ttnn.Tensor] = None,
        ln_out_bias: Optional[ttnn.Tensor] = None,
        w_z: ttnn.Tensor,
        w_g: ttnn.Tensor,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.outgoing = outgoing
        self.device = device
        self.dtype = dtype
        self.eps = eps
        self.op_precision = op_precision

        self.ln_in_weight = ln_in_weight
        self.ln_in_bias = ln_in_bias
        self.w_ab_all = w_ab_all
        self.w_ab_proj = w_ab_proj
        self.w_ab_gate = w_ab_gate
        self.ln_out_weight = ln_out_weight
        self.ln_out_bias = ln_out_bias
        self.w_z = w_z
        self.w_g = w_g

        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        bmm_fid = (
            (op_precision.bmm_math_fidelity if op_precision.bmm_math_fidelity is not None else op_precision.math_fidelity)
            if op_precision is not None
            else None
        )
        bmm_fp32d = op_precision.bmm_fp32_dest_acc if op_precision is not None else True
        self.bmm_act_dtype = (
            op_precision.bmm_act_dtype if (op_precision is not None and dtype != ttnn.float32) else None
        )
        self.mm_compute_config = get_compute_kernel_config(
            device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        self.bmm_compute_config = get_compute_kernel_config(
            device, dtype, high_precision=high_precision, math_fidelity=bmm_fid, fp32_dest_acc_en=bmm_fp32d
        )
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
        c_hidden = int(torch_trimul.c_hidden)
        use_split4 = (dtype != ttnn.float32) and (c_hidden % TILE_SIZE == 0)
        if use_split4:
            w_ab_all_torch = torch.cat(
                [
                    torch_trimul.linear_a_p.weight.detach(),
                    torch_trimul.linear_b_p.weight.detach(),
                    torch_trimul.linear_a_g.weight.detach(),
                    torch_trimul.linear_b_g.weight.detach(),
                ],
                dim=0,
            )
            w_ab_all = _to_device_linear_weight(w_ab_all_torch, device, dtype)
            w_ab_proj = None
            w_ab_gate = None
        else:
            w_ab_all = None
            w_ab_proj_torch = torch.cat(
                [torch_trimul.linear_a_p.weight.detach(), torch_trimul.linear_b_p.weight.detach()],
                dim=0,
            )
            w_ab_gate_torch = torch.cat(
                [torch_trimul.linear_a_g.weight.detach(), torch_trimul.linear_b_g.weight.detach()],
                dim=0,
            )
            w_ab_proj = _to_device_linear_weight(w_ab_proj_torch, device, dtype)
            w_ab_gate = _to_device_linear_weight(w_ab_gate_torch, device, dtype)
        eps = float(getattr(torch_trimul.layer_norm_in, "eps", 1e-5))
        return cls(
            c_z=int(torch_trimul.c_z),
            c_hidden=c_hidden,
            outgoing=bool(torch_trimul._outgoing),
            device=device,
            dtype=dtype,
            eps=eps,
            ln_in_weight=_to_device_ln_param(torch_trimul.layer_norm_in.weight, device, dtype),
            ln_in_bias=_to_device_ln_param(torch_trimul.layer_norm_in.bias, device, dtype),
            w_ab_all=w_ab_all,
            w_ab_proj=w_ab_proj,
            w_ab_gate=w_ab_gate,
            ln_out_weight=_to_device_ln_param(torch_trimul.layer_norm_out.weight, device, dtype),
            ln_out_bias=_to_device_ln_param(torch_trimul.layer_norm_out.bias, device, dtype),
            w_z=_to_device_linear_weight(torch_trimul.linear_z.weight, device, dtype),
            w_g=_to_device_linear_weight(torch_trimul.linear_g.weight, device, dtype),
        )

    def _project_and_mask_ab(
        self,
        z_norm: ttnn.Tensor,
        *,
        rows: int,
        cols: int,
        valid_mask: Optional[ttnn.Tensor],
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Compute gated & zero-masked ``(a, b)`` of shape ``[rows, cols, c_hidden]`` each."""
        if self.w_ab_all is not None and self.dtype != ttnn.float32:
            split_cfg = get_minimal_matmul_config(
                self.device,
                rows * cols,
                self.c_z,
                4 * self.c_hidden,
                chunks=4,
            )
            a_p, b_p, a_g, b_g = ttnn.experimental.minimal_matmul_split(
                z_norm,
                self.w_ab_all,
                chunks=4,
                dim=-1,
                config=split_cfg,
                compute_kernel_config=self.mm_compute_config,
                dtype=self.dtype,
            )
            a = multiply_sigmoid_gate(a_p, a_g, dtype=self.dtype)
            ttnn.deallocate(a_p)
            ttnn.deallocate(a_g)
            b = multiply_sigmoid_gate(b_p, b_g, dtype=self.dtype)
            ttnn.deallocate(b_p)
            ttnn.deallocate(b_g)
            if valid_mask is not None:
                a_m = ttnn.multiply(a, valid_mask)
                ttnn.deallocate(a)
                a = a_m
                b_m = ttnn.multiply(b, valid_mask)
                ttnn.deallocate(b)
                b = b_m
            return a, b

        assert self.w_ab_proj is not None and self.w_ab_gate is not None
        ab_proj = minimal_matmul_linear(
            z_norm,
            self.w_ab_proj,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ab_gate_raw = minimal_matmul_linear(
            z_norm,
            self.w_ab_gate,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ab = multiply_sigmoid_gate(ab_proj, ab_gate_raw, dtype=self.dtype)
        ttnn.deallocate(ab_proj)
        ttnn.deallocate(ab_gate_raw)
        if valid_mask is not None:
            ab_masked = ttnn.multiply(ab, valid_mask)
            ttnn.deallocate(ab)
            ab = ab_masked
        a = ttnn.slice(ab, [0, 0, 0], [rows, cols, self.c_hidden], pad_value=0.0)
        b = ttnn.slice(ab, [0, 0, self.c_hidden], [rows, cols, 2 * self.c_hidden], pad_value=0.0)
        ttnn.deallocate(ab)
        return a, b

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

        # 1. Input LayerNorm (HiFi4 + fp32_dest_acc_en, eps=1e-5; supports direct FP32->BF16).
        z_norm = layernorm_to_dtype(
            z,
            weight=self.ln_in_weight,
            bias=self.ln_in_bias,
            epsilon=self.eps,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )

        # 2-4. Fused [a, b] projection, sigmoid gate, padding mask, and channel split.
        # For large N in FP32 (e.g. N=1218), materializing [N, N, 2*c_hidden] (5.58 GB each for
        # ab_proj, ab_gate, ab) simultaneously exceeds single-chip 32 GB DRAM. Row-chunking keeps
        # intermediate peak under ~1.2 GB with identical math.
        valid_mask = self._get_valid_pair_mask(effective_valid, n_in, pair_mask)
        fp32_trimul_chunk = int(os.environ.get("MOL1_FP32_TRIMUL_CHUNK", "128" if n_in > 900 else "256"))
        use_row_chunk = (
            self.dtype == ttnn.float32
            and fp32_trimul_chunk > 0
            and n_in > 640
            and fp32_trimul_chunk < n_in
        )
        if use_row_chunk:
            a_chunks: list[ttnn.Tensor] = []
            b_chunks: list[ttnn.Tensor] = []
            for start in range(0, n_in, fp32_trimul_chunk):
                end = min(start + fp32_trimul_chunk, n_in)
                z_c = ttnn.slice(z_norm, [start, 0, 0], [end, n_in, self.c_z], pad_value=0.0)
                vm_c = (
                    ttnn.slice(valid_mask, [start, 0, 0], [end, n_in, 1], pad_value=0.0)
                    if valid_mask is not None
                    else None
                )
                a_c, b_c = self._project_and_mask_ab(z_c, rows=end - start, cols=n_in, valid_mask=vm_c)
                ttnn.deallocate(z_c)
                if vm_c is not None:
                    ttnn.deallocate(vm_c)
                a_chunks.append(a_c)
                b_chunks.append(b_c)
            a = a_chunks[0] if len(a_chunks) == 1 else ttnn.concat(a_chunks, dim=0)
            b = b_chunks[0] if len(b_chunks) == 1 else ttnn.concat(b_chunks, dim=0)
            if len(a_chunks) > 1:
                for c in a_chunks:
                    ttnn.deallocate(c)
                for c in b_chunks:
                    ttnn.deallocate(c)
        else:
            a, b = self._project_and_mask_ab(z_norm, rows=n_in, cols=n_in, valid_mask=valid_mask)

        # 5. Triangular contraction across k via batched [c_hidden, N_in, N_in] matmul.
        #    Both inputs use fast permute((2, 0, 1)) + transpose_a/b (eliminating 4.7x slower permute((2, 1, 0))).
        if self.dtype == ttnn.float32 and n_in > 900 and self.c_hidden >= 128:
            # At N=1218 FP32, full [c_hidden, N, N] tensors (a_perm, b_perm, p) are 2.79 GB each.
            # Channel-slabbing 128 channels at a time directly from [N, N, C] keeps peak < 2.2 GB
            # (fitting all 577M pipeline weights + FP32 ConfidenceHead cleanly in 32 GB DRAM).
            c_step = 128
            x_chunks: list[ttnn.Tensor] = []
            for c0 in range(0, self.c_hidden, c_step):
                c1 = min(c0 + c_step, self.c_hidden)
                a_c = ttnn.slice(a, [0, 0, c0], [n_in, n_in, c1], pad_value=0.0)
                ap_c = ttnn.permute(a_c, (2, 0, 1), pad_value=0.0)
                ttnn.deallocate(a_c)
                b_c = ttnn.slice(b, [0, 0, c0], [n_in, n_in, c1], pad_value=0.0)
                bp_c = ttnn.permute(b_c, (2, 0, 1), pad_value=0.0)
                ttnn.deallocate(b_c)
                p_c = fp32_matmul_accurate(
                    ap_c,
                    bp_c,
                    device=self.device,
                    transpose_a=(not self.outgoing),
                    transpose_b=self.outgoing,
                )
                ttnn.deallocate(ap_c)
                ttnn.deallocate(bp_c)
                x_chunks.append(_fast_permute_cmn_to_mnc(p_c, deallocate_input=True))
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            x = x_chunks[0] if len(x_chunks) == 1 else ttnn.concat(x_chunks, dim=2)
            if len(x_chunks) > 1:
                for xc in x_chunks:
                    ttnn.deallocate(xc)
        else:
            a_perm = ttnn.permute(a, (2, 0, 1), pad_value=0.0)
            ttnn.deallocate(a)
            b_perm = ttnn.permute(b, (2, 0, 1), pad_value=0.0)
            ttnn.deallocate(b)

            if self.dtype == ttnn.float32:
                p = fp32_matmul_accurate(
                    a_perm,
                    b_perm,
                    device=self.device,
                    transpose_a=(not self.outgoing),
                    transpose_b=self.outgoing,
                )
                ttnn.deallocate(a_perm)
                ttnn.deallocate(b_perm)
            else:
                if self.bmm_act_dtype is not None and a_perm.dtype != self.bmm_act_dtype:
                    a_bmm = ttnn.typecast(a_perm, self.bmm_act_dtype)
                    b_bmm = ttnn.typecast(b_perm, self.bmm_act_dtype)
                    ttnn.deallocate(a_perm)
                    ttnn.deallocate(b_perm)
                else:
                    a_bmm, b_bmm = a_perm, b_perm
                p = ttnn.matmul(
                    a_bmm,
                    b_bmm,
                    transpose_a=(not self.outgoing),
                    transpose_b=self.outgoing,
                    compute_kernel_config=self.bmm_compute_config,
                    dtype=self.dtype,
                )
                ttnn.deallocate(a_bmm)
                ttnn.deallocate(b_bmm)

            # Bit-exact 3.1x faster replacement for permute(p, (1, 2, 0))
            x = _fast_permute_cmn_to_mnc(p, deallocate_input=True)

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

        g_raw = minimal_matmul_linear(
            z_norm,
            self.w_g,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(z_norm)

        out = multiply_sigmoid_gate(x_proj, g_raw, dtype=self.dtype)
        ttnn.deallocate(x_proj)
        ttnn.deallocate(g_raw)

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

        # 1. Input LayerNorm (100% local on [shard_rows, n_pad, c_z]; supports direct FP32->BF16)
        z_norm = layernorm_to_dtype(
            z,
            weight=self.ln_in_weight,
            bias=self.ln_in_bias,
            epsilon=self.eps,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )

        # 2-4. Strict local valid-pair mask + fused 4-way [a_p, b_p, a_g, b_g] projection + BinaryNg sigmoid-mul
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

        a, b = self._project_and_mask_ab(z_norm, rows=shard_rows, cols=n_pad, valid_mask=valid_mask)

        # 5. Distributed triangular contraction (zero slow generic permutes).
        #    - MOL1_TRIMUL_A2A=1 (default): channel-sharded A2A ([C, shard_rows, N] <-> [C/P, N, N]),
        #      4x lower peak DRAM (262-367 MB vs 1.05-1.47 GB), 25% less CCL volume, 11-17% faster.
        #    - MOL1_TRIMUL_A2A=0: 1-collective AllGather (Out) / ReduceScatter (In).
        a_perm = ttnn.permute(a, (2, 0, 1), pad_value=0.0)  # [C, shard_rows, n_pad]
        b_perm = ttnn.permute(b, (2, 0, 1), pad_value=0.0)  # [C, shard_rows, n_pad]
        ttnn.deallocate(a)
        ttnn.deallocate(b)

        use_trimul_a2a = (
            os.environ.get("MOL1_TRIMUL_A2A", "1").strip().lower() in ("1", "true", "yes", "on")
            and (self.c_hidden % ccl.num_devices == 0)
        )
        if use_trimul_a2a:
            a_ch, owns_a_ch = ccl.row_to_channel_shard(a_perm)  # [C/P, n_pad, n_pad]
            ttnn.deallocate(a_perm)
            b_ch, owns_b_ch = ccl.row_to_channel_shard(b_perm)  # [C/P, n_pad, n_pad]
            ttnn.deallocate(b_perm)

            if self.dtype == ttnn.float32:
                p_ch = fp32_matmul_accurate(
                    a_ch,
                    b_ch,
                    device=self.device,
                    transpose_a=(not self.outgoing),
                    transpose_b=self.outgoing,
                )
            else:
                p_ch = ttnn.matmul(
                    a_ch,
                    b_ch,
                    transpose_a=(not self.outgoing),
                    transpose_b=self.outgoing,
                    compute_kernel_config=self.bmm_compute_config,
                )

            if owns_a_ch:
                ttnn.deallocate(a_ch)
            if owns_b_ch:
                ttnn.deallocate(b_ch)

            p, owns_p = ccl.channel_to_row_shard(p_ch)  # [C, shard_rows, n_pad]
            ttnn.deallocate(p_ch)

            x = _fast_permute_cmn_to_mnc(p, deallocate_input=owns_p)  # [shard_rows, n_pad, C]
        elif self.outgoing:
            # Outgoing: gather b_perm along dim 1 -> [C, n_pad, n_pad], then a_perm @ b_full_perm^T
            b_full_perm, owns_b_full = ccl.all_gather_dim1_3d(b_perm)  # [C, n_pad, n_pad]
            ttnn.deallocate(b_perm)

            if self.dtype == ttnn.float32:
                p = fp32_matmul_accurate(a_perm, b_full_perm, device=self.device, transpose_b=True)
                ttnn.deallocate(a_perm)
                if owns_b_full:
                    ttnn.deallocate(b_full_perm)
            else:
                if self.bmm_act_dtype is not None and a_perm.dtype != self.bmm_act_dtype:
                    a_bmm = ttnn.typecast(a_perm, self.bmm_act_dtype)
                    b_bmm = ttnn.typecast(b_full_perm, self.bmm_act_dtype)
                    ttnn.deallocate(a_perm)
                    if owns_b_full:
                        ttnn.deallocate(b_full_perm)
                    p = ttnn.matmul(
                        a_bmm,
                        b_bmm,
                        transpose_b=True,
                        compute_kernel_config=self.bmm_compute_config,
                        dtype=self.dtype,
                    )
                    ttnn.deallocate(a_bmm)
                    ttnn.deallocate(b_bmm)
                else:
                    p = ttnn.matmul(
                        a_perm,
                        b_full_perm,
                        transpose_b=True,
                        compute_kernel_config=self.bmm_compute_config,
                        dtype=self.dtype,
                    )
                    ttnn.deallocate(a_perm)
                    if owns_b_full:
                        ttnn.deallocate(b_full_perm)

            x = _fast_permute_cmn_to_mnc(p, deallocate_input=True)  # [shard_rows, n_pad, C]
        else:
            # Incoming: p_partial[c, i, j] = sum_{k_local} a_perm[c, k_local, i] * b_perm[c, k_local, j]
            if self.dtype == ttnn.float32:
                p_partial = fp32_matmul_accurate(a_perm, b_perm, device=self.device, transpose_a=True)
                ttnn.deallocate(a_perm)
                ttnn.deallocate(b_perm)
            else:
                if self.bmm_act_dtype is not None and a_perm.dtype != self.bmm_act_dtype:
                    a_bmm = ttnn.typecast(a_perm, self.bmm_act_dtype)
                    b_bmm = ttnn.typecast(b_perm, self.bmm_act_dtype)
                    ttnn.deallocate(a_perm)
                    ttnn.deallocate(b_perm)
                else:
                    a_bmm, b_bmm = a_perm, b_perm
                p_partial = ttnn.matmul(
                    a_bmm,
                    b_bmm,
                    transpose_a=True,
                    compute_kernel_config=self.bmm_compute_config,
                    dtype=self.dtype,
                )
                ttnn.deallocate(a_bmm)
                ttnn.deallocate(b_bmm)

            p, owns_p = ccl.reduce_scatter_dim1_3d(p_partial)  # [C, shard_rows, n_pad]
            ttnn.deallocate(p_partial)

            x = _fast_permute_cmn_to_mnc(p, deallocate_input=owns_p)  # [shard_rows, n_pad, C]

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

        g_raw = minimal_matmul_linear(
            z_norm,
            self.w_g,
            device=self.device,
            compute_kernel_config=self.mm_compute_config,
        )
        ttnn.deallocate(z_norm)

        out = multiply_sigmoid_gate(x_proj, g_raw, dtype=self.dtype)
        ttnn.deallocate(x_proj)
        ttnn.deallocate(g_raw)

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
        high_precision: Optional[bool] = None,
        scale_folded_in_wq: bool = False,
        op_precision: Optional[Mol1OpPrecision] = None,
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
        self.scale_folded_in_wq = bool(scale_folded_in_wq and dtype != ttnn.float32)
        self.sdpa_scale = 1.0 if self.scale_folded_in_wq else self.scale
        self.default_fp32_chunk_size = default_fp32_chunk_size
        self.op_precision = op_precision

        self.ln_weight = ln_weight
        self.ln_bias = ln_bias
        self.w_bias = w_bias
        self.w_qkv = w_qkv
        self.w_g = w_g
        self.w_o = w_o

        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.mm_compute_config = get_compute_kernel_config(
            device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        self.sdpa_compute_config = get_sdpa_compute_kernel_config(
            device, dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.sdpa_exp_approx = bool(op_precision.sdpa_exp_approx) if (op_precision is not None and dtype != ttnn.float32) else False
        self.sdpa_act_dtype = op_precision.sdpa_act_dtype if (op_precision is not None and dtype != ttnn.float32) else None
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
        c_hidden = int(torch_triatt.c_hidden)
        fold_scale = dtype != ttnn.float32
        w_q_torch = mha.linear_q.weight.detach()
        if fold_scale:
            w_q_torch = w_q_torch * (1.0 / math.sqrt(c_hidden))
        w_qkv_torch = torch.cat(
            [
                w_q_torch,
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
            c_hidden=c_hidden,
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
            scale_folded_in_wq=fold_scale,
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

    def _resolve_sdpa_configs(
        self,
        n_padded: int,
        *,
        allow_retain_mask: bool = True,
    ) -> tuple[ttnn.SDPAProgramConfig, Any]:
        """Return ``(SDPAProgramConfig, DeviceComputeKernelConfig)`` for BF16 TriangleAttention.

        - Lossless default (``stream_fp32``): Streaming SDPA v2 + ``streaming_fp32_dest=True`` +
          L1 broadcast-mask retention (``retain_broadcast_mask=True``) + exact TTI exp + ``HiFi3``.
          Passes all Stage 2b/2c unit bars (RMSE <= 0.92% <= 1.00%) and E2E 7r6r (RMSD=0.270 A)
          while running 2.77x faster than legacy SDPA (40.3 ms vs 111.7 ms at [320,10,1280,32]).
        - Low-precision default (``stream_bf16_exp1``, selected automatically by ``Mol1Config.low_precision()``):
          Streaming SDPA v2 (``fp32_dest_acc_en=False``) + ``exp_approx_mode=True`` + ``retain_broadcast_mask=True``
          + ``HiFi2`` (10.61 ms at [320,10,1280,32], 10.5x faster than legacy).
        - Overrideable via ``MOL1_SDPA_MODE`` in ``{legacy, stream_fp32, stream_fp32_exp1, stream_bf16, stream_bf16_exp1}``.
        """
        env_mode = os.environ.get("MOL1_SDPA_MODE", "").strip().lower()
        if env_mode:
            mode = env_mode
        elif self.sdpa_exp_approx or (self.op_precision is not None and not self.op_precision.sdpa_fp32_dest_acc):
            mode = "stream_bf16_exp1" if self.sdpa_exp_approx else "stream_bf16"
        else:
            mode = "stream_fp32"

        grid = self.device.compute_with_storage_grid_size()
        chunk = _select_sdpa_chunk_size(n_padded, max_chunk=256)
        retain = bool(allow_retain_mask)
        if mode == "legacy":
            sdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=chunk,
                k_chunk_size=chunk,
                exp_approx_mode=False,
            )
            return sdpa_cfg, self.mm_compute_config
        if mode in ("stream_bf16", "stream_bf16_exp1"):
            sdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=chunk,
                k_chunk_size=chunk,
                exp_approx_mode=(mode == "stream_bf16_exp1"),
                retain_broadcast_mask=retain,
            )
            sdpa_cc = ttnn.init_device_compute_kernel_config(
                self.device.arch(),
                math_fidelity=(
                    ttnn.MathFidelity.HiFi2 if mode == "stream_bf16_exp1" else ttnn.MathFidelity.HiFi3
                ),
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                packer_l1_acc=True,
            )
            return sdpa_cfg, sdpa_cc
        # stream_fp32 / stream_fp32_exp1: Streaming SDPA v2 with FP32 dest accumulation.
        sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=chunk,
            k_chunk_size=chunk,
            exp_approx_mode=(mode == "stream_fp32_exp1"),
            streaming_fp32_dest=True,
            retain_broadcast_mask=retain,
        )
        sdpa_cc = ttnn.init_device_compute_kernel_config(
            self.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        return sdpa_cfg, sdpa_cc

    def _sdpa_program_config(self, n_padded: int) -> ttnn.SDPAProgramConfig:
        sdpa_cfg, _ = self._resolve_sdpa_configs(n_padded, allow_retain_mask=True)
        return sdpa_cfg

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

            # Merge heads: [B_chunk, H, N_pad, D] -> [B_chunk, 1, N_pad, H * D]
            o_concat = ttnn.experimental.nlp_concat_heads(o_heads)
            ttnn.deallocate(o_heads)
        else:
            # BF16 Streaming SDPA v2 path with L1 broadcast-mask retention, fused output_concat_heads=True,
            # and scale=1.0 folded into w_q.
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv_4d,
                num_heads=h,
                num_kv_heads=h,
                transpose_k_heads=False,
            )
            ttnn.deallocate(qkv)

            can_retain = len(attn_bias.shape) == 4 and int(attn_bias.shape[0]) == 1
            eff_sdpa_cfg, eff_sdpa_cc = self._resolve_sdpa_configs(
                n_padded,
                allow_retain_mask=can_retain,
            )
            if self.sdpa_act_dtype is not None and q.dtype != self.sdpa_act_dtype:
                q_sdpa = ttnn.typecast(q, self.sdpa_act_dtype)
                k_sdpa = ttnn.typecast(k, self.sdpa_act_dtype)
                v_sdpa = ttnn.typecast(v, self.sdpa_act_dtype)
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
            else:
                q_sdpa, k_sdpa, v_sdpa = q, k, v

            o_concat = ttnn.transformer.scaled_dot_product_attention(
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_bias,
                is_causal=False,
                scale=self.sdpa_scale,
                program_config=eff_sdpa_cfg,
                compute_kernel_config=eff_sdpa_cc,
                output_concat_heads=True,
            )
            ttnn.deallocate(q_sdpa)
            ttnn.deallocate(k_sdpa)
            ttnn.deallocate(v_sdpa)

        if n_in < n_padded:
            o_sliced = ttnn.slice(o_concat, [0, 0, 0, 0], [b_chunk, 1, n_in, hd], pad_value=0.0)
            ttnn.deallocate(o_concat)
            o_concat = o_sliced

        o_flat = ttnn.reshape(o_concat, (b_chunk, n_in, hd))

        if self.w_g is not None:
            g_raw = minimal_matmul_linear(
                x_chunk,
                self.w_g,
                device=self.device,
                compute_kernel_config=self.mm_compute_config,
            )
            o_gated = multiply_sigmoid_gate(o_flat, g_raw, dtype=self.dtype)
            ttnn.deallocate(o_concat)
            ttnn.deallocate(g_raw)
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
        # Cast to compute dtype before transpose when ending-node receives FP32 residual so transpose moves 2B/elem.
        x_in = x
        owns_x_in = False
        if not self.starting:
            if x.dtype != self.dtype:
                x_cast = ttnn.typecast(x, self.dtype)
                x_in = ttnn.permute(x_cast, (1, 0, 2), pad_value=0.0)
                ttnn.deallocate(x_cast)
            else:
                x_in = ttnn.permute(x, (1, 0, 2), pad_value=0.0)
            owns_x_in = True

        x_norm = layernorm_to_dtype(
            x_in,
            weight=self.ln_weight,
            bias=self.ln_bias,
            epsilon=self.eps,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )
        if owns_x_in:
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

        # Select chunking: FP32 defaults to DRAM-bounded row-chunking (larger chunks at small/mid N
        # cut dispatch & kernel overhead while staying safely within 32 GB DRAM at N=1218);
        # BF16 runs full batch B=N_in into FlashAttention-2 SDPA unless chunk_size or general pair_mask is given.
        effective_chunk = chunk_size
        if effective_chunk is None:
            if self.dtype == ttnn.float32:
                env_chunk = os.environ.get("MOL1_FP32_TRIATT_CHUNK", "").strip()
                if env_chunk:
                    effective_chunk = int(env_chunk)
                else:
                    # Bound scores + probs DRAM (2 * B_chunk * H * N_pad^2 * 4B) to ~6.5 GB
                    bytes_per_row = 2 * self.no_heads * n_padded * n_padded * 4
                    auto_chunk = max(
                        self.default_fp32_chunk_size,
                        (int(6_500_000_000 // max(1, bytes_per_row)) // TILE_SIZE) * TILE_SIZE,
                    )
                    effective_chunk = min(256, max(TILE_SIZE, auto_chunk))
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
        # Cast to compute dtype before all-to-all when ending-node receives FP32 residual so fabric moves 2B/elem.
        owns_x_in = False
        if not self.starting:
            if x.dtype != self.dtype:
                x_cast = ttnn.typecast(x, self.dtype)
                x_in, is_col_major = ccl.transpose_row_to_col(x_cast)
                ttnn.deallocate(x_cast)
            else:
                x_in, is_col_major = ccl.transpose_row_to_col(x)
            owns_x_in = True
        else:
            x_in = x
            is_col_major = False

        x_norm = layernorm_to_dtype(
            x_in,
            weight=self.ln_weight,
            bias=self.ln_bias,
            epsilon=self.eps,
            target_dtype=self.dtype,
            compute_kernel_config=self.ln_compute_config,
            program_config=self.ln_program_config,
        )
        if owns_x_in:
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

        sdpa_cfg, sdpa_cc = self._resolve_sdpa_configs(n_pad, allow_retain_mask=True)

        o_concat = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            is_causal=False,
            scale=self.sdpa_scale,
            program_config=sdpa_cfg,
            compute_kernel_config=sdpa_cc,
            output_concat_heads=True,
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        o_flat = ttnn.reshape(o_concat, (b_chunk, n_pad, hd))

        if self.w_g is not None:
            g_raw = minimal_matmul_linear(
                x_chunk,
                self.w_g,
                device=self.device,
                compute_kernel_config=self.mm_compute_config,
            )
            o_gated = multiply_sigmoid_gate(o_flat, g_raw, dtype=self.dtype)
            ttnn.deallocate(o_concat)
            ttnn.deallocate(g_raw)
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
